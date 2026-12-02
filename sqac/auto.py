"""sqac.auto — automation hooks for memory injection & capture.

Fights time-based memory drift by making observe / checkpoint / inject
scriptable and schedulable, independent of any agent harness:

    sqac inject   Print the current memory-injection block (bootstrap + attention).
    sqac observe  Record a turn / observation into session memory.
    sqac auto     Long-running loop: checkpoint on an interval, optionally tail
                  an observe file (one observation per line).

All three share one memory dir (``--dir`` / ``SQAC_MEM_DIR`` / ``~/.sqacm``)
with the MCP server and the integrations middleware, so an OS scheduled task, a
shell profile, or any harness (opencode, opencode-genos, ...) drives the SAME
memory. No ``mcp`` extra is required — this module only uses the core.

Reuses the exact bootstrap/attention/continuity code paths the MCP surface uses
(``continuity.bootstrap_packet`` / ``attention.render_block_with_fallback``), so
``sqac inject`` and ``mem_bootstrap`` never disagree.
"""

from __future__ import annotations

import argparse
import json
import os
import sys
import time
from pathlib import Path
from types import SimpleNamespace
from typing import Optional

from .rack import CartridgeRack
from .offloader import ContextOffloader
from .dms import DMS
from .continuity import ContinuityStore, bootstrap_packet, detect_host
from .tasks import project_name, TaskManager
from .attention import render_block_with_fallback
from . import textnorm

DEFAULT_MEM_DIR = "~/.sqacm"
DEFAULT_ROUTES = {"fact": "facts", "doc": "docs", "skill": "skills", "task": "tasks"}
DEFAULT_CARTRIDGES = ("facts", "docs", "skills", "tasks")
SESSION_BUDGET = 25_000  # DMS budget: capacity sweep sweet spot

FLUSH_TURNS = int(os.environ.get("SQAC_SESSION_FLUSH_TURNS", "10"))
FLUSH_SECS = float(os.environ.get("SQAC_SESSION_FLUSH_SECS", "60"))
ATTENTION_TURNS = int(os.environ.get("SQAC_ATTENTION_TURNS", "5"))


# ── shared state ─────────────────────────────────────────────────────────────

def build_state(memory_dir: Optional[str | Path] = None) -> SimpleNamespace:
    """Build the rack + session offloader + continuity store for a memory dir.

    Mirrors ``sqac_mcp._MemoryState`` but without the optional ``mcp`` import,
    so the CLI automation works with a bare ``pip install sqac``.
    """
    d = Path(memory_dir or os.environ.get("SQAC_MEM_DIR", DEFAULT_MEM_DIR)).expanduser()
    d.mkdir(parents=True, exist_ok=True)
    semantic = os.environ.get("SQAC_SEMANTIC", "1") != "0"
    rack = CartridgeRack(
        directory=d,
        routes=dict(DEFAULT_ROUTES),
        default="facts",
        semantic=semantic,
        min_confidence=0.60,
        auto_load=True,
        max_entries=25_000,
        folder_routing=True,
        normalizer=textnorm.from_env(),
    )
    for name in DEFAULT_CARTRIDGES:
        if name not in rack:
            rack.create(name, description=f"{name} cartridge (auto-created)")
    session = ContextOffloader(
        d / "session.sqac", window=8, semantic=semantic, dms=DMS(budget=SESSION_BUDGET)
    )
    continuity = ContinuityStore.load(d / "continuity.json")
    return SimpleNamespace(dir=d, rack=rack, session=session, continuity=continuity)


def _project(project: Optional[str]) -> str:
    return project_name(project)


def _recent(state: SimpleNamespace, project: str, n: int = 5) -> list[dict]:
    """Most relevant recent exchanges for the active goal (fail-safe empty)."""
    try:
        rec = state.continuity.record(project)
        query = rec.get("goal") or rec.get("last_summary") or project
        return state.session.recall_detailed(query, top_k=n)
    except Exception:
        return []


def render_attention(state: SimpleNamespace, project: str) -> str:
    """Current attention block (explicit tasks first, derived fallback)."""
    try:
        tm = TaskManager(state.rack)
        cur = [(t["content"], t["mem_id"]) for t in tm.list(status="current", project=project)]
        pnd = [(t["content"], t["mem_id"]) for t in tm.list(status="pending", project=project)]
    except Exception:
        cur, pnd = [], []
    return render_block_with_fallback(
        state.session.turn_count, cur, pnd,
        offloader=state.session, continuity=state.continuity, project=project,
    )


# ── primitives ───────────────────────────────────────────────────────────────

def render_injection(state: SimpleNamespace, project: Optional[str] = None,
                     host: Optional[str] = None, model: Optional[str] = None,
                     touch: bool = True) -> dict:
    """The injection packet: bootstrap context + current attention block.

    Records that this host just engaged (like ``mem_bootstrap``) unless
    ``touch=False``. Never fabricates — an empty project reports no prior state.
    """
    proj = _project(project)
    host_name = detect_host(host)
    packet = bootstrap_packet(
        project=proj,
        continuity=state.continuity,
        host=host_name,
        model=model,
        session_stats=state.session.stats(),
        rack_stats=state.rack.stats(),
        recent=_recent(state, proj),
    )
    packet["attention"] = render_attention(state, proj)
    if touch:
        state.continuity.touch(proj, host=host_name, model=model)
        state.continuity.save()
    return packet


def do_observe(state: SimpleNamespace, text: str, role: str = "user",
               project: Optional[str] = None, force_save: bool = False) -> dict:
    """Record one turn into session memory; include attention when due.

    ``force_save`` persists immediately (for one-shot CLI use where the process
    exits after a single turn); the long-running ``auto`` loop leaves it False so
    the save debounce applies and checkpoints flush the buffer.
    """
    proj = _project(project)
    evicted = state.session.observe(role, text)
    if force_save or state.session.should_flush(FLUSH_TURNS, FLUSH_SECS):
        state.session.save()
    out: dict = {"recorded": True, "turn": state.session.turn_count, "project": proj}
    if evicted is not None:
        out["evicted_exchange"] = evicted
    if state.session.attention_due(ATTENTION_TURNS):
        out["attention"] = render_attention(state, proj)
    return out


def do_checkpoint(state: SimpleNamespace, reason: str = "auto", goal: Optional[str] = None,
                  summary: Optional[str] = None, project: Optional[str] = None,
                  host: Optional[str] = None) -> dict:
    """Persist a task-boundary handoff (mirrors ``mem_checkpoint``)."""
    proj = _project(project)
    host_name = detect_host(host)
    rec = state.continuity.checkpoint(proj, host=host_name, goal=goal, summary=summary)
    state.continuity.save()
    state.session.record_checkpoint()
    state.session.save()
    try:
        from . import events
        events.emit("mem_checkpoint", project=proj, goal=goal, host=host_name, source="auto")
    except Exception:
        pass
    return {
        "project": proj,
        "saved": True,
        "reason": reason,
        "goal": rec.get("goal"),
        "summary": rec.get("last_summary"),
        "last_host": rec.get("last_host"),
        "checkpoints": len(rec.get("checkpoints", [])),
    }


# ── observe-file tail ────────────────────────────────────────────────────────

class _Tail:
    """Minimal ``tail -f`` over a text file (one observation per line)."""

    def __init__(self, path: str | Path):
        self.path = Path(path).expanduser()
        self._f = None
        self._pos = 0

    def _open(self):
        if self._f is None:
            self._f = self.path.open("r", encoding="utf-8", errors="replace")
            self._f.seek(0, os.SEEK_END)  # start at end: only NEW lines
            self._pos = self._f.tell()

    def readlines(self) -> list[str]:
        if not self.path.exists():
            return []
        self._open()
        # rotation / truncation guard
        try:
            if self._f.tell() > self.path.stat().st_size:
                self._f.seek(0)
        except OSError:
            return []
        return self._f.readlines()

    def close(self):
        if self._f is not None:
            self._f.close()
            self._f = None


# ── the loop ─────────────────────────────────────────────────────────────────

def auto_loop(state: SimpleNamespace, interval: float = 60.0,
              observe_file: Optional[str | Path] = None, project: Optional[str] = None,
              host: Optional[str] = None, quiet: bool = False,
              max_checkpoints: Optional[int] = None, poll: float = 0.5) -> dict:
    """Run the checkpoint/observe loop until interrupted (or ``max_checkpoints``).

    Returns a summary dict (used by tests and the ``--max-checkpoints`` exit).
    """
    tail = _Tail(observe_file) if observe_file else None
    checkpoints = 0
    observed = 0
    last_cp = 0.0  # monotonic clock of last checkpoint (0 => due immediately)
    try:
        while True:
            now = time.monotonic()
            if now - last_cp >= interval:
                do_checkpoint(state, reason="auto", project=project, host=host)
                checkpoints += 1
                last_cp = now
                if not quiet:
                    print(f"[sqac auto] checkpoint #{checkpoints} saved "
                          f"(turn {state.session.turn_count})", file=sys.stderr)
                if max_checkpoints is not None and checkpoints >= max_checkpoints:
                    break
            if tail is not None:
                for line in tail.readlines():
                    line = line.rstrip("\n")
                    if line.strip():
                        do_observe(state, line, role="user", project=project)
                        observed += 1
            time.sleep(max(0.05, min(poll, interval)))
    except KeyboardInterrupt:
        if not quiet:
            print("\n[sqac auto] stopped", file=sys.stderr)
    finally:
        if tail is not None:
            tail.close()
    return {"checkpoints": checkpoints, "observed": observed,
            "turn": state.session.turn_count}


# ── CLI entry (python -m sqac.auto) ──────────────────────────────────────────

def main(argv: Optional[list[str]] = None) -> int:
    ap = argparse.ArgumentParser(prog="sqac auto", description="SQAC memory automation hooks")
    ap.add_argument("--dir", default=None, help=f"memory dir (default: {DEFAULT_MEM_DIR})")
    sub = ap.add_subparsers(dest="cmd", required=True)

    p_inj = sub.add_parser("inject", help="print the current injection block")
    p_inj.add_argument("--project", default=None)
    p_inj.add_argument("--host", default=None)
    p_inj.add_argument("--model", default=None)
    p_inj.add_argument("--json", action="store_true", help="emit JSON (default: text)")

    p_obs = sub.add_parser("observe", help="record a turn into session memory")
    p_obs.add_argument("text", nargs="?", default=None, help="observation (stdin if omitted)")
    p_obs.add_argument("--role", default="user", choices=("user", "assistant"))
    p_obs.add_argument("--project", default=None)

    p_auto = sub.add_parser("auto", help="checkpoint on an interval; optionally tail a file")
    p_auto.add_argument("--interval", type=float, default=60.0)
    p_auto.add_argument("--observe-file", default=None)
    p_auto.add_argument("--project", default=None)
    p_auto.add_argument("--host", default=None)
    p_auto.add_argument("--quiet", "-q", action="store_true")
    p_auto.add_argument("--max-checkpoints", type=int, default=None,
                        help="stop after N checkpoints (default: run forever)")

    args = ap.parse_args(argv)
    state = build_state(args.dir)

    if args.cmd == "inject":
        packet = render_injection(state, project=args.project, host=args.host, model=args.model)
        if args.json:
            print(json.dumps(packet, indent=2, default=str))
        else:
            print(packet.get("summary", ""))
            if packet.get("attention"):
                print()
                print(packet["attention"], end="")
        return 0

    if args.cmd == "observe":
        text = args.text if args.text is not None else sys.stdin.read()
        out = do_observe(state, text, role=args.role, project=args.project)
        print(json.dumps(out, indent=2, default=str))
        return 0

    if args.cmd == "auto":
        summary = auto_loop(state, interval=args.interval, observe_file=args.observe_file,
                            project=args.project, host=args.host, quiet=args.quiet,
                            max_checkpoints=args.max_checkpoints)
        if args.max_checkpoints is not None:
            print(json.dumps(summary, indent=2, default=str))
        return 0

    return 2


if __name__ == "__main__":
    sys.exit(main())