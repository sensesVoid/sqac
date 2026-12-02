"""Tests for sqac.auto — automation hooks (inject / observe / auto)."""

from __future__ import annotations

import json

import pytest

from sqac import auto, mcp_setup


@pytest.fixture(autouse=True)
def _no_semantic(monkeypatch):
    # keep tests fast + offline: no static-encoder model
    monkeypatch.setenv("SQAC_SEMANTIC", "0")


# ── build_state ──────────────────────────────────────────────────────────────

def test_build_state_creates_default_cartridges(tmp_path):
    st = auto.build_state(tmp_path)
    for name in auto.DEFAULT_CARTRIDGES:
        assert name in st.rack
    assert (tmp_path / "session.sqac").exists() is False  # created lazily on save


# ── inject ───────────────────────────────────────────────────────────────────

def test_inject_returns_bootstrap_and_attention(tmp_path):
    st = auto.build_state(tmp_path)
    packet = auto.render_injection(st, project="demo", host="opencode")
    assert packet["project"] == "demo"
    assert "summary" in packet
    assert "attention" in packet
    assert packet["attention"].startswith("[SQAC attention | turn")
    # bootstrap records that this (real) host engaged
    assert st.continuity.record("demo").get("last_host") == "opencode"


def test_inject_touch_false_does_not_record(tmp_path):
    st = auto.build_state(tmp_path)
    auto.render_injection(st, project="demo", touch=False)
    assert st.continuity.record("demo").get("last_host") is None


# ── observe ──────────────────────────────────────────────────────────────────

def test_observe_persists_across_processes(tmp_path):
    st = auto.build_state(tmp_path)
    out = auto.do_observe(st, "We deploy to ARM64 only", force_save=True)
    assert out["recorded"] is True
    assert out["turn"] == 1
    # a fresh state (new "process") sees the persisted turn
    st2 = auto.build_state(tmp_path)
    assert st2.session.turn_count == 1


def test_observe_includes_attention_when_due(tmp_path, monkeypatch):
    monkeypatch.setattr(auto, "ATTENTION_TURNS", 1)
    st = auto.build_state(tmp_path)
    out = auto.do_observe(st, "hello", force_save=True)
    assert "attention" in out


# ── checkpoint ───────────────────────────────────────────────────────────────

def test_checkpoint_records_goal_and_summary(tmp_path):
    st = auto.build_state(tmp_path)
    res = auto.do_checkpoint(st, goal="ship v1.5", summary="hooks done", project="demo")
    assert res["saved"] is True
    rec = st.continuity.record("demo")
    assert rec.get("goal") == "ship v1.5"
    assert rec.get("last_summary") == "hooks done"
    assert len(rec.get("checkpoints", [])) == 0  # record() strips the trail
    assert len(st.continuity.last_checkpoints("demo")) == 1


# ── auto loop ────────────────────────────────────────────────────────────────

def test_auto_loop_stops_after_max_checkpoints(tmp_path):
    st = auto.build_state(tmp_path)
    summary = auto.auto_loop(st, interval=0.01, max_checkpoints=3, quiet=True, poll=0.01)
    assert summary["checkpoints"] == 3
    assert len(st.continuity.last_checkpoints("demo_project")) == 0  # project key is cwd-based


def test_auto_loop_checkpoints_use_project(tmp_path):
    st = auto.build_state(tmp_path)
    auto.auto_loop(st, interval=0.01, max_checkpoints=1, project="p", quiet=True, poll=0.01)
    assert len(st.continuity.last_checkpoints("p")) == 1


# ── tail ─────────────────────────────────────────────────────────────────────

def test_tail_reads_only_new_lines(tmp_path):
    f = tmp_path / "turns.log"
    f.write_text("old line\n", encoding="utf-8")
    t = auto._Tail(f)
    assert t.readlines() == []  # starts at end
    with f.open("a", encoding="utf-8") as fh:
        fh.write("new1\nnew2\n")
    assert t.readlines() == ["new1\n", "new2\n"]
    t.close()


def test_tail_missing_file_is_empty(tmp_path):
    t = auto._Tail(tmp_path / "nope.log")
    assert t.readlines() == []
    t.close()


# ── CLI entry (python -m sqac.auto) ──────────────────────────────────────────

def test_main_inject_json(tmp_path, capsys):
    rc = auto.main(["--dir", str(tmp_path), "inject", "--json", "--project", "demo"])
    assert rc == 0
    packet = json.loads(capsys.readouterr().out)
    assert packet["project"] == "demo"
    assert "attention" in packet


def test_main_observe_then_auto(tmp_path, capsys):
    assert auto.main(["--dir", str(tmp_path), "observe", "a fact"]) == 0
    capsys.readouterr()
    rc = auto.main(["--dir", str(tmp_path), "auto", "--interval", "0.01",
                    "--max-checkpoints", "1", "--quiet"])
    assert rc == 0
    summary = json.loads(capsys.readouterr().out)
    assert summary["checkpoints"] == 1


# ── mcp_setup wiring ─────────────────────────────────────────────────────────

def test_opencode_snippet_present():
    snip = mcp_setup.opencode("/tmp/mem")
    assert '"sqac"' in snip
    assert "opencode-genos" in mcp_setup.GENERATORS


def test_automation_snippet_mentions_commands():
    snip = mcp_setup.automation("/tmp/mem")
    assert "sqac inject" in snip
    assert "sqac observe" in snip
    assert "sqac auto" in snip


def test_all_snippets_includes_automation():
    out = mcp_setup.all_snippets("/tmp/mem")
    assert "sqac auto" in out
    assert "Automation hooks" in out