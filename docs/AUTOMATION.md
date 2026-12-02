# Automation Hooks

Memory drifts over time: an agent's working context falls out of sync with what
is actually stored, checkpoints go stale after corrections, and a fresh session
re-reads the world instead of querying it. The automation hooks make
**observe / checkpoint / inject** scriptable and schedulable so memory stays
grounded without relying on the agent remembering to call a tool.

All three commands share one memory dir (`--dir` / `SQAC_MEM_DIR` /
`~/.sqacm`) with the MCP server and the integrations middleware — an OS
scheduled task, a shell profile, or any harness (opencode, opencode-genos, …)
drives the **same** memory. No `mcp` extra required (`pip install sqac` is
enough).

## The three primitives

```bash
# INJECT — print the current memory block (bootstrap context + attention)
sqac inject                 # human-readable: summary + [SQAC attention | turn N]
sqac inject --json          # machine-readable packet (project, goal, checkpoints, attention)

# OBSERVE — record a turn / observation into session memory
sqac observe "We deploy to ARM64 only"
echo "Ship the fix" | sqac observe --role assistant

# AUTO — long-running loop: checkpoint every N seconds, optionally tail a file
sqac auto --interval 60                      # checkpoint every 60s until Ctrl-C
sqac auto --interval 30 --observe-file turns.log   # also: each new line -> observe
```

| Command | Direction | Use |
|---|---|---|
| `sqac inject` | memory → context | hydrate any harness / session start |
| `sqac observe` | context → memory | capture a turn from a script or OS task |
| `sqac auto` | both (loop) | background daemon that fights drift |

`sqac auto` prints the injection summary on startup, then checkpoints on the
interval (flushing the session buffer to durable storage and recording a
continuity handoff). With `--observe-file` it tails the file (one observation
per line, only *new* lines) and records each one. `--max-checkpoints N` stops
after N checkpoints (handy for tests / one-shot runs).

## Wiring into a harness (opencode, opencode-genos, …)

`sqac mcp setup --host opencode` prints the `opencode.json` MCP block **and** an
automation snippet. `opencode-genos` uses the same config shape (alias). The
memory hook tells the agent to `mem_bootstrap` at session start and
`mem_checkpoint` at task boundaries; the automation snippet covers the
agent-free path.

Recommended integration pattern (works today, any harness):

1. **Bootstrap** — `sqac inject` (or `mem_bootstrap`) at session start.
2. **Narrow search** — `mem_search`/`sqac search` for the specific topic.
3. **Exact fetch** — `mem_get(mem_id)` / `sqac get <mem_id>` (no re-search).
4. **Deliberate writes** — `mem_write`/`sqac teach` with an explicit key.
5. **Task state** — `task_add`/`task_done` (graduates to a fact, mem_id kept).
6. **Structured checkpoint** — `mem_checkpoint(goal=, summary=)` at boundaries.
7. **Explicit correction** — write a correcting fact; never leave a stale
   checkpoint unchallenged.

## Background OS task (no agent running)

Run `sqac auto` on a schedule so memory is checkpointed even when no agent is
active.

### Windows (Task Scheduler)

Create a task that runs at logon / every N minutes:

```
Program:  python
Args:     -m sqac auto --dir C:\Users\you\.sqacm --interval 60
Start in: C:\path\to\repo   (so the project key resolves)
```

Or one-shot observe from a script: `echo "..." | sqac observe --dir ...`.

### macOS / Linux (cron)

```cron
# checkpoint every 5 minutes
*/5 * * * * cd /path/to/project && sqac auto --dir ~/.sqacm --interval 300 --quiet --max-checkpoints 1
```

`--max-checkpoints 1` makes each cron tick a single checkpoint then exit (so cron
does not stack daemons). For a continuous daemon instead, run `sqac auto` under
a process manager (launchd / systemd) without `--max-checkpoints`.

## Cadence & tuning

| Env var | Default | Meaning |
|---|---|---|
| `SQAC_MEM_DIR` | `~/.sqacm` | shared memory dir |
| `SQAC_SESSION_FLUSH_TURNS` | `10` | save session after N observes |
| `SQAC_SESSION_FLUSH_SECS` | `60` | …or M seconds |
| `SQAC_ATTENTION_TURNS` | `5` | re-inject attention every N turns |

One-shot `sqac observe` always flushes (the process exits after one turn); the
`sqac auto` loop uses the debounce and flushes on each checkpoint.

## See also

- [ATTENTION.md](ATTENTION.md) — the `[SQAC attention | turn N]` block
- [MCP.md](MCP.md) — the `mem_*` tool reference
- [INTEGRATIONS.md](INTEGRATIONS.md) — automatic middleware hydration