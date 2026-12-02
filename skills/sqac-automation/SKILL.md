---
name: sqac-automation
description: Set up SQAC automation hooks — sqac inject / observe / auto — so memory is continuously injected and captured without relying on the agent remembering. Load when memory drifts over time, when you want a background checkpoint loop, or when wiring opencode / opencode-genos / an OS scheduled task. Companion to sqac-memory.
---

# SQAC automation hooks

Memory drifts over time: context falls out of sync with what's stored and fresh
sessions reread the world. Make observe/checkpoint/inject schedulable so memory
stays grounded. Full recipes: [`docs/AUTOMATION.md`](../../docs/AUTOMATION.md).

## The three primitives

```bash
sqac inject                                   # print memory block (bootstrap + attention)
echo "Ship the fix" | sqac observe            # record a turn (stdin if no text)
sqac auto --interval 60                        # background checkpoint loop
sqac auto --interval 30 --observe-file turns.log
```

- **`sqac inject`** — hydrate any session/harness. Use at session start.
- **`sqac observe`** — capture a turn from a script or OS task. One-shot runs
  force a save so the turn survives the process.
- **`sqac auto`** — long-running loop: checkpoint on `--interval` (flush +
  continuity handoff), optionally tail `--observe-file` (one observation per
  line, new lines only). `--max-checkpoints N` stops after N (for cron/tests).

All three share one memory dir (`--dir` / `SQAC_MEM_DIR` / `~/.sqacm`) with the
MCP server and middleware. No `mcp` extra required.

## Wire a harness

`sqac mcp setup --host opencode` prints the `opencode.json` block **and** an
automation snippet. `opencode-genos` uses the same config shape (alias).

## Background OS task (no agent running)

- **Windows (Task Scheduler):** run `python -m sqac auto --dir <mem> --interval 60`
  at logon / on a schedule. For a one-shot observe: `echo "..." | sqac observe --dir <mem>`.
- **macOS / Linux (cron):** `*/5 * * * * cd /proj && sqac auto --dir ~/.sqacm --interval 300 --quiet --max-checkpoints 1`
  (`--max-checkpoints 1` so cron ticks don't stack daemons).

## Done criteria

`sqac auto` runs on a schedule (or `sqac inject` runs at session start), and new
turns are captured via `sqac observe` or the `--observe-file` tail.