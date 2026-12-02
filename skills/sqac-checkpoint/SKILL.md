---
name: sqac-checkpoint
description: Use SQAC task state and structured checkpoints at task boundaries — task_add/task_done/task_list, mem_checkpoint(goal, summary), and explicit corrections that supersede stale facts. Load when a task completes, hits a blocker, you switch context, or a recalled fact conflicts with fresh reality. Companion to sqac-memory.
---

# SQAC checkpoints & corrections

Checkpoints and facts go **stale** after reality changes; one bad checkpoint can
propagate across sessions until something challenges it. This skill keeps the
bootstrap packet honest. Full guide: [`SQAC.md`](../../SQAC.md) §5–6.

## Task state (per-project, excluded from ordinary search)

- `task_add(content=...)` — add a pending task.
- `task_list(status="current"|"pending")` — see what's in flight.
- `task_done(mem_id=...)` — finish it; **graduates to a durable `kind=fact`
  memory, preserving the mem_id**. Rejects ids from other projects (honest miss).

The attention block (Current + Pending, with mem_ids) is re-injected every
`SQAC_ATTENTION_TURNS` (default 5) turns and immediately on task changes.

## Structured checkpoint (at every boundary)

Call `mem_checkpoint(goal=..., summary=...)` (MCP) or
`sqac auto`/`sqac observe` (CLI) when:

- a goal is reached,
- you hit a blocker,
- you switch context or CLI.

`goal` = the active objective carried forward. `summary` = what was accomplished
and where it left off. Any later session, any CLI, resumes exactly here via
`mem_bootstrap`.

## Explicit correction (critical)

When a recalled fact conflicts with what you just observed, **trust the
observation** and correct explicitly:

1. `mem_write(key=..., content=<corrected fact>)` — state plainly it supersedes
   the old value.
2. `mem_checkpoint(goal=..., summary=<updated>)` — so the next bootstrap reflects
   the correction, not the stale state.

Never leave a stale checkpoint or fact unchallenged.

## Done criteria

Task state is current, a structured checkpoint captures goal + summary, and any
correction is written as a new fact and re-checkpointed.