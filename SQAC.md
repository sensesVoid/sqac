# SQAC — Official Agentic Guide

> The single source of truth for how an agent should use SQAC. Read this once;
> it is the difference between an agent that *queries* memory and one that
> *rereads* the world.

SQAC (Symbolic Query Addressable Cartridge) gives your model a memory it can
carry in a file. Facts, skills, session context, agent personas, and secrets
become portable `.sqac` cartridges that any LLM can **search** at runtime —
exact, lexical/fuzzy, and optional semantic tiers — with a confidence gate that
**fails safe**: when SQAC doesn't know, it says so instead of inventing an
answer.

The core principle: **query, don't reread.** Keep the markdown for humans; give
the cartridge to the agent.

---

## 1. One memory dir, every surface

All surfaces share one memory dir (`--dir` / `SQAC_MEM_DIR` / `~/.sqacm`), so a
fact written in one harness is visible in every other:

| Surface | How memory is reached |
|---|---|
| **MCP** (`sqac-mcp`) | `mem_*` tools + `memory://context` resource — the richest surface |
| **CLI** (`sqac`) | `sqac inject / observe / auto / teach / search / get / checkpoint` |
| **HTTP** (`sqac-server`) | `GET /attention`, `POST /session/observe`, `GET /entries/{mem_id}`, … |
| **Middleware** | `from sqac.integrations import wrap` around any OpenAI-compatible client |

Wire a harness once: `sqac mcp setup --host <cli>` prints the config block (and
an automation snippet). `opencode` and `opencode-genos` share the same
`opencode.json` shape.

---

## 2. The memory protocol (the loop)

Follow this every session. It is the antidote to memory drift.

1. **Bootstrap** — at session start, `mem_bootstrap` (or `sqac inject`). Loads
   the project's continuity packet: last host/model/time, active goal, last
   summary, recent checkpoints, and the current **attention block**. This puts
   you in the loop even after a CLI switch. Call it **once** per session.
2. **Narrow search** — `mem_search` / `sqac search` for the *specific* topic.
   Don't dump whole cartridges into context; search narrowly.
3. **Exact fetch** — every hit carries a `mem_id` (and a short `snippet`).
   Fetch the full entry with `mem_get(mem_id)` / `sqac get <mem_id>` (O(1)) —
   `mem_get` also accepts the stable `key` as a fallback. Never re-search for
   something you just found.
4. **Deliberate writes** — `mem_write(key=..., content=...)` / `sqac teach
   "..." --key k`. Use an explicit, stable key. The response gives you the
   `mem_id` — keep it.
5. **Task state** — `task_add` / `task_done` / `task_list` (per-project,
   excluded from ordinary search). `task_done` graduates the task to a durable
   `kind=fact` memory, **preserving the mem_id**.
6. **Structured checkpoint** — at every task boundary (goal reached, blocker,
   context switch), `mem_checkpoint(goal=..., summary=...)`. Any later session,
   any CLI, resumes exactly here.
7. **Explicit correction** — when reality changes, write a correcting fact with
   `mem_write`. Never leave a stale checkpoint or fact unchallenged (see §5).

---

## 3. Tool & command reference

### MCP memory tools (`sqac-mcp`)

| Tool | Purpose |
|---|---|
| `mem_bootstrap` | Load working context at session start (once) |
| `mem_search` / `mem_recall` / `mem_recall_detailed` | Fuzzy/semantic recall — compact by default (confidence + `mem_id` + `snippet`); `compact=false` for full bodies |
| `mem_get(mem_id)` | O(1) exact fetch by `mem_id` (or stable `key`) |
| `mem_write(key, content)` | Store a fact/skill/doc with a stable key |
| `mem_observe(role, text)` | Record a live turn into session memory |
| `mem_checkpoint(goal, summary)` | Persist a task-boundary handoff |
| `mem_graduate` / `mem_sparsify` | Promote stable findings / demote low-utility ones |
| `mem_swap` / `mem_save` / `mem_stats` | Hot-swap cartridges / flush / stats |
| `mem_cartridge_create` / `mem_cartridge_list` | Manage cartridges |
| `task_add` / `task_done` / `task_list` | Per-project task state |

Plus the `memory://context` resource (always-current context) and separate
servers for agent / vault / secret / cloud / code-graph tools.

### CLI (`sqac`)

```bash
sqac inject                      # print memory block (bootstrap + attention) — hydrate a session
sqac observe "..."               # record a turn (stdin if no text)
sqac auto --interval 60          # background checkpoint loop (fights drift)
sqac teach "..." --key k         # store one fact
sqac search "query"              # retrieve it back
sqac get <mem_id>                # O(1) exact lookup
sqac init . / sqac track .       # build / keep a project cartridge in sync
sqac checkpoint create/recover   # rate-limit recovery checkpoints
sqac stats / compact             # stats / tombstone GC
sqac agent / vault / secret / cloud / graph / mcp setup
```

### HTTP (`sqac-server`)

`GET /attention` · `POST /session/observe` · `GET /entries/{mem_id}` ·
`GET /rack` · `POST /teach` · `GET /events` (SSE) · `GET /describe` ·
`GET /version` — self-hosting memory behind your own endpoints.

---

## 4. Retrieval & the confidence gate

Every entry is reachable three ways:

- **Exact** — key lookup, O(1).
- **Lexical/fuzzy** — 1024-bit key similarity (SIMD popcount, numpy fallback).
- **Semantic** (optional) — paraphrase matching, no GPU/torch required.

Below the confidence threshold SQAC returns **"not in memory"** rather than a
confident guess. Treat that as a real answer: it means *write the fact* (step 4)
or *say you don't know* — never fabricate.

`mem_search` is **compact by default**: each hit is metadata + `mem_id` + a short
`snippet`, not the full body — cheap to scan, then `mem_get(mem_id)` for the one
you need. Pass `compact=false` when you actually want full bodies.

---

## 5. Corrections & staleness (critical)

Checkpoints and facts go **stale** after reality changes. One bad checkpoint can
propagate across sessions until something challenges it. The rule:

- **Correct explicitly.** Write a new fact with a correcting key/content via
  `mem_write`. State plainly that it supersedes the old value.
- **Re-checkpoint.** After a correction, `mem_checkpoint` with an updated
  `summary` so the next session's bootstrap reflects the correction, not the
  stale state.
- **Prefer fresh over assumed.** If a recalled fact conflicts with what you just
  observed, trust the observation and write the correction.

Structured checkpoints (`goal` + `summary`) plus explicit corrections keep the
bootstrap packet honest.

---

## 6. Attention block & task state

The compact `[SQAC attention | turn N]` block (Current + Pending tasks, with
mem_ids) is re-injected every `SQAC_ATTENTION_TURNS` (default 5) turns and
immediately on task changes. Sources, in priority order:

1. **Explicit tasks** — `TaskManager.list(status="current"|"pending")`.
2. **Derived fallback** — Current = continuity goal; Pending = recent session
   exchanges.

Keep Current ≤ 5 and Pending ≤ 10 (hard 150-token budget). Finished tasks
graduate to facts with mem_id preserved.

---

## 7. Automation hooks (fight drift)

Memory drifts over time. Make observe/checkpoint/inject schedulable so context
stays grounded without relying on the agent remembering:

```bash
sqac inject                                   # hydrate any session/harness
echo "Ship the fix" | sqac observe            # capture a turn from a script
sqac auto --interval 60                        # background checkpoint loop
sqac auto --interval 30 --observe-file turns.log
```

Schedule `sqac auto` via Task Scheduler / cron (use `--max-checkpoints 1` per
cron tick so daemons don't stack). Full recipes: [docs/AUTOMATION.md](docs/AUTOMATION.md).

---

## 8. Project scoping, host & model

- **Project key** — inferred from cwd basename; override with `project=`.
  Task state and the attention block filter by active project (`SQAC_PROJECT`).
  `task_done` rejects ids from other projects (honest miss).
- **Host/model detection** — `mem_bootstrap` records which host/model just
  engaged, so a later session on a different CLI resumes seamlessly. Override
  with `host=` / `model=`.

---

## 9. Official skills

Task-focused playbooks live in [`skills/`](skills/) (loadable by opencode,
opencode-genos, Claude Code, …):

| Skill | Use when |
|---|---|
| [`sqac-memory`](skills/sqac-memory/SKILL.md) | The core loop: bootstrap, narrow search, get, write |
| [`sqac-checkpoint`](skills/sqac-checkpoint/SKILL.md) | Task boundaries, structured checkpoints, corrections |
| [`sqac-automation`](skills/sqac-automation/SKILL.md) | Setting up inject/observe/auto to stop drift |

---

## 10. Rules (do / don't)

**Do**
- Bootstrap once per session; re-checkpoint at boundaries.
- Fetch by `mem_id` instead of re-searching.
- Write with explicit, stable keys; keep the returned `mem_id`.
- Correct stale facts explicitly and re-checkpoint.
- Say "not in memory" when the gate fails.

**Don't**
- Reread whole cartridges into context — search narrowly.
- Trust a recalled fact over a fresh observation.
- Leave a stale checkpoint unchallenged after a correction.
- Store secrets in plaintext cartridges — use the vault (AES-256-GCM).

---

*SQAC stands on hyperdimensional computing and vector-symbolic architecture
research — see [docs/THESIS.md](docs/THESIS.md) and `experiments/`.*