---
name: sqac-memory
description: Use SQAC's core memory loop — bootstrap working context, narrow search, exact fetch by mem_id, and deliberate writes with stable keys. Load at the start of any session that uses SQAC, or when you need to recall or store a fact without rereading whole cartridges. Companion to sqac-checkpoint and sqac-automation.
---

# SQAC memory loop

The antidote to rereading: **query, don't reread.** Follow these steps every
session. Full guide: [`SQAC.md`](../../SQAC.md).

## 1. Bootstrap (once per session)

Call `mem_bootstrap` (MCP) or `sqac inject` (CLI). This loads the project's
continuity packet — last host/model, active goal, last summary, recent
checkpoints — plus the current `[SQAC attention | turn N]` block. Do this once;
it puts you in the loop even after a CLI switch.

If the packet says "no prior state recorded", that's honest — proceed and write
facts as you learn them.

## 2. Narrow search

`mem_search` / `sqac search "specific topic"`. Search the *specific* thing you
need — never dump a whole cartridge into context. Results are **compact by
default** (confidence + `mem_id` + a short `snippet`); pass `compact=false` only
when you truly want full bodies. Use `mem_recall_detailed` for scores/tiers.

## 3. Exact fetch by mem_id

Every hit carries a `mem_id` (and a `snippet`). Fetch the full entry with
`mem_get(mem_id)` (MCP) or `sqac get <mem_id>` (CLI) — O(1). `mem_get` also
accepts the stable `key` as a fallback. **Never re-search for something you just
found.** Keep the mem_id.

## 4. Deliberate writes

`mem_write(key="stable-key", content="...")` or `sqac teach "..." --key k`. Use
an explicit, stable key. The response returns the canonical `mem_id` — record it;
you'll use it for exact fetch and to reference the fact later.

## 5. Respect the confidence gate

Below threshold, SQAC returns **"not in memory."** Treat that as a real answer:
either write the fact (step 4) or say you don't know. Never fabricate to fill the
gap.

## Done criteria

You can answer from memory with mem_ids in hand, you wrote new facts with stable
keys, and you did not reread cartridges. At task boundaries, hand off to
[`sqac-checkpoint`](../sqac-checkpoint/SKILL.md).