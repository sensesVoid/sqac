# Changelog

## [1.5.5] — 2026-12-03

### Fixed (#50)
- **`mem_search` validates `kind` instead of silently returning empty** (`sqac_mcp.py`): `kind` was passed straight through to the rack, and `resolve_kind()` degrades unknown names to `generic`, so `kind=agent`, `kind=agents`, and `kind=nonsense` all silently filtered to kind-0 and returned `{"count": 0, "hits": []}` — indistinguishable from a real miss. `mem_search` now rejects `kind=agent` with a pointer to `agent_search`/`agent_list`/`agent_show` (agent cartridges are reference-only, outside the memory rack) and rejects unknown kinds with the valid set. Scoped to the `mem_search` MCP surface; `resolve_kind`'s safe-degrade contract (store/CLI/HTTP) is unchanged. Added the missing `task` kind to the `kind` description.

## [1.5.4] — 2026-12-03

### Fixed (OpenCode MCP protocol negotiation)
- **Pin `mcp` to `>=2.0,<2.2`** (`pyproject.toml`): mcp 2.2/2.3's `server/discover` always advertises `supportedVersions: ["2026-07-28"]` (modern-only). OpenCode ≥2.4 sends a `server/discover` probe in `auto` mode, races on that reply, then refuses to fall back to the `initialize` handshake — surfacing as *"connection is serving the 2026-07-28 protocol; the initialize handshake is not accepted."* mcp ≤2.1 has no `server/discover` (returns `-32601`), so OpenCode falls back to legacy cleanly (like other stdio servers). Verified: sqac 1.5.3 on mcp 2.1.1 negotiates `initialize` → `2025-11-25` and lists all tools.
- **`sqac mcp setup` pins `"protocol": "legacy"` in the OpenCode snippet** (`sqac/mcp_setup.py`): belt-and-suspenders so generated `opencode.json` uses the classic handshake even if a newer mcp is present. (Existing configs: add `"protocol": "legacy"` to the sqac server entry, or downgrade to `mcp<2.2`.)

## [1.5.3] — 2026-12-03

### Fixed (#47)
- **`sqac_mcp --dir` now propagates to the agent tools** (`sqac/agent.py`, `sqac/agent_mcp.py`, `sqac/server.py`): `agent_list`/`agent_show`/`agent_bootstrap`/`agent_search` read a static `AGENT_DIR` (and `agent_mcp` had a second hardcoded copy), so they could not see agent cartridges under `<dir>/agents` on the same store the memory tools use. The agents dir and active-agent pointer now resolve from `SQAC_MEM_DIR` (set by `--dir`) via `agent._agent_dir()` / `agent._active_agent_path()`, with `agent_mcp` and the HTTP server delegating to them — one source of truth. `mem_search kind=agent` remains by design (agent cartridges are reference-only; use `agent_search`).

## [1.5.2] — 2026-12-02

### Fixed (#45)
- **`mem_bootstrap` host detection / persistence** (`sqac/continuity.py`): `detect_host()` returns the truthy string `"unknown"` on a miss, and `ContinuityStore.touch()` persisted it over a known host — so a `host=` override was clobbered on the next no-override call while `model=` (skipped when `None`) survived. `touch()` now ignores falsey placeholders (`"unknown"`/`""`/`"0"`/…), so `host=` persists exactly like `model=`. Also: a generic `SQAC_HOST` env override (most reliable signal on service hosts) and `opencode-genos` env/ancestry markers.

## [1.5.1] — 2026-12-02

### Fixed (agent-review P0 + frictions)
- **`mem_write` now returns the canonical `mem_id`** (`sqac_mcp.py`): the response is `{"written", "mem_id", "cartridge", "kind", "entries"}`. The store/rack expose the last-written id (`SqacStore.last_mem_id`, `CartridgeRack.last_written_mem_id`). Fixes the docs/impl disagreement where the guide said "the response gives you the mem_id" but it didn't — no more re-searching to recover an id you just wrote.
- **`mem_get` accepts a stable `key` as a fallback** (`sqac_mcp.py`, `SqacStore.get_by_key`, `CartridgeRack.get_by_key`): fetch by `mem_id` (O(1)) or by key; the response reports `resolved_by` and the canonical `mem_id`.
- **`mem_search` is compact by default** (`sqac_mcp.py`): each hit is metadata + `mem_id` + a short `snippet` instead of the full body (pass `compact=false` for full content) — no more expensive cartridge dumps.
- **Attention block no longer prints a blank `(mem_id )`** (`sqac/attention.py`): the `(mem_id …)` suffix is omitted for derived (id-less) goals.

### Docs
- `SQAC.md` and `skills/sqac-memory` updated for compact search + key-fallback `mem_get`.

## [1.5.0] — 2026-12-02

### Automation hooks (memory injection & capture)
Fights time-based memory drift by making observe / checkpoint / inject scriptable and schedulable, independent of any agent harness. New `sqac/auto.py` (core-only — no `mcp` extra needed) shares one memory dir with the MCP server and integrations middleware.
- **`sqac inject`** — print the current memory-injection block (bootstrap packet + `[SQAC attention | turn N]`); `--json` for machine use. Reuses `continuity.bootstrap_packet` / `attention.render_block_with_fallback`, so CLI and `mem_bootstrap` never disagree.
- **`sqac observe [text]`** — record a turn/observation into session memory (stdin if no arg); one-shot runs force a save so the turn survives the process; prints attention when due.
- **`sqac auto`** — long-running loop: checkpoint on `--interval` (flush session + continuity handoff), optionally tail `--observe-file` (one observation per line, new lines only); `--max-checkpoints N` for one-shot/test runs.
- **`sqac mcp setup`** — new automation snippet; `opencode-genos` added as an opencode config alias.
- Docs: new [docs/AUTOMATION.md](docs/AUTOMATION.md) (integration pattern + Windows Task Scheduler / cron setup); ATTENTION/README updated.

### Compatibility
- Additive; no `.sqac` format or version bump. `sqac inject`/`observe`/`auto` work with a bare `pip install sqac` (no `[mcp]` extra).

## [1.4.3] — 2026-11-25

### Open-source readiness (no code changes)
- **Relicensed to Apache License 2.0** (from BUSL-1.1). The BUSL already named Apache 2.0 as its change license; this makes SQAC OSI-approved now and adds an explicit patent grant alongside the existing copyright grant. Sole copyright holder, so no contributor consent was required. `pyproject.toml` uses the PEP 639 SPDX expression `license = "Apache-2.0"`; the redundant `License ::` classifier was removed (setuptools ≥77 rejects both together).
- **Discoverability metadata**: expanded PyPI keywords (mcp, agent-memory, hyperdimensional-computing, claude-code, cursor, opencode, …); added Development Status / Intended Audience / OS classifiers; added Documentation + Changelog project URLs; new `CITATION.cff` for citation.
- **Community files**: Contributor Covenant v2.1 `CODE_OF_CONDUCT.md`, GitHub issue forms (bug + feature) and a pull request template.
- **Docs**: mkdocs `social` plugin now generates Open Graph / Twitter cards so shared doc links unfurl with a preview image.

## [1.4.2] — 2026-11-24

### mem_id backfill & chronological ordering
- **Monotonic ULIDs** (`sqac/memid.py`): `MonotonicMemId` mints strictly-increasing ids even within one millisecond (same-ms increments the random suffix instead of re-drawing); `decode_mem_id`/`decode_mem_id_ms` decode via the Crockford alphabet (never `int(x, 32)`, which rejects 'Z').
- **Store wiring** (`sqac/store.py`): all three mint sites (`add`/`compact`/`_backfill_mem_ids`) route through the per-store monotonic generator; `load()` seeds the generator from the max existing id so a future-dated/restored id can't break newest-first ordering; `_backfill_mem_ids()` returns the count minted; new `load(backfill_mem_ids=True)` opt-out.
- **Header preservation** (`sqac/store.py`): `save()` no longer wipes the cartridge `name`/`description`/`cartridge_type` on a load→save roundtrip (fixes a latent bug affecting every save).
- **`list_by_recency` + `sqac backfill` + `sqac ids`** (`sqac/cli.py`): read-only newest-first listing (excludes tombstoned + task entries); `sqac backfill [--db]` persists legacy ids save-if-changed, skipping vault/agent/secret/session/archives/checkpoint cartridges (path + header type + try/except); bare `sqac backfill` enumerates the memory dir (`SQAC_MEM_DIR` / `~/.sqacm` / cwd).
- **`mem_backfill` MCP tool** (`sqac_mcp.py`): same operation for agents that can't shell out.

### Fixed
- `sqac backfill` / `mem_backfill` now actually persist legacy mem_ids: `load()` already backfills in memory, so the commands detect missing ids on disk (`load(backfill_mem_ids=False)` → `_backfill_mem_ids()` → save-if-changed) — legacy ids are now stable across restarts.

### Compatibility
- No `.sqac` format or version bump. `mem_id` stays in entry `meta`; older readers ignore the key; backfill-on-load already tolerated missing ids. Additive and downgrade-safe.

## [1.4.1] — Unreleased (tagged on release)

### Spec compliance (PR A2)
- **S5 upsert tombstoning**: `SqacStore.add()` tombstones the old same-key entry so the old `mem_id` is an honest miss; id tombstones persist via a `checkpoint_turn`-style header token and `claim_mem_id()` transfers id ownership on graduation/demotion.
- **Q2 cross-project rejection**: `task_done` rejects ids from other projects (honest miss, never graduated).
- **Q2 active-project filtering**: the attention block and `task_list` filter by the active project (`SQAC_PROJECT`/cwd basename).
- **S3 immediate re-injection**: `task_add`/`task_done` responses carry the refreshed attention block.
- **C5 checkpoint turn marker**: `mem_checkpoint` records the turn; the attention fallback (`recent()`) only shows session turns after the latest checkpoint; persisted across save/restart.
- **C6 continuity lifecycle**: server `/session/observe` touches + saves `ContinuityStore`; middleware loads `continuity.json` so the attention fallback shows the goal; `GET /attention` filters by project.
- **D**: `TaskManager.add` defaults to `status=pending` (spec tool signature).

### Cleanup (PR A)
- Removed dead `TaskManager.update`, dead params (`add(meta=)`, `max_pending=`), redundant `recent()` wrapping.
- `_project_name` delegates to `tasks.project_name` — **fixes a Windows portability bug** (`os.getcwd().split("/")` returned the whole path on Windows).
- Memory-dir consolidation (`integrations._memory_dir` → `tasks_dir`); route tables gain `task → tasks` (server, integrations); CLI `sqac get` uses `KIND_NAMES` (task entries no longer print as "generic").
- Attention block: 100-char per-item line cap — the ≤150-token budget is now honestly enforced.
- Graph endpoint colors `task` entries (teal).

## [1.4.0] — 2026-11-22

### Canonical mem_id & mem_get
- **`sqac/memid.py`**: 26-char Crockford base32 ULID (48-bit ms timestamp + 80 bits `os.urandom`, stdlib only).
- `SqacStore`: assigns `meta["mem_id"]` on `add()`, backfills on `load()`, store-level `_id_index` (rebuilt in `load()`/`compact()`), `get(mem_id)` O(1), `add_with_mem_id()`, `delete_entry_by_mem_id()`. Ids are preserved across compact, shard split, save/load, and export.
- **Surfaces**: MCP `mem_get`, CLI `sqac get <mem_id>`, HTTP `GET /entries/{mem_id}` (scope-aware).
- **Every hit carries `mem_id`**: `mem_search`/`_hit_json`, `mem_recall_detailed` + `mem_bootstrap.recent` + `/session/recall` (`mem_ids` arrays), `/rack/search`, `_enriched_hit`, integrations-injected memory lines.

### Tasks & attention block
- **`sqac/tasks.py`** (new): per-project tasks cartridge (`kind=task`, new first-class kind) — `task_add` / `task_done` / `task_list`. `task_done` graduates the task into a durable `kind=fact` memory **preserving its mem_id**; finished tasks never appear in the attention block.
- **Kind=task excluded from ordinary search** (tasks are working memory, not knowledge — Q1); `task_list` and the attention block are the surface.
- **`sqac/attention.py`**: compact `[SQAC attention | turn N]` block with Current + Pending sections (caps 5/10, "+N more", ≤150-token budget).
- **Attention injection (`SQAC_ATTENTION_TURNS`, default 5)** — middleware, MCP `mem_observe`, HTTP `/session/observe`; always available via `GET /attention`.
- **Derived fallback**: with no explicit tasks, Current = continuity goal, Pending = `offloader.recent(5)` — the block never comes up empty.
- **Continuity fixes (D2)**: `_MemoryState` and `server.py` now call `ContinuityStore.load()`; server gains a ContinuityStore.
- Design docs: `docs/ATTENTION.md`, `docs/NORMALIZE.md`, `docs/INTEGRATIONS.md`, `docs/superpowers/specs/`, `docs/superpowers/plans/`.

## [1.3.1] — Unreleased (tagged on release)

### Wheels
- Expanded wheel matrix to include native **Linux aarch64** wheels (Ubuntu 24.04 ARM) alongside `x86_64` and Windows. macOS users install from the sdist (pure Python + optional Rust acceleration).

### Changed
- Bumped `actions/checkout` 4 → 7 across CI and wheel workflows (supersedes dependabot #4).

## [1.3.0] — 2026-11-19

### HTTP parity (`sqac.server`)
- **Agent cartridges over HTTP** (Tier 1A): `GET /agents`, `GET/POST/PUT/DELETE /agents/{name}`. Metadata is read header-only — encrypted (SQAE) agents expose name + `encrypted` flag only, never their contents. `POST /agents` runs `create_agent` (schema-v2 binding); `PUT` applies partial binding updates (`set_binding`); `DELETE` tombstones to `agents/.trash/` (default) or unlinks with `?hard=true`. Agent names are slug-validated and traversal-proof.
- **Rack introspection + reload** (Tier 1B): `GET /rack` (mounted stems with entries/kinds/percent_full/max_entries), `GET /rack/capabilities`, `POST /reload` (re-reads the rack dir without restart).
- **Kind-aware `/teach`** (Tier 1C): with a rack mounted and `kind` set, writes route by kind (`fact`→`facts`, `doc`→`docs`, `skill`→`skills`); otherwise default-memory behavior is preserved.
- **Rack search parity** (Tier 1D): `POST /rack/search` hits now carry `cartridge`/`key`/`kind` at top level plus a top-level `searched` list; new `POST /rack/trace` adds explicit `tier` (`exact`|`fuzzy`|`semantic`) and `latency_ms`. `store._hit` meta gains `key_norm`.
- **Session lifecycle** (Tier 1E): `GET /session/stats` (entries, offloaded exchanges, turns, live buffer, window, kinds), `POST /session/graduate` (auto-creates the target like `write_routed`), `POST /session/forget` (n oldest or all turns; tombstones only, never writes elsewhere; clears the live buffer on `all_turns`). `POST /session/observe` now debounces saves like the MCP layer (`SQAC_SESSION_FLUSH_TURNS`/`SECS`).
- **Auth tiers** (Tier 2G): `--readonly`/`SQAC_READONLY=1` makes every non-GET/HEAD/OPTIONS route return 403; `--scope`/`SQAC_SCOPE=stems` restricts cartridge-scoped calls to the allowed stems (prefix match covers shards and folder artifacts) — search, stats, writes, listings, and exports/imports are all scoped, fail-closed. New `GET /capabilities` reports the active mode.
- **Cartridge lifecycle** (Tier 2F): `POST /cartridges/{name}/export` → base64 tar.gz of the single `.sqac`; `POST /cartridges/{name}/import` → counterpart with traversal guard, 50 MB cap, and an `overwrite=true` guard; rack-aware paths (folder-routed cartridges export correctly).
- **System endpoints** (Tier 2H): `GET /version` (semver + feature flags) and `GET /describe` (machine-readable route index).

### Events (SSE + webhook)
- New **`GET /events`** Server-Sent Events stream on the HTTP server: `mem_write` / `mem_graduate` / `mem_swap` / `mem_checkpoint` (and their HTTP analogs: `/teach`, `/rack/write`, `/session/graduate`) emit **metadata-only** events (never content, never secret values) with an `event:` name and monotonic `seq`. `?once=true` sends the bounded backlog (256 events) and closes — good for probes.
- **Webhooks**: `SQAC_WEBHOOK_URL` (or `SQAC_WEBHOOK`) — every event is POSTed as JSON, best-effort with a 3 s timeout; failures never propagate into write paths.
- Event bus lives in `sqac/events.py` so both the MCP layer (`mem_*`) and the HTTP server emit identically; sandboxed read-only agents can subscribe (`/events` is GET).

### Normalization
- **`sqac.textnorm`** — pluggable pre-encoding normalization for the hybrid tokenizer (opt-in via `SQAC_NORMALIZE`, off by default, fingerprint-stable): `unicode_fold` (NFKD combining-mark strip), `stopwords:<lang>` (built-in `en`; `stopwords:file=...` for any language), `affix:<lang>` (light rule-based suffix stripping; `affix:file=...` for any language). Threaded through `SqacStore`/`SqacStore.load`/`CartridgeRack`/MCP + HTTP server (mounted cartridges included). User-supplied multilingual static embedding tables work today via `SQAC_STATIC_MODEL_DIR` (see [docs/NORMALIZE.md](docs/NORMALIZE.md)).

### Integrations
- **`sqac.integrations`** — drop-in `chat.completions.create` middleware for OpenAI-compatible clients (Ollama, vLLM, LiteLLM, OpenAI): hydrates the system prompt with confidence-gated memories (`threshold=0.60`, `top_k=5`), records both turns into the session offloader (debounced), and passes responses through untouched; anything unmodeled falls through to the wrapped client. `SQAC_MEM_DIR`/`memory_dir` resolution, `SQAC_NORMALIZE` honored.

### Fixed
- **Pre-existing**: `GET /stats`/`POST /teach` (and any default-cartridge call) returned **404** when `memory.sqac` was empty — `SqacStore` implements `__len__`, so an empty store was falsy under `if s:`.
- The HTTP server mounted the rack with **no routes**, so `rack/search` and kind-routed writes could never resolve kinds; it now mirrors sqac_mcp exactly (`routes`, `default="facts"`, `auto_load`, `folder_routing`, session bucket excluded by the rack itself).

### CLI (`sqac export` / `sqac diff`)
- **`sqac export <cartridge> [--format md|json] [--out FILE]`** — serialize a plaintext cartridge to human-readable Markdown or JSON (entries, kind, source, key, type, count). Encrypted cartridges (SQAE/SQSE — vault/secret/agent) refuse to export; payloads stay in-process by design. Console-safe output on legacy (cp1252) terminals.
- **`sqac diff <old.sqac> <new.sqac> [--format md|json]`** — added / removed / updated / **reclassified** (kind-changed) entries between two cartridge versions, matched by `key_norm`. Review memory changes in git PRs; audit agent learning across sessions.

### Notes
- `POST /rack/search` and `/rack/trace` accept an optional `cartridges` scoping via `SQAC_SCOPE`; `/agents` is out of scope by design (documented in `/describe` as applying to cartridges, not agents).
- Deliverable record stored in SQAC at key `proposal:http-parity` (kind `doc`, source `maintainer-proposal`).

## [1.2.2] — 2026-11-17

### Performance
- **Session-bucket save debounce**: `mem_observe` no longer rewrites `session.sqac` on every turn. Saves are now debounced to at most every **10 turns** or **60 seconds** (env `SQAC_SESSION_FLUSH_TURNS` / `SQAC_SESSION_FLUSH_SECS`), whichever comes first, and forced immediately on explicit persist points (`mem_save`, `mem_checkpoint`, `mem_graduate`, `mem_swap`). At 18K entries a per-turn full-session rewrite is O(cartridge size); this removes it from the per-turn hot path entirely. Set `SQAC_SESSION_FLUSH_TURNS=1` / `SQAC_SESSION_FLUSH_SECS=0` to restore v1.2.1 per-turn atomic saves.
- `ContextOffloader` now tracks `_since_flush`/`_last_flush` and exposes `should_flush(turns, secs)`; `save()` resets both counters.

### Behavior change
- A crash of the MCP host now loses at most the unsaved tail of the conversation (≤ 10 turns of recallable exchanges). The cross-CLI continuity packet (`continuity.json`) is unaffected (it is written on every `mem_observe`/`mem_checkpoint`); explicit persist points still flush synchronously. `mem_sparsify` and friends are unchanged.

### Fixed
- MCP stdio tests now spawn the server with an explicit isolated `SQAC_MEM_DIR` (the MCP SDK's default child environment does not inherit it). Previously `tests/test_mcp_continuity.py` and the new debounce test silently used the developer's real `~/.sqacm`; the `recent ≥ 1` assertion previously passed only against accumulated real-home state. It now fills the offload window hermetically (8 alternating turns) before asserting.

## [1.2.1] — 2026-11-17

### Performance
- `SqacStore.stats()` and `__len__` are now **O(1)**: incremental per-kind alive counters maintained at add/delete/compact/load. `rack.stats()`/`session.stats()` cost (~11/7 ms at 18K entries) is gone, including after writes.
- `mem_bootstrap` warm path no longer pays the full kinds-loop; measured ~112–124 ms → ~100 ms on a 18K-entry memory (remaining cost is the Rust similarity scan; SIMD-bound).
- `mem_observe` no longer recomputes a full `stats()` for the save description (~50–80 ms saved per turn at 18K entries).
- `search()` hot loop: inline eligible-entries filter (no per-entry `eligible()` calls), and `heapq.nlargest` instead of full `sort()` for tier results.
- `mem_write` persists **only the written cartridge** (crash-safe, shard-aware) instead of the entire rack — ~2/3 less disk I/O per taught fact at scale.
- Format writer: one joined buffer write (single syscall pass) instead of per-entry `write()` calls; JSON payloads serialized with compact separators (~10 % faster).

### Fixed
- Cartridge serialization of `session` save path no longer forces an all-entries stats recomputation per turn.

## [1.2.0] — 2026-11-16

### Added
- **Secret Domain cartridge** (`cartridge_type: secret`, `sqac secret init/list/put-ref/get-meta/rm/rename/list-domains`): encrypted (SQSE envelope, keychain or Argon2id portable mode) registry of secret *references and metadata only*. Credential-like material is rejected in every field; `secret:` indirection chains are rejected. Backends live under `~/.sqacm/secrets/<name>.sqac`.
- **SecretResolver** (`sqac.secret_resolver.SecretResolver`): backend-only resolution of `vault:NAME`, `vault:VAULT/NAME`, `secret:DOMAIN/NAME`, `provider:1password:*`, `provider:bitwarden:*`, `op://`, `bw://` refs. Fail-closed agent allowlist enforcement (`agent_context.secret_refs`), cycle guard, hash-chained audit events without values.
- **Secret Domain MCP tools** (reference-only): `secret_list`, `secret_meta`. No plaintext tools, ever.
- **Agent schema v2** (additive): `model_profile_id`, `secret_ref`, `secret_refs`, `allowed_tools` header binding + `sync_policy`. Schema 1 cartridges remain readable and upgrade on save. `AgentCartridge.set_binding(...)`, `sqac agent bind`, `sqac agent init --model-profile/--secret-ref/--secret-refs/--allowed-tools`.
- **Per-cartridge sync policy** enforced by the sync engine (authoritative): `extra.sync_policy` = `write_through | never | local_only`, fail-closed on unreadable/encrypted headers; `agent`/`vault`/`secret` default to `never`; `secrets/` is hard-denied; pull refuses to overwrite or create policy-denied cartridges; `sqac cloud status --show-denied` surfaces policy-denied local cartridges; `sqac vault set-policy` for opting in; `sqac agent bind --sync-policy` likewise.
- `sqac cloud sync --allow-local-only-vault` removed (it was never wired up).

### Security
- **Behavior change:** agent/vault/secret cartridges no longer sync by default, even under `--force-remote`/`--force-local`. Operators must set `sync_policy: write_through` explicitly per cartridge. No data loss — denial skips sync; nothing is deleted.
- Encrypted (SQAE/SQSE) cartridges can never have their policy verified remotely; they are treated as `never` on pull.
- Vault create/save always writes `sync_policy: never` (opt-in only via `sqac vault set-policy`).
- OpenAI project key (`sk-proj-*`) detection added to the credential scanner; high-entropy token heuristic added to Secret Domain field validation.

### Changed
- Cloud `SyncState` load/save now honor a module-level path override (testability; no behavior change).

## [1.1.0] — 2026-11-16

### Added
- Multi-vault support: named vaults under `~/.sqacm/vaults/`, `--vault` global flag, `vault init/list-vaults/use` subcommands, `vault:VAULT/NAME` reference syntax (backward compatible with `vault:NAME`).
- External secret providers: 1Password (`op`) and Bitwarden (`bw`) CLI wrappers for vault master keys. Zero new Python dependencies. Provider KDF mode stored in vault header.
- Agent-cartridge encryption: opt-in AES-256-GCM encryption at rest via `--encrypt` flag. `sqac agent encrypt/decrypt/key rotate` commands. Plaintext agents remain first-class.
- Blocking performance gate: `experiments/perf_gate.py` compares against `experiments/PERF_BASELINE.json` (5K-entry baseline), fails CI on >20% regression. Median-of-3 to reduce runner noise.
- Docs site: MkDocs Material on GitHub Pages (`mkdocs.yml`), deployed on release tags.
- Package hygiene: relocated `sqac/RESEARCH.md` → `docs/RESEARCH-unlimited-context.md`, moved benchmark scripts to `experiments/`.

### Security
- Cross-vault AAD isolation: ciphertext copied between vaults fails decryption.
- Provider CLI errors surface install hints and locked-state guidance.

## [1.0.0] — 2026-11-16

### Added
- Format hardening: caps on pb_len (64MB), decompressed payload (64MB), dims (8192), vocab (1M), entries (10M), token length (1024).
- Format fuzz tests (truncation, corruption, version mismatch, huge counts).
- Removed obsolete `format_version` attribute; always writes raw binary vectors (v2+).
- Deleted duplicated `sqac/graph/graph/` package.
- Adversarial credential detection tests (15 tests).
- Adversarial prompt injection detection tests (23 tests).
- Windows lock audit tests (5 tests).
- Cross-CLI integration tests (4 tests).
- `CONTRIBUTING.md` with development setup, testing, code style, PR process.
- `sqac report` CLI command for filing GitHub issues with diagnostics.
- Dedicated docs: `docs/VAULT.md`, `docs/AGENT.md`, `docs/CLOUD.md`, `docs/FORMAT.md`, `docs/MCP.md`, `docs/RELEASE.md`, root `SECURITY.md`.
- README reframed around "SQAC replaces agent-facing `.md` files" with a source-aligned CLI reference.
- Cross-platform capacity benchmark (`experiments/capacity_bench.py` runs on Windows; 100K-entry measurement).

### Security
- Hardened `read_cartridge`: rejects huge counts, caps payload sizes, handles decompression errors.
- Credential detector: adversarial tests for base64, split tokens, homoglyphs, zero-width chars.
- Prompt injection: adversarial tests for RTL overrides, tag chars, HTML comments, code blocks.

### Changed
- `cryptography>=42` is now a core dependency (vault is core feature).

---

## [0.5.0] — 2026-11-16

### Added
- Cloud sync: provider-agnostic S3 storage backend (R2, S3, Supabase, MinIO, B2, Spaces).
- Sync engine: push/pull/status/conflict detection with force flags.
- Cloud CLI: `init`, `status`, `sync` with provider/bucket options and dry-run/force flags.
- MCP tools: `cloud_status`, `cloud_sync`.

---

## [0.4.0] — 2026-11-16

### Added
- Agent cartridge: persona + working state (identity, instruction, preference, goal, decision, note).
- `agent` CLI: init, list, use, show, set, note, done, bootstrap, search.
- MCP tools: agent_bootstrap, agent_update, agent_done, agent_search, agent_list, agent_use, agent_show.
- `mem_bootstrap` prepends active agent packet (SQAC_AGENT=0 to disable).
- Type-based rack isolation: agent/vault cartridges excluded from default search.

### Privacy
- Agent state is plaintext in v1; docs flag it. Encryption can reuse vault crypto later.

---

## [0.3.0] — 2026-11-15

### Added
- Vault cartridge (v5 format): encrypted secret/PII storage with AES-256-GCM.
- `vault` CLI: init, put, list, rm, exec, audit, scan, import-env, rotate.
- MCP tools: vault_list, vault_meta, vault_http (host-allowlisted proxy), vault_audit.
- PII detection (email, phone, SSN, credit card, IP, IBAN) with Luhn validation.
- Hash-chained audit log (vault-audit.jsonl) with tamper evidence.
- Rack/search isolation: vault and agent cartridges excluded from default search.
- Reference-only access: no MCP tool returns plaintext; `vault exec` injects env vars with redaction.

### Security
- Keychain (default) and Argon2id passphrase modes; keychain vaults are local-only.
- Value cap: 64 KB per entry; names validated against PII patterns.
- HTTP proxy: HTTPS only, exact host allowlist, redirect policy, 1 MB response cap.

---

All notable changes to SQAC (Symbolic Query Addressable Cartridge) are documented here.

## [0.2.0] — 2026-11-15

### Added
- Bundled Rust SIMD extension (`sqac._simd`) built into the main wheel with abi3.
- GitHub Actions CI matrix (3 OS × Python 3.10–3.13), NumPy-fallback job,
  cibuildwheel builds, and Trusted Publishing releases.

### Changed
- `numpy<2` pin removed; NumPy 2 and Python 3.13 are supported.
- `sentence-transformers` removed from optional extras (unused).
- Version is single-sourced from `sqac/_version.py`.
- `tree-sitter-language-pack` is now a declared runtime dependency.

### Fixed
- `sqac/autobuild.py` parses on Python 3.10/3.11.
- Removed host-specific `target-cpu=native` from the Rust release profile.
- Windows cartridge writes use a sidecar lock, so atomic replace works.
- `extract_config` handles CRLF files.

## [0.1.10] — 2026-09-09
### Changed
- Semantic tier unblocked by pinning `numpy<2`; README benchmarks refreshed.

## [0.1.9] — 2026-09-09
### Changed
- Renamed `codegraph` to `graph`; improved Windows compatibility and `.gitignore` handling.

## [0.1.8] — 2026-09-09
### Added
- Major retrieval optimizations and a checkpoint recovery system.

## [0.1.7] — 2026-09-08
### Fixed
- Server session cartridge access and graph endpoint.

## [0.1.6] — 2026-09-08
### Security
- Credential detection; removed test secrets from the repository.

## [0.1.5] — 2026-09-08

### Added
- **Credential detection:** SQAC now rejects content matching common secret patterns (AWS keys, GitHub tokens, OpenAI/Anthropic keys, Stripe keys, private keys, passwords, connection strings, JWTs) with a clear `CredentialError`. This prevents accidental storage of credentials in plaintext `.sqac` files.

### Security
- **SQAC is not a secrets manager** — README now documents this boundary prominently. `.sqac` files are plaintext with no encryption at rest. Use environment variables or a secrets manager for credentials.

## [0.1.4] — 2026-09-08

### Added
- **sqac ast** — AST-level code structure intelligence. Parses source files with tree-sitter, extracts symbols (functions, classes, methods) and edges (calls, imports, inheritance). Query API: `ast_explore` (definition + callers + callees), `ast_blast` (blast radius analysis), `ast_callers`, `ast_callees`, `ast_search` (fuzzy name matching). Supports Python, JavaScript/TypeScript, Go, Rust with regex fallback.
- **sqac ast CLI** — `sqac ast init`, `sqac ast explore <symbol>`, `sqac ast blast <symbol>`, `sqac ast callers <symbol>`, `sqac ast callees <symbol>`, `sqac ast search <query>`, `sqac ast stats`, `sqac ast watch`.
- **MCP tools** — `ast_init`, `ast_explore`, `ast_blast`, `ast_callers`, `ast_callees`, `ast_search`, `ast_stats` available via the SQAC MCP server.
- **File watcher** — `sqac ast watch` polls for file changes and rebuilds the graph automatically.

## [0.1.3] — 2026-09-08

### Added
- **Shard compaction:** `rack.compact("facts")` merges all shards of a cartridge back into a single file, drops tombstones, and removes shard files from disk. Keeps search fast and file count manageable after heavy delete workloads.
- **MCP server uses folder routing** (`facts/`, `skills/`, `docs/` subdirectories) and auto-split (`max_entries=25,000`) by default.

### Improved
- **KV cache relief documentation:** README now highlights the 200x–5,000x KV cache reduction as the primary benefit — SQAC recalls only top-k tokens instead of stuffing the entire memory into context.

## [0.1.2] — 2026-09-08

### Changed
- **SQAC acronym formalized:** SQAC now stands for **Symbolic Query Addressable Cartridge** — reflecting the VSA encoding (Symbolic), retrieval tiers (Query Addressable), and portable file format (Cartridge).
- Updated README title, PyPI description, and CLI help text.

## [0.1.1] — 2026-09-08

### Changed
- **README overhaul** for PyPI: install section now shows `pip install sqac` as primary method.
- MCP tools list updated with `mem_bootstrap`, `mem_checkpoint`, `mem_sparsify`.
- Documented server security hardening: HMAC auth, path traversal guard, XSS escaping, threshold isolation, atomic writes, per-cartridge locks.
- Fixed stale test counts (261/261).

## [0.1.0] — 2026-09-08

Initial PyPI release.

### Added
- **Cross-CLI continuity (AgentBridge):** `mem_bootstrap`, `mem_checkpoint`, `mem_sparsify` MCP tools. Seamless handoff between opencode, Claude Code, Codex, Cursor, Zed, and others via shared `continuity.json`.
- **MCP setup CLI:** `sqac mcp setup --host <cli>` generates per-CLI wiring snippets.
- **Dynamic Memory Sparsification (DMS):** Utility-based eviction policy with salience scoring, aging, and access-count promotion.
- **Prompt injection detection:** Trust scoring, risk levels (safe → critical), pattern matching for direct overrides, system impersonation, data exfiltration, unicode tricks, leetspeak bypass.
- **3D graph visualization:** Force-directed layout, bloom post-processing, animated particles, K-means clustering, node dragging, search, focus.
- **Prometheus metrics endpoint** + web dashboard with real-time stats.
- **HTTP API server:** Auth, teach-search pipeline, graph endpoint, compact, rack endpoints, session endpoints.
- **Rust SIMD fuzzy scan:** 261x speedup for XOR+popcount inner loop (AVX2/NEON).
- **Production-grade features:** File locking, compact, query cache, content sanitization.
- **Auto-build & realtime tracking:** `sqac init .` + `sqac track . --interval 5` with audit logging.
- **Skill store:** Multi-key routing, validation, trigger suggestion, thought injection pipeline.
- **Regression test suite** covering search, mutation, rack persistence, and server helpers.

### Fixed
- **Exact-hit search short-circuit:** Previously returned 1 result even with `top_k > 1`; now seeds the results and fuzzy tiers fill the rest.
- **Delete dropping sibling exact mapping:** Deleting one entry of an exact-key pair no longer drops the live sibling's O(1) mapping.
- **Meta/trust alias leaks:** `Hit.as_dict()` and `Hit.trust`/`meta` now return copies, not live references to the store.
- **Dashboard `html` variable shadowing:** Local variable `html` shadowed the `html` module import, causing `NameError` in `html.escape()` calls.
- **Per-request threshold leak:** `/search` threshold changes now restore the original value after the request.
- **`rack.save(None)` vs `save([])`:** Empty list now correctly persists nothing; `None` persists all.
- **Autoload failures silenced:** Cartridge files that fail to load now emit `logging.warning()` instead of being silently dropped.

### Security
- **Timing-safe API key comparison:** `hmac.compare_digest` replaces `==` for API key verification.
- **Path traversal guard:** Cartridge names are validated; `/`, `\`, `..`, `.` are rejected.
- **Per-cartridge write locks:** Concurrent `/teach` requests to the same cartridge are serialized.
- **Thread-safe lazy init:** `_ensure_state()` uses a lock to prevent race conditions.
- **XSS escaping:** Dashboard HTML output escapes all dynamic content with `html.escape()`.
- **Atomic writes:** `state.json` and rack manifests use tmp+replace to prevent corruption on crash.
