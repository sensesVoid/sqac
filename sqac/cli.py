#!/usr/bin/env python3
"""SQAC CLI — teach, search, pack, stats, init, track, compact, mcp setup.

    python -m sqac.cli teach "our deploys are ARM64 only" [--key deployment] [--db memory.sqac]
    python -m sqac.cli search "deployment target?" [--db memory.sqac] [--k 3]
    python -m sqac.cli pack rules.txt -o rules.sqac     # one fact per line
    python -m sqac.cli stats --db memory.sqac
    python -m sqac.cli init .                           # auto-build cartridge from project
    python -m sqac.cli track . --interval 5             # realtime tracking (Ctrl-C to stop)
    python -m sqac.cli compact --db memory.sqac         # remove tombstoned entries
    python -m sqac.cli mcp setup [--dir ~/.sqacm]       # per-CLI wiring snippets
    python -m sqac.server --dir ./memory --port 8420    # HTTP API server
"""

from __future__ import annotations

import argparse
import os
import sys
import time as time_module
from pathlib import Path

from .store import KIND_NAMES, SqacStore

DEFAULT_DB = "memory.sqac"
DEFAULT_SQAC_DIR = ".sqac"


def _open(path: str) -> SqacStore:
    p = Path(path)
    return SqacStore.load(p) if p.exists() else SqacStore()


def main(argv: list[str] | None = None) -> int:
    if hasattr(sys.stdout, "reconfigure"):
        try:
            # cartridge contents can hold arbitrary unicode; never crash on console encode
            sys.stdout.reconfigure(errors="replace")
        except Exception:
            pass
    ap = argparse.ArgumentParser(prog="sqac", description="SQAC - Symbolic Query Addressable Cartridge")
    ap.add_argument("--vault", default=None, help="vault name to use (default: active vault)")
    sub = ap.add_subparsers(dest="cmd", required=True)

    def add_db(p):
        p.add_argument("--db", default=DEFAULT_DB, help="cartridge path (default: ./memory.sqac)")

    p_teach = sub.add_parser("teach", help="teach one fact")
    p_teach.add_argument("content")
    p_teach.add_argument("--key", default=None, help="lookup key (defaults to content)")
    p_teach.add_argument("--kind", default=None, help="knowledge kind: fact/skill/doc/turn (default: generic)")
    p_teach.add_argument("--source", default="cli")
    add_db(p_teach)

    p_search = sub.add_parser("search", help="query the memory")
    p_search.add_argument("query")
    p_search.add_argument("--k", type=int, default=3)
    p_search.add_argument("--kind", default=None, help="filter by knowledge kind: fact/skill/doc/turn")
    p_search.add_argument("--threshold", type=float, default=None)
    add_db(p_search)

    p_get = sub.add_parser("get", help="lookup an entry by mem_id")
    p_get.add_argument("mem_id")
    add_db(p_get)

    p_backfill = sub.add_parser("backfill", help="backfill mem_ids onto legacy entries and save")
    p_backfill.add_argument("--db", default=None, help="cartridge path; omit to backfill every memory cartridge in the memory dir (SQAC_MEM_DIR / ~/.sqacm / cwd)")

    p_ids = sub.add_parser("ids", help="list entries newest-first by mem_id")
    add_db(p_ids)
    p_ids.add_argument("--limit", type=int, default=None)

    p_pack = sub.add_parser("pack", help="build a cartridge from a text file (one fact per line)")
    p_pack.add_argument("input")
    p_pack.add_argument("-o", "--out", required=True)
    p_pack.add_argument("--kind", default=None, help="knowledge kind stamp: fact/skill/doc/turn")
    p_pack.add_argument("--name", default="")
    p_pack.add_argument("--source", default="pack")

    p_stats = sub.add_parser("stats", help="show cartridge stats")
    add_db(p_stats)

    p_compact = sub.add_parser("compact", help="remove tombstoned entries and reclaim space")
    add_db(p_compact)

    p_serve = sub.add_parser("serve", help="start HTTP API server")
    p_serve.add_argument("--dir", default=".", help="cartridge directory (default: .)")
    p_serve.add_argument("--port", type=int, default=8420, help="port (default: 8420)")
    p_serve.add_argument("--host", default="0.0.0.0", help="host (default: 0.0.0.0)")
    p_serve.add_argument("--api-key", default=None, help="API key (or set SQAC_API_KEY)")
    p_serve.add_argument("--rack", action="store_true", help="mount all cartridges as a rack")
    p_serve.add_argument("--session", default=None, help="session bucket for offloader")
    p_serve.add_argument("--readonly", action="store_true", help="mutations return 403")
    p_serve.add_argument("--scope", default=None, help="comma-separated allowed cartridge stems")

    p_init = sub.add_parser("init", help="auto-build a project cartridge from a directory")
    p_init.add_argument("root", nargs="?", default=".", help="project root (default: .)")
    p_init.add_argument("-o", "--out-dir", default=DEFAULT_SQAC_DIR,
                        help="output .sqac dir (default: .sqac)")
    p_init.add_argument("--semantic", action="store_true",
                        help="enable semantic tier in the built cartridge")
    p_init.add_argument("--exclude", action="append", default=[],
                        help="additional glob patterns to exclude (e.g. 'vendor/**', '*.min.js')")
    p_init.add_argument("--no-gitignore", action="store_true",
                        help="ignore .gitignore files when scanning")

    p_dashboard = sub.add_parser("dashboard", help="open web dashboard (starts server)")
    p_dashboard.add_argument("--dir", default=".", help="cartridge directory (default: .)")
    p_dashboard.add_argument("--port", type=int, default=8420, help="port (default: 8420)")
    p_dashboard.add_argument("--host", default="0.0.0.0", help="host (default: 0.0.0.0)")
    p_dashboard.add_argument("--api-key", default=None, help="API key")
    p_dashboard.add_argument("--rack", action="store_true", help="mount cartridges as rack")
    p_dashboard.add_argument("--no-browser", action="store_true", help="don't try to open browser")

    p_viz = sub.add_parser("viz", help="open 3D hyperdimensional graph (starts server)")
    p_viz.add_argument("--dir", default=".", help="cartridge directory (default: .)")
    p_viz.add_argument("--port", type=int, default=8420, help="port (default: 8420)")
    p_viz.add_argument("--host", default="0.0.0.0", help="host (default: 0.0.0.0)")
    p_viz.add_argument("--api-key", default=None, help="API key")
    p_viz.add_argument("--threshold", type=float, default=0.50, help="min similarity for edges (default: 0.50)")
    p_viz.add_argument("--no-browser", action="store_true", help="don't try to open browser")

    p_track = sub.add_parser("track", help="realtime project tracking (Ctrl-C to stop)")
    p_track.add_argument("root", nargs="?", default=".", help="project root (default: .)")
    p_track.add_argument("-o", "--out-dir", default=DEFAULT_SQAC_DIR,
                         help="output .sqac dir (default: .sqac)")
    p_track.add_argument("--interval", type=float, default=5.0,
                         help="poll interval in seconds (default: 5)")
    p_track.add_argument("--log", default=None, metavar="FILE",
                         help="append JSONL audit log (one event per line)")
    p_track.add_argument("--rack", default=None, metavar="DIR",
                         help="auto-register cartridge into a CartridgeRack directory")
    p_track.add_argument("--rack-name", default=None,
                         help="name for the cartridge in the rack (default: project dir name)")
    p_track.add_argument("--quiet", "-q", action="store_true",
                         help="only show changes, suppress 'no change' messages")
    p_track.add_argument("--watch", "-w", action="store_true",
                         help="use OS file events (watchdog) instead of polling")

    p_export = sub.add_parser("export", help="serialize a plaintext cartridge to Markdown or JSON")
    p_export.add_argument("cartridge", help="path to the .sqac cartridge")
    p_export.add_argument("--format", choices=("md", "json"), default="md", help="output format (default: md)")
    p_export.add_argument("--out", default=None, help="write to file instead of stdout")

    p_diff = sub.add_parser("diff", help="diff two plaintext cartridges (added/removed/updated/reclassified)")
    p_diff.add_argument("old", help="old .sqac cartridge")
    p_diff.add_argument("new", help="new .sqac cartridge")
    p_diff.add_argument("--format", choices=("md", "json"), default="md", help="output format (default: md)")

    p_checkpoint = sub.add_parser("checkpoint", help="rate-limit recovery checkpoints")
    cp_sub = p_checkpoint.add_subparsers(dest="cp_action", required=True)
    p_cp_create = cp_sub.add_parser("create", help="create a checkpoint from offloader")
    p_cp_create.add_argument("--db", default="session.sqac", help="offloader session cartridge")
    p_cp_create.add_argument("--reason", default="manual", help="checkpoint reason")
    p_cp_create.add_argument("--out-dir", default="~/.sqacm", help="checkpoint directory")
    p_cp_recover = cp_sub.add_parser("recover", help="recover from latest checkpoint")
    p_cp_recover.add_argument("--query", default="", help="search query")
    p_cp_recover.add_argument("--session-id", default="", help="specific session to recover")
    p_cp_recover.add_argument("--out-dir", default="~/.sqacm", help="checkpoint directory")
    p_cp_stats = cp_sub.add_parser("stats", help="show checkpoint cartridge stats")
    p_cp_stats.add_argument("--out-dir", default="~/.sqacm", help="checkpoint directory")

    p_inject = sub.add_parser("inject", help="print the memory-injection block (bootstrap + attention)")
    p_inject.add_argument("--dir", default=None, help="memory dir (default: ~/.sqacm)")
    p_inject.add_argument("--project", default=None, help="project key (default: cwd basename)")
    p_inject.add_argument("--host", default=None, help="host CLI name override")
    p_inject.add_argument("--model", default=None, help="model id to record as last active")
    p_inject.add_argument("--json", action="store_true", help="emit JSON instead of text")

    p_observe = sub.add_parser("observe", help="record a turn/observation into session memory")
    p_observe.add_argument("text", nargs="?", default=None, help="observation (stdin if omitted)")
    p_observe.add_argument("--dir", default=None, help="memory dir (default: ~/.sqacm)")
    p_observe.add_argument("--role", default="user", choices=("user", "assistant"))
    p_observe.add_argument("--project", default=None)

    p_auto = sub.add_parser("auto", help="automation loop: checkpoint on interval, tail an observe file")
    p_auto.add_argument("--dir", default=None, help="memory dir (default: ~/.sqacm)")
    p_auto.add_argument("--interval", type=float, default=60.0,
                        help="checkpoint interval in seconds (default: 60)")
    p_auto.add_argument("--observe-file", default=None, metavar="FILE",
                        help="tail this file; one observation per line")
    p_auto.add_argument("--project", default=None)
    p_auto.add_argument("--host", default=None)
    p_auto.add_argument("--quiet", "-q", action="store_true")
    p_auto.add_argument("--max-checkpoints", type=int, default=None,
                        help="stop after N checkpoints (default: run forever)")

    # Hidden easter egg: sqac lord sensesvoid
    p_lord = sub.add_parser("lord", help=argparse.SUPPRESS)
    p_lord.add_argument("name", nargs="?", default="", help=argparse.SUPPRESS)
    p_lord.add_argument("--out-dir", default=None, help=argparse.SUPPRESS)

    p_graph = sub.add_parser("graph", help="AST-level code graph intelligence")
    graph_sub = p_graph.add_subparsers(dest="graph_action", required=True)
    p_graph_init = graph_sub.add_parser("init", help="build the code graph for this project")
    p_graph_init.add_argument("root", nargs="?", default=".", help="project root (default: .)")
    p_graph_explore = graph_sub.add_parser("explore", help="explore a code symbol")
    p_graph_explore.add_argument("symbol", help="symbol name to explore")
    p_graph_explore.add_argument("--root", default=".", help="project root (default: .)")
    p_graph_blast = graph_sub.add_parser("blast", help="blast radius analysis")
    p_graph_blast.add_argument("symbol", help="symbol to analyze")
    p_graph_blast.add_argument("--depth", type=int, default=3, help="max depth (default: 3)")
    p_graph_blast.add_argument("--root", default=".", help="project root (default: .)")
    p_graph_callers = graph_sub.add_parser("callers", help="find who calls a symbol")
    p_graph_callers.add_argument("symbol", help="symbol name")
    p_graph_callers.add_argument("--root", default=".", help="project root (default: .)")
    p_graph_callees = graph_sub.add_parser("callees", help="find what a symbol calls")
    p_graph_callees.add_argument("symbol", help="symbol name")
    p_graph_callees.add_argument("--root", default=".", help="project root (default: .)")
    p_graph_search = graph_sub.add_parser("search", help="search code symbols")
    p_graph_search.add_argument("query", help="search query")
    p_graph_search.add_argument("--kind", default=None, help="filter by kind: function, class, method")
    p_graph_search.add_argument("--top", type=int, default=20, help="max results (default: 20)")
    p_graph_search.add_argument("--root", default=".", help="project root (default: .)")
    p_graph_stats = graph_sub.add_parser("stats", help="show code graph statistics")
    p_graph_stats.add_argument("--root", default=".", help="project root (default: .)")
    p_graph_watch = graph_sub.add_parser("watch", help="watch for changes and auto-rebuild")
    p_graph_watch.add_argument("root", nargs="?", default=".", help="project root (default: .)")
    p_graph_watch.add_argument("--interval", type=float, default=5.0, help="poll interval in seconds")

    # Vault subcommands
    p_vault = sub.add_parser("vault", help="encrypted secret/PII vault")
    vault_sub = p_vault.add_subparsers(dest="vault_cmd", required=True)

    p_vi = vault_sub.add_parser("init", help="create the vault")
    p_vi.add_argument("name", nargs="?", default="default", help="vault name (default: default)")
    p_vi.add_argument("--portable", action="store_true", help="use passphrase (portable) instead of keychain")
    p_vi.add_argument("--provider", choices=["1password", "bitwarden"], default=None, help="use external secret provider")

    p_vlv = vault_sub.add_parser("list-vaults", help="list named vaults")
    p_vu = vault_sub.add_parser("use", help="set the active vault")
    p_vu.add_argument("name", help="vault name")

    p_vp = vault_sub.add_parser("put", help="store a secret")
    p_vp.add_argument("name", help="entry name")
    p_vp.add_argument("--type", dest="entry_type", default="secret", choices=["secret", "pii"])
    p_vp.add_argument("--label", default="")
    p_vp.add_argument("--allowed-host", action="append", default=[], dest="allowed_hosts")
    p_vp.add_argument("--from-env", default=None)
    p_vp.add_argument("--from-file", default=None)

    p_vl = vault_sub.add_parser("list", help="list vault entries (metadata only)")
    p_vl.add_argument("--json", action="store_true", dest="as_json")

    p_vr = vault_sub.add_parser("rm", help="remove a vault entry")
    p_vr.add_argument("name")

    p_ve = vault_sub.add_parser("exec", help="run a command with vault secrets injected")
    p_ve.add_argument("--env", action="append", default=[], help="VAR=vault:NAME")
    p_ve.add_argument("--no-redact", action="store_true")
    p_ve.add_argument("command", nargs=argparse.REMAINDER, help="command to run")

    p_va = vault_sub.add_parser("audit", help="show audit log")
    p_va.add_argument("--tail", type=int, default=20)

    p_vs = vault_sub.add_parser("scan", help="scan cartridges for PII/secrets")
    p_vs.add_argument("cartridges", nargs="*")

    p_vsp = vault_sub.add_parser("set-policy",
        help="set cartridge sync policy (write_through|never|local_only); vaults never sync by default")
    p_vsp.add_argument("policy", choices=["write_through", "never", "local_only"])

    # Agent subcommands
    p_agent = sub.add_parser("agent", help="agent persona + working state")
    agent_sub = p_agent.add_subparsers(dest="agent_cmd", required=True)

    p_ai = agent_sub.add_parser("init", help="create an agent")
    p_ai.add_argument("name", help="agent name")
    p_ai.add_argument("--role", default="", help="agent role")

    agent_sub.add_parser("list", help="list agents")

    p_au = agent_sub.add_parser("use", help="set active agent")
    p_au.add_argument("name", help="agent name")

    p_as = agent_sub.add_parser("show", help="show agent bootstrap")
    p_as.add_argument("name", nargs="?", default=None, help="agent name (default: active)")

    p_aset = agent_sub.add_parser("set", help="set a section")
    p_aset.add_argument("section", help="section: identity/instruction/preference/goal/decision/note")
    p_aset.add_argument("content", help="content")
    p_aset.add_argument("--key", default=None, help="upsert key")
    p_aset.add_argument("--priority", type=int, default=1)
    p_aset.add_argument("--name", default=None, help="agent name (default: active)")

    p_an = agent_sub.add_parser("note", help="add a note")
    p_an.add_argument("content", help="note content")
    p_an.add_argument("--name", default=None, help="agent name (default: active)")

    p_ad = agent_sub.add_parser("done", help="mark a goal/decision as done")
    p_ad.add_argument("key_or_query", help="key or search query")
    p_ad.add_argument("--name", default=None, help="agent name (default: active)")

    p_ab = agent_sub.add_parser("bootstrap", help="show agent bootstrap packet")
    p_ab.add_argument("--max-chars", type=int, default=4000)
    p_ab.add_argument("--name", default=None, help="agent name (default: active)")

    p_asearch = agent_sub.add_parser("search", help="search agent memory")
    p_asearch.add_argument("query", help="search query")
    p_asearch.add_argument("--name", default=None, help="agent name (default: active)")

    p_ai.add_argument("--model-profile", default=None, help="model profile id to bind (schema v2)")
    p_ai.add_argument("--secret-ref", default=None, help="primary secret ref to bind (schema v2)")
    p_ai.add_argument("--secret-refs", action="append", default=[],
                      help="additional allowed secret ref (repeatable, schema v2)")
    p_ai.add_argument("--allowed-tools", action="append", default=[],
                      help="allowed tool id (repeatable, schema v2)")
    p_abind = agent_sub.add_parser("bind", help="set agent schema-v2 binding fields")
    p_abind.add_argument("--name", default=None, help="agent name (default: active)")
    p_abind.add_argument("--model-profile", default=None, help="model profile id to bind")
    p_abind.add_argument("--secret-ref", default=None, help="primary secret ref")
    p_abind.add_argument("--secret-refs", action="append", default=None,
                         help="allowed secret ref (repeatable; replaces the list)")
    p_abind.add_argument("--allowed-tools", action="append", default=None,
                         help="allowed tool id (repeatable; replaces the list)")
    p_abind.add_argument("--sync-policy", default=None,
                         choices=["write_through", "never", "local_only"],
                         help="cartridge sync policy (default: never)")

    # Secret Domain subcommands
    p_secret = sub.add_parser("secret", help="secret domain: refs/metadata only, never values")
    secret_sub = p_secret.add_subparsers(dest="secret_cmd", required=True)

    p_si = secret_sub.add_parser("init", help="create a secret domain")
    p_si.add_argument("name", nargs="?", default="default", help="domain name (default: default)")
    p_si.add_argument("--portable", action="store_true",
                      help="use passphrase (portable) instead of keychain")
    p_si.add_argument("--unencrypted", action="store_true",
                      help="store refs unencrypted (development only)")

    p_slist = secret_sub.add_parser("list", help="list secret refs in a domain (metadata only)")
    p_slist.add_argument("--domain", default="default", help="domain name (default: default)")
    p_slist.add_argument("--json", action="store_true", dest="as_json")

    p_ssp = secret_sub.add_parser("put-ref", help="store a secret reference (never a value)")
    p_ssp.add_argument("name", help="ref name (e.g. openrouter_api_key)")
    p_ssp.add_argument("ref", help="resolution target: vault:NAME, vault:VAULT/NAME, provider:1password:<op://...>, provider:bitwarden:<id>, op://..., bw://...")
    p_ssp.add_argument("--description", default="")
    p_ssp.add_argument("--tag", action="append", default=[], dest="tags")
    p_ssp.add_argument("--scope", action="append", default=[], dest="scopes")
    p_ssp.add_argument("--domain", default="default", help="domain name (default: default)")

    p_sgm = secret_sub.add_parser("get-meta", help="show metadata for a secret ref")
    p_sgm.add_argument("name")
    p_sgm.add_argument("--domain", default="default", help="domain name (default: default)")
    p_sgm.add_argument("--json", action="store_true", dest="as_json")

    p_srm = secret_sub.add_parser("rm", help="remove a secret reference")
    p_srm.add_argument("name")
    p_srm.add_argument("--domain", default="default", help="domain name (default: default)")

    p_srn = secret_sub.add_parser("rename", help="rename a secret reference")
    p_srn.add_argument("old")
    p_srn.add_argument("new")
    p_srn.add_argument("--domain", default="default", help="domain name (default: default)")

    secret_sub.add_parser("list-domains", help="list secret domain names")

    # Cloud subcommands
    p_cloud = sub.add_parser("cloud", help="cloud sync (R2/S3/Supabase/etc.)")
    cloud_sub = p_cloud.add_subparsers(dest="cloud_cmd", required=True)

    p_ci = cloud_sub.add_parser("init", help="initialize cloud config")
    p_ci.add_argument("--provider", default="r2", choices=["r2", "s3", "supabase", "minio", "b2", "spaces", "custom"])
    p_ci.add_argument("--bucket", required=True, help="bucket name")
    p_ci.add_argument("--prefix", default="v1", help="remote prefix (default: v1)")
    p_ci.add_argument("--endpoint", default=None, help="custom endpoint URL")
    p_ci.add_argument("--region", default=None, help="region")
    p_ci.add_argument("--account-id", default=None, help="account ID (R2) or project ref (Supabase)")

    p_cstatus = cloud_sub.add_parser("status", help="show sync status")
    p_cstatus.add_argument("--show-denied", action="store_true",
                           help="also list local cartridges denied by sync_policy (never synced)")

    p_csync = cloud_sub.add_parser("sync", help="sync cartridges")
    p_csync.add_argument("--push", action="store_true", help="push only")
    p_csync.add_argument("--pull", action="store_true", help="pull only")
    p_csync.add_argument("--dry-run", action="store_true", help="show what would happen")
    p_csync.add_argument("--force-local", action="store_true", help="force local version on conflict")
    p_csync.add_argument("--force-remote", action="store_true", help="force remote version on conflict")
    p_csync.add_argument("names", nargs="*", help="cartridge names to sync")

    p_report = sub.add_parser("report", help="file a bug report on GitHub Issues")
    p_report.add_argument("title", help="issue title")
    p_report.add_argument("--description", "-d", default="", help="bug description")
    p_report.add_argument("--label", action="append", default=["bug"], help="labels (default: bug)")

    p_mcp_setup = sub.add_parser("mcp", help="MCP server wiring for agent CLIs")
    p_mcp_setup.add_argument("action", choices=["setup"], help="generate/install per-CLI wiring")
    p_mcp_setup.add_argument("--dir", default="~/.sqacm", help="shared memory dir (default: ~/.sqacm)")
    p_mcp_setup.add_argument("--host", default="all",
                             help="opencode, claude-code, claude-desktop, codex, cursor, zed (default: all)")
    p_mcp_setup.add_argument("--hook-project", default=None,
                             help="install AGENTS.md memory hook into this project (path)")

    args = ap.parse_args(argv)

    # Agent commands
    if args.cmd == "agent":
        from sqac.agent import (
            create_agent, load_agent, list_agents, get_active_agent, set_active_agent,
        )

        if args.agent_cmd == "init":
            create_agent(args.name, role=args.role,
                         model_profile_id=getattr(args, "model_profile", None),
                         secret_ref=getattr(args, "secret_ref", None),
                         secret_refs=getattr(args, "secret_refs", None) or None,
                         allowed_tools=getattr(args, "allowed_tools", None) or None)
            print(f"agent created: {args.name}")
            return 0

        if args.agent_cmd == "bind":
            bind_name = args.name or get_active_agent()
            if bind_name is None:
                print("no active agent; use 'sqac agent use <name>' or pass --name")
                return 1
            ag = load_agent(bind_name)
            ag.set_binding(model_profile_id=args.model_profile,
                           secret_ref=args.secret_ref,
                           secret_refs=args.secret_refs,
                           allowed_tools=args.allowed_tools,
                           sync_policy=args.sync_policy)
            print(f"agent binding updated: {bind_name}")
            return 0

        if args.agent_cmd == "list":
            for name in list_agents():
                marker = " *" if name == get_active_agent() else ""
                print(f"{name}{marker}")
            return 0

        if args.agent_cmd == "use":
            set_active_agent(args.name)
            print(f"active agent: {args.name}")
            return 0

        agent_name = args.name if getattr(args, "name", None) else get_active_agent()
        if agent_name is None:
            print("no active agent; use 'sqac agent use <name>' or 'sqac agent init <name>'")
            return 1
        ag = load_agent(agent_name)

        if args.agent_cmd in ("show", "bootstrap"):
            max_chars = getattr(args, "max_chars", 4000)
            print(ag.bootstrap(max_chars=max_chars))
            return 0

        if args.agent_cmd == "set":
            idx = ag.set(args.section, args.content, key=args.key, priority=args.priority)
            print(f"set {args.section}: entry {idx}")
            return 0

        if args.agent_cmd == "note":
            idx = ag.note(args.content)
            print(f"note added: entry {idx}")
            return 0

        if args.agent_cmd == "done":
            ok = ag.complete(args.key_or_query)
            print("completed" if ok else "not found or ambiguous")
            return 0 if ok else 1

        if args.agent_cmd == "search":
            hits = ag.search(args.query)
            if not hits:
                print("no hit")
                return 1
            for h in hits:
                print(f"[{h.mode} {h.confidence:.3f}] {h.content}")
            return 0

        return 0

    # Secret Domain commands (reference-only; never plaintext)
    if args.cmd == "secret":
        import getpass
        import json as _json
        import os as _os
        from .secret_domain import (
            SecretDomain, create_domain, open_domain, list_domains,
        )
        from .vault_crypto import VaultCryptoError as _SecretLocked

        def _passphrase(args) -> str | None:
            env = _os.environ.get("SQAC_SECRET_PASSPHRASE")
            if env:
                return env
            return None  # keychain mode

        if args.secret_cmd == "init":
            if args.unencrypted:
                encrypted, portable = False, False
            else:
                encrypted, portable = True, args.portable
            pw = None
            if portable:
                pw = _os.environ.get("SQAC_SECRET_PASSPHRASE")
                if pw is None:
                    try:
                        pw = getpass.getpass("Secret domain passphrase: ")
                    except (EOFError, KeyboardInterrupt):
                        print("passphrase required (or set SQAC_SECRET_PASSPHRASE)")
                        return 1
            try:
                create_domain(args.name, encrypted=encrypted, passphrase=pw)
            except _SecretLocked as exc:
                print(str(exc))
                return 1
            print(f"secret domain initialized: {args.name} (encrypted={encrypted})")
            return 0

        if args.secret_cmd == "list-domains":
            for name in list_domains():
                print(f"  {name}")
            return 0

        try:
            domain = open_domain(args.domain, passphrase=_passphrase(args))
        except FileNotFoundError as exc:
            print(str(exc))
            return 1
        except _SecretLocked as exc:
            print(str(exc))
            return 1

        if args.secret_cmd == "list":
            rows = domain.list()
            if getattr(args, "as_json", False):
                print(_json.dumps(rows, indent=2))
            else:
                for r in rows:
                    tags = ",".join(r.get("tags") or [])
                    desc = f" — {r['description']}" if r.get("description") else ""
                    print(f"{r['name']}: {r['ref_kind']} {r['ref']}{desc} tags=[{tags}]")
                if not rows:
                    print("no secret references")
            return 0

        if args.secret_cmd == "put-ref":
            try:
                meta = domain.put_ref(args.name, args.ref, description=args.description,
                                      tags=args.tags, scopes=args.scopes)
            except ValueError as exc:
                print(f"rejected: {exc}")
                return 1
            print(f"stored ref: {meta['name']} -> {meta['ref']}")
            return 0

        if args.secret_cmd == "get-meta":
            try:
                meta = domain.get_ref_meta(args.name)
            except KeyError as exc:
                print(str(exc))
                return 1
            if getattr(args, "as_json", False):
                print(_json.dumps(meta, indent=2))
            else:
                for k, v in meta.items():
                    print(f"{k}: {v}")
            return 0

        if args.secret_cmd == "rm":
            ok = domain.remove(args.name)
            print("removed" if ok else f"not found: {args.name}")
            return 0 if ok else 1

        if args.secret_cmd == "rename":
            try:
                ok = domain.rename(args.old, args.new)
            except ValueError as exc:
                print(f"rejected: {exc}")
                return 1
            print(f"renamed {args.old} -> {args.new}" if ok else f"not found: {args.old}")
            return 0 if ok else 1

        return 0

    # Cloud commands
    if args.cmd == "cloud":
        from .cloud import cloud_init, load_cloud_config, SyncEngine
        from pathlib import Path as _Path

        if args.cloud_cmd == "init":
            config = cloud_init(provider=args.provider, bucket=args.bucket, prefix=args.prefix, endpoint_url=args.endpoint, region=args.region, account_id=args.account_id)
            print(f"cloud initialized: provider={config['provider']}, bucket={config['bucket']}")
            return 0

        config = load_cloud_config()
        if config is None:
            print("cloud not initialized; run: sqac cloud init --provider <name> --bucket <bucket>")
            return 1

        from .cloud import create_backend_from_config
        backend = create_backend_from_config(config)
        sqac_dir = _Path.home() / ".sqacm"
        engine = SyncEngine(backend, sqac_dir, config)

        if args.cloud_cmd == "status":
            objects = engine.status()
            for obj in objects:
                print(f"{obj.remote_key}: {obj.status}")
            if not objects:
                print("no syncable objects found")
            if getattr(args, "show_denied", False):
                denied = engine.denied_objects()
                for d in denied:
                    print(f"{d['path']}: policy-denied ({d['sync_policy']}) — never synced")
                if not denied:
                    print("no policy-denied cartridges")
            return 0

        if args.cloud_cmd == "sync":
            direction = "both"
            if args.push and not args.pull:
                direction = "push"
            elif args.pull and not args.push:
                direction = "pull"

            if direction in ("push", "both"):
                results = engine.push(names=args.names or None, dry_run=args.dry_run, force_local=args.force_local, force_remote=args.force_remote)
                for r in results:
                    print(f"{r['key']}: {r['action']} {r.get('reason', r.get('etag', ''))}")

            if direction in ("pull", "both"):
                results = engine.pull(names=args.names or None, dry_run=args.dry_run, force_local=args.force_local, force_remote=args.force_remote)
                for r in results:
                    print(f"{r['key']}: {r['action']} {r.get('reason', r.get('size', ''))}")

            return 0

        return 0

    # Report command
    if args.cmd == "report":
        from .report import collect_diagnostics, format_diagnostics, create_issue
        diag = collect_diagnostics()
        body = "## Description\n\n" + args.description + "\n\n" + format_diagnostics(diag) + "\n\n## Reproduction Steps\n\n<!-- Add steps to reproduce -->\n\n## Expected Behavior\n\n<!-- What should happen -->\n\n## Actual Behavior\n\n<!-- What actually happened -->\n"
        try:
            url = create_issue(args.title, body, args.label)
            print(f"issue created: {url}")
            return 0
        except Exception as e:
            print(f"failed to create issue: {e}")
            print("\nDiagnostics:\n" + format_diagnostics(diag))
            return 1

    # Vault commands
    if args.cmd == "vault":
        from .vault import Vault, create_vault, open_vault
        import getpass, sys as _sys

        if args.vault_cmd == "init":
            import os as _os
            mode = "portable" if args.portable else "keychain"
            if args.provider:
                mode = "provider"
            pw = _os.environ.get("SQAC_VAULT_PASSPHRASE")
            if mode == "portable" and pw is None:
                if _sys.stdin.isatty():
                    pw = getpass.getpass("Vault passphrase: ")
                else:
                    pw = _sys.stdin.read().strip()
            from .vault_registry import VaultRegistry
            reg = VaultRegistry()
            name = getattr(args, "name", "default")
            if mode == "provider":
                from .providers import available_providers
                if args.provider not in available_providers():
                    print(f"provider not available: {args.provider}")
                    print(f"available: {available_providers()}")
                    print(f"install the {args.provider} CLI first")
                    return 1
                import os as _os2
                ref = _os2.environ.get("SQAC_VAULT_PROVIDER_REF")
                if ref is None:
                    ref = input(f"{args.provider} reference (e.g. op://vault/item/field): ").strip()
                reg.init(name, mode="provider", provider=args.provider,
                         provider_ref=ref)
            elif mode == "portable":
                reg.init(name, mode="portable", passphrase=pw)
            else:
                reg.init(name, mode="keychain")
            print(f"vault initialized: {name}")
            return 0

        if args.vault_cmd == "list-vaults":
            from .vault_registry import VaultRegistry
            reg = VaultRegistry()
            vaults = reg.list_vaults()
            active = reg.active()
            for v in vaults:
                marker = " (active)" if v == active else ""
                print(f"  {v}{marker}")
            if "default" not in vaults and not (reg.path_for("default") if False else False):
                print(f"  default{' (active)' if active == 'default' else ''}")
            return 0

        if args.vault_cmd == "use":
            from .vault_registry import VaultRegistry
            reg = VaultRegistry()
            reg.set_active(args.name)
            print(f"active vault: {args.name}")
            return 0

        # Resolve vault from --vault flag or active
        from .vault_registry import VaultRegistry
        reg = VaultRegistry()
        vname = getattr(args, "vault", None) or reg.active()
        try:
            v = reg.open(vname)
        except Exception:
            v = None
        if v is None:
            # Auto-create default
            try:
                v = reg.init("default", mode="keychain")
            except Exception:
                v = reg.init("default", mode="portable", passphrase="")
                pw = getpass.getpass("Vault passphrase: ")
                v = create_vault(mode="portable", passphrase=pw)

        if args.vault_cmd == "put":
            name = args.name
            if args.from_env:
                val = os.environ.get(args.from_env, "")
                if not val:
                    print(f"env var {args.from_env} not set or empty")
                    return 1
            elif args.from_file:
                val = Path(args.from_file).read_text(encoding="utf-8")
            else:
                if _sys.stdin.isatty():
                    val = getpass.getpass(f"Value for {name}: ")
                else:
                    val = _sys.stdin.read()
            if not val.endswith("\n"):
                pass
            val = val.rstrip("\n")
            entry_type = args.entry_type
            v.put(name, val, entry_type=entry_type, label=args.label, policy={"allowed_hosts": args.allowed_hosts, "auth": "bearer"})
            print(f"stored: {name} ({entry_type})")
            return 0

        elif args.vault_cmd == "list":
            entries = v.list()
            if args.as_json:
                import json
                print(json.dumps(entries, indent=2))
            else:
                for e in entries:
                    print(f"{e['name']}  [{e['entry_type']}]  {e.get('label', '')}")
            return 0

        elif args.vault_cmd == "rm":
            if v.remove(args.name):
                print(f"removed: {args.name}")
                return 0
            else:
                print(f"not found: {args.name}")
                return 1

        elif args.vault_cmd == "set-policy":
            v.set_sync_policy(args.policy)
            print(f"vault {vname}: sync_policy set to {args.policy}")
            return 0

        elif args.vault_cmd == "exec":
            mapping = {}
            for spec in args.env:
                if "=" not in spec:
                    print(f"invalid --env spec: {spec} (expected VAR=vault:NAME)")
                    return 1
                var, ref = spec.split("=", 1)
                mapping[var] = ref
            cmd = args.command
            while cmd and cmd[0] == "--":
                cmd = cmd[1:]
            if not cmd:
                print("no command specified")
                return 1
            result = v.exec_env(mapping, cmd, redact=not args.no_redact)
            if result.stdout:
                print(result.stdout, end="")
            if result.stderr:
                print(result.stderr, end="", file=__import__("sys").stderr)
            return result.returncode

        elif args.vault_cmd == "audit":
            from .vault_audit import read_audit
            entries = read_audit(tail=args.tail)
            for e in entries:
                print(f"{e['ts']}  {e['op']:6s}  {e['name']:20s}  {'ok' if e['success'] else 'FAIL'}")
            return 0

        elif args.vault_cmd == "scan":
            paths = args.cartridges or []
            if not paths:
                # scan all .sqac in cwd
                paths = [str(p) for p in Path(".").glob("*.sqac")]
            findings = v.scan(paths)
            if not findings:
                print("no PII/secrets found in scanned cartridges")
            else:
                for f in findings:
                    print(f"{f['cartridge']}: {f['type']} at {f['start']}-{f['end']}")
            return 0

        return 0

    if args.cmd == "teach":
        store = _open(args.db)
        store.add(args.content, key=args.key, source=args.source, kind=args.kind)
        store.save(args.db)
        print(f"taught: {args.content[:70]}{'…' if len(args.content) > 70 else ''}")
        print(f"cartridge: {args.db} ({len(store)} entries)")

    elif args.cmd == "search":
        store = _open(args.db)
        if args.threshold is not None:
            store.fuzzy_threshold = args.threshold
        hits = store.search(args.query, top_k=args.k, kind=args.kind)
        if not hits:
            print("no hit (confidence below threshold)")
            return 1
        for h in hits:
            tag = "EXACT" if h.mode == "exact" else f"fuzzy"
            print(f"[{tag} {h.confidence:.3f}] {h.content}")
            if h.source:
                print(f"          source: {h.source}")

    elif args.cmd == "get":
        import json as _json
        db = Path(args.db)
        found = None
        found_cart = None
        # try the specified db
        if db.exists():
            st = _open(args.db)
            e = st.get(args.mem_id)
            if e is not None:
                found, found_cart = e, db.stem
        # fallback: scan sibling .sqac files in same dir
        if found is None and db.parent.exists():
            for p in sorted(db.parent.glob("*.sqac")):
                if p.resolve() == db.resolve():
                    continue
                try:
                    st = SqacStore.load(p)
                except Exception:
                    continue
                e = st.get(args.mem_id)
                if e is not None:
                    found, found_cart = e, p.stem
                    break
        if found is None:
            print(_json.dumps({"found": False, "mem_id": args.mem_id}))
            return 1
        kind_name = KIND_NAMES.get(found.get("kind", 0), "generic")
        out = {"found": True, "mem_id": args.mem_id, "content": found.get("content", ""),
               "kind": kind_name, "source": found.get("source", ""), "cartridge": found_cart,
               "meta": dict(found.get("meta") or {})}
        print(_json.dumps(out, ensure_ascii=False))

    elif args.cmd == "ids":
        import json as _json
        st = _open(args.db)
        rows = st.list_by_recency(limit=args.limit)
        print(_json.dumps(rows, ensure_ascii=False))
        return 0

    elif args.cmd == "backfill":
        import json as _json
        from .format import read_cartridge as _read_cartridge

        # Resolve candidate paths: an existing --db file, else enumerate the
        # shared memory dir (SQAC_MEM_DIR, ~/.sqacm, or cwd) recursively.
        if args.db is not None and Path(args.db).exists():
            candidates = [Path(args.db)]
        else:
            env_dir = os.environ.get("SQAC_MEM_DIR")
            if env_dir:
                base = Path(env_dir).expanduser()
            else:
                home_dir = Path.home() / ".sqacm"
                base = home_dir if home_dir.exists() else Path.cwd()
            candidates = sorted(base.rglob("*.sqac"))

        skip_segments = {"vault", "agent", "secret", "session", "archives", "checkpoint"}
        cartridges: list[str] = []
        minted = 0
        for p in candidates:
            if any(part.lower() in skip_segments for part in p.parts):
                continue
            # Cheap header read — a v5 encrypted vault has no readable header.
            try:
                hdr = _read_cartridge(p).header
            except Exception:
                continue
            if hdr.cartridge_type != "memory":
                continue
            try:
                st = SqacStore.load(p, backfill_mem_ids=False)
            except Exception:
                continue
            n = st._backfill_mem_ids()
            if n:
                st.save(p)
                minted += n
                cartridges.append(p.name)
        print(_json.dumps({"cartridges": cartridges, "minted": minted}, ensure_ascii=False))
        return 0

    elif args.cmd == "pack":
        lines = [
            ln.strip()
            for ln in Path(args.input).read_text(encoding="utf-8").splitlines()
            if ln.strip() and not ln.strip().startswith("#")
        ]
        store = SqacStore()
        for ln in lines:
            store.add(ln, source=args.source, kind=args.kind)
        store.save(args.out, name=args.name, description=f"packed from {args.input}")
        print(f"packed {len(lines)} facts -> {args.out} ({len(store)} entries)")

    elif args.cmd == "stats":
        store = _open(args.db)
        for k, v in store.stats().items():
            if k == "kinds":
                if v:
                    print("kinds:")
                    for kk, vv in sorted(v.items()):
                        print(f"  {kk}: {vv}")
            else:
                print(f"{k}: {v}")

    elif args.cmd == "compact":
        from .format import compact_cartridge
        p = Path(args.db)
        if not p.exists():
            print(f"cartridge not found: {p}")
            return 1
        report = compact_cartridge(p)
        if report["compacted"]:
            print(f"compacted: {report['original']} -> {report['alive']} entries ({report['removed']} removed)")
        else:
            print(f"no tombstones to compact ({report['original']} entries)")

    elif args.cmd == "init":
        from .autobuild import extract_project_units, build_store
        root = Path(args.root).resolve()
        out_dir = Path(args.out_dir)
        print(f"scanning {root} ...")
        units = extract_project_units(root, exclude_patterns=args.exclude, respect_gitignore=not args.no_gitignore)
        if not units:
            print("no units extracted — empty or unsupported project")
            return 1
        store = build_store(units)
        out_dir.mkdir(parents=True, exist_ok=True)
        cart_path = out_dir / "project.sqac"
        store.save(cart_path, name=root.name,
                   description=f"autobuilt from {root}")
        stats = store.stats()
        size_kb = cart_path.stat().st_size / 1024
        print(f"built {cart_path} ({stats['entries']} entries, {size_kb:.1f} KB)")
        print(f"  kinds: {', '.join(f'{k}={v}' for k, v in sorted(stats['kinds'].items()))}")
        # also write state.json so track can diff against the initial build
        from .autobuild import save_state, unit_map
        save_state(out_dir, unit_map(units))
        print(f"  state: {out_dir / 'state.json'}")

    elif args.cmd == "track":
        if args.watch:
            from .autobuild_watcher import ProjectWatcher
            root = Path(args.root).resolve()
            out_dir = Path(args.out_dir)
            log_path = Path(args.log) if args.log else None
            rack_dir = Path(args.rack) if args.rack else None
            
            def on_sync(summary):
                dirty = len(summary["added"]) + len(summary["changed"]) + len(summary["removed"])
                ts = time_module.strftime("%H:%M:%S")
                if dirty or not args.quiet:
                    print(f"  synced {ts} "
                          f"({'changed' if dirty else 'no change'} "
                          f"{dirty and f'({dirty} source(s))' or ''})")
                if dirty:
                    for s in summary["added"]:
                        print(f"  + {s}")
                    for s in summary["changed"]:
                        print(f"  ~ {s}")
                    for s in summary["removed"]:
                        print(f"  - {s}")
            
            watcher = ProjectWatcher(
                root, out_dir, args.interval,
                on_sync=on_sync,
                use_watchdog=True,
            )
            print(f"tracking {root} -> {out_dir}/project.sqac (file events)")
            print(f"  watching for changes... (Ctrl-C to stop)")
            try:
                watcher.start()
                while watcher.is_running:
                    time_module.sleep(1)
            except KeyboardInterrupt:
                pass
            finally:
                watcher.stop()
        else:
            from .autobuild import track
            root = Path(args.root).resolve()
            out_dir = Path(args.out_dir)
            log_path = Path(args.log) if args.log else None
            rack_dir = Path(args.rack) if args.rack else None
            rack_name = args.rack_name
            try:
                track(root, out_dir, args.interval, log_path=log_path,
                      rack_dir=rack_dir, rack_name=rack_name, quiet=args.quiet)
            except KeyboardInterrupt:
                pass

    elif args.cmd == "export":
        from .export import export_cartridge, ExportError
        try:
            out = export_cartridge(args.cartridge, fmt=args.format)
        except ExportError as exc:
            print(f"export failed: {exc}")
            return 1
        if args.out:
            Path(args.out).write_text(out, encoding="utf-8")
            print(f"exported {args.cartridge} -> {args.out}")
        else:
            print(out)

    elif args.cmd == "diff":
        from .export import diff_cartridges, ExportError
        try:
            out = diff_cartridges(args.old, args.new, fmt=args.format)
        except ExportError as exc:
            print(f"diff failed: {exc}")
            return 1
        print(out)

    elif args.cmd == "checkpoint":
        from .checkpoint import CheckpointCartridge
        from .offloader import ContextOffloader
        out_dir = Path(args.out_dir).expanduser()
        checkpoint_path = out_dir / "checkpoint.sqac"
        
        if args.cp_action == "create":
            off = ContextOffloader(args.db)
            cp = CheckpointCartridge(path=checkpoint_path)
            checkpoint = cp.checkpoint(off, reason=args.reason)
            print(f"Checkpoint created: {checkpoint.reason}")
            print(f"  Session: {checkpoint.session_id}")
            print(f"  Turns: {checkpoint.turn_count}, Exchanges: {checkpoint.exchange_count}")
            print(f"  Buffer: {len(checkpoint.buffer_turns)} turns")
        
        elif args.cp_action == "recover":
            cp = CheckpointCartridge(path=checkpoint_path, session_id=args.session_id or None)
            result = cp.recover(query=args.query)
            if not result["recovered"]:
                print("No checkpoint found")
                return 1
            latest = result["latest_checkpoint"]
            print(f"=== RECOVERY: session {result['session_id'][:8]} ===")
            print(f"Checkpoint: {latest['reason']} by {latest['agent_cli']}")
            print(f"Progress: {latest['turn_count']} turns, {latest['exchange_count']} exchanges")
            print(f"Buffer: {len(latest['buffer_turns'])} turns")
            for t in latest["buffer_turns"]:
                print(f"  [{t['role']}] {t['text'][:80]}")
        
        elif args.cp_action == "stats":
            cp = CheckpointCartridge(path=checkpoint_path)
            for k, v in cp.stats().items():
                if isinstance(v, dict):
                    print(f"{k}:")
                    for kk, vv in v.items():
                        print(f"  {kk}: {vv}")
                else:
                    print(f"{k}: {v}")

    elif args.cmd == "inject":
        from .auto import build_state, render_injection
        import json as _json
        st = build_state(args.dir)
        packet = render_injection(st, project=args.project, host=args.host, model=args.model)
        if args.json:
            print(_json.dumps(packet, indent=2, default=str))
        else:
            print(packet.get("summary", ""))
            if packet.get("attention"):
                print()
                print(packet["attention"], end="")
        return 0

    elif args.cmd == "observe":
        from .auto import build_state, do_observe
        import sys as _sys, json as _json
        st = build_state(args.dir)
        text = args.text if args.text is not None else _sys.stdin.read()
        out = do_observe(st, text, role=args.role, project=args.project, force_save=True)
        print(_json.dumps(out, indent=2, default=str))
        return 0

    elif args.cmd == "auto":
        from .auto import build_state, auto_loop, render_injection
        st = build_state(args.dir)
        packet = render_injection(st, project=args.project, host=args.host)
        print(packet.get("summary", ""))
        summary = auto_loop(st, interval=args.interval, observe_file=args.observe_file,
                            project=args.project, host=args.host, quiet=args.quiet,
                            max_checkpoints=args.max_checkpoints)
        if args.max_checkpoints is not None:
            import json as _json
            print(_json.dumps(summary, indent=2, default=str))
        return 0

    elif args.cmd == "mcp":
        from . import mcp_setup
        return mcp_setup.main([
            "--dir", args.dir,
            "--host", args.host,
        ] + (["--hook-project", args.hook_project] if args.hook_project else []))

    elif args.cmd == "lord":
        # Hidden easter egg: sqac lord sensesvoid
        if args.name.lower() == "sensesvoid":
            from .checkpoint import CheckpointCartridge
            if args.out_dir:
                out_dir = Path(args.out_dir).expanduser()
                checkpoint_path = out_dir / "checkpoint.sqac"
            else:
                from .checkpoint import CheckpointCartridge as CPClass
                checkpoint_path = CPClass.DEFAULT_PATH
            cp = CheckpointCartridge(path=checkpoint_path)
            result = cp.recover()
            if not result["recovered"]:
                print("No memory of that.")
                return 1
            latest = result["latest_checkpoint"]
            print(f"⚡ RECOVERY INITIATED ⚡")
            print(f"Session: {result['session_id'][:8]}")
            print(f"Checkpoint: {latest['reason']} by {latest['agent_cli']}")
            print(f"Progress: {latest['turn_count']} turns, {latest['exchange_count']} exchanges")
            print(f"Buffer: {len(latest['buffer_turns'])} turns preserved")
            for t in latest["buffer_turns"]:
                print(f"  [{t['role']}] {t['text'][:80]}")
            if result["recent_exchanges"]:
                print()
                print("Recent context:")
                for ex in result["recent_exchanges"][:3]:
                    print(f"  [{ex['confidence']:.2f}] {ex['content'][:120]}")
            print()
            print("Memory restored. Continue.")
        else:
            print("Unknown lord. The void remembers only one name.")
        return 0

    elif args.cmd == "serve":
        from .server import main as serve_main
        serve_args = ["--dir", args.dir, "--port", str(args.port), "--host", args.host]
        if args.api_key:
            serve_args += ["--api-key", args.api_key]
        if args.rack:
            serve_args.append("--rack")
        if args.session:
            serve_args += ["--session", args.session]
        if getattr(args, "readonly", False):
            serve_args.append("--readonly")
        if getattr(args, "scope", None):
            serve_args += ["--scope", args.scope]
        return serve_main(serve_args)

    elif args.cmd == "dashboard":
        from .server import main as serve_main
        serve_args = ["--dir", args.dir, "--port", str(args.port), "--host", args.host]
        if args.api_key:
            serve_args += ["--api-key", args.api_key]
        if args.rack:
            serve_args.append("--rack")
        url = f"http://{'localhost' if args.host == '0.0.0.0' else args.host}:{args.port}/dashboard"
        print(f"\n  ⚡ SQAC Dashboard: {url}\n")
        if not args.no_browser:
            try:
                import webbrowser
                webbrowser.open(url)
            except Exception:
                pass
        return serve_main(serve_args)

    elif args.cmd == "viz":
        from .server import main as serve_main
        serve_args = ["--dir", args.dir, "--port", str(args.port), "--host", args.host]
        if args.api_key:
            serve_args += ["--api-key", args.api_key]
        host = "localhost" if args.host == "0.0.0.0" else args.host
        url = f"http://{host}:{args.port}/graph"
        print(f"\n  ⚡ SQAC Hyperdimensional Graph: {url}\n")
        print(f"  Threshold: {args.threshold} · Open in browser for 3D visualization\n")
        if not args.no_browser:
            try:
                import webbrowser
                webbrowser.open(url)
            except Exception:
                pass
        return serve_main(serve_args)

    elif args.cmd == "graph":
            from .graph import CodeGraph
            root = Path(args.root if hasattr(args, 'root') else '.').resolve()
            graph = CodeGraph(root)

            if args.graph_action == "init":
                summary = graph.build()
                graph.save()
                print(f"built .sqac-graph/ — {summary['files_parsed']} files, "
                      f"{summary['symbols']} symbols, {summary['edges']} edges")
                if summary['errors']:
                    print(f"  {summary['errors']} files failed to parse")

            elif args.graph_action == "explore":
                graph.load()
                result = graph.explore(args.symbol)
                if not result["found"]:
                    print(f"symbol not found: {args.symbol}")
                    return 1
                sym = result["symbol"]
                print(f"{sym['kind']} {sym['name']} @ {sym['file_path']}:{sym['line_start']}-{sym['line_end']}")
                if sym.get("docstring"):
                    print(f"  \"\"{sym['docstring']}\"\"")
                if sym.get("parent"):
                    print(f"  parent: {sym['parent']}")
                if result["callers"]:
                    print(f"  callers ({result['caller_count']}):")
                    for c in result["callers"][:10]:
                        print(f"    {c['name']} @ {c['file_path']}:{c['line_start']}")
                if result["callees"]:
                    print(f"  callees ({result['callee_count']}):")
                    for c in result["callees"][:10]:
                        print(f"    {c['name']} @ {c['file_path']}:{c['line_start']}")

            elif args.graph_action == "blast":
                graph.load()
                result = graph.blast_radius(args.symbol, max_depth=args.depth)
                if not result["found"]:
                    print(f"symbol not found: {args.symbol}")
                    return 1
                sym = result["symbol"]
                print(f"blast radius for {sym['name']} ({result['total_affected']} affected):")
                for a in result["affected"]:
                    depth_str = f"depth={a['depth']}" if a['depth'] >= 0 else "dependency"
                    print(f"  {a['name']} @ {a['file_path']}:{a['line_start']} ({depth_str})")

            elif args.graph_action == "callers":
                graph.load()
                callers = graph.callers(args.symbol)
                print(f"callers of {args.symbol} ({len(callers)}):")
                for c in callers:
                    print(f"  {c['name']} @ {c['file_path']}:{c['line_start']}")

            elif args.graph_action == "callees":
                graph.load()
                callees = graph.callees(args.symbol)
                print(f"callees of {args.symbol} ({len(callees)}):")
                for c in callees:
                    print(f"  {c['name']} @ {c['file_path']}:{c['line_start']}")

            elif args.graph_action == "search":
                graph.load()
                results = graph.search(args.query, kind=args.kind, top_k=args.top)
                print(f"search '{args.query}' ({len(results)} results):")
                for r in results:
                    print(f"  {r['kind']} {r['name']} @ {r['file_path']}:{r['line_start']}")

            elif args.graph_action == "stats":
                graph.load()
                stats = graph.stats()
                print(f"symbols: {stats['symbols']}")
                print(f"edges: {stats['edges']}")
                print(f"files: {stats['files']}")
                if stats["symbol_kinds"]:
                    print(f"symbol kinds: {', '.join(f'{k}={v}' for k, v in sorted(stats['symbol_kinds'].items()))}")
                if stats["edge_kinds"]:
                    print(f"edge kinds: {', '.join(f'{k}={v}' for k, v in sorted(stats['edge_kinds'].items()))}")
                if stats["languages"]:
                    print(f"languages: {', '.join(f'{k}={v}' for k, v in sorted(stats['languages'].items()))}")

            elif args.graph_action == "watch":
                from .graph.watcher import GraphWatcher
                print(f"watching {root} for changes (every {args.interval}s)...")
                watcher = GraphWatcher(root, interval=args.interval)
                watcher.start()
                try:
                    while watcher.is_running:
                        import time
                        time.sleep(1)
                except KeyboardInterrupt:
                    watcher.stop()
                    print("\nstopped.")

    return 0


if __name__ == "__main__":
    sys.exit(main())
