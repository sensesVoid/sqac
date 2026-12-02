"""Regression tests for the agent-review P0/frictions:

- mem_write returns the canonical mem_id (docs/impl agree)
- mem_get accepts a stable key as a fallback (not just mem_id)
- mem_search is compact by default (metadata + mem_id + snippet, not full body)
- attention block omits the blank ``(mem_id )`` for derived (id-less) goals
"""

from __future__ import annotations

import json

import pytest

from sqac import attention
from sqac.rack import CartridgeRack
from sqac.store import SqacStore


# ── store / rack primitives ──────────────────────────────────────────────────

def test_store_get_by_key(tmp_path):
    store = SqacStore()
    store.add("The capital of France is Paris.", key="france-capital", kind="fact")
    e = store.get_by_key("france-capital")
    assert e is not None
    assert "Paris" in e["content"]
    assert store.get_by_key("does-not-exist") is None


def _rack(tmp_path):
    r = CartridgeRack(
        directory=tmp_path,
        routes={"fact": "facts", "doc": "docs", "skill": "skills", "task": "tasks"},
        default="facts", auto_load=True, semantic=False,
    )
    for n in ("facts", "docs", "skills", "tasks"):
        if n not in r:
            r.create(n)
    return r


def test_rack_write_sets_last_written_mem_id(tmp_path):
    rack = _rack(tmp_path)
    rack.write("facts", "Deploy to ARM64 only", key="deploy-target", kind="fact")
    assert rack.last_written == "facts"
    assert rack.last_written_mem_id  # non-empty
    # the reported id resolves back to the same entry
    name, e = rack.get_by_mem_id(rack.last_written_mem_id)
    assert name == "facts"
    assert e["meta"]["mem_id"] == rack.last_written_mem_id


def test_rack_get_by_key(tmp_path):
    rack = _rack(tmp_path)
    rack.write("facts", "Payments owned by Team Atlas", key="payments-owner", kind="fact")
    name, e = rack.get_by_key("payments-owner")
    assert name == "facts"
    assert "Team Atlas" in e["content"]


# ── attention: blank mem_id omitted ──────────────────────────────────────────

def test_attention_omits_blank_mem_id():
    out = attention.render_block(3, current=[("Ship the v1.5 release", "")], pending=[])
    assert "- Ship the v1.5 release" in out
    assert "(mem_id )" not in out
    assert "(mem_id" not in out


def test_attention_keeps_real_mem_id():
    out = attention.render_block(3, current=[("Do the thing", "01M8TJJ7R8SHG6331ANAQVTD3D")], pending=[])
    assert "(mem_id 01M8TJJ7R8SHG6331ANAQVTD3D)" in out


# ── MCP surface (direct calls) ───────────────────────────────────────────────

@pytest.fixture
def mcp(tmp_path, monkeypatch):
    monkeypatch.setenv("SQAC_MEM_DIR", str(tmp_path))
    monkeypatch.setenv("SQAC_SEMANTIC", "0")
    import sqac_mcp
    sqac_mcp._STATE = None
    yield sqac_mcp
    sqac_mcp._STATE = None


def test_mem_write_returns_mem_id(mcp):
    r = json.loads(mcp.mem_write(content="We deploy to ARM64 only", key="deploy-target"))
    assert r["written"] is True
    assert r["mem_id"]
    # the returned id is fetchable
    g = json.loads(mcp.mem_get(mem_id=r["mem_id"]))
    assert g["found"] is True
    assert g["resolved_by"] == "mem_id"


def test_mem_get_accepts_key(mcp):
    mcp.mem_write(content="Payments owned by Team Atlas", key="payments-owner")
    g = json.loads(mcp.mem_get(mem_id="payments-owner"))
    assert g["found"] is True
    assert g["resolved_by"] == "key"
    assert g["mem_id"]  # the canonical id is returned even when fetched by key
    assert "Team Atlas" in g["content"]


def test_mem_get_missing_is_honest(mcp):
    g = json.loads(mcp.mem_get(mem_id="nope"))
    assert g["found"] is False


def test_mem_search_compact_by_default(mcp):
    mcp.mem_write(content="The deploy key lives in vault, path secret/deploy", key="deploy-key-loc")
    hits = json.loads(mcp.mem_search(query="where is the deploy key"))["hits"]
    assert hits, "expected a hit"
    h = hits[0]
    assert "content" not in h  # compact: no full body
    assert "snippet" in h
    assert h.get("mem_id")


def test_mem_search_full_when_not_compact(mcp):
    mcp.mem_write(content="The deploy key lives in vault, path secret/deploy", key="deploy-key-loc")
    hits = json.loads(mcp.mem_search(query="where is the deploy key", compact=False))["hits"]
    assert hits
    assert "content" in hits[0]