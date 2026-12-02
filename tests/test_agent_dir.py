"""Regression tests for GitHub issue #47:

`sqac_mcp --dir X` must make the agent_* tools read `X/agents` (and the
active-agent pointer `X/agent_active`), not a separate default dir.
"""

from __future__ import annotations

import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from sqac import agent as am
from sqac import agent_mcp


@pytest.fixture(autouse=True)
def _clean_env(monkeypatch):
    monkeypatch.delenv("SQAC_MEM_DIR", raising=False)


def test_agent_dir_honors_sqac_mem_dir(tmp_path, monkeypatch):
    monkeypatch.setenv("SQAC_MEM_DIR", str(tmp_path))
    (tmp_path / "agents").mkdir(parents=True, exist_ok=True)

    am.create_agent("Bell", role="ops bot")

    # agents live under <dir>/agents
    assert (tmp_path / "agents" / "Bell.sqac").exists()
    assert "Bell" in am.list_agents()

    ag = am.load_agent("Bell")
    assert ag is not None

    # active-agent pointer is per-dir too
    am.set_active_agent("Bell")
    assert (tmp_path / "agent_active").exists()
    assert am.get_active_agent() == "Bell"
    # agent_mcp resolves the same dir (single source of truth)
    assert agent_mcp._active_agent_name() == "Bell"
    assert agent_mcp._agent_dir() == tmp_path / "agents"


def test_default_dir_when_env_unset(monkeypatch):
    monkeypatch.delenv("SQAC_MEM_DIR", raising=False)
    assert am._agent_dir() == am.AGENT_DIR
    assert am._active_agent_path() == am.ACTIVE_AGENT_PATH


def test_switched_dir_isolates_agents(tmp_path, monkeypatch):
    a = tmp_path / "a"
    b = tmp_path / "b"
    (a / "agents").mkdir(parents=True)
    (b / "agents").mkdir(parents=True)

    monkeypatch.setenv("SQAC_MEM_DIR", str(a))
    am.create_agent("Alpha", role="x")
    monkeypatch.setenv("SQAC_MEM_DIR", str(b))
    am.create_agent("Beta", role="y")

    assert am.list_agents() == ["Beta"]  # only b's agents
    monkeypatch.setenv("SQAC_MEM_DIR", str(a))
    assert am.list_agents() == ["Alpha"]