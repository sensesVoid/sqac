"""Feature-detected test for the OpenCode `server/discover` compatibility override.

mcp >=2.2 answers `server/discover` with modern-only supportedVersions
(["2026-07-28"]); sqac overrides it to advertise the handshake revisions so
OpenCode falls back to the classic `initialize` handshake. On mcp <=2.1 (no
`server/discover`) these tests skip.
"""

from __future__ import annotations

import asyncio
from types import SimpleNamespace

import pytest

import sqac_mcp


def _discover_handler():
    low = getattr(sqac_mcp.mcp, "_lowlevel_server", None)
    handlers = getattr(low, "_request_handlers", None) or {}
    entry = handlers.get("server/discover")
    return getattr(entry, "handler", None) if entry is not None else None


def test_discover_override_registered():
    handler = _discover_handler()
    if handler is None:
        pytest.skip("mcp version without server/discover")
    assert handler.__name__ == "_sqac_discover"


def test_discover_reports_handshake_not_modern():
    handler = _discover_handler()
    if handler is None:
        pytest.skip("mcp version without server/discover")
    ctx = SimpleNamespace(protocol_version="2025-11-25")
    res = asyncio.new_event_loop().run_until_complete(handler(ctx, None))
    # must NOT advertise the modern-only revision OpenCode races on
    assert "2026-07-28" not in res.supported_versions
    # must advertise a handshake revision so OpenCode uses initialize
    assert res.supported_versions
    assert "2025-11-25" in res.supported_versions