"""Regression tests for GitHub issue #45:

mem_bootstrap host detection always "unknown"; a `host=` override did not
persist while `model=` did. Root cause: detect_host() returns the truthy
string "unknown", and ContinuityStore.touch() persisted it over a known host.
"""

from __future__ import annotations

import os
import sys
import tempfile
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from sqac.continuity import ContinuityStore, bootstrap_packet, detect_host

# env vars that could make detect_host() non-deterministic in a test
_CLEAR = (
    "SQAC_HOST", "OPENCODE", "OPENCODE_SESSION_ID", "OPENCODE_PROJECT_DIR",
    "OPENCODE_CONFIG", "OPENCODE_GENOS", "OPENCODE_GENOS_PROJECT_DIR",
    "CLAUDE", "CLAUDECODE", "CLAUDE_CODE", "CLAUDE_DESKTOP", "CODEX",
    "CURSOR", "TERM_PROGRAM",
)


class _EnvClean:
    def __enter__(self):
        self._saved = {k: os.environ.get(k) for k in _CLEAR}
        for k in _CLEAR:
            os.environ.pop(k, None)
        return self

    def __exit__(self, *exc):
        for k, v in self._saved.items():
            if v is None:
                os.environ.pop(k, None)
            else:
                os.environ[k] = v
        return False


class HostPersistenceTest(unittest.TestCase):
    def setUp(self):
        self.td = tempfile.TemporaryDirectory()
        self.path = Path(self.td.name) / "continuity.json"

    def tearDown(self):
        self.td.cleanup()

    def test_unknown_does_not_clobber_known_host(self):
        c = ContinuityStore(self.path)
        c.touch("p", host="opencode")
        c.touch("p", host="unknown")  # what detect_host() returns on a miss
        self.assertEqual(c.record("p")["last_host"], "opencode")

    def test_none_does_not_clobber_known_host(self):
        c = ContinuityStore(self.path)
        c.touch("p", host="opencode")
        c.touch("p")  # no host supplied
        self.assertEqual(c.record("p")["last_host"], "opencode")

    def test_host_override_persists_like_model(self):
        # the exact issue repro: a host= override must survive a later no-override call
        c = ContinuityStore(self.path)
        c.touch("p", host="opencode", model="m-1")
        c.touch("p", host=detect_host(None))  # -> "unknown" in a clean env
        rec = c.record("p")
        self.assertEqual(rec["last_host"], "opencode")
        self.assertEqual(rec["last_model"], "m-1")

    def test_bootstrap_packet_reports_prior_host(self):
        c = ContinuityStore(self.path)
        c.checkpoint("p", host="opencode", goal="ship it", summary="done")
        # a later no-override bootstrap must still surface opencode as last host
        pkt = bootstrap_packet("p", c, host=detect_host(None))
        self.assertEqual(pkt["last_state"]["last_host"], "opencode")
        self.assertIn("opencode", pkt["summary"])


class HostDetectionTest(unittest.TestCase):
    def test_generic_sqac_host_override(self):
        with _EnvClean():
            os.environ["SQAC_HOST"] = "opencode"
            self.assertEqual(detect_host(), "opencode")

    def test_sqac_host_falsey_ignored(self):
        with _EnvClean():
            os.environ["SQAC_HOST"] = "unknown"  # falsey: must be ignored
            os.environ["OPENCODE_PROJECT_DIR"] = "/x"  # a real marker wins
            self.assertEqual(detect_host(), "opencode")

    def test_opencode_genos_env_detection(self):
        with _EnvClean():
            os.environ["OPENCODE_GENOS_PROJECT_DIR"] = "/x"
            self.assertEqual(detect_host(), "opencode-genos")

    def test_override_param_wins(self):
        with _EnvClean():
            os.environ["SQAC_HOST"] = "opencode"
            self.assertEqual(detect_host("cursor"), "cursor")


if __name__ == "__main__":
    unittest.main()