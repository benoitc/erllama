"""CPU-only tests for rejecting traffic and unsafe headroom in resident mode."""

import contextlib
import io
import json
import os
from pathlib import Path
import sys
import tempfile
import unittest
from unittest import mock

import resident_guard as guard


def sample(count=0, connections=0):
    return {
        "metrics": {
            **dict.fromkeys(guard.COUNTERS, count),
            **dict.fromkeys(guard.GAUGES, 0),
        },
        "connections": connections,
        "waiting": 0,
        "MemFree": 4 * 1024**3,
        "MemAvailable": 10 * 1024**3,
    }


class Guard(unittest.TestCase):
    def test_short_request_and_activity(self):
        pre = sample(15)
        self.assertTrue(guard.disrupted(sample(16), guard.counters(pre)))
        self.assertTrue(guard.disrupted(sample(15, 1), guard.counters(pre)))
        self.assertFalse(guard.disrupted(sample(15), guard.counters(pre)))
        pre["MemFree"] = 0
        self.assertTrue(guard.disrupted(pre, guard.counters(pre)))

    def test_memory_bound(self):
        self.assertGreater(guard.need(["./stock"]), 1358954496)
        self.assertTrue(guard.can_start(sample(), guard.need(["./stock"])))
        low = sample()
        low["MemAvailable"] = 100
        self.assertFalse(guard.can_start(low, guard.need(["./stock"])))

    def test_discard_overlapped_attempt(self):
        previous = Path.cwd()
        with tempfile.TemporaryDirectory() as work, contextlib.ExitStack() as stack:
            os.chdir(work)
            stack.callback(os.chdir, previous)
            Path("result").mkdir()
            script = "import pathlib,time; p=pathlib.Path('starts'); n=len(p.read_text())+1 if p.exists() else 1; p.write_text('x'*n); print('timing',n,flush=True);time.sleep(.03)"
            stack.enter_context(
                mock.patch.multiple(
                    guard,
                    QUIET=0.002,
                    POLL=0.002,
                    WAIT=1.0,
                    need=mock.Mock(return_value=100),
                )
            )
            stack.enter_context(
                mock.patch.object(
                    guard.subprocess, "check_output", return_value=b"4000000000"
                )
            )

            def observation():
                return sample(int(Path("starts").exists()))

            stack.enter_context(
                mock.patch.object(guard, "snapshot", side_effect=observation)
            )
            out = io.BytesIO()
            stack.enter_context(mock.patch.object(sys, "stdout", mock.Mock(buffer=out)))
            self.assertEqual(
                0, guard.guarded("fixture", 1, [sys.executable, "-c", script])
            )
            events = [
                json.loads(s)["event"] for s in guard.LOG.read_text().splitlines()
            ]
            self.assertIn("discarded", events)
            self.assertEqual(b"timing 2\n", out.getvalue())


if __name__ == "__main__":
    unittest.main()
