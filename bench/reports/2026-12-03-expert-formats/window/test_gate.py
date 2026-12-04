"""CPU checks for the gate controlling a joint two-rank timing reservation."""

import json
import os
from pathlib import Path
import shutil
import tempfile
import unittest

import replay


class Gate(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.cwd = Path.cwd()
        src = Path(__file__).resolve().parents[1] / "inputs"
        os.chdir(self.tmp.name)
        for rank in (0, 1):
            shutil.copyfile(src / f"rank{rank}.json", f"rank{rank}.json")
        self.rows = replay.samples(0)
        self.exact = {
            str(w): dict(
                exact=True,
                outputs=[
                    dict(call=row["call"], native="d" * 64, candidate="d" * 64)
                    for row in self.rows
                ],
            )
            for w in (3, 4, 2)
        }
        self.dirs = [Path("result-r0"), Path("result-r1")]
        for rank, d in enumerate(self.dirs):
            d.mkdir()
            (d / "exactness.json").write_text(json.dumps(self.exact))
            times = {
                a: {row["call"]: time for row in self.rows}
                for a, time in [
                    ("stock", 1200),
                    ("3", 1000),
                    ("4", 1140),
                    ("2", 900 if rank == 0 else 1160),
                ]
            }
            (d / "times.json").write_text(json.dumps(times))

    def tearDown(self):
        os.chdir(self.cwd)
        self.tmp.cleanup()

    def test_exact_on_both_and_three_ms_on_both(self):
        result = replay.decision(self.dirs)
        self.assertEqual(result["eligible"], [3])
        self.assertEqual(result["projection_ms_saved"]["3"], [8.4, 8.4])

    def test_mismatch_and_missing_call(self):
        import copy

        bad = copy.deepcopy(self.exact)
        bad["3"]["outputs"][0]["candidate"] = "e" * 64
        bad["4"]["outputs"][-1] = bad["4"]["outputs"][0]
        self.assertEqual(replay.common(self.exact, bad), [2])

    def test_incomplete_measurement(self):
        t = json.loads((self.dirs[1] / "times.json").read_text())
        t["3"].popitem()
        (self.dirs[1] / "times.json").write_text(json.dumps(t))
        with self.assertRaises(ValueError):
            replay.decision(self.dirs)

    def test_empty_gate_skips_timing(self):
        for d in self.dirs:
            (d / "exactness.json").write_text("{}")
            (d / "times.json").unlink()
        self.assertEqual(replay.decision(self.dirs)["eligible"], [])

    def test_duplicate_and_invalid_timing(self):
        for lines in (
            ["timing_us,0,1", "timing_us,0,1"],
            ["timing_us,0,nan"],
            ["timing_us,0,-1"],
        ):
            with self.assertRaises(ValueError):
                replay.times(lines, 3)


if __name__ == "__main__":
    unittest.main()
