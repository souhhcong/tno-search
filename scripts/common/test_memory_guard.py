"""Tests for memory_guard.py. The largest allocation is 0.6 GB."""
import os
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest

import memory_guard

SCRIPTS = Path(__file__).resolve().parents[1]
HOLD = """import sys, time
sys.path.insert(0, sys.argv[1])
import codepaths; codepaths.add()
held = b"x" * int(float(sys.argv[2]) * 1e9)
time.sleep(4)
print("survived")"""


@unittest.skipUnless(sys.platform == "darwin", "macOS only")
class MemoryGuard(unittest.TestCase):
    def hold(self, tmp, gb, **limits):
        env = {**os.environ, "TMPDIR": tmp, **{k: str(v) for k, v in limits.items()}}
        return subprocess.Popen([sys.executable, "-B", "-c", HOLD, str(SCRIPTS), str(gb)], env=env, text=True,
                                stdout=subprocess.PIPE, stderr=subprocess.PIPE)

    def test_footprint_counts_what_is_held(self):
        before = memory_guard.footprint_gb(os.getpid())
        held = b"x" * 200_000_000
        self.assertAlmostEqual(memory_guard.footprint_gb(os.getpid()) - before, len(held)/1e9, delta=.05)

    def test_only_the_largest_stops_over_the_total(self):
        sizes = {1: 3., 2: 5., 3: 5.}
        self.assertEqual([bool(memory_guard.verdict(p, sizes, 8., 12.)) for p in sizes], [False, False, True])
        self.assertIsNone(memory_guard.verdict(2, {1: 3., 2: 5.}, 8., 12.))
        self.assertIn("MEMORY_PROCESS_GB", memory_guard.verdict(1, {1: 9.}, 8., 12.))

    def test_every_script_is_stopped_over_its_limit(self):
        with tempfile.TemporaryDirectory() as tmp:
            over, under = (self.hold(tmp, gb, MEMORY_PROCESS_GB=.4) for gb in (.6, .1))
            (_, error), (out, _) = over.communicate(timeout=30), under.communicate(timeout=30)
        self.assertEqual((over.returncode, under.returncode), (memory_guard.EXIT_CODE, 0), error)
        self.assertIn("MEMORY GUARD stopped", error)
        self.assertIn("survived", out)

    def test_processes_share_a_total(self):
        with tempfile.TemporaryDirectory() as tmp:
            large, small = (self.hold(tmp, gb, MEMORY_TOTAL_GB=.6) for gb in (.45, .3))
            large.communicate(timeout=30), small.communicate(timeout=30)
        self.assertEqual((large.returncode, small.returncode), (memory_guard.EXIT_CODE, 0))


if __name__ == "__main__":
    unittest.main()
