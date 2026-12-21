"""One worker process must keep tiles apart, although their modules share names, and stop after a failure."""

import json
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

WORKER = Path(__file__).with_name("v10_worker.py")
STAGE = """
import os, sys
from fields import NAME
from helper import label
if "fail" in sys.argv:
    raise RuntimeError("lost device")
print("ran", NAME, label, sys.argv[1:], os.getpid())
"""


class WorkerTests(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)
        self.child = subprocess.Popen([sys.executable, "-B", str(WORKER)], stdin=subprocess.PIPE, stdout=subprocess.PIPE, text=True)
        self.addCleanup(self.child.wait)
        self.addCleanup(self.child.stdout.close)
        self.addCleanup(self.child.stdin.close)

    def run_tile(self, name, *args):
        code = self.root / name
        code.mkdir()
        (code / "s2_evaluate.py").write_text(STAGE)
        (code / "fields.py").write_text(f"NAME = {name!r}\n")
        (code / "helper.py").write_text("from fields import NAME as label\n")
        log = code / "evaluate.log"
        self.child.stdin.write(json.dumps(dict(step="evaluate", entry=str(code / "s2_evaluate.py"), args=args, log=str(log))) + "\n")
        self.child.stdin.flush()
        return json.loads(self.child.stdout.readline())["ok"], log.read_text()

    def test_tiles_do_not_mix(self):
        pids = set()
        for name in ("a", "b", "c"):
            ok, log = self.run_tile(name, "x")
            words = log.split()
            self.assertTrue(ok)
            self.assertEqual(words[:4], ["ran", name, name, "['x']"])
            pids.add(words[-1])
        self.assertEqual(len(pids), 1)

    def test_a_failure_ends_the_worker(self):
        ok, log = self.run_tile("a", "fail")
        self.assertFalse(ok)
        self.assertIn("lost device", log)
        self.assertEqual(self.child.wait(10), 1)


if __name__ == "__main__":
    unittest.main()
