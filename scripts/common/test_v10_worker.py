"""Persistent workers must isolate tiles and repeat a failed step once."""

import contextlib
import io
import json
import tempfile
import unittest
from pathlib import Path
from subprocess import CalledProcessError
from types import SimpleNamespace
import sys
sys.path.insert(0, str(next(p for p in Path(__file__).resolve().parents if p.name == "scripts")))
import codepaths; codepaths.add()  # noqa: E401,E402

import v10_field
from v10_process import RESTARTED

STAGE = """
import os, sys
from fields import NAME
from helper import label
fresh = "%s" in os.environ
if "fail" in sys.argv and not (fresh and "recover" in sys.argv):
    raise RuntimeError("lost device")
print("ran", NAME, label, sys.argv[1:], os.getpid())
"""


class WorkerTests(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.field = field = v10_field.FastField.__new__(v10_field.FastField)
        field.root = Path(tmp.name)
        field.env = dict(v10_field.os.environ)
        self.worker = v10_field.Worker(field.env)
        field.workers = {"stack": self.worker}
        self.addCleanup(self.worker.close)

    def tile(self, name):
        folder = self.field.root / "tiles" / name
        (folder / "code").mkdir(parents=True)
        (folder / "seed_0").mkdir()
        (folder / "code/s2_evaluate.py").write_text(STAGE % RESTARTED)
        (folder / "code/fields.py").write_text(f"NAME = {name!r}\n")
        (folder / "code/helper.py").write_text("from fields import NAME as label\n")
        return folder / "seed_0"

    def run_step(self, name, *args):
        with contextlib.redirect_stderr(io.StringIO()) as err:
            self.field.sub({"name": name}, "evaluate", list(args))
        return err.getvalue()

    def test_tiles_do_not_mix(self):
        pids = set()
        for name in ("a", "b", "c"):
            out = self.tile(name)
            self.run_step(name, "x")
            words = (out / "evaluate.log").read_text().split()
            self.assertEqual(words[:4], ["ran", name, name, "['x']"])
            pids.add(words[-1])
        self.assertEqual(len(pids), 1)

    def test_failure_repeats_once(self):
        out = self.tile("a")
        err = self.run_step("a", "fail", "recover")
        self.assertIn("ALERT", err)
        self.assertIn("ran a a", (out / "evaluate.log").read_text())
        self.assertIn("lost device", (out / "evaluate.failed.log").read_text())
        self.tile("b")
        with self.assertRaises(CalledProcessError):
            self.run_step("b", "fail")
        # The next tile gets a new worker.
        self.tile("c")
        self.assertEqual(self.run_step("c"), "")
        events = (self.field.root / "events.jsonl").read_text().splitlines()
        self.assertEqual([json.loads(e)["retried"] for e in events], [True, False])

    def test_missing_images_stop_the_run(self):
        self.field.tiles = [{"name": "a"}]
        self.field.args = SimpleNamespace(limit=0)
        self.field.ready = lambda tile: False
        with self.assertRaisesRegex(SystemExit, "images missing"):
            self.field.run()


if __name__ == "__main__":
    unittest.main()
