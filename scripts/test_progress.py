"""Tests for scripts/progress.py. No images, GPU or network."""
import json
import os
from pathlib import Path
import sys
import tempfile
import unittest

sys.path.insert(0, str(Path(__file__).resolve().parent))

import progress


class Progress(unittest.TestCase):
    def test_pace_leaves_out_an_interruption(self):
        self.assertIsNone(progress.pace([0, 10, 20]))
        self.assertAlmostEqual(progress.pace([0, 10, 20, 30, 9000, 9010, 9020]), 10)
        self.assertAlmostEqual(progress.pace([0, 10, 20, 30, 100]), 25)  # building strips counts

    def test_states(self):
        def run(done, alive, latest=100., each=10.):
            return progress.state([dict(done=done, total=5, latest=latest, seconds_each=each)], alive, 110.)

        self.assertEqual([run(2, True), run(2, False), run(0, False), run(5, False), run(5, True)],
                         ["running", "stopped", "not started", "finished", "finishing"])
        self.assertEqual(run(2, True, latest=-1000.), "quiet")
        self.assertEqual(run(0, True, latest=None, each=None), "running")

    def test_a_run_is_read_from_its_files(self):
        with tempfile.TemporaryDirectory() as tmp:
            folder = Path(tmp)
            for i in range(5):
                (folder / f"{i}_clean.json").touch()
                os.utime(folder / f"{i}_clean.json", (i*20, i*20))
            (folder / "log").write_text("a\nb\n")
            path = folder / "progress.json"
            path.write_text(json.dumps(dict(name="x", process="job.py", log="log", stages=[
                dict(name="clean", files="*_clean.json", total=5), dict(name="fake", files="*_fake.json", total=5)])))
            found = progress.describe(path, ["python job.py"], 90.)
        self.assertEqual([(s["done"], s["seconds_each"]) for s in found["stages"]], [(5, 20.), (0, None)])
        self.assertEqual((found["state"], found["latest"], found["log"]), ("running", 80., ["a", "b"]))

    def test_a_run_folder_is_found_without_registering_it(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp).resolve()
            paths = [root / "work/a/progress.json", root / "work/a/run2/progress.json"]
            for path in paths:
                path.parent.mkdir(parents=True, exist_ok=True)
                path.write_text("{}")
            self.assertEqual(progress.specs(root), paths)


if __name__ == "__main__":
    unittest.main()
