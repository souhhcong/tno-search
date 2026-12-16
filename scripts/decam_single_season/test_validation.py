"""Validation invariants. Run from the project root after building the reports."""
import json
from pathlib import Path
import sys
import unittest

import numpy as np
sys.path.insert(0, str(next(p for p in Path(__file__).resolve().parents if p.name == "scripts")))
import codepaths  # noqa: E402

codepaths.add()
from validation_score import CUT, MATCH, ROOT, passes
from validation_flux import nightly, score


class ValidationTests(unittest.TestCase):
    def test_frozen_decision(self):
        old = json.loads(Path("data/decam_single_season/known_bench/joint.json").read_text())
        self.assertEqual(old["summary"]["threshold"], CUT)
        self.assertFalse(passes(dict(score=None)))
        self.assertFalse(passes(dict(score=CUT)))
        self.assertTrue(passes(dict(score=CUT+.01)))

    def test_nightly_not_exposure_count(self):
        data = np.zeros(7, dtype=[("TDB", float), ("CLIPPED", bool), ("FLUX_30AU", float),
                                  ("FLUXERR_30AU", float)])
        data["TDB"] = np.array([0, .01, 1, 2, 3, 4, 5])/365.25
        data["CLIPPED"][-1] = True
        data["FLUXERR_30AU"] = 1
        data["FLUX_30AU"] = 2
        days, p, f = nightly(data)
        self.assertEqual(len(days), 5)
        self.assertIsNone(score(p[:-1], f[:-1]))
        self.assertAlmostEqual(score(p, f), 12/np.sqrt(6), places=5)

    def test_distinct_eligible_targets(self):
        new = json.loads((ROOT/"scores.json").read_text())
        old = json.loads(Path("data/decam_single_season/known_bench/joint.json").read_text())
        names = {o["name"] for o in old["objects"]}
        targets = [o for o in new["objects"] if o["status"]=="eligible"]
        self.assertEqual(len(targets), new["summary"]["tp"]+new["summary"]["fn"])
        self.assertEqual(len(targets), len({o["name"] for o in targets}))
        for o in targets:
            self.assertNotIn(o["name"], names)
            self.assertTrue(o["classification"].startswith("KBO"))
            self.assertEqual(o["recovered"], passes(o["peak"]) and o["rms_arcsec"] < MATCH)

    def test_artifact_groups(self):
        out = json.loads(Path("data/decam_single_season/s2_work/seed_0/artifact_replay.json").read_text())
        self.assertEqual(len(out["wide"]["groups"]), 3)
        self.assertEqual(len(out["forced"]), 14)
        self.assertEqual(out["plain"]["groups"]["Gaia G=9.34 halo"]["passed"], 3)
        self.assertFalse(any(r["passes_forced_checks"] for r in out["forced"]))
        self.assertEqual(out["wide"]["groups_triggered"], 0)


if __name__ == "__main__":
    unittest.main()
