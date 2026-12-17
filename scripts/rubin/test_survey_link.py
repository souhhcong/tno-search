"""Pure-function checks for survey_link. No data files or network."""
import unittest

import numpy as np

from scripts.rubin.survey_link import P_MIN, best_window, brightness_p, cell_of, pack, unpack_id, validation_strips


class SurveyLinkTest(unittest.TestCase):
    def test_pack(self):
        self.assertEqual(pack("2007 OR10"), "K07O10R")      # Gonggong, as Rubin's ssObjectId spells it
        self.assertEqual(pack("2003 UB313"), "K03UV3B")     # Eris
        self.assertEqual(pack("2015 BO518"), "K15Bp8O")
        self.assertEqual(pack("1998 WW31"), "J98W31W")
        self.assertIsNone(pack("Eris"))
        self.assertEqual(unpack_id(21163637363257426), "K07O10R")

    def test_split_is_fixed(self):
        self.assertEqual(sorted(validation_strips()),
                         [6, 7, 9, 10, 12, 14, 17, 19, 20, 21, 22, 26, 29, 30, 31, 32, 33, 34])
        self.assertEqual(int(cell_of(np.array([0.5]), np.array([-0.5]))[0]), 89 * 360)

    def test_best_window(self):
        self.assertEqual(best_window([0, 5, 19, 20, 21, 40]), 4)
        self.assertEqual(best_window([]), 0)

    def test_brightness(self):
        # A constant TNO seen in r, i and g at S/N 10 passes; a 1.5 mag jump fails.
        f = 10 ** (-0.4 * (23.0 - 31.4))
        flux = np.array([f, f * 10 ** (0.4 * 0.30), f * 10 ** (-0.4 * 0.70)])
        self.assertGreater(brightness_p(flux, flux / 10, np.array(list("rig"))), 0.5)
        flux[1] *= 10 ** 0.6
        self.assertLess(brightness_p(flux, flux / 10, np.array(list("rig"))), P_MIN)



class FreezeTest(unittest.TestCase):
    """Sealing, plan gating and hash checks, on a temporary output folder. No data files."""

    def setUp(self):
        import tempfile
        from pathlib import Path

        import scripts.rubin.survey_link as S

        self.S = S
        self.tmp = tempfile.TemporaryDirectory()
        self.saved = S.OUT, S.run_patch
        S.OUT = Path(self.tmp.name)
        (S.OUT / "validation").mkdir()

    def tearDown(self):
        self.S.OUT, self.S.run_patch = self.saved
        self.tmp.cleanup()

    def link(self, ids, fakes, nights=4, chi=1.0):
        return dict(ids=[str(i) for i in ids], nights=nights, chi=chi, brightness_p=0.5, fakes=fakes)

    def test_real_links_are_sealed(self):
        import json

        S = self.S
        real, fake, mixed = self.link([1, 2, 3, 4], [-1]), self.link([-5, -6, -7, -8], [3]), self.link([9, -10, -11, -12], [-1, 4])
        S.run_patch = lambda *a, **k: dict(patch=7, detections=12, min3=dict(links=[real, fake, mixed]),
                                           min4=dict(links=[real, fake], controls=[dict(links=1, kept=0)]))
        path = S.OUT / "validation" / "patch00007_inj600.json"
        line = S._patch_job((dict(index=7, ra=1.0, dec=2.0), path, "inj600", "metal", 0, False, 1, True))
        kept = json.loads(path.read_text())
        self.assertEqual(kept["min3"]["links"], [fake, mixed])
        self.assertEqual(kept["min4"]["links"], [fake])
        self.assertEqual(kept["min4"]["controls"], [dict(links=1, kept=0)])
        self.assertNotIn('"1"', path.read_text())
        sealed = json.loads((S.OUT / "validation" / "sealed" / path.name).read_text())
        self.assertEqual(sealed, dict(min3=[real], min4=[real]))
        self.assertIn("unsealed links 2/1", line)
        # Sealed links still compete for detections when links are merged.
        other = self.link([1, -20, -21, -22], [-1, 9], nights=4, chi=5.0)
        (S.OUT / "validation" / "patch00008_inj600.json").write_text(json.dumps(dict(min4=dict(links=[other]))))
        got = S.merged("validation", "inj600", 4)
        self.assertNotIn(other, got)
        self.assertIn(real, got)

    def test_unfrozen_sky_is_refused(self):
        with self.assertRaises(SystemExit):
            self.S.run("validation", "metal", None, 0, False, 0)
        with self.assertRaises(SystemExit):
            self.S.run("evaluation", "metal", None, 0, False, 0)

    def test_changed_hash_stops(self):
        S = self.S
        now = dict(code={"a.py": "1"}, inputs={"x": "2"}, export_manifest="3", protocol="4")
        saved, S.fingerprint = S.fingerprint, lambda: now
        try:
            S.verify(dict(hashes=now))
            for change in (dict(code={"a.py": "9"}), dict(inputs={"x": "9"}), dict(export_manifest="9"),
                           dict(protocol="9")):
                with self.assertRaises(SystemExit):
                    S.verify(dict(hashes=now | change))
        finally:
            S.fingerprint = saved

    def test_locked_and_ordered(self):
        import json

        S = self.S
        plan = S.PLANS / "test_plan.json"
        S.verify, saved = (lambda plan: None), S.verify
        try:
            import tempfile
            from pathlib import Path
            with tempfile.TemporaryDirectory() as d:
                f = Path(d) / "plan.json"
                f.write_text(json.dumps(dict(splits=["validation", "evaluation"], device="metal")))
                with self.assertRaises(SystemExit):  # evaluation before a validation pass
                    S.run_plan(f, "evaluation", 1)
                (S.OUT / "validation" / "verdict.json").write_text(json.dumps({"pass": False}))
                with self.assertRaises(SystemExit):  # a finished split is locked
                    S.run_plan(f, "validation", 1)
                with self.assertRaises(SystemExit):  # evaluation after a failed validation
                    S.run_plan(f, "evaluation", 1)
        finally:
            S.verify = saved
        self.assertFalse(plan.exists())


if __name__ == "__main__":
    unittest.main()
