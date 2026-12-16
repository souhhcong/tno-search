"""Long paths checked against real KBOs and full gravity. See scripts/decam_multi_season/path_check.py.

On 14 December 2026 these tests found two errors that all earlier tests had missed, because fakes and
search shared them: fakes followed the Sun's wobble, and the linker ignored motion toward or away from us.
"""

import unittest

import numpy as np
import sys
from pathlib import Path
sys.path.insert(0, str(next(p for p in Path(__file__).resolve().parents if p.name == "scripts")))
import codepaths; codepaths.add()  # noqa: E401,E402

from decam_multi_season import path_check as pc
from common.orbits import draw_population


class TestKboPaths(unittest.TestCase):
    @unittest.skipUnless(pc.FIXTURE.is_file(), "requires the DES catalogue fixture")
    def test_full_gravity_matches_real_kbos(self):
        kbos = pc.load_kbos()
        self.assertEqual(len(kbos), 12)
        for k in kbos:
            mjd = np.array(k["mjd"])
            self.assertGreater(np.ptp(mjd), 900, k["name"])
            err = pc.separation(pc.full_gravity(k["state"], pc.EPOCH, mjd), (np.array(k["ra"]), np.array(k["dec"])))
            self.assertLess(err.max(), 0.1, k["name"])

    @unittest.skipUnless(pc.FIXTURE.is_file(), "requires the DES catalogue fixture")
    def test_simulator_follows_real_kbos_within_one_season(self):
        checked = 0
        for k in pc.load_kbos():
            mjd = np.array(k["mjd"])
            near = np.abs(mjd - pc.REF) < 60
            if near.any():
                sky = np.array(k["ra"])[near], np.array(k["dec"])[near]
                self.assertLess(pc.separation(pc.simulator(k["state"], pc.EPOCH, mjd[near]), sky).max(), 0.3, k["name"])
                checked += 1
        self.assertGreaterEqual(checked, 6)

    @unittest.skipUnless(pc.FIXTURE.is_file(), "requires the DES catalogue fixture")
    def test_simulator_follows_real_kbos_for_years(self):
        for k in pc.load_kbos():
            mjd = np.array(k["mjd"])
            sky = np.array(k["ra"]), np.array(k["dec"])
            self.assertLess(pc.separation(pc.simulator(k["state"], pc.EPOCH, mjd), sky).max(), 0.3, k["name"])
            # the old mode must still reproduce old results, so it is still wrong
            self.assertGreater(pc.separation(pc.simulator(k["state"], pc.EPOCH, mjd, mode="sun"), sky).max(), 3.0, k["name"])

    def test_fakes_in_gravity_mode_follow_full_gravity(self):
        args = dict(n=10, seed=7, field_ra=pc.TILE[0], field_dec=pc.TILE[1], mjd_ref=pc.REF, mjds=pc.NIGHTS,
                    exp_keys=[str(i) for i in range(len(pc.NIGHTS))], bands=["r"] * len(pc.NIGHTS),
                    dist_range=(180.0, 2000.0), astrom_jitter_arcsec=0.0)
        new, old = (draw_population(**args, orbit_mode=m)["fakes"] for m in ("gravity", "sun"))
        for f, g in zip(new, old, strict=True):
            self.assertEqual([f[k] for k in ("e0", "n0", "dist_au", "ve", "vn", "mag_r")], [g[k] for k in ("e0", "n0", "dist_au", "ve", "vn", "mag_r")])
            sky = np.array([f["exposures"][str(i)][:2] for i in range(len(pc.NIGHTS))]).T
            true = pc.full_gravity(np.r_[f["r0_au"], f["v0_au_d"]], pc.REF + pc.TDB_UTC, pc.NIGHTS)
            self.assertLess(pc.separation(sky, true).max(), 0.05)

    def test_search_path_keeps_the_signal(self):
        for near, far in ((180, 250), (250, 400), (400, 800), (800, 2000)):
            kept = [pc.signal_kept(pc.search_path_error(t, pc.NIGHTS)) for t in pc.distant_orbits(20, near, far)]
            self.assertGreater(np.percentile(kept, 5), 0.95, f"{near}-{far} AU")

    def test_fixed_distance_loses_near_objects(self):
        kept = [pc.signal_kept(pc.search_path_error(t, pc.NIGHTS, version="v17")) for t in pc.distant_orbits(40, 180, 250)]
        self.assertLess(np.median(kept), 0.85)  # if this fails, the test above no longer tests anything


if __name__ == "__main__":
    unittest.main()
