"""Unit tests for scripts/decam_multi_season/cascade.py."""

from __future__ import annotations

import json
import sys
import tempfile
import unittest
from pathlib import Path

import numpy as np
sys.path.insert(0, str(next(p for p in Path(__file__).resolve().parents if p.name == "scripts")))
import codepaths  # noqa: E402

REPO_ROOT = Path(__file__).resolve().parents[2]
codepaths.add()

from decam_multi_season import cascade# noqa: E402
from decam_multi_season.v13_multiseason import SeasonLayer, _en_to_xy, _offsets_custom, _season_id_from_mjd  # noqa: E402


TILE_RA = 6.9676
TILE_DEC = -42.6763
REF_MJD = 57702.0


def _make_blank_layer(name: str, mjds: list[float], size_px: int = 1201, pix: float = 0.5, seed: int = 1) -> SeasonLayer:
    rng = np.random.default_rng(seed)
    n = len(mjds)
    mjd = np.asarray(mjds, dtype=np.float64)
    phi = np.ones((n, size_px, size_px), dtype=np.float32) * 100.0
    psi = (rng.normal(0.0, 1.0, size=(n, size_px, size_px)) * np.sqrt(phi)).astype(np.float32)
    return SeasonLayer(
        name=name,
        mjd=mjd,
        psi=psi,
        phi=phi,
        origin_e=0.0,
        origin_n=0.0,
        pix=pix,
        season_ids=_season_id_from_mjd(mjd),
    )


def _inject_psf(layer: SeasonLayer, cand: dict, snr_per_night: float, fwhm: float = 1.6) -> None:
    par = _offsets_custom(layer.mjd, REF_MJD, 1.0 / cand["dist_au"], (cand["ve"], cand["vn"]), False, TILE_RA, TILE_DEC, REF_MJD)
    es = cand["e0"] + par[:, 0]
    ns = cand["n0"] + par[:, 1]
    xs, ys = _en_to_xy(layer, es, ns)
    sig_auto = np.sqrt(2.0) * (fwhm / 2.35482) / layer.pix
    rad = int(np.ceil(3.0 * sig_auto))
    yy, xx = np.mgrid[-rad : rad + 1, -rad : rad + 1]
    for k in range(len(layer.mjd)):
        ix, iy = int(round(float(xs[k]))), int(round(float(ys[k])))
        dx, dy = float(xs[k]) - ix, float(ys[k]) - iy
        kern = np.exp(-0.5 * ((xx - dx) ** 2 + (yy - dy) ** 2) / (sig_auto * sig_auto))
        sl = np.s_[iy - rad : iy + rad + 1, ix - rad : ix + rad + 1]
        layer.psi[k][sl] += (snr_per_night * np.sqrt(layer.phi[k][sl]) * kern).astype(np.float32)


class TestCascade(unittest.TestCase):
    def test_make_offset_grid(self):
        g = cascade.make_offset_grid(radius=3.0, step=0.75)
        self.assertEqual(g.shape[1], 4)
        self.assertTrue(np.allclose(g[0], [0.0, 0.0, 0.0, 0.0]))
        self.assertTrue(np.all(np.hypot(g[:, 0], g[:, 1]) <= 3.0 + 1e-6))

        g2 = cascade.make_offset_grid(radius=1.5, step=0.75, drift_max=3.0, drift_step=1.5)
        self.assertTrue(np.allclose(g2[0], [0.0, 0.0, 0.0, 0.0]))
        self.assertTrue(np.all(np.hypot(g2[:, 2], g2[:, 3]) <= 3.0 + 1e-6))

    def test_guard_not_e2(self):
        with self.assertRaises(SystemExit):
            cascade._guard_not_e2("e2")
        with self.assertRaises(SystemExit):
            cascade._guard_not_e2("E2")
        with self.assertRaises(SystemExit):
            cascade._guard_not_e2("e1", ra=9.5, dec=-43.998)
        cascade._guard_not_e2("e1", ra=6.96, dec=-42.68)

    def test_synthetic_cascade_confirm_and_early_stop(self):
        s16 = _make_blank_layer("2016", [57682.0, 57690.0, 57698.0, 57706.0, 57714.0, 57722.0], seed=10)
        s15 = _make_blank_layer("2015", [57329.0, 57334.0, 57339.0, 57344.0], seed=11)
        s17 = _make_blank_layer("2017", [58064.0, 58070.0, 58076.0, 58082.0], seed=12)
        s14 = _make_blank_layer("2014", [56943.0, 56950.0, 56957.0, 56973.0, 56980.0], seed=13)
        s18 = _make_blank_layer("2018", [58401.0, 58415.0, 58431.0, 58445.0, 58455.0], seed=14)

        true_obj = dict(e0=2.0, n0=-1.5, dist_au=400.0, ve=0.015, vn=-0.008)
        for L in (s16, s15, s17, s14, s18):
            _inject_psf(L, true_obj, snr_per_night=2.5)

        # Perturb initial velocity slightly (~1.5" offset in 2014)
        cand_real = dict(score=9.0, e0=2.0, n0=-1.5, dist_au=400.0, ve=0.015 + 0.002, vn=-0.008 - 0.001)
        cand_noise = dict(score=8.3, e0=-18.0, n0=14.0, dist_au=250.0, ve=-0.02, vn=0.01, flux=0.22)

        res = cascade.run_cascade_on_layers(
            [cand_real, cand_noise],
            [s16, s15, s17],
            [s14, s18],
            TILE_RA,
            TILE_DEC,
            REF_MJD,
            cfg=cascade.CascadeConfig(),
        )
        self.assertEqual(res[0]["final_status"], "confirmed")
        self.assertEqual(res[0]["stages_evaluated"], 2)
        self.assertEqual(res[0]["passed_stages"], 2)

        # Noise candidate must stop at Stage 2 (2014) and never evaluate 2018
        self.assertEqual(res[1]["final_status"], "rejected")
        self.assertEqual(res[1]["stopped_at"], "2014")
        self.assertEqual(res[1]["stages_evaluated"], 1)

    def test_single_night_outlier_and_ring_glow_and_inconclusive(self):
        s16 = _make_blank_layer("2016", [57682.0, 57690.0, 57698.0, 57706.0], seed=20)
        s14 = _make_blank_layer("2014", [56943.0, 56950.0, 56957.0, 56973.0], seed=21)
        s18 = _make_blank_layer("2018", [58401.0, 58415.0, 58431.0, 58445.0], seed=22)

        # 1. Single-night +12 sigma glitch in 2014 on top of weak 1.1 sigma nights -> score >= 3.5, wo_best < 2.5
        cand_glitch = dict(score=8.2, e0=0.0, n0=0.0, dist_au=350.0, ve=0.0, vn=0.0, flux=0.20)
        par14 = _offsets_custom(s14.mjd, REF_MJD, 1.0 / 350.0, (0.0, 0.0), False, TILE_RA, TILE_DEC, REF_MJD)
        xs14, ys14 = _en_to_xy(s14, par14[:, 0], par14[:, 1])
        for k in range(len(s14.mjd)):
            snr_k = 12.0 if k == 0 else 1.25
            ix, iy = int(round(float(xs14[k]))), int(round(float(ys14[k])))
            s14.psi[k, iy - 1 : iy + 2, ix - 1 : ix + 2] = snr_k * np.sqrt(100.0)
        st_glitch = cascade.evaluate_stage(cand_glitch, s14, TILE_RA, TILE_DEC, REF_MJD, cascade.CascadeConfig())
        self.assertEqual(st_glitch["verdict"], "reject")
        self.assertEqual(st_glitch["reason"], "single_night_outlier")

        # 2. Bright diffuse glow pedestal (+1.5 sigma everywhere around candidate in 2018)
        cand_glow = dict(score=8.2, e0=10.0, n0=10.0, dist_au=350.0, ve=0.0, vn=0.0, flux=0.20)
        par18 = _offsets_custom(s18.mjd, REF_MJD, 1.0 / 350.0, (0.0, 0.0), False, TILE_RA, TILE_DEC, REF_MJD)
        xs18, ys18 = _en_to_xy(s18, 10.0 + par18[:, 0], 10.0 + par18[:, 1])
        for k in range(len(s18.mjd)):
            ix, iy = int(round(float(xs18[k]))), int(round(float(ys18[k])))
            s18.psi[k, iy - 16 : iy + 17, ix - 16 : ix + 17] += 1.5 * np.sqrt(100.0)
        st_glow = cascade.evaluate_stage(cand_glow, s18, TILE_RA, TILE_DEC, REF_MJD, cascade.CascadeConfig())
        self.assertEqual(st_glow["verdict"], "reject")

        # 3. Uncovered 2014 (1 night) -> inconclusive -> continues to 2018 where real signal confirms
        s14_1n = _make_blank_layer("2014", [56943.0], seed=23)
        s18_good = _make_blank_layer("2018", [58401.0, 58415.0, 58431.0, 58445.0, 58455.0], seed=24)
        obj = dict(e0=-5.0, n0=-5.0, dist_au=400.0, ve=0.01, vn=0.01)
        _inject_psf(s16, obj, snr_per_night=3.0)
        _inject_psf(s18_good, obj, snr_per_night=3.0)
        cand_inc = dict(score=8.5, e0=-5.0, n0=-5.0, dist_au=400.0, ve=0.01, vn=0.01, flux=0.25)
        res_inc = cascade.run_cascade_on_layers(
            [cand_inc], [s16], [s14_1n, s18_good], TILE_RA, TILE_DEC, REF_MJD, cfg=cascade.CascadeConfig()
        )[0]
        self.assertEqual(res_inc["cascade_stages"][0]["verdict"], "inconclusive")
        self.assertEqual(res_inc["cascade_stages"][1]["verdict"], "pass")
        self.assertEqual(res_inc["final_status"], "confirmed")

    def test_refit_orbit_linear(self):
        s16 = _make_blank_layer("2016", [57682.0, 57690.0, 57698.0, 57706.0], seed=30)
        s14 = _make_blank_layer("2014", [56943.0, 56950.0, 56957.0, 56973.0], seed=31)
        s18 = _make_blank_layer("2018", [58401.0, 58415.0, 58431.0, 58445.0], seed=32)
        true_obj = dict(e0=1.0, n0=1.0, dist_au=400.0, ve=0.012, vn=-0.010)
        for L in (s16, s14, s18):
            _inject_psf(L, true_obj, snr_per_night=3.0)

        bad = dict(e0=1.0, n0=1.0, dist_au=400.0, ve=0.012 + 0.0025, vn=-0.010 - 0.0020)
        err_before = float(
            np.hypot(
                *(cascade.track_offsets(bad, s18.mjd, TILE_RA, TILE_DEC, REF_MJD)
                  - cascade.track_offsets(true_obj, s18.mjd, TILE_RA, TILE_DEC, REF_MJD)).T
            ).mean()
        )
        refined = cascade.refit_orbit_linear(
            bad, [s16, s14], TILE_RA, TILE_DEC, REF_MJD, shift_hint=(-2.5 * 0.0025 * -750.0, 0.0, -750.0)
        )
        err_after = float(
            np.hypot(
                *(cascade.track_offsets(refined, s18.mjd, TILE_RA, TILE_DEC, REF_MJD)
                  - cascade.track_offsets(true_obj, s18.mjd, TILE_RA, TILE_DEC, REF_MJD)).T
            ).mean()
        )
        self.assertLess(err_after, err_before)

    def test_bright_psf_wing_and_slam_dunk_not_revoked(self):
        s16 = _make_blank_layer("2016", [57682.0, 57690.0, 57698.0, 57706.0], seed=40)
        s14 = _make_blank_layer("2014", [56943.0, 56950.0, 56957.0, 56973.0, 56980.0], seed=41)
        s18 = _make_blank_layer("2018", [58401.0, 58415.0, 58431.0], seed=42)

        # 1. Bright PSF with wide wings (ring_med ~ 0.8, score ~ 9.5) must PASS, not be flagged as ring_glow
        obj_bright = dict(e0=5.0, n0=-5.0, dist_au=450.0, ve=0.01, vn=0.01)
        _inject_psf(s14, obj_bright, snr_per_night=4.5, fwhm=3.2)
        cand_bright = dict(score=16.0, e0=5.0, n0=-5.0, dist_au=450.0, ve=0.01, vn=0.01, flux=0.45)
        st_bright = cascade.evaluate_stage(cand_bright, s14, TILE_RA, TILE_DEC, REF_MJD, cascade.CascadeConfig())
        self.assertEqual(st_bright["verdict"], "pass")

        # 2. Slam-dunk in Stage 2 (s14) must remain confirmed even if thin 3-night Stage 3 (s18) has noise
        res = cascade.run_cascade_on_layers(
            [cand_bright], [s16], [s14, s18], TILE_RA, TILE_DEC, REF_MJD, cfg=cascade.CascadeConfig()
        )
        self.assertEqual(res[0]["final_status"], "confirmed")

        # 3. Diffuse glow (ring_med ~ 1.5, score ~ 4.0) must still be rejected
        s14_glow = _make_blank_layer("2014", [56943.0, 56950.0, 56957.0, 56973.0], seed=43)
        par14 = _offsets_custom(s14_glow.mjd, REF_MJD, 1.0 / 350.0, (0.0, 0.0), False, TILE_RA, TILE_DEC, REF_MJD)
        xs14, ys14 = _en_to_xy(s14_glow, -10.0 + par14[:, 0], -10.0 + par14[:, 1])
        for k in range(len(s14_glow.mjd)):
            ix, iy = int(round(float(xs14[k]))), int(round(float(ys14[k])))
            s14_glow.psi[k, iy - 16 : iy + 17, ix - 16 : ix + 17] += 1.5 * np.sqrt(100.0)
        cand_glow = dict(score=8.2, e0=-10.0, n0=-10.0, dist_au=350.0, ve=0.0, vn=0.0, flux=0.20)
        st_glow = cascade.evaluate_stage(cand_glow, s14_glow, TILE_RA, TILE_DEC, REF_MJD, cascade.CascadeConfig())
        self.assertEqual(st_glow["verdict"], "reject")

    def test_plan_dry_run_offline(self):
        rep_p = REPO_ROOT / "data" / "decam_multi_season" / "multiseason" / "report.json"
        if not rep_p.is_file():
            self.skipTest("data/decam_multi_season/multiseason/report.json not present")
        with tempfile.TemporaryDirectory() as tmp:
            state = cascade.plan_cascade(rep_p, Path(tmp))
            self.assertTrue((Path(tmp) / "cascade_state.json").is_file())
            self.assertGreater(len(state["candidates"]), 0)
            self.assertTrue(any(c.get("next_season") is not None for c in state["candidates"]))

    def test_season_date_bounds_and_offline_step_guard(self):
        self.assertEqual(cascade._season_date_bounds(2016), ("2016-08-01", "2017-02-28"))
        self.assertEqual(cascade._season_date_bounds(2014), ("2014-08-01", "2015-02-28"))

        with tempfile.TemporaryDirectory() as tmp:
            work = Path(tmp)
            state = dict(
                config={},
                candidates_source="none",
                candidates=[
                    dict(
                        id="c_test_1",
                        field="e1",
                        tile="t-04+02",
                        tile_ra=TILE_RA,
                        tile_dec=TILE_DEC,
                        e0=0.0,
                        n0=0.0,
                        dist_au=300.0,
                        ve=0.0,
                        vn=0.0,
                        score=8.0,
                        final_status="pending",
                        next_season=dict(season=2014, exposures=5, nights=5, est_chips=5),
                        cascade_stages=[],
                    )
                ],
            )
            (work / "cascade_state.json").write_text(json.dumps(state))
            with self.assertRaises(SystemExit):
                cascade.step_cascade(work, fetch=False)

    def test_propagate_truth_to_plan(self):
        truth_p = REPO_ROOT / "data" / "decam_multi_season" / "bench" / "tune_e1_t-04+02_kbo" / "round_20280101" / "2016" / "truth.json"
        plan_p = REPO_ROOT / "data" / "common" / "field_runs" / "e1" / "tiles" / "t-04+02" / "raw" / "plan.json"
        if not (truth_p.is_file() and plan_p.is_file()):
            self.skipTest("e1_kbo truth.json or plan.json not present")

        orig_truth = json.loads(truth_p.read_text())
        plan = json.loads(plan_p.read_text())
        sub_truth = dict(meta=orig_truth["meta"], fakes=orig_truth["fakes"][:5])
        with tempfile.TemporaryDirectory() as tmp:
            sub_p = Path(tmp) / "truth.json"
            sub_p.write_text(json.dumps(sub_truth))
            prop = cascade.propagate_truth_to_plan(sub_p, plan, 57702.0)

        for f_orig, f_prop in zip(sub_truth["fakes"], prop["fakes"]):
            for k, (ra1, dec1, m1) in f_orig["exposures"].items():
                ra2, dec2, m2 = f_prop["exposures"][k]
                sep_arcsec = np.hypot((ra1 - ra2) * np.cos(np.radians(dec1)), dec1 - dec2) * 3600.0
                self.assertLess(sep_arcsec, 0.3)
                self.assertLess(abs(m1 - m2), 0.005)


if __name__ == "__main__":
    unittest.main()
