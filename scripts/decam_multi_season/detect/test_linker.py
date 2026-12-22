"""Unit tests for v17 static-residual masking, redescending scoring, and annulus vetting."""

from __future__ import annotations

import sys
import unittest
from pathlib import Path

import numpy as np
sys.path.insert(0, str(next(p for p in Path(__file__).resolve().parents if p.name == "scripts")))
import codepaths  # noqa: E402

codepaths.add()

from season_layers import SeasonLayer
from star_mask import mask_static_residuals
from linker import V17Config, refine_and_vet_v17


def _make_layer(name: str, mjds: list[float], h: int = 41, w: int = 41, season_id: int = 2) -> SeasonLayer:
    n = len(mjds)
    psi = np.zeros((n, h, w), dtype=np.float32)
    phi = np.ones((n, h, w), dtype=np.float32)
    return SeasonLayer(
        name=name,
        mjd=np.array(mjds, dtype=np.float64),
        psi=psi,
        phi=phi,
        origin_e=0.0,
        origin_n=0.0,
        pix=0.5,
        season_ids=np.full(n, season_id, dtype=np.int32),
    )


class TestV17Clean(unittest.TestCase):
    def test_static_mask_kills_repeating_artifact_and_preserves_moving_fake(self):
        rng = np.random.default_rng(12345)
        L0 = _make_layer("2016", [57680.0 + 3 * i for i in range(8)], season_id=2)
        L1 = _make_layer("15_17", [57320.0 + 5 * i for i in range(6)], season_id=1)
        for L in (L0, L1):
            L.psi[:] = rng.normal(0.0, 1.0, size=L.psi.shape).astype(np.float32)

        # Static +5 sigma artifact at (20, 20) on 2 nights in L0 and 2 nights in L1
        L0.psi[0, 20, 20] = 5.2
        L0.psi[4, 20, 20] = 4.8
        L1.psi[1, 20, 20] = 5.5
        L1.psi[3, 20, 20] = -4.5

        # Moving bright fake (mag ~23): moves 1 pixel per night across L0, far away in L1
        for k in range(len(L0.mjd)):
            L0.psi[k, 10, 5 + 2 * k] += 6.0
        for k in range(len(L1.mjd)):
            L1.psi[k, 30, 5 + 2 * k] += 6.0

        cleaned, stats = mask_static_residuals([L0, L1], z_thr=3.5, var_slack=1.8)
        self.assertGreater(stats["masked_frac"], 0.0)
        # Static pixel zeroed everywhere
        self.assertTrue(np.all(cleaned[0].phi[:, 20, 20] == 0.0))
        self.assertTrue(np.all(cleaned[1].phi[:, 20, 20] == 0.0))
        # Moving fake untouched
        for k in range(len(L0.mjd)):
            self.assertAlmostEqual(float(cleaned[0].psi[k, 10, 5 + 2 * k]), float(L0.psi[k, 10, 5 + 2 * k]), places=4)

    def test_static_mask_is_permutation_invariant(self):
        rng = np.random.default_rng(77)
        L0 = _make_layer("2016", [57680.0 + i for i in range(8)], season_id=2)
        L1 = _make_layer("15_17", [57320.0 + i for i in range(6)], season_id=1)
        L0.psi[:] = rng.normal(0.0, 1.0, size=L0.psi.shape).astype(np.float32)
        L1.psi[:] = rng.normal(0.0, 1.0, size=L1.psi.shape).astype(np.float32)
        L0.psi[0, 15, 15] = 5.0
        L0.psi[2, 15, 15] = 4.2
        L1.psi[1, 15, 15] = 4.5

        c_orig, _ = mask_static_residuals([L0, L1], z_thr=3.5, var_slack=1.8)
        p0 = np.array([3, 1, 7, 0, 5, 2, 6, 4])
        p1 = np.array([5, 2, 0, 4, 1, 3])
        L0p = SeasonLayer("2016", L0.mjd, L0.psi[p0], L0.phi[p0], 0.0, 0.0, 0.5, L0.season_ids)
        L1p = SeasonLayer("15_17", L1.mjd, L1.psi[p1], L1.phi[p1], 0.0, 0.0, 0.5, L1.season_ids)
        c_perm, _ = mask_static_residuals([L0p, L1p], z_thr=3.5, var_slack=1.8)

        np.testing.assert_allclose(c_orig[0].psi[p0], c_perm[0].psi, atol=1e-6)
        np.testing.assert_allclose(c_orig[0].phi[p0], c_perm[0].phi, atol=1e-6)
        np.testing.assert_allclose(c_orig[1].psi[p1], c_perm[1].psi, atol=1e-6)

    def test_broad_patch_masked_on_bad_night_only_and_prevents_cross_layer_landmine(self):
        rng = np.random.default_rng(2026)
        L0 = _make_layer("2014", [56770.0 + i for i in range(6)], h=80, w=80, season_id=0)
        L1 = _make_layer("2015", [57135.0 + i for i in range(6)], h=80, w=80, season_id=1)
        L0.psi[:] = rng.normal(0.0, 1.0, size=L0.psi.shape).astype(np.float32)
        L1.psi[:] = rng.normal(0.0, 1.0, size=L1.psi.shape).astype(np.float32)

        # Broad 36x36 artifact on L1 night 5 only
        L1.psi[5, 20:56, 20:56] = 10.0

        yy, xx = np.mgrid[0:80, 0:80]
        # Moving bright point source in L0 crossing the L1 night-5 artifact region
        for k in range(6):
            r2 = (xx - (24 + 5 * k)) ** 2 + (yy - 38) ** 2
            L0.psi[k] += (15.0 * np.exp(-0.5 * r2)).astype(np.float32)

        # Isolated 50-sigma point source in L0 night 0 outside the broad patch
        r2_iso = (xx - 10) ** 2 + (yy - 10) ** 2
        L0.psi[0] += (50.0 * np.exp(-0.5 * r2_iso)).astype(np.float32)
        iso_orig = float(L0.psi[0, 10, 10])

        cleaned, stats = mask_static_residuals([L0, L1], z_thr=3.5, dilate_px=1, var_slack=1.8)
        self.assertGreater(stats["patch_masked_frac"], 0.0)
        self.assertIn("anchor_masked_frac", stats)
        self.assertIn("max_night_hi_frac", stats)
        self.assertLess(stats["max_night_hi_frac"], 0.03)

        # L1 night 5 is zeroed inside the broad patch; L1 nights 0..4 mostly survive
        self.assertTrue(np.all(cleaned[1].phi[5, 24:52, 24:52] == 0.0))
        self.assertGreater(float(np.mean(cleaned[1].phi[:5, 24:52, 24:52] > 0.0)), 0.99)

        # All 6 centers of the moving bright source in L0 survive
        for k in range(6):
            cx = 24 + 5 * k
            self.assertGreater(float(cleaned[0].phi[k, 38, cx]), 0.0)
            self.assertGreater(float(cleaned[0].psi[k, 38, cx]), 10.0)

        # Isolated 50-sigma point source outside the patch is untouched
        self.assertTrue(np.isclose(float(cleaned[0].psi[0, 10, 10]), iso_orig, atol=1e-5))

        # Night-permutation invariance in L1
        p1 = np.array([5, 2, 0, 4, 1, 3])
        L1p = SeasonLayer("2015", L1.mjd, L1.psi[p1], L1.phi[p1], 0.0, 0.0, 0.5, L1.season_ids)
        c_perm, _ = mask_static_residuals([L0, L1p], z_thr=3.5, dilate_px=1, var_slack=1.8)
        np.testing.assert_allclose(cleaned[0].psi, c_perm[0].psi, atol=1e-6)
        np.testing.assert_allclose(cleaned[0].phi, c_perm[0].phi, atol=1e-6)
        np.testing.assert_allclose(cleaned[1].psi[p1], c_perm[1].psi, atol=1e-6)
        np.testing.assert_allclose(cleaned[1].phi[p1], c_perm[1].phi, atol=1e-6)


class TestV17Kernel(unittest.TestCase):
    def _run_vet(self, L: SeasonLayer, raw_score: float, cfg: V17Config) -> dict:
        c = dict(score=raw_score, e0=0.0, n0=0.0, dist_au=500.0, ve=0.0, vn=0.0, n_seasons=3)
        dt = np.zeros(len(L.mjd), dtype=np.float32)
        pe = np.zeros(len(L.mjd), dtype=np.float32)
        pn = np.zeros(len(L.mjd), dtype=np.float32)
        out = refine_and_vet_v17([c], [L], dt, pe, pn, (-10.0, 10.0), (-10.0, 10.0), cfg, inv_min=1.0 / 2000.0)
        return out[0]

    def test_redescending_kills_single_outlier_and_keeps_steady_or_rotating_fake(self):
        # 20 nights across 4 seasons at center pixel (20, 20)
        mjds = [56900.0 + i for i in range(5)] + [57300.0 + i for i in range(5)] + [57700.0 + i for i in range(5)] + [58050.0 + i for i in range(5)]
        sids = [0] * 5 + [1] * 5 + [2] * 5 + [3] * 5
        L_out = SeasonLayer("all", np.array(mjds), np.zeros((20, 41, 41), np.float32), np.ones((20, 41, 41), np.float32), 0.0, 0.0, 0.5, np.array(sids, np.int32))
        # Noise track: 19 nights ~ +1.6 sigma, 1 night +7.0 sigma outlier (would be capped at +4.0)
        L_out.psi[:, 20, 20] = 1.6
        L_out.psi[10, 20, 20] = 7.0
        raw_out = float(np.clip(L_out.psi[:, 20, 20], -4, 4).sum() / np.sqrt(20.0))

        cfg = V17Config(use_redesc=True, bg_slack_base=0.5, bg_slack_slope=0.0, mad_slack=1.5)
        res_out = self._run_vet(L_out, raw_out, cfg)
        # Outlier should be heavily downweighted -> score drops well below raw_out
        self.assertLess(res_out["score"], raw_out - 0.5)

        # Steady/rotating faint fake: ~1.8 +/- 0.6 sigma per night
        L_fake = SeasonLayer("all", np.array(mjds), np.zeros((20, 41, 41), np.float32), np.ones((20, 41, 41), np.float32), 0.0, 0.0, 0.5, np.array(sids, np.int32))
        L_fake.psi[:, 20, 20] = 1.8 + 0.6 * np.sin(np.arange(20))
        raw_fake = float(np.clip(L_fake.psi[:, 20, 20], -4, 4).sum() / np.sqrt(20.0))
        res_fake = self._run_vet(L_fake, raw_fake, cfg)
        self.assertGreater(res_fake["score"], raw_fake - 0.15)

        # Bright steady fake: +5.0 sigma/night -> CAP=4.0 gives 4*sqrt(20)=17.89, redesc must preserve it
        L_bright = SeasonLayer("all", np.array(mjds), np.zeros((20, 41, 41), np.float32), np.ones((20, 41, 41), np.float32), 0.0, 0.0, 0.5, np.array(sids, np.int32))
        L_bright.psi[:, 20, 20] = 5.0
        res_bright = self._run_vet(L_bright, 4.0 * np.sqrt(20.0), cfg)
        self.assertGreater(res_bright["score"], 17.5)

    def test_signal_aware_bg_slack_penalizes_glow_not_bright_psf_wings(self):
        L = _make_layer("2016", [57680.0 + i for i in range(10)], h=41, w=41, season_id=2)
        # Set ring (r in 3.5..6.5" -> 7..13 px) to +0.55 sigma stacked -> ~0.174 per night
        yy, xx = np.mgrid[0:41, 0:41]
        r = np.hypot(xx - 20, yy - 20) * 0.5
        ring = (r >= 3.5) & (r <= 6.5)
        L.psi[:, ring] = 0.55 / np.sqrt(10.0)

        cfg = V17Config(use_redesc=False, bg_slack_base=0.25, bg_slack_slope=0.025, mad_slack=1.25)
        res_faint = self._run_vet(L, 8.3, cfg)
        self.assertAlmostEqual(res_faint["score"], 8.3 - (0.55 - 0.2575), places=2)

        res_bright = self._run_vet(L, 20.0, cfg)
        # At score=20, eff_bg = 0.25 + 0.025 * 12 = 0.55 -> zero penalty!
        self.assertAlmostEqual(res_bright["score"], 20.0, places=3)

    def test_mask_static_residuals_c_matches_python(self):
        from star_mask import _mask_static_residuals_py, mask_static_residuals

        rng = np.random.default_rng(12345)
        L1 = _make_layer("2015", [57300.0 + i for i in range(6)], h=120, w=130, season_id=1)
        L2 = SeasonLayer(
            "2016",
            np.array([57680.0 + i for i in range(8)], dtype=np.float64),
            rng.normal(0.0, 1.0, (8, 110, 120)).astype(np.float32),
            rng.uniform(0.5, 2.0, (8, 110, 120)).astype(np.float32),
            origin_e=2.5,
            origin_n=-3.0,
            pix=0.5,
            season_ids=np.full(8, 2, dtype=np.int32),
        )
        L1.psi[:] = rng.normal(0.0, 1.0, L1.psi.shape).astype(np.float32)
        L1.phi[:] = rng.uniform(0.5, 2.0, L1.phi.shape).astype(np.float32)
        # Inject static 3-night artifact, cross-layer artifact, NaNs, and high-variance pixel
        L1.psi[:3, 40, 45] = 4.5 * np.sqrt(L1.phi[:3, 40, 45])
        L2.psi[0, 30, 35] = 5.0 * np.sqrt(L2.phi[0, 30, 35])
        L1.psi[0, 10, 10] = np.nan
        L2.phi[2, 20, 25] = 0.0
        L2.psi[:, 50, 60] = 2.8 * np.sqrt(L2.phi[:, 50, 60])
        # Inject a 36x36 broad artifact patch on L1 night 4 so patch_masked_frac > 0 is tested
        L1.psi[4, 60:96, 60:96] = 9.0 * np.sqrt(L1.phi[4, 60:96, 60:96])

        for dil in (0, 1, 2):
            for vs in (None, 1.8):
                out_c, st_c = mask_static_residuals([L1, L2], z_thr=3.5, min_nights=2, z_thr_3=3.0, dilate_px=dil, var_slack=vs)
                out_p, st_p = _mask_static_residuals_py([L1, L2], z_thr=3.5, min_nights=2, z_thr_3=3.0, dilate_px=dil, var_slack=vs)
                self.assertGreater(st_c["patch_masked_frac"], 0.0)
                self.assertIn("anchor_masked_frac", st_c)
                self.assertIn("max_night_hi_frac", st_c)
                self.assertEqual(st_c, st_p, msg=f"dilate_px={dil}, var_slack={vs}")
                for a, b in zip(out_c, out_p, strict=True):
                    np.testing.assert_allclose(a.psi, b.psi, rtol=1e-6, atol=1e-6, equal_nan=True)
                    np.testing.assert_allclose(a.phi, b.phi, rtol=1e-6, atol=1e-6, equal_nan=True)

    def test_1s_wide_subpixel_extended_and_boundary_safety(self):
        from linker import _extract_1season_candidates

        mjds = [57680.0 + i for i in range(8)]
        h, w = 80, 80
        L = _make_layer("2016", mjds, h=h, w=w, season_id=2)
        # Inject a broad extended halo (35% ring > 20% cutoff) at (40, 40) AND an edge track at (3, 3)
        yy, xx = np.mgrid[0:h, 0:w]
        L.psi[:, 40, 40] = 3.5
        ring = (np.hypot(xx - 40, yy - 40) >= 6.0) & (np.hypot(xx - 40, yy - 40) <= 7.0)
        L.psi[:, ring] = 1.2
        # Edge spike right near boundary (3, 3) to verify subpixel/polish never throws
        L.psi[:, 3, 3] = 3.5

        best = np.full((h // 2, w // 2), -np.inf, dtype=np.float32)
        best[20, 20] = 9.0
        best[1, 1] = 8.5
        arg = np.zeros((h // 2, w // 2), dtype=np.int32)
        params = np.array([[1.0 / 500.0, 0.0, 0.0]], dtype=np.float64)
        models = np.zeros((1, 2, 8), dtype=np.float64)
        anchor_info = (best, arg, params, models, 0, 0, 2, 0.5 * w - 0.5, 0.5 * h - 0.5)

        cfg_wide = V17Config(use_1s_wide=True, dist_pen_1s_near=1.2)
        cands = _extract_1season_candidates(
            L, anchor_info, False, 57683.5, 0.0, 0.0, (-30.0, 30.0), (-30.0, 30.0), 180.0, cfg_wide, multi_layer=False,
        )
        # Extended(0.2) must reject the 34% halo and edge track must not crash
        self.assertEqual(cands, [])

    def test_dist_pen_1s_near_zero_beyond_250(self):
        from linker import _extract_1season_candidates

        mjds = [57680.0 + i for i in range(8)]
        h, w = 80, 80
        L = _make_layer("2016", mjds, h=h, w=w, season_id=2)
        L.psi[:, 40, 40] = 3.0
        L.psi[:, 20, 20] = 3.0
        best = np.full((h // 2, w // 2), -np.inf, dtype=np.float32)
        best[20, 20] = 8.4
        best[10, 10] = 8.4
        arg = np.zeros((h // 2, w // 2), dtype=np.int32)
        arg[10, 10] = 1
        params = np.array([[1.0 / 300.0, 0.0, 0.0], [1.0 / 180.0, 0.0, 0.0]], dtype=np.float64)
        models = np.zeros((2, 2, 8), dtype=np.float64)
        anchor_info = (best, arg, params, models, 0, 0, 2, 0.5 * w - 0.5, 0.5 * h - 0.5)

        c0 = _extract_1season_candidates(
            L, anchor_info, False, 57683.5, 0.0, 0.0, (-30.0, 30.0), (-30.0, 30.0), 180.0,
            V17Config(dist_pen_k=0.0, dist_pen_1s_near=0.0), multi_layer=False,
        )
        c1 = _extract_1season_candidates(
            L, anchor_info, False, 57683.5, 0.0, 0.0, (-30.0, 30.0), (-30.0, 30.0), 180.0,
            V17Config(dist_pen_k=0.0, dist_pen_1s_near=1.2), multi_layer=False,
        )
        s0 = {round(c["dist_au"]): c["score"] for c in c0}
        s1 = {round(c["dist_au"]): c["score"] for c in c1}
        self.assertAlmostEqual(s1[300], s0[300], places=6)
        self.assertLess(s1[180], s0[180] - 0.35)

    def test_the_floor_applies_after_the_distance_penalty(self):
        from linker import _extract_1season_candidates

        L = _make_layer("2016", [57680.0 + i for i in range(8)], h=80, w=80, season_id=2)
        L.psi[:, 40, 40] = 2.1
        best = np.full((40, 40), -np.inf, dtype=np.float32)
        best[20, 20] = 5.9
        info = (best, np.zeros((40, 40), np.int32), np.array([[1/150, 0., 0.]]), np.zeros((1, 2, 8)), 0, 0, 2, 39.5, 39.5)

        def scores(**settings):
            found = _extract_1season_candidates(L, info, False, 57683.5, 0., 0., (-30., 30.), (-30., 30.), 130.,
                                                V17Config(**settings), multi_layer=False)
            return [c["score"] for c in found]

        score, = scores()
        self.assertGreater(score, 5.5)
        self.assertEqual(scores(dist_pen_1s_near=1.2), [])
        self.assertEqual(len(scores(dist_pen_1s_near=1.2, floor_1s=5.)), 1)
        self.assertEqual(scores(floor_1s=score+.1), [])

    def test_calibrate_1s_branch_from_controls(self):
        from linker import apply_1s_shift, calibrate_1s_branch_from_controls

        # 1-season-only controls -> delta_1s == 0.0
        ctrl_1s = [[{"branch": "1s", "score": 7.5 + 0.1 * i, "score_1s": 7.5 + 0.1 * i}] for i in range(10)]
        self.assertEqual(calibrate_1s_branch_from_controls(ctrl_1s, 1.0, 5.0), 0.0)

        # Multi-season controls: ms tail around 8.5, 1s tail around 7.3 -> delta ~ 1.2
        ctrl_ms = [
            [
                {"branch": "1s", "score": 7.6, "score_1s": 7.3 - 0.05 * i},
                {"branch": "3s+", "score": 8.5 - 0.05 * i},
            ]
            for i in range(20)
        ]
        delta = calibrate_1s_branch_from_controls(ctrl_ms, 1.0, 5.0, far_1s_frac=0.30)
        self.assertGreater(delta, 0.8)
        self.assertLess(delta, 1.6)
        shifted = apply_1s_shift([{"branch": "1s", "score": 7.6, "score_1s": 7.3}, {"branch": "3s+", "score": 8.0}], delta)
        self.assertAlmostEqual(shifted[0]["score"], 7.3 + delta, places=6)

    def test_duplicate_layer_mjd_raises(self):
        from linker import search_v17

        L = _make_layer("2015", [57300.0 + i for i in range(6)], h=41, w=41, season_id=1)
        with self.assertRaises(ValueError):
            search_v17([L, L])

    def test_star_library_cache_roundtrip(self):
        import tempfile
        from pathlib import Path
        from common.psf_stamps import StarLibrary, StarStamp, load_star_library, save_star_library

        with tempfile.TemporaryDirectory() as tmp:
            p1 = Path(tmp) / "pop.npz"
            st = np.ones((7, 7), dtype=np.float64) / 49.0
            lib1 = StarLibrary(
                stars=[StarStamp(100.5, 200.25, 0.1, -0.2, 3.1, 0.05, st)],
                fwhm_px=3.0, radius=3, sigma_sky=12.5, used_fallback=False,
            )
            save_star_library(p1, lib1)
            got1 = load_star_library(p1)
            self.assertEqual(len(got1.stars), 1)
            self.assertEqual(got1.fwhm_px, 3.0)
            self.assertEqual(got1.radius, 3)
            self.assertEqual(got1.sigma_sky, 12.5)
            self.assertFalse(got1.used_fallback)
            np.testing.assert_array_equal(got1.stars[0].stamp, st)

            p2 = Path(tmp) / "empty.npz"
            lib2 = StarLibrary(stars=[], fwhm_px=2.8, radius=3, sigma_sky=9.0, used_fallback=True)
            save_star_library(p2, lib2)
            got2 = load_star_library(p2)
            self.assertEqual(got2.stars, [])
            self.assertTrue(got2.used_fallback)


class TestV17Fast(unittest.TestCase):
    def test_bound_requires_fixed_full_area_and_finite_rank(self):
        from search_tile import can_stop

        # At area .6, three peaks above the real score are allowed.
        self.assertIsNone(can_stop(7., [8., 8., 8., np.nan, np.inf], .6))
        self.assertIsNone(can_stop(7.000002, [8., 8., 8., 7.], .6))
        self.assertEqual(can_stop(7.000001, [8., 8., 8., 7.], .6), 7.000001)
        self.assertIsNone(can_stop(5., [], .01))
        self.assertEqual(can_stop(7., [7.], .01), 7.000001)

    def test_indexed_schedule_and_results(self):
        from unittest.mock import patch
        import search_tile as night

        layers = [_make_layer("2016", [1., 2.])]
        perms = [[[1, 0]] for _ in range(night.t5.SHUFFLES)]
        for best, expected in [(7., 5), (7.000002, 31)]:
            def search(maps, cfg, anti=False, order=None, batch=None):
                self.assertIs(maps, layers)
                self.assertFalse(cfg.static_mask)
                if not anti and order is None:
                    return [{"score": best}]
                return [{"score": 7.}]

            with patch.object(night, "_covered_fraction", return_value=1.), patch.object(
                night, "_run_v17", side_effect=search
            ) as run:
                real, cutoff, info = night.fast_search({}, layers, perms)
            self.assertEqual(run.call_count, 1 + expected)
            self.assertEqual(info["controls_run"], expected)
            self.assertEqual(info["early_stopped"], expected < 31)
            self.assertTrue(run.call_args_list[1].kwargs["anti"])
            for i, call in enumerate(run.call_args_list[2:]):
                self.assertIs(call.kwargs["order"], perms[i])
            if expected == 31:
                self.assertEqual(cutoff, 7.000001)
                self.assertGreater(real[0]["score"], cutoff)
                self.assertIsNone(info["cutoff_lower_bound"])
            else:
                self.assertIsNone(cutoff)
                self.assertIsNone(info["controls_above"])
                self.assertGreaterEqual(info["cutoff_lower_bound"], best)

    def test_batch_reuses_only_the_current_tiles_buffers(self):
        from dataclasses import replace
        from linker import ControlBatch, shuffle_nights

        first = _make_layer("2016", [1., 2., 3.])
        first.psi[:] = np.arange(3)[:, None, None]
        first.phi[:] = first.psi + 10
        layers = [first, _make_layer("15_17", [4., 5.])]
        with ControlBatch(layers) as batch:
            batch.check(layers)
            with self.assertRaises(ValueError):
                batch.check([replace(first, psi=first.psi.copy()), layers[1]])
            with self.assertRaises(ValueError):
                shuffle_nights(layers, [[0, 1, 3], [0, 1]], batch)
            for order in ([[1, 2, 0], [1, 0]], [[2, 0, 1], [0, 1]]):
                shuffled, index = shuffle_nights(layers, order, batch)
                expected, indices = shuffle_nights(layers, order)
                np.testing.assert_array_equal(shuffled.psi.copy(), expected.psi)
                np.testing.assert_array_equal(shuffled.phi.copy(), expected.phi)
                np.testing.assert_array_equal(index, indices)
                # Nothing copied up front: Metal reads the source maps through the order.
                self.assertIs(shuffled.psi.source, first.psi)
                self.assertIs(shuffled.phi.source, first.phi)
                with self.assertRaises(TypeError):
                    np.asarray(shuffled.psi)
            serial = batch.serial
            self.assertGreater(serial, 0)
        self.assertEqual(batch.serial, 0)
        with ControlBatch(layers) as other:
            self.assertNotEqual(other.serial, serial)
        with self.assertRaises(ValueError):
            batch.check(layers)

    def test_linker_rebuilds_after_tile_change_or_error(self):
        from unittest.mock import patch
        import linker_gpu

        zero = np.zeros(1, dtype=np.float32)
        maps = [np.ones((1, 4, 4), dtype=np.float32)]

        def link(token):
            linker_gpu.link_seeds_gpu(
                zero, zero, zero, zero, np.array([1., 0.]), np.array([0., 1.]),
                1., 1., 0.0005, 0.005, zero, zero, zero, zero, zero, zero,
                maps, maps, zero, zero, np.ones(1), pyramid_token=token,
            )

        a, b = object(), object()
        with patch.object(linker_gpu, "_load_metal") as load, patch.object(linker_gpu, "_pyramid_owner", None):
            calls = load.return_value.v17_link_seeds_4stage
            calls.side_effect = [0, 0, 0, 4, 0, 0, 0]
            link(a)
            link(a)
            link(b)
            with self.assertRaisesRegex(RuntimeError, "failed with code 4"):
                link(b)
            link(b)
            link(None)
            link(b)
            self.assertEqual([call.args[-2] for call in calls.call_args_list], [0, 1, 0, 1, 0, 0, 0])

    def test_prefix_bound_never_excludes_a_detection(self):
        from search_tile import can_stop, far_threshold, OP_FAR

        rng = np.random.default_rng(1729)
        for _ in range(1000):
            scores = rng.normal(7., .3, 64).round(3).tolist()
            area = float(rng.uniform(.01, .87))
            final = far_threshold(scores, area, OP_FAR)[0]
            prefix = scores[:rng.integers(0, 65)]
            for best in (7., final, np.nextafter(final, np.inf)):
                bound = can_stop(best, prefix, area)
                if bound is not None:
                    self.assertLessEqual(best, bound)
                    self.assertLessEqual(bound, final)


if __name__ == "__main__":
    unittest.main()
