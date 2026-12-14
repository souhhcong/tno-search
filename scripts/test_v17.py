"""Unit tests for v17 static-residual masking, redescending scoring, and annulus vetting."""

from __future__ import annotations

import sys
import unittest
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))

from bench.v13_multiseason import SeasonLayer
from bench.v17_clean import mask_static_residuals
from bench.v17_search import V17Config, refine_and_vet_v17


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
        from bench.v17_clean import _mask_static_residuals_py, mask_static_residuals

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

        for vs in (None, 1.8):
            out_c, st_c = mask_static_residuals([L1, L2], z_thr=3.5, min_nights=2, z_thr_3=3.0, dilate_px=0, var_slack=vs)
            out_p, st_p = _mask_static_residuals_py([L1, L2], z_thr=3.5, min_nights=2, z_thr_3=3.0, dilate_px=0, var_slack=vs)
            self.assertEqual(st_c, st_p)
            for a, b in zip(out_c, out_p, strict=True):
                np.testing.assert_allclose(a.psi, b.psi, rtol=1e-6, atol=1e-6, equal_nan=True)
                np.testing.assert_allclose(a.phi, b.phi, rtol=1e-6, atol=1e-6, equal_nan=True)


if __name__ == "__main__":
    unittest.main()
