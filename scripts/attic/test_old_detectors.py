"""Tests of the tier 3, v12 and v14 experiments, split from test_bench.py when their code was archived."""

from __future__ import annotations

import json
import sys
import tempfile
import unittest
from pathlib import Path

import numpy as np
from astropy.io import fits
sys.path.insert(0, str(next(p for p in Path(__file__).resolve().parents if p.name == "scripts")))
import codepaths  # noqa: E402

REPO_ROOT = Path(__file__).resolve().parents[2]
codepaths.add()

from common.psf_stamps import SIG2FWHM
from decam_multi_season.tier3 import compare_tier3, roc_auc, score_v10
from decam_multi_season.v12_native import COLOR_TEMPLATES, _combine_color_template, _matched_filter_exposure


class TestTier3(unittest.TestCase):
    def test_score_v10_clean_broad_and_spike(self):
        n, h, w = 8, 41, 41
        phi = np.ones((n, h, w), dtype=np.float32)
        xy = np.vstack([np.full(n, 20), np.full(n, 20)])

        # 1. Clean consistent point source
        psi_clean = np.zeros((n, h, w), dtype=np.float32)
        psi_clean[:, 20, 20] = 3.0
        r_clean = score_v10(psi_clean, phi, xy, pix=0.5)
        self.assertTrue(r_clean["passed"])
        self.assertFalse(r_clean["extended"])
        self.assertTrue(r_clean["consistent"])
        self.assertAlmostEqual(r_clean["score"], 3.0 * np.sqrt(n), places=3)

        # 2. Broad halo (ring has 50% of core -> rejected as extended)
        psi_broad = np.full((n, h, w), 1.5, dtype=np.float32)
        psi_broad[:, 20, 20] = 3.0
        r_broad = score_v10(psi_broad, phi, xy, pix=0.5)
        self.assertTrue(r_broad["extended"])
        self.assertFalse(r_broad["passed"])

        # 3. Single-night cosmic ray spike (fails flux consistency chisq)
        psi_spike = np.zeros((n, h, w), dtype=np.float32)
        psi_spike[0, 20, 20] = 25.0
        r_spike = score_v10(psi_spike, phi, xy, pix=0.5)
        self.assertFalse(r_spike["consistent"])
        self.assertFalse(r_spike["passed"])

    def test_real_kbo_2012_vv113_and_auc(self):
        # 2013 VV71 passes all V10 filters at >9 sigma; 2012 VV113 scores >11 sigma
        for stem, expect_passed, min_score in [("2013_VV71", True, 9.0), ("2012_VV113", None, 10.5)]:
            npz_path = REPO_ROOT / "data" / "decam_single_season" / "validation_s1" / "stamps" / f"{stem}.npz"
            with np.load(npz_path) as z:
                psi, phi, pix = z["psi"], z["phi"], float(z["pix"])
            c = int(round((psi.shape[1] - 1) / 2.0))
            xy = np.vstack([np.full(psi.shape[0], c), np.full(psi.shape[0], c)])
            res = score_v10(psi, phi, xy, pix)
            self.assertGreater(res["score"], min_score)
            if expect_passed is not None:
                self.assertEqual(res["passed"], expect_passed)

        self.assertAlmostEqual(roc_auc([9.0, 8.0], [5.0, 6.0]), 1.0)
        self.assertAlmostEqual(roc_auc([5.0, 6.0], [9.0, 8.0]), 0.0)
        self.assertAlmostEqual(roc_auc([8.0, 5.0], [6.0, 7.0]), 0.5)

        with tempfile.TemporaryDirectory() as tmp:
            pa, pb = Path(tmp) / "a.json", Path(tmp) / "b.json"
            base = dict(
                summary=dict(
                    scorer="v10",
                    auc=dict(kbo_5n_vs_overnight=0.6, kbo_5n_vs_s2_artifacts=0.95, kbo_5n_vs_offtrack=0.99),
                    leakage_at_90pct_5n_kbo=dict(
                        overnight_priority=dict(rate=0.8),
                        s2_artifacts=dict(rate=0.0),
                    ),
                )
            )
            pa.write_text(json.dumps(base))
            base["summary"]["scorer"] = "trial"
            base["summary"]["auc"]["kbo_5n_vs_overnight"] = 0.85
            pb.write_text(json.dumps(base))
            md = compare_tier3(pa, pb)
            self.assertIn("+0.2500", md)


class TestV12(unittest.TestCase):
    def test_v12_native_sharper_psf_and_color_bank(self):
        rng = np.random.default_rng(123)
        h, w = 80, 80
        yy, xx = np.mgrid[0:h, 0:w]
        # Sharp 1.0" point source vs blurred 1.6" point source in identical sky noise
        sig_sharp = 1.0 / SIG2FWHM / 0.5
        sig_blur = 1.6 / SIG2FWHM / 0.5
        noise = rng.normal(0.0, 1.0, size=(h, w)).astype(np.float32)
        p_s = np.exp(-0.5 * ((xx - 40) ** 2 + (yy - 40) ** 2) / (sig_sharp**2))
        p_s /= p_s.sum()
        p_b = np.exp(-0.5 * ((xx - 40) ** 2 + (yy - 40) ** 2) / (sig_blur**2))
        p_b /= p_b.sum()
        psi_s, phi_s = _matched_filter_exposure(noise + 40.0 * p_s, 1.0, 1.0)
        psi_b, phi_b = _matched_filter_exposure(noise + 40.0 * p_b, 1.0, 1.6)
        snr_s = float(psi_s[40, 40] / np.sqrt(phi_s[40, 40]))
        snr_b = float(psi_b[40, 40] / np.sqrt(phi_b[40, 40]))
        self.assertGreater(snr_s, 1.25 * snr_b)

        # Color bank boosts a red source (r=1, i=1.6, z=2.2) over flat gray weights
        phi_b_map = {b: np.ones((5, 20, 20), dtype=np.float32) for b in ("r", "i", "z")}
        psi_b_map = {
            "r": np.full((5, 20, 20), 1.0, dtype=np.float32),
            "i": np.full((5, 20, 20), 1.6, dtype=np.float32),
            "z": np.full((5, 20, 20), 2.2, dtype=np.float32),
        }
        # Zero out noise background so empirical renorm is 1.0 (use unit noise + signal at center)
        for b, amp in [("r", 1.0), ("i", 1.6), ("z", 2.2)]:
            arr = rng.normal(0.0, 1.0, size=(5, 20, 20)).astype(np.float32)
            arr[:, 10, 10] += 3.0 * amp
            psi_b_map[b] = arr
        p_gray, f_gray = _combine_color_template(psi_b_map, phi_b_map, {"r": 1.0, "i": 1.0, "z": 1.0})
        p_red, f_red = _combine_color_template(psi_b_map, phi_b_map, COLOR_TEMPLATES["c1_red"])
        snr_gray = float(p_gray[:, 10, 10].sum() / np.sqrt(f_gray[:, 10, 10].sum()))
        snr_red = float(p_red[:, 10, 10].sum() / np.sqrt(f_red[:, 10, 10].sum()))
        self.assertGreater(snr_red, snr_gray)


class TestV14(unittest.TestCase):
    def test_klip_paco_zero_self_subtraction_and_static_suppression(self):
        from decam_multi_season.v14_klip_paco import whiten_klip_paco

        rng = np.random.default_rng(7)
        n, h, w = 8, 40, 40
        phi = np.ones((n, h, w), dtype=np.float32)
        psi = rng.normal(0.0, 1.0, size=(n, h, w)).astype(np.float32)
        # Static star residual at (10, 10) on all 8 nights
        psi[:, 10, 10] += 6.0
        # Moving TNO on night 3 ONLY at (25, 25)
        psi[3, 25, 25] += 5.0

        pw, fw = whiten_klip_paco(psi, phi)
        snr_static = float(pw[:, 10, 10].mean() / np.sqrt(max(float(fw[:, 10, 10].mean()), 1e-12)))
        snr_moving = float(pw[3, 25, 25] / np.sqrt(max(float(fw[3, 25, 25]), 1e-12)))
        self.assertLess(abs(snr_static), 1.5)
        self.assertGreater(snr_moving, 3.5)

    def test_loo_median_matches_nanmedian_with_gaps_and_ties(self):
        from decam_multi_season.v14_klip_paco import loo_median

        rng = np.random.default_rng(3)
        for n in (5, 8, 11):
            z = rng.normal(size=(n, 60, 60)).astype(np.float32)
            z[:, :20] = np.round(z[:, :20])  # ties
            valid = rng.random(z.shape) > 0.3
            fill = np.where(valid, z, np.float32(np.inf))
            z_sorted = np.sort(fill, axis=0)
            for t in range(n):
                count = valid.sum(axis=0) - valid[t]
                ok = count >= 3
                want = np.nanmedian(np.where(valid, z, np.nan)[np.arange(n) != t][:, ok], axis=0)
                np.testing.assert_array_equal(loo_median(z_sorted, fill[t], count)[ok], want)

    def test_tiny_mlp_convergence(self):
        from decam_multi_season.v14_learned_llr import TinyMLP

        rng = np.random.default_rng(11)
        X_pos = rng.normal(1.5, 0.5, size=(100, 9))
        X_neg = rng.normal(-1.5, 0.5, size=(100, 9))
        X = np.vstack([X_pos, X_neg])
        y = np.concatenate([np.ones(100), np.zeros(100)])
        m = TinyMLP().fit(X, y)
        self.assertGreater(float(m.predict_proba(X_pos).mean()), 0.9)
        self.assertLess(float(m.predict_proba(X_neg).mean()), 0.1)


if __name__ == "__main__":
    unittest.main()
