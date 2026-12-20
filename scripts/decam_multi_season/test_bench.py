"""Unit tests for the Tier 1 + Tier 2 offline benchmark harness (scripts/bench)."""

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

from decam_multi_season.controls import make_derangements
from decam_multi_season.fields import get_field
from decam_multi_season.metrics import compare_reports, far_threshold, fit_m50, pool_reports
from common.orbits import (
    band_mean_mag,
    draw_population,
    integrate_keplerian,
    observer_ephemeris,
    sun_posvel,
)
from common.psf_stamps import SIG2FWHM, extract_star_library, render_star_stamp
from decam_multi_season.tier3 import compare_tier3, roc_auc, score_v10
from decam_multi_season.v11_algos import (
    _run_scan_dist,
    _run_scan_llr,
    distance_bonus,
    morphology_check,
    per_night_llr,
    prepare_llr_maps,
    profiled_mixture_llr,
    scalar_distance_bonus,
)
from decam_multi_season.v12_native import COLOR_TEMPLATES, _combine_color_template, _matched_filter_exposure
from decam_multi_season.v13_multiseason import inject_5season_fakes, load_5season_e1, search_5season_v13


class TestFields(unittest.TestCase):
    def test_e2_is_reserved(self):
        with self.assertRaises(ValueError):
            get_field("e2")
        with self.assertRaises(ValueError):
            get_field("E2")

    def test_s1_lookup(self):
        cfg = get_field("s1", verify_files=True)
        self.assertEqual(cfg.name, "s1")
        self.assertTrue((cfg.raw_dir / "plan.json").is_file())


class TestOrbits(unittest.TestCase):
    def test_keplerian_matches_motion_orbits(self):
        sys.path.insert(0, str(REPO_ROOT / "scripts" / "decam_single_season" / "overnight"))
        import motion_orbits

        ref = 57706.0
        mjds = np.array([57685.0, 57695.0, 57706.0, 57718.0, 57730.0])
        obs_xyz, sun_xyz = observer_ephemeris(mjds)
        sun_ref, sun_vref = sun_posvel(ref)

        rng = np.random.default_rng(12345)
        _d, r0, v0 = motion_orbits.draw(rng, (42.82, 0.0), ref)
        ra1, dec1 = integrate_keplerian(r0, v0, ref, mjds, obs_xyz, sun_xyz, sun_ref, sun_vref)
        dirs2 = motion_orbits.truth(r0, v0, ref, mjds)
        ra2 = np.degrees(np.arctan2(dirs2[:, 1], dirs2[:, 0])) % 360.0
        dec2 = np.degrees(np.arcsin(dirs2[:, 2]))

        dra = ((ra1 - ra2 + 180.0) % 360.0 - 180.0) * np.cos(np.radians(dec2)) * 3600.0
        ddec = (dec1 - dec2) * 3600.0
        max_err = float(np.max(np.hypot(dra, ddec)))
        self.assertLess(max_err, 1e-4)

    def test_population_bounds_colors_and_rotation(self):
        mjds = np.linspace(57680.0, 57732.0, 12)
        keys = [f"exp_{i}" for i in range(len(mjds))]
        bands = ["r", "i", "z"] * 4
        t1 = draw_population(20, 42.82, 0.0, 57706.0, keys, mjds, bands, seed=99)
        t2 = draw_population(20, 42.82, 0.0, 57706.0, keys, mjds, bands, seed=99)
        self.assertEqual(t1, t2)
        for f in t1["fakes"]:
            self.assertLess(f["v_helio_frac_esc"], 1.0)
            self.assertGreaterEqual(f["dist_au"], 250.0)
            self.assertLessEqual(f["dist_au"], 2000.0)
            mr = band_mean_mag(f["mag_r"], f["color_ri"], f["color_iz"], "r")
            mi = band_mean_mag(f["mag_r"], f["color_ri"], f["color_iz"], "i")
            mz = band_mean_mag(f["mag_r"], f["color_ri"], f["color_iz"], "z")
            self.assertLess(mz, mi)
            self.assertLess(mi, mr)
            for k, b in zip(keys, bands):
                m_inst = f["exposures"][k][2]
                m_mean = band_mean_mag(f["mag_r"], f["color_ri"], f["color_iz"], b)
                self.assertLessEqual(abs(m_inst - m_mean), 0.5 * f["rot_amp"] + 1e-9)


class TestPsfStamps(unittest.TestCase):
    def _gaussian(self, shape, x0, y0, flux, fwhm):
        yy, xx = np.mgrid[0 : shape[0], 0 : shape[1]]
        sig = fwhm / SIG2FWHM
        g = np.exp(-0.5 * ((xx - x0) ** 2 + (yy - y0) ** 2) / (sig * sig))
        return flux * g / g.sum()

    def test_synthetic_ccd_selection_and_photometry(self):
        rng = np.random.default_rng(7)
        shape = (300, 300)
        fwhm = 4.2
        img = rng.normal(0.0, 2.0, size=shape).astype(np.float32)

        # 12 clean isolated unsaturated stars
        clean_coords = [(50 + 50 * i, 50 + 60 * j) for i in range(4) for j in range(3)]
        for x, y in clean_coords:
            img += self._gaussian(shape, x + 0.23, y - 0.17, 5000.0, fwhm)

        # Bad objects that MUST be rejected:
        # 1. Saturated star
        img += self._gaussian(shape, 125.0, 250.0, 500000.0, fwhm)
        # 2. Extended galaxy (2.5x FWHM)
        img += self._gaussian(shape, 175.0, 250.0, 15000.0, 2.5 * fwhm)
        # 3. Single-pixel cosmic ray
        img[250, 225] += 2000.0
        # 4. Star with masked NaN pixel nearby
        img += self._gaussian(shape, 75.0, 250.0, 5000.0, fwhm)
        img[252, 77] = np.nan

        lib = extract_star_library(img, fwhm, saturate_sub=40000.0, radius=15, max_stars=30)
        self.assertFalse(lib.used_fallback)
        self.assertGreaterEqual(len(lib.stars), 10)
        for s in lib.stars:
            # None of the bad objects at y=250 should be selected
            self.assertLess(s.y_ccd, 220.0)
            self.assertAlmostEqual(float(s.stamp.sum()), 1.0, places=3)

        # Test injection flux conservation, subpixel centroid accuracy, and NaN safety
        blank = np.zeros((100, 100), dtype=np.float32)
        blank[52, 52] = np.nan
        ok = render_star_stamp(blank, 50.35, 49.70, 1000.0, lib, rng=None)
        self.assertTrue(ok)
        self.assertTrue(np.isnan(blank[52, 52]))
        self.assertEqual(int(np.isnan(blank).sum()), 1)

        # Clean blank without NaN for exact flux + centroid test
        clean_blank = np.zeros((100, 100), dtype=np.float64)
        render_star_stamp(clean_blank, 50.35, 49.70, 1000.0, lib, rng=None)
        self.assertAlmostEqual(float(clean_blank.sum()), 1000.0, delta=2.0)
        yy, xx = np.mgrid[0:100, 0:100]
        ap = np.hypot(xx - 50.35, yy - 49.70) <= 6.0
        cx = float((xx[ap] * clean_blank[ap]).sum() / clean_blank[ap].sum())
        cy = float((yy[ap] * clean_blank[ap]).sum() / clean_blank[ap].sum())
        self.assertLess(np.hypot(cx - 50.35, cy - 49.70), 0.12)

        # Unbiased Poisson photon noise check
        totals = []
        prng = np.random.default_rng(42)
        for _ in range(50):
            b = np.zeros((60, 60), dtype=np.float64)
            render_star_stamp(b, 30.2, 30.4, 200.0, lib, rng=prng, gain_e_per_adu=4.0, flux_scale_to_adu=1.0)
            totals.append(float(b.sum()))
        self.assertAlmostEqual(float(np.mean(totals)), 200.0, delta=6.0)

    def test_real_cached_decam_ccd(self):
        raw = REPO_ROOT / "data" / "decam_single_season" / "s1_blind" / "raw"
        img_path = sorted(raw.glob("*_img.fits"))[0]
        dq_path = Path(str(img_path).replace("_img.fits", "_dqm.fits"))
        with fits.open(img_path) as f:
            h = f[1].header
            data = f[1].data.astype(np.float32)
        with fits.open(dq_path) as g:
            data[g[1].data != 0] = np.nan
        sky = float(np.nanmedian(data))
        data -= sky
        fwhm_px = float(h["FWHM"])
        sat_sub = float(h.get("SATURATE") or 40000.0) - sky
        lib = extract_star_library(data, fwhm_px, sat_sub)
        self.assertFalse(lib.used_fallback)
        self.assertGreaterEqual(len(lib.stars), 10)
        fwhm_med = float(np.median([s.fwhm_meas for s in lib.stars]))
        self.assertGreater(fwhm_med, 0.70 * fwhm_px)
        self.assertLess(fwhm_med, 1.30 * fwhm_px)


    def test_mask_codes_are_read_only_where_the_image_is_masked(self):
        from astropy.io import fits

        from common.psf_stamps import extract_dq_flags

        rng = np.random.default_rng(3)
        dq = np.where(rng.random((60, 40)) < 0.3, rng.integers(1, 200, (60, 40)), 0).astype(np.int32)
        image = np.where(dq != 0, np.nan, 1.0)
        xs, ys = rng.uniform(-5, 45, 300), rng.uniform(-5, 65, 300)
        xs[0] = np.nan
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "mask.fits"
            fits.HDUList([fits.PrimaryHDU(), fits.CompImageHDU(dq)]).writeto(path)
            want = extract_dq_flags(path, xs, ys)
            self.assertEqual(extract_dq_flags(path, xs, ys, image), want)
        self.assertTrue(0 < sum(v > 0 for v in want.values()) < len(want))


class TestControlsAndMetrics(unittest.TestCase):
    def test_anti_parallax_reflection(self):
        sys.path.insert(0, str(REPO_ROOT / "scripts" / "common" / "v9" / "code"))
        import s2_common

        ref = 57706.0
        mjds = np.array([57685.0, 57706.0, 57727.0])
        real = s2_common.offsets(mjds, ref, 1.0 / 300.0, (0.0, 0.0), 42.82, 0.0)

        orig = s2_common.earth_xyz
        e_ref = orig(ref)[0]
        try:
            s2_common.earth_xyz = lambda m: 2.0 * e_ref - orig(m)
            anti = s2_common.offsets(mjds, ref, 1.0 / 300.0, (0.0, 0.0), 42.82, 0.0)
        finally:
            s2_common.earth_xyz = orig

        np.testing.assert_allclose(anti[1], [0.0, 0.0], atol=1e-9)
        # Radial Earth-motion term in gnomonic denominator differs by ~dE_r / d (~0.1% at 300 AU).
        np.testing.assert_allclose(anti, -real, rtol=2e-3, atol=1e-6)

    def test_make_derangements(self):
        mjd = np.linspace(57680.0, 57732.0, 9)
        perms = make_derangements(mjd, 4, seed=123)
        self.assertEqual(len(perms), 4)
        self.assertEqual(len({tuple(p) for p in perms}), 4)
        for p in perms:
            self.assertFalse(any(p[i] == i for i in range(len(mjd))))
            self.assertLess(abs(float(np.corrcoef(mjd, mjd[p])[0, 1])), 0.35)

    def test_far_threshold_m50_and_compare(self):
        thr0, far0, n0 = far_threshold([5.5, 6.2, 6.8], 0.1, 0.0)
        self.assertGreater(thr0, 6.8)
        self.assertEqual(far0, 0.0)
        self.assertEqual(n0, 0)

        thr10, far10, n10 = far_threshold([5.5, 6.2, 6.8], 0.1, 10.0)
        self.assertEqual(n10, 1)
        self.assertAlmostEqual(far10, 10.0)
        self.assertEqual(far_threshold([], 0.5, 5.0)[0], 5.0)
        self.assertEqual(far_threshold([], 0.5, 5.0, floor=6.0)[0], 6.0)

        mags = np.linspace(22.5, 26.0, 70)
        hits = (mags < 24.3).astype(float)
        m50 = fit_m50(mags, hits)
        self.assertIsNotNone(m50)
        self.assertAlmostEqual(m50, 24.3, delta=0.15)

        dummy = dict(
            run_name="a",
            controls=dict(pooled_ctrl_max=6.8),
            timings=dict(total=10.0),
            operating_points=dict(
                zero_ctrl=dict(
                    m50=24.2,
                    overall=dict(recall=0.5),
                    track=dict(recall=0.48),
                    by_dist={"800-2000": dict(recall=0.4)},
                    by_color={"red (r-i>=0.4)": dict(recall=0.55)},
                    by_rotation={"variable (amp>=0.2)": dict(recall=0.45)},
                    clean_above=0,
                )
            ),
        )
        with tempfile.TemporaryDirectory() as tmp:
            pa = Path(tmp) / "a.json"
            pb = Path(tmp) / "b.json"
            pa.write_text(json.dumps(dummy))
            dummy["run_name"] = "b"
            dummy["operating_points"]["zero_ctrl"]["m50"] = 24.6
            pb.write_text(json.dumps(dummy))
            md = compare_reports(pa, pb)
            self.assertIn("+0.400", md)

    def test_pool_reports(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            reps = []
            for idx, field in enumerate(("s1", "x1")):
                bdir = root / field
                rdir = bdir / "runs" / "base"
                rdir.mkdir(parents=True)
                (bdir / "psf_summary.json").write_text(json.dumps({"fallbacks": 0}))
                clean_p = rdir / "clean.json"
                anti_p = rdir / "anti.json"
                shuf_p = rdir / "shuf.json"
                clean_p.write_text(json.dumps({"metric": "score", "candidates": [{"score": 6.0}]}))
                anti_p.write_text(json.dumps({"metric": "score", "candidates": [{"score": 6.5 + idx * 0.5}]}))
                shuf_p.write_text(json.dumps({"metric": "score", "candidates": [{"score": 6.2}]}))
                (rdir / "run_meta.json").write_text(
                    json.dumps(
                        dict(
                            bench_dir=str(bdir),
                            clean_candidates=str(clean_p),
                            anti_parallax_candidates=str(anti_p),
                            shuffle_candidates=[str(shuf_p)],
                        )
                    )
                )
                fakes = [
                    dict(
                        id=0, mag_r=23.0, dist_au=300.0, color_ri=0.5, rot_amp=0.1,
                        nights_on_ccd=8, nights_unmasked=8, best_score=9.0, best_track_score=9.0,
                        hit_legacy_neg=True, track_legacy_neg=True,
                    ),
                    dict(
                        id=1, mag_r=25.2, dist_au=1200.0, color_ri=0.2, rot_amp=0.3,
                        nights_on_ccd=8, nights_unmasked=8, best_score=6.0, best_track_score=6.0,
                        hit_legacy_neg=False, track_legacy_neg=False,
                    ),
                ]
                rep_p = rdir / "report.json"
                rep_p.write_text(
                    json.dumps(
                        dict(
                            field=field,
                            n_fakes=2,
                            box_area_deg2=0.025,
                            ctrl_area_deg2=0.05,
                            timings=dict(total=10.0),
                            controls=dict(legacy_neg_max=6.1, anti_parallax_max=6.5 + idx * 0.5, shuffle_max=6.2),
                            operating_points=dict(
                                zero_ctrl=dict(threshold=6.6 + idx * 0.5, m50=24.1, overall=dict(recall=0.5), clean_above=0),
                                legacy_neg=dict(ctrl_fp=0, clean_above=0),
                            ),
                            fakes=fakes,
                        )
                    )
                )
                reps.append(rep_p)
            out = root / "pooled"
            pooled = pool_reports(reps, out, title="test_pool")
            self.assertEqual(pooled["n_fakes"], 4)
            self.assertAlmostEqual(pooled["total_ctrl_area_deg2"], 0.1, places=4)
            self.assertGreaterEqual(pooled["operating_points"]["zero_ctrl"]["threshold"], 7.0)
            self.assertTrue((out / "POOLED_REPORT.md").is_file())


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


class TestV11Algos(unittest.TestCase):
    def test_redescending_per_night_and_profiled_llr(self):
        # At mu=2.2, a 2.5 sigma signal gets strong credit; a 12 sigma glitch redescends near 0
        llr_sig, w_sig = per_night_llr(np.array([2.5]), 2.2)
        llr_gl, w_gl = per_night_llr(np.array([12.0]), 2.2)
        self.assertGreater(float(llr_sig[0]), 2.5)
        self.assertLess(float(llr_gl[0]), 0.2)
        self.assertGreater(float(w_sig[0]), 0.9)
        self.assertLess(float(w_gl[0]), 0.05)

        # Clean constant-flux 8-night track
        fs = np.ones(8)
        ps_clean = np.full(8, 2.5)
        r_clean = profiled_mixture_llr(ps_clean, fs)
        self.assertAlmostEqual(r_clean["score"], 2.5 * np.sqrt(8), delta=0.6)

        # Single-night +12 sigma glitch + 7 zero nights -> crushed!
        ps_spike = np.array([12.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0])
        r_spike = profiled_mixture_llr(ps_spike, fs)
        self.assertLess(r_spike["score"], 2.0)

        # Bright real KBO with 1 huge outlier night (2012 VV113 style) -> still scores > 7.5!
        ps_kbo = np.array([4.4, 6.1, 6.5, 4.6, 5.3, 8.0, 20.4, 8.8, 1.2])
        r_kbo = profiled_mixture_llr(ps_kbo, np.ones(9))
        self.assertGreater(r_kbo["score"], 7.5)

    def test_morphology_clean_streak_and_dipole(self):
        n, h, w = 8, 41, 41
        phi = np.ones((n, h, w), dtype=np.float32)
        xy = np.vstack([np.full(n, 20), np.full(n, 20)])

        # Clean point source
        yy, xx = np.mgrid[0:h, 0:w]
        psf = np.exp(-0.5 * ((xx - 20) ** 2 + (yy - 20) ** 2) / (1.8**2)).astype(np.float32)
        psi_clean = np.broadcast_to(3.0 * psf, (n, h, w)).copy()
        m_clean = morphology_check(psi_clean, phi, xy, pix=0.5)
        self.assertFalse(m_clean["morph_rejected"])

        # 1D horizontal streak: hits 2 of 16 ring points (mean ring < 0.20, but opposing pair ~ 1.0!)
        psi_streak = np.zeros((n, h, w), dtype=np.float32)
        psi_streak[:, 20, 10:31] = 3.0
        m_streak = morphology_check(psi_streak, phi, xy, pix=0.5)
        self.assertFalse(m_streak["mean_extended"])
        self.assertTrue(m_streak["streak_extended"])
        self.assertTrue(m_streak["morph_rejected"])

        # Subtraction dipole (strong negative lobe right next to positive peak)
        psi_dip = psi_clean.copy()
        psi_dip[:, 20, 24] = -3.0
        m_dip = morphology_check(psi_dip, phi, xy, pix=0.5)
        self.assertTrue(m_dip["dipole_flag"])
        self.assertTrue(m_dip["morph_rejected"])

    def test_distance_bonus_and_c_kernels(self):
        # 250 AU has many tracks, 1500 AU has few -> higher bonus at 1500 AU
        inv_ds = np.concatenate([np.full(5000, 1.0 / 260.0), np.full(50, 1.0 / 1500.0)])
        bon, edges, bin_b = distance_bonus(inv_ds, n_pix=360000)
        self.assertAlmostEqual(scalar_distance_bonus(260.0, edges, bin_b), 0.0, places=5)
        self.assertGreater(scalar_distance_bonus(1500.0, edges, bin_b), 0.25)

        # Verify scan_dist and scan_llr C kernels match exact NumPy values
        n, h, w = 6, 12, 12
        rng = np.random.default_rng(11)
        psi = rng.normal(0.0, 1.0, size=(n, h, w)).astype(np.float32)
        phi = np.ones((n, h, w), dtype=np.float32)
        offs = np.zeros((2, 2, n), dtype=np.int32)
        offs[1, 0, :] = 1  # shifted by +1 in x
        bon2 = np.array([0.0, 0.5], dtype=np.float32)
        res_d = _run_scan_dist(psi, phi, offs, bon2, x0=2, y0=2, width=6, height=6, threads=2)
        s0 = psi[:, 2:8, 2:8].sum(0) / np.sqrt(n)
        s1 = psi[:, 2:8, 3:9].sum(0) / np.sqrt(n) + 0.5
        np.testing.assert_allclose(res_d[1][0], np.maximum(s0, s1), atol=1e-4)

        llr_maps = prepare_llr_maps(psi, phi)
        res_l = _run_scan_llr(*llr_maps, offs, x0=2, y0=2, width=6, height=6, min_nights=5, threads=2)
        lp, hp = llr_maps[0], llr_maps[1]
        e0 = np.sqrt(2.0 * np.maximum(np.maximum(lp[:, 2:8, 2:8].sum(0), hp[:, 2:8, 2:8].sum(0)), 0.0))
        e1 = np.sqrt(2.0 * np.maximum(np.maximum(lp[:, 2:8, 3:9].sum(0), hp[:, 2:8, 3:9].sum(0)), 0.0))
        np.testing.assert_allclose(res_l[1][0], np.maximum(e0, e1), atol=1e-4)


class TestV12NativeAndV13MultiSeason(unittest.TestCase):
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

    def test_v13_5season_alignment_and_recovery(self):
        layers = load_5season_e1()
        self.assertEqual(sum(len(L.mjd) for L in layers), 27)
        inj, truth = inject_5season_fakes(layers, n_fakes=5, seed=77, mag_range=(24.5, 25.0))
        self.assertEqual(len(truth), 5)
        self.assertGreaterEqual(max(t["covered_seasons"] for t in truth), 4)


class TestNoSilentCpuFallback(unittest.TestCase):
    def test_gpu_failure_stops_instead_of_using_the_cpu(self):
        from unittest.mock import patch

        from decam_multi_season import v13_gpu
        from decam_multi_season.v11_algos import _run_scan_dist

        p = f = np.ones((4, 16, 16), np.float32)
        offs = np.zeros((1, 2, 4), np.int64)
        with patch.object(v13_gpu, "_load_metal", return_value=None):
            for device in ("auto", "gpu"):
                with self.assertRaisesRegex(RuntimeError, "not falling back"):
                    v13_gpu.use_gpu(device)
                with self.assertRaisesRegex(RuntimeError, "not falling back"):
                    _run_scan_dist(p, f, offs, np.zeros(1), 0, 0, 8, 8, device=device)
            self.assertFalse(v13_gpu.use_gpu("cpu"))
        with self.assertRaises(ValueError):
            v13_gpu.use_gpu("gpuu")


class TestV13MetalParity(unittest.TestCase):
    def test_scan_dist_gpu_vs_cpu_parity(self):
        from decam_multi_season import v13_gpu
        from decam_multi_season.v11_algos import _run_scan_dist

        self.assertTrue(v13_gpu.metal_available(), "Metal GPU missing or its code failed to compile")

        rng = np.random.default_rng(12345)
        n, h, w = 8, 96, 96
        p = rng.normal(0.0, 1.0, size=(n, h, w)).astype(np.float32)
        f = rng.uniform(0.5, 2.0, size=(n, h, w)).astype(np.float32)
        f[:, :3, :3] = 0.0
        offs = rng.integers(-8, 9, size=(512, 2, n), dtype=np.int64)
        bonus = rng.uniform(0.0, 0.4, size=512).astype(np.float32)

        cpu = _run_scan_dist(p, f, offs, bonus, x0=12, y0=12, width=64, height=64, threads=4, device="cpu")
        gpu = _run_scan_dist(p, f, offs, bonus, x0=12, y0=12, width=64, height=64, threads=4, device="gpu")

        for sign in (1, -1):
            sc_c, idx_c = cpu[sign]
            sc_g, idx_g = gpu[sign]
            max_diff = float(np.max(np.abs(sc_g - sc_c)))
            self.assertLess(max_diff, 1e-4, f"sign={sign} max_diff={max_diff}")
            agree = float(np.mean(idx_g == idx_c))
            self.assertGreaterEqual(agree, 0.999, f"sign={sign} idx agree={agree}")

        # Pruned scan must match CPU on every pixel reaching floor
        floor = 3.5
        gpu_p = _run_scan_dist(p, f, offs, bonus, x0=12, y0=12, width=64, height=64, threads=4, device="gpu", floor=floor)
        for sign in (1, -1):
            sc_c, idx_c = cpu[sign]
            sc_p, idx_p = gpu_p[sign]
            mask = sc_c >= floor
            if np.any(mask):
                self.assertLess(float(np.max(np.abs(sc_p[mask] - sc_c[mask]))), 1e-4)
                self.assertGreaterEqual(float(np.mean(idx_p[mask] == idx_c[mask])), 0.999)

    def test_link_seeds_gpu_vs_cpu_parity(self):
        from decam_multi_season import v13_gpu

        self.assertTrue(v13_gpu.metal_available(), "Metal GPU missing or its code failed to compile")

        layers = load_5season_e1()
        inj, truth = inject_5season_fakes(layers, n_fakes=40, seed=909, mag_range=(23.8, 25.2))
        c_cpu = search_5season_v13(inj, anti_parallax=False, max_seeds=400, device="cpu")
        c_gpu = search_5season_v13(inj, anti_parallax=False, max_seeds=400, device="gpu")
        self.assertGreater(len(c_cpu), 5)
        self.assertGreater(len(c_gpu), 5)

        # Top bright detections must match closely between GPU pyramid and CPU
        matched = 0
        for g in c_gpu[:10]:
            diffs = [abs(g["score"] - c["score"]) for c in c_cpu if np.hypot(g["e0"] - c["e0"], g["n0"] - c["n0"]) < 2.5]
            if diffs:
                self.assertLess(min(diffs), 0.5)
                matched += 1
        self.assertGreaterEqual(matched, 8)


class TestV14Algos(unittest.TestCase):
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

    def test_local_noise_quiets_a_noisy_patch_and_keeps_a_source(self):
        from decam_multi_season.local_noise import normalize_local

        rng = np.random.default_rng(3)
        snr = rng.normal(size=(2, 300, 300)).astype(np.float32)
        snr[0, 180:260, 180:260] *= 4.0
        snr[1, 60, 60] += 50.0
        phi = np.full_like(snr, 9.0)
        phi[:, :20] = 0.0
        psi = snr * 3.0 * (phi > 0)
        p, f = normalize_local(psi, phi)
        out = np.divide(p, np.sqrt(f), out=np.zeros_like(p), where=f > 0)
        self.assertLess(out[0, 200:240, 200:240].std(), 1.3)
        self.assertGreater(psi[0, 200:240, 200:240].std() / 3.0, 3.5)
        self.assertAlmostEqual(float(out[1, 60, 60]), float(snr[1, 60, 60]), places=3)
        quiet = np.s_[1, 120:280, 120:280]
        self.assertGreater(float(np.median(f[quiet] / phi[quiet])), 0.999)
        self.assertTrue((f[:, :20] == 0).all() and (p[:, :20] == 0).all())


class TestPlanetX2Range(unittest.TestCase):
    def test_grid_tracks_range_matches_v9_and_extends_to_180(self):
        sys.path.insert(0, str(REPO_ROOT / "scripts" / "common" / "v9" / "code"))
        import refine as v9_refine
        import s2_common as v9_common
        from decam_multi_season.v13_multiseason import grid_tracks_range

        mjds = np.array([57682.0, 57690.0, 57702.0, 57714.0, 57723.0])
        ref = 57702.0
        par = lambda inv: v9_common.offsets(mjds, ref, inv, (0.0, 0.0), 6.9676, -42.6763)
        p_v9, pr_v9, m_v9 = v9_refine.grid_tracks(mjds, ref, 1.0, 1.5, par)
        p_250, pr_250, m_250 = grid_tracks_range(mjds, ref, 1.0, 1.5, par, d_min=250.0, d_max=2000.0)
        np.testing.assert_array_equal(p_v9, p_250)
        np.testing.assert_allclose(pr_v9, pr_250)
        np.testing.assert_allclose(m_v9, m_250)

        p_180, pr_180, _ = grid_tracks_range(mjds, ref, 1.0, 1.5, par, d_min=180.0, d_max=2000.0)
        self.assertGreater(len(p_180), len(p_250))
        self.assertGreaterEqual(float(pr_180[:, 0].max()), 1.0 / 182.0)
        self.assertLessEqual(int(np.abs(p_180[:, 0, :]).max()), 400)
        self.assertLessEqual(int(np.abs(p_180[:, 1, :]).max()), 260)

    def test_stage_code_dmin_override(self):
        from decam_multi_season.prepare import _stage_code

        cfg = get_field("s1", verify_files=True)
        with tempfile.TemporaryDirectory() as tmp:
            tpath = Path(tmp) / "truth.json"
            tpath.write_text('{"meta": {"seed": 1}, "fakes": []}')
            code_dir = _stage_code(Path(tmp), cfg, tpath, keep_dq7=False, d_min=180.0)
            staged_common = (code_dir / "s2_common.py").read_text()
            self.assertIn("D_MIN, D_MAX = 180.0, 2000.0", staged_common)
        v9_common_src = (REPO_ROOT / "scripts" / "common" / "v9" / "code" / "s2_common.py").read_text()
        self.assertIn("D_MIN, D_MAX = 250.0, 2000.0", v9_common_src)

    def test_metrics_includes_planet_x2_distance_bin(self):
        from decam_multi_season.metrics import _summarize_pooled_op

        base_row = dict(nights_on_ccd=8, color_ri=0.3, rot_amp=0.1, best_score=9.0, best_track_score=9.0)
        rows_x2 = [
            {**base_row, "dist_au": 200.0, "mag_r": 23.5},
            {**base_row, "dist_au": 300.0, "mag_r": 24.0},
        ]
        res_x2 = _summarize_pooled_op(rows_x2, thr=7.5, far_per_deg2=5.0, ctrl_fp=1, clean_above=0)
        self.assertIn("180-250", res_x2["by_dist"])
        self.assertEqual(res_x2["by_dist"]["180-250"]["hits"], 1)

        rows_250 = [{**base_row, "dist_au": 300.0, "mag_r": 24.0}]
        res_250 = _summarize_pooled_op(rows_250, thr=7.5, far_per_deg2=5.0, ctrl_fp=1, clean_above=0)
        self.assertNotIn("180-250", res_250["by_dist"])

    def test_v13_recovers_planet_x2_180_to_250_au(self):
        from decam_multi_season import tile5, v13_gpu
        from decam_multi_season.v13_multiseason import SeasonLayer, _en_to_xy, _season_id_from_mjd

        self.assertTrue(v13_gpu.metal_available(), "Metal GPU missing or its code failed to compile")
        tile5.use("e1")
        if not tile5.maps_path(0, "2016").is_file():
            self.skipTest("E1 t-04+02 round_0 maps not present")

        layers = tile5.load_layers(0)
        all_mjds = np.concatenate([L.mjd for L in layers])
        exp_keys = [f"n_{i}" for i in range(len(all_mjds))]
        bands = ["r"] * len(all_mjds)
        pop_faint = draw_population(
            20, tile5.RA, tile5.DEC, tile5.REF, exp_keys, all_mjds, bands,
            seed=20281101, box_arcmin=4.0, mag_range=(23.5, 25.0), dist_range=(185.0, 240.0),
            color_mode="flat",
        )
        pop_bright = draw_population(
            15, tile5.RA, tile5.DEC, tile5.REF, exp_keys, all_mjds, bands,
            seed=20281102, box_arcmin=4.0, mag_range=(20.5, 22.5), dist_range=(185.0, 240.0),
            color_mode="flat",
        )
        fakes = pop_faint["fakes"] + pop_bright["fakes"]

        from astropy.wcs import WCS
        w = WCS(naxis=2)
        w.wcs.ctype = ["RA---TAN", "DEC--TAN"]
        w.wcs.crval = [tile5.RA, tile5.DEC]
        w.wcs.crpix = [1.0, 1.0]
        w.wcs.cdelt = [-1.0 / 3600.0, 1.0 / 3600.0]

        inj = [
            SeasonLayer(L.name, L.mjd.copy(), L.psi.copy(), L.phi.copy(), L.origin_e, L.origin_n, L.pix, L.season_ids.copy())
            for L in layers
        ]
        sig_auto = np.sqrt(2.0) * (1.6 / 2.354820045) / 0.5
        rad = int(np.ceil(3.5 * sig_auto))
        yy, xx = np.mgrid[-rad : rad + 1, -rad : rad + 1]
        truth = []
        col = 0
        for L in inj:
            nl = len(L.mjd)
            L._slice = (col, col + nl)
            col += nl
        for f in fakes:
            ras = np.array([f["exposures"][k][0] for k in exp_keys], dtype=float)
            decs = np.array([f["exposures"][k][1] for k in exp_keys], dtype=float)
            mags = np.array([f["exposures"][k][2] for k in exp_keys], dtype=float)
            px, py = w.all_world2pix(ras, decs, 0)
            es, ns = -np.asarray(px), np.asarray(py)
            p0x, p0y = w.all_world2pix([f["ra0"]], [f["dec0"]], 0)
            e0, n0 = -float(p0x[0]), float(p0y[0])
            cov_s = set()
            for L in inj:
                s0, s1 = L._slice
                xs, ys = _en_to_xy(L, es[s0:s1], ns[s0:s1])
                h, ww = L.psi.shape[1:]
                for k in range(len(L.mjd)):
                    x, y = float(xs[k]), float(ys[k])
                    ix, iy = int(round(x)), int(round(y))
                    if rad <= ix < ww - rad and rad <= iy < h - rad and L.phi[k, iy, ix] > 0:
                        cov_s.add(int(L.season_ids[k]))
                        flux = 10.0 ** (-0.4 * (float(mags[s0 + k]) - 25.0))
                        dx, dy = x - ix, y - iy
                        kern = np.exp(-0.5 * ((xx - dx) ** 2 + (yy - dy) ** 2) / (sig_auto * sig_auto))
                        sl = np.s_[iy - rad : iy + rad + 1, ix - rad : ix + rad + 1]
                        L.psi[k][sl] += (flux * kern * L.phi[k][sl]).astype(np.float32)
            truth.append((e0, n0, float(f["dist_au"]), len(cov_s)))

        three = tile5.three_layers(inj)
        kw = dict(tile_ra=tile5.RA, tile_dec=tile5.DEC, ref_mjd=tile5.REF, box_e=(-300.0, 300.0), box_n=(-300.0, 300.0))
        c250 = search_5season_v13(three, max_seeds=6500, device="gpu", d_min=250.0, **kw)
        c180 = search_5season_v13(three, max_seeds=6500, device="gpu", d_min=180.0, **kw)

        def hits(cands):
            return sum(
                any(np.hypot(c["e0"] - e0, c["n0"] - n0) < 2.5 and c["score"] > 8.5 for c in cands)
                for e0, n0, _, ns in truth if ns >= 3
            )

        h250, h180 = hits(c250), hits(c180)
        elig = sum(1 for _, _, _, ns in truth if ns >= 3)
        self.assertGreater(h180, h250)
        self.assertGreaterEqual(h180, int(0.6 * elig))

        # CPU parity on a smaller seed cap at d_min=180.0
        c_cpu = search_5season_v13(three, max_seeds=400, device="cpu", d_min=180.0, **kw)
        c_gpu_small = search_5season_v13(three, max_seeds=400, device="gpu", d_min=180.0, **kw)
        matched = sum(
            any(abs(g["score"] - c["score"]) < 0.5 and np.hypot(g["e0"] - c["e0"], g["n0"] - c["n0"]) < 2.5 for c in c_cpu)
            for g in c_gpu_small[:10]
        )
        self.assertGreaterEqual(matched, 7)

    def test_scan_dist_gpu_positive_only_matches_two_sign(self):
        from decam_multi_season import v13_gpu

        self.assertTrue(v13_gpu.metal_available(), "Metal GPU missing or its code failed to compile")

        rng = np.random.default_rng(12345)
        for n_nights in (5, 8):
            h, w = 80, 96
            p = rng.normal(0.0, 2.0, (n_nights, h, w)).astype(np.float32)
            f = rng.uniform(0.5, 2.0, (n_nights, h, w)).astype(np.float32)
            p[:, 30, 40] += 8.0 * f[:, 30, 40]
            offs = np.zeros((64, 2, n_nights), dtype=np.int32)
            for t in range(64):
                dx = (t % 8) - 4
                dy = (t // 8) - 4
                offs[t, 0] = np.round(np.linspace(-dx, dx, n_nights)).astype(np.int32)
                offs[t, 1] = np.round(np.linspace(-dy, dy, n_nights)).astype(np.int32)
            bon = rng.uniform(0.0, 0.2, 64).astype(np.float32)

            res_two = v13_gpu.scan_dist_gpu(p, f, offs, bon, 10, 10, 60, 60, floor=4.0, positive_only=False)
            res_pos = v13_gpu.scan_dist_gpu(p, f, offs, bon, 10, 10, 60, 60, floor=4.0, positive_only=True)
            np.testing.assert_array_equal(res_pos[1][0], res_two[1][0])
            np.testing.assert_array_equal(res_pos[1][1], res_two[1][1])

    def test_link_seeds_gpu_is_bit_deterministic(self):
        from decam_multi_season import tile5, v13_gpu
        from decam_multi_season.v13_multiseason import search_5season_v13

        self.assertTrue(v13_gpu.metal_available(), "Metal GPU missing or its code failed to compile")
        if not tile5.maps_path(0, "2016").exists():
            self.skipTest("E1 tuning maps not present")

        three = tile5.three_layers(tile5.load_layers(0))
        kw = dict(tile_ra=tile5.RA, tile_dec=tile5.DEC, ref_mjd=tile5.REF, box_e=(-300.0, 300.0), box_n=(-300.0, 300.0), max_seeds=1500, d_min=180.0, device="gpu")
        r1 = search_5season_v13(three, **kw)
        r2 = search_5season_v13(three, **kw)
        self.assertEqual(len(r1), len(r2))
        for a, b in zip(r1, r2, strict=True):
            self.assertEqual(a["score"], b["score"])
            self.assertEqual(a["e0"], b["e0"])
            self.assertEqual(a["n0"], b["n0"])
            self.assertEqual(a["dist_au"], b["dist_au"])
            self.assertEqual(a["ve"], b["ve"])
            self.assertEqual(a["vn"], b["vn"])

    def test_v13_uncapped_centroid_refit_and_cr_immunity(self):
        from decam_multi_season.v13_multiseason import SeasonLayer, _refine_and_vet_5season

        n_nights = 15
        h, w = 80, 80
        pix = 0.5
        mjd = np.linspace(57000.0, 58000.0, n_nights)
        dt_all = mjd - 57500.0
        par_e = np.zeros(n_nights, dtype=np.float32)
        par_n = np.zeros(n_nights, dtype=np.float32)
        yy, xx = np.mgrid[0:h, 0:w]
        cx, cy = w / 2.0 - 0.5, h / 2.0 - 0.5
        sig_pix = 1.6 / 2.3548 / pix * np.sqrt(2.0)

        # 1. Bright object at (e0=0, n0=0) -> (cx, cy), clipping CAP=4.0 on all 15 nights
        psi_b = np.zeros((n_nights, h, w), dtype=np.float32)
        phi_b = np.ones((n_nights, h, w), dtype=np.float32)
        kern = np.exp(-0.5 * ((xx - cx) ** 2 + (yy - cy) ** 2) / (sig_pix**2))
        psi_b[:] = (20.0 * kern).astype(np.float32)
        layers_b = [SeasonLayer("s0", mjd, psi_b, phi_b, 0.0, 0.0, pix, np.arange(n_nights, dtype=np.int32) // 5)]
        # Intentionally shift candidate by 2.5" on the CAP=4.0 plateau
        cands_b = [dict(score=15.0, e0=2.5, n0=-1.5, dist_au=300.0, ve=0.0, vn=0.0)]
        _refine_and_vet_5season(cands_b, layers_b, dt_all, par_e, par_n, (-20.0, 20.0), (-20.0, 20.0))
        self.assertLess(np.hypot(cands_b[0]["e0"], cands_b[0]["n0"]), 0.5)

        # 2. Faint object at (e0=0, n0=0) with single-night +50 sigma CR 2.5" away
        psi_f = np.zeros((n_nights, h, w), dtype=np.float32)
        psi_f[:] = (2.0 * kern).astype(np.float32)
        cr_x = cx - 2.5 / pix
        psi_f[0] += (50.0 * np.exp(-0.5 * ((xx - cr_x) ** 2 + (yy - cy) ** 2) / (sig_pix**2))).astype(np.float32)
        layers_f = [SeasonLayer("s0", mjd, psi_f, phi_b, 0.0, 0.0, pix, np.arange(n_nights, dtype=np.int32) // 5)]
        cands_f = [dict(score=8.0, e0=0.0, n0=0.0, dist_au=300.0, ve=0.0, vn=0.0)]
        _refine_and_vet_5season(cands_f, layers_f, dt_all, par_e, par_n, (-20.0, 20.0), (-20.0, 20.0))
        self.assertAlmostEqual(cands_f[0]["e0"], 0.0, places=5)
        self.assertAlmostEqual(cands_f[0]["n0"], 0.0, places=5)

    def test_v13_ring_bg_suppresses_halo_without_hurting_clean_sky(self):
        from decam_multi_season.v13_multiseason import SeasonLayer, _refine_and_vet_5season

        n_nights = 15
        h, w = 80, 80
        pix = 0.5
        mjd = np.linspace(57000.0, 58000.0, n_nights)
        dt_all = mjd - 57500.0
        par_e = np.zeros(n_nights, dtype=np.float32)
        par_n = np.zeros(n_nights, dtype=np.float32)
        phi = np.ones((n_nights, h, w), dtype=np.float32)
        yy, xx = np.mgrid[0:h, 0:w]
        cx, cy = w / 2.0 - 0.5, h / 2.0 - 0.5

        # 1. Broad positive halo (+1.0 per night -> +3.87 sigma over 15 nights) across 14" patch
        psi_halo = np.zeros((n_nights, h, w), dtype=np.float32)
        patch = np.hypot(xx - cx, yy - cy) * pix <= 10.0
        psi_halo[:, patch] = 1.0
        layers_h = [SeasonLayer("s0", mjd, psi_halo, phi, 0.0, 0.0, pix, np.arange(n_nights, dtype=np.int32) // 5)]
        c_halo = [dict(score=10.0, e0=0.0, n0=0.0, dist_au=300.0, ve=0.0, vn=0.0)]
        _refine_and_vet_5season(c_halo, layers_h, dt_all, par_e, par_n, (-20.0, 20.0), (-20.0, 20.0), bg_slack=0.5, mad_slack=1.5)
        self.assertLess(c_halo[0]["score"], 8.0)

        # 2. Noisy patch (zero-mean ring with rmad > 1.5) is penalized by mad_slack
        rng = np.random.default_rng(7)
        psi_noisy = rng.normal(0.0, 2.2, (n_nights, h, w)).astype(np.float32)
        layers_n = [SeasonLayer("s0", mjd, psi_noisy, phi, 0.0, 0.0, pix, np.arange(n_nights, dtype=np.int32) // 5)]
        c_noisy = [dict(score=9.5, e0=0.0, n0=0.0, dist_au=300.0, ve=0.0, vn=0.0)]
        _refine_and_vet_5season(c_noisy, layers_n, dt_all, par_e, par_n, (-20.0, 20.0), (-20.0, 20.0), bg_slack=0.5, mad_slack=1.5)
        self.assertGreater(c_noisy[0]["ring_mad"], 1.5)
        self.assertLess(c_noisy[0]["score"], 8.5)

        # 3. Clean point source on zero-mean sky: score must be unchanged
        sig_pix = 1.6 / 2.3548 / pix * np.sqrt(2.0)
        psi_pt = np.zeros((n_nights, h, w), dtype=np.float32)
        psi_pt[:] = (2.5 * np.exp(-0.5 * ((xx - cx) ** 2 + (yy - cy) ** 2) / (sig_pix**2))).astype(np.float32)
        layers_p = [SeasonLayer("s0", mjd, psi_pt, phi, 0.0, 0.0, pix, np.arange(n_nights, dtype=np.int32) // 5)]
        c_pt = [dict(score=9.5, e0=0.0, n0=0.0, dist_au=300.0, ve=0.0, vn=0.0)]
        _refine_and_vet_5season(c_pt, layers_p, dt_all, par_e, par_n, (-20.0, 20.0), (-20.0, 20.0), bg_slack=0.5, mad_slack=1.5)
        self.assertAlmostEqual(c_pt[0]["score"], 9.5, places=5)


    def test_scan_anchor_gpu_matches_unpruned_scan(self):
        from unittest.mock import patch

        import fast_stack
        from decam_multi_season import v13_gpu

        rng = np.random.default_rng(99)
        for n_nights in (5, 8):
            psi = rng.normal(0.0, 1.0, (n_nights, 240, 260)).astype(np.float32)
            phi = np.ones_like(psi)
            psi[1, 60:70, 60:90] = np.nan
            psi[:, 120, 130] += 3.0
            t = np.linspace(-1.0, 1.0, n_nights)
            vx, vy = (g.ravel() for g in np.meshgrid(np.linspace(-12, 12, 64), np.linspace(-12, 12, 64)))
            offs = np.rint(np.stack([vx[:, None] * t, vy[:, None] * t], axis=1)).astype(np.int32)
            p, f = fast_stack.prepare(psi[:, ::2, ::2], phi[:, ::2, ::2], 4.0)
            ref, _ = v13_gpu.scan_dist_gpu(p, f, offs, np.zeros(len(offs)), 20, 20, 80, 80, positive_only=True)[1]
            with patch.object(v13_gpu, "scan_dist_gpu", side_effect=AssertionError("took the slow path")):
                for _ in range(2):  # the second call reuses the cached track groups
                    got, _ = v13_gpu.scan_anchor_gpu(psi, phi, offs, 20, 20, 80, 80, step=2, cap=4.0, floor=3.5)
                    above = ref >= 3.5
                    self.assertGreater(int(above.sum()), 20)
                    np.testing.assert_allclose(got[above], ref[above], atol=1e-5)
                    self.assertFalse(np.any(got[~above] >= 3.5 + 1e-5))

    def test_linker_handles_map_origin_and_missing_inner_seasons(self):
        from decam_multi_season import tile5
        from decam_multi_season.v13_multiseason import SeasonLayer

        seed = tile5.SEEDS[0]
        if not tile5.maps_path(seed, "2016").exists():
            self.skipTest("E1 tuning maps with fakes not present")
        layers = tile5.load_layers(seed)
        bright = [f for f in tile5.fake_rows() if f["seed"] == seed and f["mag_r"] < 24.0 and f["nights_on_ccd"] >= 6 and f["seasons"] == 5]
        self.assertGreater(len(bright), 10)

        def found(cands):
            return sum(any(np.hypot(c["e0"] - f["e0"], c["n0"] - f["n0"]) < 2.0 and c["score"] > 8.3 for c in cands) for f in bright)

        full = tile5.run_v13(layers, d_min=180.0)
        self.assertGreaterEqual(found(full), 0.9 * len(bright))

        # Cutting 96 pixels off one side moves the map centre by 24"; the sky positions must not move.
        cut = [layers[0]] + [
            SeasonLayer(L.name, L.mjd, np.ascontiguousarray(L.psi[:, :, 96:]), np.ascontiguousarray(L.phi[:, :, 96:]),
                        L.origin_e - 48 * L.pix, L.origin_n, L.pix, L.season_ids)
            for L in layers[1:]
        ]
        self.assertGreaterEqual(found(tile5.run_v13(cut, d_min=180.0)), found(full) - 1)
        del cut

        # 2015 and 2017 missing: the first linking pass has to rank paths on 2014 and 2018 instead.
        inner = layers[1]
        layers[1] = SeasonLayer(inner.name, inner.mjd, inner.psi, np.zeros_like(inner.phi), 0.0, 0.0, inner.pix, inner.season_ids)
        self.assertGreaterEqual(found(tile5.run_v13(layers, d_min=180.0)), 0.8 * len(bright))

    def test_vetting_is_the_same_in_batches_and_one_by_one(self):
        from decam_multi_season.v13_multiseason import SeasonLayer, _refine_and_vet_5season

        rng = np.random.default_rng(3)
        n_nights, size = 15, 200
        mjd = np.linspace(57000.0, 58000.0, n_nights)
        psi = rng.normal(0.0, 1.5, (n_nights, size, size)).astype(np.float32)
        psi[2, 50:60, :] = np.nan
        layers = [SeasonLayer("s0", mjd, psi, np.ones_like(psi), 0.0, 0.0, 0.5, np.arange(n_nights, dtype=np.int32) // 5)]
        zero = np.zeros(n_nights, dtype=np.float32)
        args = (layers, mjd - 57500.0, zero, zero, (-45.0, 45.0), (-45.0, 45.0))
        cands = [dict(score=float(s), e0=float(e), n0=float(n), dist_au=300.0, ve=0.0, vn=0.0)
                 for s, e, n in zip(rng.uniform(7.0, 12.0, 600), *rng.uniform(-40.0, 40.0, (2, 600)))]
        batch = _refine_and_vet_5season([dict(c) for c in cands], *args)  # large enough to use several threads
        single = [_refine_and_vet_5season([dict(c)], *args)[0] for c in cands]
        self.assertEqual(batch, single)


if __name__ == "__main__":
    unittest.main()
