"""Fast CPU-only unit tests for stage2_verify.py (pure synthetic cutouts, no network needed)."""

from __future__ import annotations

import json
from pathlib import Path
import sys
import tempfile
import unittest

import numpy as np
from astropy.io import fits

SCRIPTS = Path(__file__).resolve().parents[1]
if str(SCRIPTS) not in sys.path:
    sys.path.insert(0, str(SCRIPTS))
import codepaths  # noqa: E402

codepaths.add()

from decam_multi_season import kbo_sanity as ks  # noqa: E402
from decam_multi_season import stage2_verify as s2v  # noqa: E402


def _make_hdr(fwhm: float = 3.8) -> fits.Header:
    h = fits.Header()
    h["SIMPLE"] = True
    h["BITPIX"] = -32
    h["NAXIS"] = 2
    h["NAXIS1"] = 129
    h["NAXIS2"] = 129
    h["CTYPE1"] = "RA---TAN"
    h["CTYPE2"] = "DEC--TAN"
    h["CRPIX1"] = 65.0
    h["CRPIX2"] = 65.0
    h["CRVAL1"] = 206.5
    h["CRVAL2"] = -12.1
    h["CD1_1"] = -0.263 / 3600.0
    h["CD1_2"] = 0.0
    h["CD2_1"] = 0.0
    h["CD2_2"] = 0.263 / 3600.0
    h["FWHM"] = fwhm
    h["GAINA"] = 4.0
    return h


def _write_cut(path: Path, exp: int, season: int, mjd: float, flux_adu: float, inject: bool, seed: int, zp: float = 30.0) -> None:
    rng = np.random.default_rng(seed)
    hdr = _make_hdr()
    im = rng.normal(100.0, 4.0, size=(129, 129)).astype(np.float32)
    if inject:
        ks._inject_gaussian(im, 64.0, 64.0, 3.8, flux_adu, gain=0.0, rng=rng)
    mask = np.zeros((129, 129), dtype=np.int32)
    meta = {
        "key": f"c4d_test_{exp}",
        "lead_id": "test_lead",
        "field": "f209-01",
        "tile": "t+00+00",
        "band": "r",
        "mjd": mjd,
        "night": int(mjd - 0.625),
        "season": season,
        "ra": 206.5,
        "dec": -12.1,
    }
    np.savez_compressed(
        path,
        image=im,
        mask=mask,
        x=np.float64(64.0),
        y=np.float64(64.0),
        x0=np.int64(0),
        y0=np.int64(0),
        metadata=json.dumps(meta),
        header=hdr.tostring(),
        primary_header=json.dumps({"MAGZERO": zp, "EXPTIME": 90.0}),
    )


class TestStage2Verify(unittest.TestCase):
    def test_sealed_e2_rejected(self):
        with self.assertRaises(SystemExit):
            s2v._check_not_e2("data/planet_x2/three/e2/search")

    def test_propagate_lead_roundtrip(self):
        lead = {
            "ra": 206.6,
            "dec": -12.1,
            "tile_ra": 206.57,
            "tile_dec": -12.06,
            "e0": 100.0,
            "n0": -50.0,
            "dist_au": 250.0,
            "ve": -1.0,
            "vn": 0.5,
        }
        ref_mjd = 57132.0
        ras, decs = s2v.propagate_lead(lead, ref_mjd, np.array([ref_mjd, ref_mjd + 365.25]))
        # At ref_mjd, offset matches (e0, n0)
        self.assertAlmostEqual((ras[0] - lead["tile_ra"]) * np.cos(np.radians(lead["tile_dec"])) * 3600.0, 100.0, delta=0.5)
        self.assertAlmostEqual((decs[0] - lead["tile_dec"]) * 3600.0, -50.0, delta=0.5)
        # One year later, motion matches (ve, vn) in arcsec/day (plus tiny annual parallax difference)
        self.assertAlmostEqual((ras[1] - ras[0]) * np.cos(np.radians(lead["tile_dec"])) * 3600.0, -365.25, delta=5.0)
        self.assertAlmostEqual((decs[1] - decs[0]) * 3600.0, 0.5 * 365.25, delta=5.0)

    def test_verdict_confirmed_refuted_inconclusive(self):
        self.assertEqual(
            s2v.decide_verdict(5.0, 6.2, {2015: 5.0, 2013: 3.5}, static_core_z=0.5, blank_max_all=2.5, fake_p_ge4_all=1.0, clean_physics=True),
            "confirmed",
        )
        # Grid noise peak within blank_max_all is cleanly refuted when fake power >= 0.80
        self.assertEqual(
            s2v.decide_verdict(1.8, 4.6, {2015: 1.8, 2013: 3.1, 2018: 2.9}, static_core_z=0.5, blank_max_all=4.7, fake_p_ge4_all=1.0, clean_physics=True),
            "refuted",
        )
        # Static star core blocks confirmation: refuted if deep, inconclusive if shallow
        self.assertEqual(
            s2v.decide_verdict(6.0, 6.5, {2015: 6.0}, static_core_z=44.3, blank_max_all=4.2, fake_p_ge4_all=1.0, clean_physics=True),
            "refuted",
        )
        self.assertEqual(
            s2v.decide_verdict(6.0, 6.5, {2015: 6.0}, static_core_z=44.3, blank_max_all=4.2, fake_p_ge4_all=0.62, clean_physics=True),
            "inconclusive",
        )
        # Same-season peak barely above blank_same_max (like f208-01 t-02-04) is refuted when combined <= blank_max_all
        self.assertEqual(
            s2v.decide_verdict(
                4.76,
                5.66,
                {2013: 3.1, 2015: 4.76, 2018: 4.01},
                static_core_z=2.0,
                blank_max_all=6.42,
                fake_p_ge4_all=1.0,
                clean_physics=True,
                blank_same_max=4.55,
            ),
            "refuted",
        )
        # Extended bleed artifact (clean_physics=False) blocks confirmation/marginal
        self.assertEqual(
            s2v.decide_verdict(4.8, 5.7, {2015: 4.8, 2018: 4.0}, static_core_z=2.0, blank_max_all=4.5, fake_p_ge4_all=1.0, clean_physics=False),
            "refuted",
        )
        self.assertEqual(
            s2v.decide_verdict(1.2, 2.8, {2015: 1.2, 2013: 2.0}, static_core_z=0.2, blank_max_all=4.0, fake_p_ge4_all=0.95, clean_physics=True),
            "refuted",
        )
        self.assertEqual(
            s2v.decide_verdict(1.2, 2.4, {2015: 1.2}, static_core_z=0.2, blank_max_all=4.0, fake_p_ge4_all=0.25, clean_physics=True),
            "inconclusive",
        )

    def test_vectorized_grid_coherent_score(self):
        ref_mjd = 57132.0
        mjds = [ref_mjd - 730.5, ref_mjd, ref_mjd + 730.5, ref_mjd + 1095.75]
        de0_t, dn0_t, dve_t, dvn_t = 0.5, -0.5, 1.0, -0.5
        pix = 0.5
        sp_list, sf_list = [], []
        for mjd in mjds:
            dt = (mjd - ref_mjd) / 365.25
            tx = 24 + int(round(-de0_t / pix)) + int(round(-dve_t * dt / pix))
            ty = 24 + int(round(dn0_t / pix)) + int(round(dvn_t * dt / pix))
            p = np.zeros((49, 49), dtype=np.float32)
            f = np.ones((49, 49), dtype=np.float32)
            p[ty, tx] = 3.0
            sp_list.append(p)
            sf_list.append(f)
        score, best = s2v._grid_coherent_score(sp_list, sf_list, mjds, ref_mjd)
        self.assertAlmostEqual(score, 6.0, places=5)
        self.assertEqual(best, {"de0": de0_t, "dn0": dn0_t, "dve": dve_t, "dvn": dvn_t})

    def test_evaluate_lead_confirmed_and_refuted(self):
        with tempfile.TemporaryDirectory() as tmp:
            d = Path(tmp)
            # VR flux = 1.0 -> mag_vr = 25.0 -> r mag = 24.8 -> at zp=30.0, flux_adu = 10^(0.4*5.2) = 120.2
            lead = {
                "lead_id": "test_lead",
                "field": "f209-01",
                "tile": "t+00+00",
                "tier": "priority",
                "branch": "3s+",
                "score": 8.0,
                "cutoff": 7.2,
                "dist_au": 250.0,
                "flux": 1.0,
                "ref_mjd": 57132.0,
                "ra": 206.5,
                "dec": -12.1,
            }
            flux_adu = 10.0 ** (-0.4 * (24.8 - 30.0))
            real_paths, null_paths = [], []
            for i in range(9):
                season = (2013, 2015, 2018)[i % 3]
                mjd = 56400.0 + (season - 2013) * 365.25 + (i // 3) * 3.0
                rp = d / f"real_{i}.npz"
                np_ = d / f"null_{i}.npz"
                _write_cut(rp, 100 + i, season, mjd, flux_adu, inject=True, seed=1000 + i)
                _write_cut(np_, 200 + i, season, mjd, flux_adu, inject=False, seed=2000 + i)
                real_paths.append(rp)
                null_paths.append(np_)

            res_real = s2v._evaluate_lead_cutouts(lead, real_paths, {}, n_fakes=6, use_static_check=False)
            self.assertEqual(res_real["verdict"], "confirmed")
            self.assertGreater(res_real["same_score"], 4.5)

            res_null = s2v._evaluate_lead_cutouts(lead, null_paths, {}, n_fakes=6, use_static_check=False)
            self.assertEqual(res_null["verdict"], "refuted")
            self.assertGreaterEqual(res_null["fake_p_ge4_all"], 0.80)

    def test_verdict_2d_rules(self):
        self.assertEqual(
            s2v.decide_verdict_2d(6.2, 5.1, blank_max_2d=4.3, fake_p_ge5=1.0, clean_physics=True, static_peak_z=0.5),
            "confirmed",
        )
        # Single-night spike (drop-best-night < 3.5) cannot confirm
        self.assertEqual(
            s2v.decide_verdict_2d(6.2, 2.8, blank_max_2d=4.3, fake_p_ge5=1.0, clean_physics=True, static_peak_z=0.5),
            "marginal",
        )
        # Static star veto blocks confirmation/marginal
        self.assertEqual(
            s2v.decide_verdict_2d(6.5, 5.5, blank_max_2d=4.1, fake_p_ge5=1.0, clean_physics=True, static_peak_z=6.2),
            "refuted",
        )
        # Shallow null stays inconclusive
        self.assertEqual(
            s2v.decide_verdict_2d(3.8, 2.5, blank_max_2d=4.0, fake_p_ge5=0.50, clean_physics=True, static_peak_z=0.2),
            "inconclusive",
        )

    def test_evaluate_lead_local_2d_confirmed_and_refuted(self):
        with tempfile.TemporaryDirectory() as tmp:
            d = Path(tmp)
            lead = {
                "lead_id": "test_lead_2d",
                "field": "f222-01",
                "tile": "t+00+00",
                "tier": "priority",
                "branch": "3s+",
                "score": 8.0,
                "cutoff": 7.6,
                "dist_au": 350.0,
                "flux": 1.0,  # VR mag = 25.0
                "ref_mjd": 56776.7,
                "ra": 219.4,
                "dec": -16.7,
            }
            flux_adu = 10.0 ** (-0.4 * (25.0 - 30.0))
            # Offset (+4.0'', -3.0'') -> r = 5.0''; CD1_1 = -0.263''/px so dx = -4.0 / 0.263, dy = -3.0 / 0.263
            dx_off = -4.0 / 0.263
            dy_off = -3.0 / 0.263
            real_paths, null_paths = [], []
            for i in range(6):
                mjd = 59344.0 + i * 3.0
                rng = np.random.default_rng(3000 + i)
                hdr = _make_hdr()
                im_r = rng.normal(100.0, 4.0, size=(129, 129)).astype(np.float32)
                ks._inject_gaussian(im_r, 64.0 + dx_off, 64.0 + dy_off, 3.8, flux_adu, gain=0.0, rng=rng)
                im_n = rng.normal(100.0, 4.0, size=(129, 129)).astype(np.float32)
                mask = np.zeros((129, 129), dtype=np.int32)
                meta = {
                    "key": f"c4d_2105_{i}",
                    "lead_id": "test_lead_2d",
                    "field": "f222-01",
                    "tile": "t+00+00",
                    "band": "V",
                    "mjd": mjd,
                    "night": int(mjd - 0.625),
                    "season": 2021,
                    "ra": 219.4,
                    "dec": -16.7,
                }
                rp = d / f"real2d_{i}.npz"
                np_ = d / f"null2d_{i}.npz"
                for path, im in ((rp, im_r), (np_, im_n)):
                    np.savez_compressed(
                        path,
                        image=im,
                        mask=mask,
                        x=np.float64(64.0),
                        y=np.float64(64.0),
                        x0=np.int64(0),
                        y0=np.int64(0),
                        metadata=json.dumps(meta),
                        header=hdr.tostring(),
                        primary_header=json.dumps({"MAGZERO": 30.0, "EXPTIME": 120.0}),
                    )
                real_paths.append(rp)
                null_paths.append(np_)

            res_real = s2v._evaluate_lead_local_2d(lead, real_paths, {}, radius_arcsec=7.0, n_fakes=6, use_static_check=False)
            self.assertEqual(res_real["verdict"], "confirmed")
            self.assertAlmostEqual(res_real["r_peak"], 5.0, delta=0.75)
            self.assertGreaterEqual(res_real["without_best_night"], 4.0)

            res_null = s2v._evaluate_lead_local_2d(lead, null_paths, {}, radius_arcsec=7.0, n_fakes=6, use_static_check=False)
            self.assertEqual(res_null["verdict"], "refuted")
            self.assertGreaterEqual(res_null["fake_p_ge5"], 0.80)


if __name__ == "__main__":
    unittest.main()
