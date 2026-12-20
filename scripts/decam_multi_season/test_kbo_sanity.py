"""Fast CPU-only unit tests for kbo_sanity.py (pure synthetic cutouts, no disk dataset needed)."""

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
from decam_multi_season import multiseason_search_v17 as ms17  # noqa: E402
from decam_multi_season import verify_leads as vl  # noqa: E402


def _make_wcs_header(fwhm: float = 4.0) -> fits.Header:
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
    h["CRVAL1"] = 10.0
    h["CRVAL2"] = -20.0
    h["CD1_1"] = -0.263 / 3600.0
    h["CD1_2"] = 0.0
    h["CD2_1"] = 0.0
    h["CD2_2"] = 0.263 / 3600.0
    h["FWHM"] = fwhm
    h["GAINA"] = 4.0
    return h


def _write_synthetic_dataset(root: Path, n_nights: int = 12, flux_adu: float = 120.0, fwhm: float = 4.0, zp: float = 30.0) -> tuple[Path, Path]:
    cuts = root / "cuts"
    hdrs = root / "hdr"
    cuts.mkdir(parents=True)
    hdrs.mkdir(parents=True)
    rng = np.random.default_rng(12345)
    hdr = _make_wcs_header(fwhm=fwhm)
    hdr_str = hdr.tostring()
    for i in range(n_nights):
        exp = 300000 + i
        season = 2014 + (i % 3)
        img = rng.normal(100.0, 5.0, size=(129, 129)).astype(np.float32)
        ks._inject_gaussian(img, 64.0, 64.0, fwhm, flux_adu, gain=0.0, rng=rng)
        mask = np.zeros((129, 129), dtype=np.int32)
        meta = {
            "obj": "2015 TEST1",
            "exp": exp,
            "band": "r",
            "mjd": 56900.0 + i * 10.0,
            "ra": 10.0,
            "dec": -20.0,
            "night": 56900 + i * 10,
            "season": season,
        }
        np.savez_compressed(
            cuts / f"{exp}_2015TEST1.npz",
            image=img,
            mask=mask,
            x=np.float64(64.0),
            y=np.float64(64.0),
            x0=np.int64(0),
            y0=np.int64(0),
            metadata=json.dumps(meta),
            header=hdr_str,
        )
        (hdrs / f"{exp}.json").write_text(json.dumps([{"EXPNUM": exp, "FILTER": "r DECam", "MAGZERO": zp}]))
    return cuts, hdrs


class TestKboSanity(unittest.TestCase):
    def test_cutout_to_psi_phi_recovers_snr(self):
        rng = np.random.default_rng(7)
        fwhm = 4.0
        sig = fwhm / 2.35482
        noise = 5.0
        # Target peak SNR ~ 8.0 for matched filter: F = snr * noise * 2 * sqrt(pi) * sig
        flux = 8.0 * noise * 2.0 * np.sqrt(np.pi) * sig
        img = rng.normal(100.0, noise, size=(129, 129)).astype(np.float32)
        mask = np.zeros((129, 129), dtype=np.int32)

        # Blank sky should have z MAD near 1.0
        psi0, phi0, ok0, sky, mad = ks.cutout_to_psi_phi(img, mask, fwhm, flux, 64.0, 64.0)
        z0 = psi0[ok0] / np.sqrt(phi0[ok0])
        z_mad = 1.4826 * float(np.median(np.abs(z0 - np.median(z0))))
        self.assertAlmostEqual(sky, 100.0, delta=0.5)
        self.assertAlmostEqual(mad, noise, delta=0.5)
        self.assertGreater(z_mad, 0.85)
        self.assertLess(z_mad, 1.15)

        # Inject 8-sigma Gaussian at center
        ks._inject_gaussian(img, 64.0, 64.0, fwhm, flux, gain=0.0, rng=rng)
        psi1, phi1, ok1, _, _ = ks.cutout_to_psi_phi(img, mask, fwhm, flux, 64.0, 64.0, sky=sky, mad=mad)
        self.assertTrue(bool(ok1[64, 64]))
        snr_got = float(psi1[64, 64] / np.sqrt(phi1[64, 64]))
        self.assertGreater(snr_got, 6.0)
        self.assertLess(snr_got, 10.5)

    def test_score_and_vet_clean_vs_diffuse_pedestal(self):
        rng = np.random.default_rng(11)
        yy, xx = np.mgrid[-24:25, -24:25]
        r2 = xx * xx + yy * yy
        psf = np.exp(-0.5 * r2 / (1.8 ** 2))
        stamps_psi, stamps_phi, seasons = [], [], []
        for i in range(12):
            phi = np.ones((49, 49), dtype=np.float32)
            # Total SNR ~ 8.5 across 12 nights -> ~2.45/night
            psi = (2.45 * psf + rng.normal(0.0, 1.0, size=(49, 49))).astype(np.float32)
            stamps_psi.append(psi)
            stamps_phi.append(phi)
            seasons.append(2014 + (i % 3))

        c1 = ks.score_and_vet_stamps(stamps_psi, stamps_phi, seasons)
        self.assertGreater(c1["raw_score"], 6.5)
        self.assertFalse(c1["ring_vetoed"])
        self.assertLess(abs(c1["ring_med"]), 0.6)
        self.assertLess(abs(c1["ring_mad"] - 1.0), 0.35)

        # Diffuse pedestal (+2.0 sigma per stacked map) must be penalized by ring vetting
        ped_psi = [p + np.float32(2.0 / np.sqrt(12.0)) for p in stamps_psi]
        c1_ped = ks.score_and_vet_stamps(ped_psi, stamps_phi, seasons)
        self.assertGreater(c1_ped["ring_med"], 1.5)
        self.assertGreater(c1_ped["ring_delta"], 1.0)

    def test_check2_and_check3_synthetic_end_to_end(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            cuts, hdrs = _write_synthetic_dataset(root, n_nights=12, flux_adu=120.0, fwhm=4.0, zp=30.0)
            mr = 30.0 - 2.5 * np.log10(120.0)
            orb = {"mpc": "2015 TEST1", "m_r": mr, "g-r": 0.65, "r-i": 0.5, "r-z": 0.75, "amp": 0.1, "d": 35.0, "class": "Classical"}
            zp_by_exp, zp_by_band = ks.load_hdr_zeropoints(hdrs)
            res = ks.analyze_object(
                "2015 TEST1",
                sorted(cuts.glob("*.npz")),
                orb,
                zp_by_exp,
                zp_by_band,
                root / "no_des_y6",
                allowed_bands="griz",
                n_fakes=6,
                min_nights=4,
            )
            self.assertIsNotNone(res)
            ratio = res["c2"]["real_to_fake"]
            self.assertIsNotNone(ratio)
            self.assertGreater(ratio, 0.75)
            self.assertLess(ratio, 1.25)
            self.assertLess(abs(res["c2"]["blank_median"]), 2.0)

            # Check 3: clean synthetic multi-season KBO should be triaged as priority
            triaged = vl.triage_leads([res["real_lead"]], use_physics=True)
            self.assertEqual(triaged[0]["tier"], "priority")

            # Diffuse glow should be rejected as likely_noise (bad_psf)
            glow_psi = [np.full((49, 49), 2.5 / np.sqrt(12.0), dtype=np.float32) for _ in range(12)]
            glow_phi = [np.ones((49, 49), dtype=np.float32) for _ in range(12)]
            glow_phys = ms17.stamp_physics(glow_psi, glow_phi, [2.5 / np.sqrt(12.0)] * 12)
            glow_lead = {**res["real_lead"], "id": "glow", "score": 8.0, "margin": 2.0, **glow_phys}
            glow_tri = vl.triage_leads([glow_lead], use_physics=True)
            self.assertEqual(glow_tri[0]["tier"], "likely_noise")
            self.assertIn("bad_psf", glow_tri[0]["flags"])

    def test_capped_check3_survives_single_night_field_star(self):
        rng = np.random.default_rng(23)
        yy, xx = np.mgrid[-24:25, -24:25]
        psf = np.exp(-0.5 * (xx * xx + yy * yy) / (1.8 ** 2))
        star = np.exp(-0.5 * ((xx - 5) ** 2 + yy * yy) / (1.8 ** 2))
        stamps_psi, stamps_phi, seasons = [], [], []
        for i in range(12):
            phi = np.ones((49, 49), dtype=np.float32)
            psi = (2.5 * psf + rng.normal(0.0, 1.0, size=(49, 49))).astype(np.float32)
            if i == 3:
                psi += (50.0 * star).astype(np.float32)
            stamps_psi.append(psi)
            stamps_phi.append(phi)
            seasons.append(2014 + (i % 3))

        c1 = ks.score_and_vet_stamps(stamps_psi, stamps_phi, seasons)
        phys_cap = ms17.stamp_physics(ks._cap_stamps(stamps_psi, stamps_phi), stamps_phi, c1["night_snrs"])
        lead = ks._make_lead("star_near", 10.0, -20.0, c1, phys_cap)
        tri = vl.triage_leads([lead], use_physics=True)
        self.assertEqual(tri[0]["tier"], "priority")

    def test_sealed_e2_rejected(self):
        with self.assertRaises(SystemExit):
            ks.load_kbo_dataset(Path("data/common/field_runs/e2/cuts"))
        with self.assertRaises(SystemExit):
            ks._check_not_e2("e2_t+00+00")


if __name__ == "__main__":
    unittest.main()
