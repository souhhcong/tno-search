"""Offline unit tests for scripts/decam_multi_season/verify_leads.py."""

from __future__ import annotations

import sys
import tempfile
import unittest
from pathlib import Path
from unittest import mock

import numpy as np

sys.path.insert(0, str(next(p for p in Path(__file__).resolve().parents if p.name == "scripts")))
import codepaths  # noqa: E402

codepaths.add()

from decam_multi_season import verify_leads as vl  # noqa: E402


class VerifyLeadsTest(unittest.TestCase):
    def test_parse_skybot_text(self):
        sample = "\n".join(
            [
                "# Num | Name | RA | DE | Class | Mv | Err",
                "12345 | (2015 AB1) | 13 46 32.10 | -12 04 42.6 | KBO | 23.4 | 0.2",
                "67890 | Ceres | 13 50 00.00 | +01 30 00.0 | MB | 8.2 | 0.1",
            ]
        )
        objs = vl.parse_skybot_text(sample)
        self.assertEqual(len(objs), 2)
        self.assertEqual(objs[0]["name"], "(2015 AB1)")
        self.assertAlmostEqual(objs[0]["ra"], 206.63375, places=4)
        self.assertAlmostEqual(objs[0]["dec"], -12.0785, places=4)
        self.assertEqual(objs[0]["mag"], 23.4)
        self.assertAlmostEqual(objs[1]["dec"], 1.5, places=4)

    def test_deduplicate_and_triage(self):
        dets = [
            {
                "tile": "t-02+03",
                "score": 8.11,
                "cutoff": 7.35,
                "margin": 0.76,
                "ra": 206.6338,
                "dec": -12.0785,
                "dist_au": 198.0,
                "n_seasons": 3,
                "branch": "3s+",
                "steady": True,
                "ring_med": 0.03,
                "ring_mad": 0.95,
                "without_best_night": 7.41,
                "season_scores": {"2014": 5.04, "2015": 5.42, "2016": 3.53},
            },
            {
                "tile": "t-01+03",
                "score": 7.90,
                "cutoff": 7.35,
                "margin": 0.55,
                "ra": 206.6343,
                "dec": -12.0785,
                "dist_au": 200.0,
                "n_seasons": 3,
                "branch": "3s+",
                "steady": True,
                "ring_med": 0.1,
                "ring_mad": 1.0,
                "without_best_night": 7.1,
                "season_scores": {"2014": 4.9, "2015": 5.1, "2016": 3.4},
            },
            {
                "tile": "t+00+00",
                "score": 9.0,
                "cutoff": 7.2,
                "margin": 1.8,
                "ra": 207.0,
                "dec": -12.0,
                "dist_au": 45.0,
                "n_seasons": 3,
                "branch": "3s+",
                "steady": True,
                "ring_med": 0.0,
                "ring_mad": 1.0,
                "without_best_night": 8.0,
                "season_scores": {"2014": 6.0, "2015": 6.0, "2016": 6.0},
            },
            {
                "tile": "t-02-01",
                "score": 7.4,
                "cutoff": 7.2,
                "margin": 0.2,
                "ra": 205.0,
                "dec": -11.0,
                "dist_au": 374.0,
                "n_seasons": 1,
                "branch": "1s",
                "steady": False,
                "ring_med": 0.0,
                "ring_mad": 1.0,
                "without_best_night": 4.0,
                "season_scores": {"2015": 7.9},
            },
        ]
        dedup = vl.deduplicate_leads(dets, dedup_arcsec=5.0)
        self.assertEqual(len(dedup), 3)
        known = [{"name": "2015 TEST", "class": "KBO", "mag": 23.0, "ra": 207.001, "dec": -12.0}]
        triaged = vl.triage_leads(dedup, known, match_arcsec=30.0)
        tiers = {d["tile"]: d["tier"] for d in triaged}
        self.assertEqual(tiers["t-02+03"], "priority")
        self.assertEqual(tiers["t+00+00"], "known_object")
        self.assertEqual(tiers["t-02-01"], "secondary")
        prim = next(d for d in triaged if d["tile"] == "t-02+03")
        self.assertEqual(len(prim["duplicates"]), 1)
        legacy = vl.triage_leads(dedup, known, match_arcsec=30.0, use_physics=False)
        self.assertEqual({d["tile"]: d["tier"] for d in legacy}["t-02-01"], "likely_noise")

        report = {
            "meta": {"field": "f209-01", "ra": 206.9, "dec": -12.5, "ref_mjd": 57132.1},
            "radius_deg": 1.15,
            "summary": {"tiles_total": 70, "tiles_with_detections": 3, "raw_detections": 4, "deduplicated_leads": 3, "tiers": {"priority": 1, "known_object": 1, "secondary": 1}, "skybot_objects": 1},
            "leads": triaged,
        }
        md = vl.format_markdown(report)
        self.assertIn("**priority**", md)
        self.assertIn("2015 TEST", md)
        self.assertIn("Unused epochs", md)

    def test_local_archive_cone_and_unused_coverage(self):
        with tempfile.TemporaryDirectory() as tmp:
            csv_p = Path(tmp) / "decam.csv"
            csv_p.write_text(
                "\n".join(
                    [
                        "ra_center,dec_center,archive_filename,dateobs_center,caldat,ifilter,exposure,depth,seeing,proposal,md5sum",
                        "206.6,-12.0,/a/c4d_150420_010000_ooi_i_v1.fits.fz,2015-04-20T01:00:00Z,2015-04-19,i DECam,90,23.5,1.1,2015A,aaa",
                        "206.6,-12.0,/a/c4d_150420_010000_ooi_i_v2.fits.fz,2015-04-20T01:00:00Z,2015-04-19,i DECam,90,23.5,1.1,2015A,bbb",
                        "206.7,-12.1,/a/c4d_180420_010000_ooi_r_v1.fits.fz,2018-04-20T01:00:00Z,2018-04-19,r DECam,90,23.5,1.1,2018A,ccc",
                        "220.0,-12.0,/a/c4d_180420_020000_ooi_r_v1.fits.fz,2018-04-20T02:00:00Z,2018-04-19,r DECam,90,23.5,1.1,2018A,ddd",
                    ]
                )
                + "\n"
            )
            rows = vl.load_local_archive_cone(206.6, -12.0, 1.15, csv_path=csv_p)
            self.assertEqual(len(rows), 2)
            summary, unused = vl.check_archive_unused_epochs(
                206.6, -12.0, 1.15, set(), Path(tmp) / "cache.json", csv_path=csv_p
            )
            self.assertEqual(summary["unused_total"], 2)
            leads = [
                {
                    "tile": "t-02+03",
                    "ra": 206.6,
                    "dec": -12.0,
                    "tile_ra": 206.6,
                    "tile_dec": -12.0,
                    "dist_au": 200.0,
                    "e0": 0.0,
                    "n0": 0.0,
                    "ve": 0.0,
                    "vn": 0.0,
                    "season_scores": {"2014": 5.0, "2015": 5.4, "2016": 3.5},
                }
            ]
            with mock.patch("decam_multi_season.v13_multiseason._offsets_custom", return_value=np.zeros((2, 2))):
                vl.attach_unused_epoch_coverage(leads, unused, 57132.1)
            self.assertEqual(leads[0]["unused_exposures_total"], 2)
            self.assertEqual(leads[0]["unused_same_season"], 1)
            self.assertEqual(leads[0]["unused_extrapolated"], 1)
            self.assertEqual(leads[0]["unused_nights_total"], 2)

    def test_stamp_physics_checks(self):
        from decam_multi_season.multiseason_search_v17 import stamp_physics

        dy, dx = np.mgrid[-24:25, -24:25]
        r = np.hypot(dy, dx)
        phi_ok = np.ones((49, 49), dtype=np.float32)

        # Clean Gaussian PSF (sigma=2.4, peak=8.0) split across 4 nights
        z_clean = 8.0 * np.exp(-0.5 * (r / 2.4) ** 2)
        m_clean = stamp_physics([z_clean / 2.0] * 4, [phi_ok] * 4, [4.0] * 4)
        self.assertEqual(m_clean["edge_mask_frac"], 0.0)
        self.assertLess(m_clean["dipole_ratio"], 0.2)
        self.assertLess(m_clean["psf_rchi2"], 0.5)
        self.assertTrue(1.6 <= m_clean["psf_sigma"] <= 3.6)
        self.assertLess(abs(m_clean["psf_bg_med"]), 0.2)

        # Masked border (lower half masked on all positive nights)
        phi_edge = phi_ok.copy()
        phi_edge[25:, :] = 0.0
        m_edge = stamp_physics([z_clean / 2.0] * 4, [phi_edge] * 4, [4.0] * 4)
        self.assertGreater(m_edge["edge_mask_frac"], 0.3)

        # Dipole (peak +8 at centre, trough -6 at dx=4)
        z_dip = 8.0 * np.exp(-0.5 * (r / 2.0) ** 2) - 6.0 * np.exp(-0.5 * (np.hypot(dy, dx - 4) / 2.0) ** 2)
        m_dip = stamp_physics([z_dip / 2.0] * 4, [phi_ok] * 4, [4.0] * 4)
        self.assertGreater(m_dip["dipole_ratio"], 0.55)
        self.assertLess(m_dip["stamp_min_z"], -4.0)

        # Flat bright glow and 1-px cosmic ray
        z_glow = np.full((49, 49), 6.0, dtype=np.float32)
        m_glow = stamp_physics([z_glow / 2.0] * 4, [phi_ok] * 4, [4.0] * 4)
        self.assertGreater(m_glow["psf_bg_med"], 0.8)

        z_cr = np.zeros((49, 49), dtype=np.float32)
        z_cr[24, 24] = 8.0
        m_cr = stamp_physics([z_cr / 2.0] * 4, [phi_ok] * 4, [4.0] * 4)
        self.assertLess(m_cr["psf_sigma"], 1.2)

        # Bright PSF-like source (peak=35, sigma=2.4) with slight Moffat wings must not trigger bad_psf
        z_bright = 35.0 * (1.0 + (r / 3.4) ** 2) ** (-2.5)
        m_bright = stamp_physics([z_bright / 2.0] * 4, [phi_ok] * 4, [17.5] * 4)
        bright_lead = {
            "tile": "t_bright",
            "ra": 206.6,
            "dec": -12.0,
            "score": 35.0,
            "cutoff": 7.2,
            "margin": 27.8,
            "n_seasons": 3,
            "branch": "3s+",
            "steady": True,
            "ring_med": 0.0,
            "ring_mad": 1.0,
            "without_best_night": 30.0,
            **m_bright,
        }
        bright_res = vl.triage_leads([bright_lead], use_physics=True)[0]
        self.assertNotIn("bad_psf", bright_res["flags"])
        self.assertEqual(bright_res["tier"], "priority")

        # Verify triage_leads use_physics toggle and tightened edge_masked threshold (> 0.02)
        base_lead = {
            "tile": "t1",
            "ra": 206.6,
            "dec": -12.0,
            "score": 8.0,
            "cutoff": 7.2,
            "margin": 0.8,
            "n_seasons": 3,
            "branch": "3s+",
            "steady": True,
            "ring_med": 0.0,
            "ring_mad": 1.0,
            "without_best_night": 7.0,
            **{**m_edge, "edge_mask_frac": 0.025},
        }
        old = vl.triage_leads([base_lead], use_physics=False)[0]
        new = vl.triage_leads([base_lead], use_physics=True)[0]
        self.assertEqual(old["tier"], "priority")
        self.assertEqual(new["tier"], "likely_noise")
        self.assertIn("edge_masked", new["flags"])

        # High psf_rchi2 alone or high_ring_med with clean stamp must NOT reject real point-source leads
        rchi_lead = {
            **base_lead,
            "tile": "t_rchi",
            "edge_mask_frac": 0.0,
            "dipole_ratio": 0.1,
            "stamp_min_z": -1.0,
            "psf_rchi2": 5.0,
            "psf_sigma": 2.4,
            "psf_bg_med": 0.1,
        }
        rchi_res = vl.triage_leads([rchi_lead], use_physics=True)[0]
        self.assertNotIn("bad_psf", rchi_res["flags"])
        self.assertEqual(rchi_res["tier"], "priority")

        ring_lead = {**rchi_lead, "tile": "t_ring", "psf_rchi2": 1.0, "ring_med": 0.85}
        ring_res = vl.triage_leads([ring_lead], use_physics=True)[0]
        self.assertIn("high_ring_med", ring_res["flags"])
        self.assertEqual(ring_res["tier"], "priority")

        # Diffuse glow (wide sigma or high background) triggers bad_psf -> likely_noise
        for glow_patch in ({"psf_sigma": 6.0}, {"psf_bg_med": 2.5}):
            glow_res = vl.triage_leads([{**rchi_lead, "psf_rchi2": 1.0, **glow_patch}], use_physics=True)[0]
            self.assertIn("bad_psf", glow_res["flags"])
            self.assertEqual(glow_res["tier"], "likely_noise")

        # Real KBO crossing a bright unmasked star on 1 night (5 clean PSF nights + 1 whiteout) is rescued
        z_night = 4.0 * np.exp(-0.5 * (r / 2.2) ** 2)
        z_whiteout = np.full((49, 49), 14.0, dtype=np.float32)
        m_star = stamp_physics([z_night] * 5 + [z_whiteout], [phi_ok] * 6, [4.0] * 5 + [14.0])
        self.assertTrue(1.6 <= m_star["psf_sigma"] <= 3.6)
        self.assertLess(abs(m_star["psf_bg_med"]), 0.5)
        star_res = vl.triage_leads([{**rchi_lead, "score": 14.7, "margin": 7.5, **m_star}], use_physics=True)[0]
        self.assertEqual(star_res["tier"], "priority")

        # 1-night whiteout halo artifact with empty clean nights must NOT be rescued
        z_empty = np.zeros((49, 49), dtype=np.float32)
        m_halo1 = stamp_physics([z_empty] * 5 + [z_whiteout], [phi_ok] * 6, [0.0] * 5 + [14.0])
        self.assertGreater(m_halo1["psf_bg_med"], 2.0)
        halo1_res = vl.triage_leads([{**rchi_lead, "score": 5.7, "margin": 0.5, **m_halo1}], use_physics=True)[0]
        self.assertIn("bad_psf", halo1_res["flags"])
        self.assertEqual(halo1_res["tier"], "likely_noise")

    def test_summarize_field_health_and_markdown(self):
        tiles = [
            {
                "tile": "t+00+00",
                "covered": 0.78,
                "mask_stats": {
                    "masked_frac": 0.005,
                    "anchor_masked_frac": 0.012,
                    "patch_masked_frac": 0.008,
                    "max_night_hi_frac": 0.006,
                },
            },
            {
                "tile": "t+01+00",
                "covered": 0.52,
                "mask_stats": {
                    "masked_frac": 0.030,
                    "anchor_masked_frac": 0.085,
                    "patch_masked_frac": 0.062,
                    "max_night_hi_frac": 0.041,
                },
            },
            {
                "tile": "t+02+00",
                "covered": 0.74,
                "mask_stats": {"masked_frac": 0.031},  # legacy result without anchor_masked_frac
            },
        ]
        health = vl.summarize_field_health(tiles)
        self.assertEqual(health["tiles_checked"], 3)
        self.assertEqual(health["flagged_count"], 2)
        flagged_names = [r["tile"] for r in health["flagged_tiles"]]
        self.assertEqual(flagged_names[0], "t+01+00")
        self.assertIn("t+02+00", flagged_names)
        self.assertEqual(set(health["flagged_tiles"][0]["reasons"]), {
            "anchor_mask=8.5%", "patch_mask=6.2%", "night_hi=4.1%", "covered=0.52",
        })
        self.assertEqual(health["flagged_tiles"][1]["reasons"], ["masked_frac=3.1%"])

        md = vl.format_markdown({
            "meta": {"field": "f219-02", "ra": 215.9, "dec": -16.1, "ref_mjd": 56775.0},
            "radius_deg": 1.15,
            "summary": {
                "raw_detections": 0,
                "tiles_with_detections": 0,
                "tiles_total": 3,
                "deduplicated_leads": 0,
                "tiers": {},
                "skybot_objects": 0,
            },
            "health": health,
            "leads": [],
        })
        self.assertIn("Field health (3 tiles)", md)
        self.assertIn("Health warnings (2 tiles)", md)
        self.assertIn("t+01+00", md)

    def test_bright_health_and_preflight_tile_selection(self):
        import x2_three
        import x2_three_check

        # Clean healthy recovery
        mags = [23.1] * 12 + [23.8] * 12
        hits = [True] * 10 + [False] * 2 + [True] * 10 + [False] * 2
        near5 = list(hits)
        raw_an = [5] * 24
        msk_an = [5] * 24
        ok = x2_three_check.evaluate_bright_health(mags, hits, near5_hits=near5, raw_anchor_n=raw_an, msk_anchor_n=msk_an)
        self.assertTrue(ok["bright_completeness"])
        self.assertTrue(ok["no_bright_inversion"])
        self.assertEqual(ok["miss_breakdown"]["below_cutoff"], 4)

        # Bright-end inversion + each miss category
        mags2 = [23.2] * 12 + [23.8] * 12
        hits2 = [True] * 7 + [False] * 5 + [True] * 12  # 58.3% vs 100%
        near5_2 = [True] * 7 + [False, False, True, False, False] + [True] * 12
        raw_an2 = [5] * 7 + [0, 5, 5, 5, 5] + [5] * 12
        msk_an2 = [5] * 7 + [0, 1, 5, 5, 5] + [5] * 12
        bad = x2_three_check.evaluate_bright_health(mags2, hits2, near5_hits=near5_2, raw_anchor_n=raw_an2, msk_anchor_n=msk_an2)
        self.assertFalse(bad["no_bright_inversion"])
        self.assertEqual(bad["miss_breakdown"], {
            "anchor_gap": 1,
            "masked_out": 1,
            "centroid_shift": 1,
            "below_cutoff": 2,
        })

        # Low bright completeness
        mags3 = [23.2] * 10 + [23.8] * 10
        hits3 = [True] * 5 + [False] * 5 + [True] * 5 + [False] * 5
        low = x2_three_check.evaluate_bright_health(mags3, hits3)
        self.assertFalse(low["bright_completeness"])

        # Preflight tile selection picks best + median (preferring t+00+00 when in middle third)
        tiles = [
            {"tile": "t+01+01", "coverage": 0.90},
            {"tile": "t+01+00", "coverage": 0.80},
            {"tile": "t+00+00", "coverage": 0.72},
            {"tile": "t+00+01", "coverage": 0.65},
            {"tile": "t+02+02", "coverage": 0.50},
        ]
        self.assertEqual(x2_three.select_preflight_tiles(tiles), ["t+01+01", "t+00+00"])

    def test_x2_strip_schedule_and_cli_args(self):
        from types import SimpleNamespace
        import x2_strip
        import x2_three

        # Synthetic 2D tile grid matching 14_18 dimensions
        wins = {}
        for j in range(5):
            y0 = 100 + j * 1200
            wins[f"t+00{j:+03d}"] = ((0, 18000, y0, y0 + 4600), [0.0, 0.0])
        layer = SimpleNamespace(
            dims=(18200, 10000),
            windows=wins,
            rows=lambda: (100, 9500),
            rect=lambda b: (0, 18200, b[0], b[1]),
        )
        s19 = list(x2_strip.schedule(layer, list(wins), strip_pixels=19_000_000))
        s36 = list(x2_strip.schedule(layer, list(wins), strip_pixels=36_000_000))
        self.assertGreater(len(s19), len(s36))
        # Verify zero gaps covering [100, 9500)
        for sched in (s19, s36):
            cur = 100
            for _, (a, b), _ in sched:
                self.assertEqual(a, cur)
                cur = b
            self.assertEqual(cur, 9500)

        self.assertEqual(x2_three.parse_run_args(["--mode", "strip", "--skip-preflight", "t+00+00"]), (["t+00+00"], True, "strip"))
        self.assertEqual(x2_three.parse_run_args(["t+00+00", "t+01+00"]), (["t+00+00", "t+01+00"], False, "tile"))
        with self.assertRaises(ValueError):
            x2_three.parse_run_args(["--mode", "bogus"])

    def test_x2_strip_drops_nights_empty_in_tile(self):
        import numpy as np
        import x2_strip
        from decam_multi_season.v13_multiseason import SeasonLayer

        phi = np.zeros((4, 6, 5), np.float32)
        phi[0, 2, 2] = 1.0
        phi[2] = 1.0
        psi = np.arange(phi.size, dtype=np.float32).reshape(phi.shape)
        mjd = np.array([57000.1, 57001.1, 57002.1, 57003.1])
        layer = SeasonLayer("2016", mjd, psi, phi, 1.0, 2.0, 0.27, np.array([2, 2, 2, 2]))
        out, meta = x2_strip.drop_empty_nights(layer, {"nights": 4, "covered": 0.5})
        np.testing.assert_array_equal(out.mjd, mjd[[0, 2]])
        np.testing.assert_array_equal(out.psi, psi[[0, 2]])
        np.testing.assert_array_equal(out.season_ids, [2, 2])
        self.assertEqual((out.origin_e, out.origin_n, out.pix), (1.0, 2.0, 0.27))
        self.assertEqual(meta, {"nights": 2, "covered": 0.5, "empty_nights_dropped": 2})
        same, meta2 = x2_strip.drop_empty_nights(out, {"nights": 2})
        self.assertIs(same, out)
        self.assertEqual(meta2, {"nights": 2})
        with self.assertRaises(ValueError):
            x2_strip.drop_empty_nights(SeasonLayer("2016", mjd, psi, np.zeros_like(phi), 0, 0, 0.27, mjd * 0), {})

    def test_e2_guard(self):
        with self.assertRaisesRegex(SystemExit, "sealed"):
            vl._check_not_e2("data/common/field_runs/e2/raw")
        with self.assertRaisesRegex(SystemExit, "sealed"):
            vl._check_not_e2("e2")


if __name__ == "__main__":
    unittest.main()
