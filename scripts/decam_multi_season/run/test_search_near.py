"""CPU checks for the sixteen-night DES search."""
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import numpy as np

import near_des
import search_near
import search_tile


class NearSearchTest(unittest.TestCase):
    def test_partial_gpu_chunks_do_not_cross_groups(self):
        jobs = near_des.chunks(np.array([4, 5]), np.array([6, 7]), np.array([1, 0]), np.array([0, 32, 65]))
        self.assertEqual(jobs.tolist(), [[4, 6, 32, 64], [4, 6, 64, 65], [5, 7, 0, 32]])

    def test_nearest_extra_nights_keep_their_planes(self):
        def maps(days):
            mjd = 57702. + np.array(days)
            cube = mjd[:, None, None]
            return dict(mjd=mjd, psi=cube, phi=cube+1, pix=.5, ref=57702.)

        anchor = maps(range(8))
        extra = maps(range(-10, 0))
        layer = search_near.combine(anchor, extra)
        np.testing.assert_equal(layer.mjd[8:], extra["mjd"][2:])
        np.testing.assert_equal(layer.psi[:, 0, 0], layer.mjd)
        np.testing.assert_equal(layer.phi[:, 0, 0], layer.mjd+1)
        with self.assertRaises(ValueError):
            search_near.combine(anchor, anchor)

    def test_defer_anti_until_needed(self):
        batch = SimpleNamespace(detector=near_des.NearDES())
        layers = [SimpleNamespace(name="2016", mjd=np.arange(16))]
        orders = list(range(30))
        def run(*args, anti=False, order=None, **kwargs):
            if anti:
                return [{"score": 8.}]
            return [{"score": 6.5}] if order is None else [{"score": 7.}]*4

        with patch.object(search_tile, "_covered_fraction", return_value=.85), \
                patch.object(search_tile, "_run_v17", side_effect=run) as calls:
            _, cutoff, info = search_tile._fast_search({}, layers, orders, batch, True)
            self.assertIsNone(cutoff)
            self.assertEqual(info["controls_run"], 1)
            self.assertFalse(calls.call_args.kwargs["anti"])
            _, cutoff, full = search_tile._fast_search({}, layers, orders, batch, False)
            self.assertGreaterEqual(cutoff, info["cutoff_lower_bound"])
            self.assertEqual(full["controls_run"], 31)
            self.assertTrue(calls.call_args.kwargs["anti"])

    def test_mapped_reads_match_selected_nights(self):
        import tempfile
        from pathlib import Path
        import map_files

        cube = np.arange(80, dtype=np.float32).reshape(5, 4, 4)
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "nightly.npz"
            np.savez(path, psi=cube, phi=cube+20)
            src = map_files.read_npz(path, mmap=True)["phi"]
            dest = np.empty((3, 4, 4), np.float32)
            search_near.read_planes(src, [4, 0, 2], dest)
            np.testing.assert_equal(dest, cube[[4, 0, 2]]+20)

    def test_field_budget_and_noisy_tile_fallback(self):
        rows = [dict(field="e1", tile=f"t{i:02}", anchor=f"a{i}", extra=f"b{i}") for i in range(32)]

        area = 31*.8/36
        noise = [s for i in range(31) for s in [6.9+i/1000] + [6.1] * 10]
        cutoff = search_near.tail_cutoff(noise, area, search_tile.OP_FAR)

        def sample(row, i, count):
            self.assertEqual(count, 1)
            self.assertEqual(row, rows[i])
            scores = [10.] * 20 if i == 31 else [6.9+i/1000] + [6.1] * 10
            info = dict(row, controls=[scores], covered=.8, shuffle_seed=i,
                        search_seconds=2, map_and_search_seconds=3)
            return info, [], [dict(score=cutoff-1e-6), dict(score=cutoff+1e-6)]

        with patch.object(search_near, "field_sample", side_effect=sample), \
                patch.object(search_near, "search", return_value=dict(search_seconds=4, map_and_search_seconds=6)) as own, \
                patch.object(search_tile, "use"), patch.object(search_tile, "merge", side_effect=lambda c, _: c), \
                patch("builtins.print"):
            results = list(search_near.field_search(rows[::-1]))
        own.assert_called_once_with(rows[31], False)
        self.assertEqual(results[-1]["calibration"], "individual")
        self.assertEqual(results[-1]["search_seconds"], 6)
        self.assertAlmostEqual(results[0]["field_control_area_deg2"], 31*.8/36)
        above = sum(s > cutoff for s in noise)
        self.assertEqual(results[0]["field_controls_above"], above)
        self.assertAlmostEqual(results[0]["cutoff"], cutoff)
        self.assertEqual(results[0]["leads"], [dict(score=cutoff+1e-6)])
        self.assertEqual(sum(r["controls_above"] for r in results[:-1]), above)

    def test_tail_cutoff_reaches_the_asked_rate(self):
        rng = np.random.default_rng(3)
        # exp(-(score² - 36)/2 / .9), 200 per square degree above 6
        scores = np.sqrt(36 + 2*.9*rng.exponential(size=200*1000))
        self.assertAlmostEqual(np.mean(scores > search_near.tail_cutoff(scores, 1000, 5.))*200, 5., delta=.2)
        with self.assertRaises(ValueError):
            search_near.tail_cutoff([5.]*1000 + [6.5]*20, 1., 5.)

    def test_field_must_be_unique_and_unmixed(self):
        row = dict(field="e1", tile="a", anchor="map", extra="other")
        for second in (row, dict(row, field="c2"), dict(row, tile="b")):
            with self.assertRaises(ValueError):
                list(search_near.field_search([row, second]))
