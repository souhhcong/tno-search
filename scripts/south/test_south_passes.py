"""CPU checks of the transitions between passes and the field runner."""
import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import numpy as np
import pandas as pd

from scripts.south import detections as D
from scripts.south import recovery as R
from scripts.south import run
from scripts.south import search as L
from scripts.south.catalogue import Patch
from scripts.south.test_doublets import separated_sky


class Passes(unittest.TestCase):
    def test_candidate_cache_requires_identical_inputs_and_intact_contents(self):
        sky = separated_sky()
        rows = (1, 3, 8, 12, 18)
        fits = {rows: (1., 70., np.arange(6, dtype=float), -70.)}
        calls = []

        def compute():
            calls.append(1)
            return 172, fits

        with tempfile.TemporaryDirectory() as tmp:
            def read(s, taken=(), source="initial"):
                cache = R.FitCache(Path(tmp), s, R.POLE, source)
                n, result = cache.run("local", (taken,), compute)
                self.assertEqual(n, 172)
                self.assertEqual(list(result), [rows])
                np.testing.assert_array_equal(result[rows][2], fits[rows][2])

            read(sky)
            read(sky)
            self.assertEqual(len(calls), 1)
            read(sky, (4, 8))
            read(sky, (4, 8), "changed")
            read(sky.slid(np.random.default_rng(2)), (4, 8), "changed")
            read(sky)
            sky.d.loc[0, "mag_auto"] += .05
            read(sky)
            sky.first[0] = False
            read(sky)
            self.assertEqual(len(calls), 7)
            (Path(tmp) / "local.fits-cache").write_bytes(b"incomplete")
            read(sky)
            self.assertEqual(len(calls), 8)


    def test_counts_on_rounding_boundary_follow_shifted_coordinates(self):
        sky = separated_sky()
        sky.pts["y"] = 0
        sky.pts["x"] = np.tile([0, 600, 1200, 1800], 5) / L.AS
        cache = R.SlideCounts(sky)
        self.assertTrue(cache.boundary)
        for seed in range(10):
            shifted = sky.slid(np.random.default_rng(seed))
            np.testing.assert_array_equal(cache.shifted(shifted), R.neighbours(shifted))
        with self.assertRaises(ValueError):
            cache.shifted(separated_sky())


    def test_residual_keeps_original_epoch_positions_and_rows(self):
        sky = separated_sky()
        sky.first[::3] = False
        sky.pts["x"] += .001
        original = np.arange(0, len(sky.d), 4)
        kept = np.setdiff1d(np.arange(len(sky.d)), original)
        selected = [{"rows": original.tolist()}]
        r = tuple(np.arange(0, len(kept), 3))
        value = (2., 100., np.zeros(6), 3.)
        with patch.object(L, "links_of", return_value=(1, {r: value})) as search:
            links, fits = R.second_pass(sky, selected)
        residual = search.call_args.args[0]
        self.assertEqual(residual.t0, sky.t0)
        self.assertIs(residual.watch, sky.watch)
        for attr in ("first", "pts", "night"):
            np.testing.assert_array_equal(getattr(residual, attr), getattr(sky, attr)[kept])
        self.assertEqual(links[0]["rows"], kept[list(r)].tolist())
        self.assertEqual(list(fits), [tuple(kept[list(r)])])
        self.assertIs(next(iter(fits.values())), value)

    def test_losing_a_night_disables_the_delta(self):
        sky = separated_sky()
        with patch.object(L, "links_of", return_value=(0, {})) as search:
            R.second_pass(sky, [{"rows": [0, 1, 2, 3, 6]}])
            self.assertEqual(search.call_args.kwargs, dict(longer=True, delta=False))
            R.second_pass(sky, [{"rows": [1, 5, 9, 13, 17]}])
            self.assertEqual(search.call_args.kwargs, dict(longer=True, delta=True))

    def test_both_extended_windows_contribute_to_time_eligibility(self):
        self.assertTrue(L.linkable([0, 150, 330, 850, 1600], 40))
        self.assertTrue(L.linkable([0, 55, 500, 555, 1100], 60))
        self.assertFalse(L.linkable([0, 55, 500, 555, 1100], 40))

    def test_stage_three_drops_only_an_outlying_sixth_night(self):
        sky = separated_sky()
        sky.night = np.array([0, 1, 2, 3, 4, 800] + list(range(801, 815)))
        old = tuple(range(6))
        good = old[:5]
        other = old[1:]
        state = np.array([.01, .01, .00005, 0., .025, 0.])
        fits = {old: (16., 40., state, 0.), good: (1., 40., state, 0.), other: (.1, 40., state, 0.)}
        self.assertEqual(R.reconsider(sky, [old], fits, None), [good])
        self.assertEqual(R.reconsider(sky, [old], fits, None, {0}), [old])


class FieldRunner(unittest.TestCase):
    def test_resume_mid_sky_and_pause_without_publishing_partial_rate(self):
        sky = separated_sky()
        sky.d["row"] = np.arange(len(sky.d)) + 100
        short = dict(rows=[0, 1, 2, 3, 4], nights=5, chi=1.)
        long = dict(rows=[2, 5, 6, 7, 8, 9], nights=6, chi=2.)
        with (tempfile.TemporaryDirectory() as tmp, patch.object(run, "OUT", Path(tmp)),
              patch.dict(run.AREAS, east=lambda: run.A.Area("east", 0., 0.)), patch.dict(run.SKIES, east=2),
              patch.object(run, "Watch"), patch.object(run, "cleaned"), patch.object(run.A, "skies", return_value=[sky, sky]),
              patch.object(R, "search", side_effect=[[short], InterruptedError, [long], [], [short]]) as search):
            path = Path(tmp) / "east"
            path.mkdir()
            planes = path / "chance.planes.json"
            final = path / "chance.json"
            with self.assertRaises(InterruptedError):
                run.chance("east")
            snapshot = json.loads(planes.read_text())
            self.assertEqual(snapshot["completed"][0][0]["rows"], list(range(100, 105)))
            run.chance("east", resume=True, stop_after=1)
            self.assertEqual(search.call_count, 3)
            self.assertFalse(planes.exists())
            self.assertFalse(final.exists())
            self.assertEqual(json.loads((path / "chance.partial.json").read_text()), [[6]])
            # Simulate interruption after the sky was written, before plane cleanup.
            run.write_json(planes, snapshot)
            run.chance("east", resume=True)
            self.assertEqual(search.call_count, 5)
            self.assertEqual(json.loads(final.read_text())["chance"], [[6], [5]])

    def test_invalid_stop_does_not_start_a_search(self):
        for n in (0, run.SKIES["east"] + 1):
            with self.assertRaises(ValueError):
                run.chance("east", stop_after=n)

    def test_noise_is_counted_across_tiles_and_per_distinct_chip(self):
        area = Patch("fixture", 0., 0., noisy=2)
        exposures = pd.DataFrame(dict(exposure=["a", "b"], filter="r", fwhm_exposure=1.))
        with tempfile.TemporaryDirectory() as tmp, patch.object(D, "OUT", Path(tmp)), patch.object(D.V, "all_exposures", return_value=exposures):
            root = Path(tmp) / area.name
            root.mkdir()
            for i in range(2):
                pd.DataFrame(dict(exposure=["a", "a", "b", "b"], ccdnum=[1, 1, 1, 2], flags=0, fwhm=1., mag_auto=21.)
                             ).to_parquet(root / f"tile{i}.parquet")
            self.assertEqual(D.noisy(area), {"a"})
            D.noisy.cache_clear()

    def test_resume_counts_each_finished_sky_once(self):
        with (tempfile.TemporaryDirectory() as tmp, patch.object(run, "OUT", Path(tmp)),
              patch.dict(run.AREAS, east=lambda: run.A.Area("east", 0., 0.)), patch.dict(run.SKIES, east=3),
              patch.object(run, "Watch"), patch.object(run, "cleaned"), patch.object(run.A, "skies", return_value=[]),
              patch.object(run.A, "links", side_effect=[[{"nights": 5}], []]) as link):
            path = Path(tmp) / "east"
            path.mkdir()
            checkpoint = path / "chance.partial.json"
            checkpoint.write_text("[[6]]")
            run.chance("east", resume=True)
            self.assertEqual([call.args[1][-1] for call in link.call_args_list], [1, 2])
            self.assertFalse(checkpoint.exists())
            result = json.loads((path / "chance.json").read_text())
            self.assertEqual(result["chance"], [[6], [5], []])
            self.assertEqual(result["per_search"], 2 / 3)
