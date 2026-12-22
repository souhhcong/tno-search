"""Offline checks for stamp collection, labels and calibrated retention."""
import json
from pathlib import Path
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import numpy as np
from scipy.ndimage import map_coordinates

import near_stamps
import near_verifier as verify
import peak_comparison


class ExampleTests(unittest.TestCase):
    def test_dual_input_adds_the_scaled_signal_once(self):
        raw = np.ones((2, 2, 16, 49, 49), np.float32)
        raw[0, 0, :, 24, 24] *= 3.
        raw[1, 1, 3] = 0.
        data = dict(x=verify.images(raw), peak=verify.images(raw, normalize_peak=True))
        self.assertNotIn("dual", peak_comparison.views(data, False))
        dual = peak_comparison.views(data, True)["dual"]
        self.assertEqual(dual.shape, (2, 17, 25, 25, 3))
        np.testing.assert_array_equal(dual[..., :2], data["x"])
        np.testing.assert_array_equal(dual[..., 2], data["peak"][..., 0])
        np.testing.assert_array_equal(dual[0, -1, 12, 12], [8., 1., 6.])
        np.testing.assert_array_equal(dual[1, 3], 0.)

    def test_fractional_centres_and_shuffle_order(self):
        rng = np.random.default_rng(12)
        p = rng.normal(size=(3, 56, 56)).astype(np.float32)
        layer = SimpleNamespace(psi=p, phi=p+5, origin_e=0., origin_n=0., pix=.5)
        xy = np.array([[0., 0.], [.5, -.375], [-.1, .4]])
        order = [2, 0, 1]
        dy, dx = np.mgrid[-24:25, -24:25]
        for stamps, source in zip(near_stamps.stamps(layer, xy, order), (layer.psi, layer.phi)):
            for (east, north), slot, stamp in zip(xy, order, stamps):
                coords = [27.5+2*north-dy, 27.5-2*east+dx]
                np.testing.assert_allclose(stamp, map_coordinates(source[slot], coords, order=1), atol=1e-6)

    def test_one_to_one_with_strict_radius(self):
        candidates = [dict(e0=x, n0=0.) for x in (1., -.25, 8.)]
        truth = np.array([[0., 0.], [2., 0.], [10., 0.]])
        self.assertEqual(near_stamps.matched(candidates, truth), [(candidates[0], 1), (candidates[1], 0)])
        self.assertEqual(near_stamps.matched([], truth), [])

    def test_masked_values_cannot_create_signal(self):
        raw = np.ones((1, 2, 16, 49, 49), np.float32)
        raw[:, 1, 0] = 0.
        raw[:, 0, 0] = 99.
        x = verify.images(raw)
        self.assertEqual(x.shape, (1, 17, 25, 25, 2))
        np.testing.assert_array_equal(x[0, 0], 0.)
        np.testing.assert_allclose(x[0, 16, 12, 12], [np.sqrt(15), 1.], rtol=1e-3)

    def test_peak_normalization_uses_one_unclipped_factor_per_candidate(self):
        raw = np.ones((2, 2, 16, 49, 49), np.float32)
        raw[:, 0, :, 24, 26] = 3.  # stack peak 12, before clipping
        raw[:, 0, :, 0, 0] = 100.  # off-centre source must not set the scale
        raw[:, 0, 0, 24, 24] = -2.
        raw[1, 0] *= 2.
        base = verify.images(raw)
        scaled = verify.images(raw, normalize_peak=True)
        np.testing.assert_array_equal(base[..., 1], scaled[..., 1])
        np.testing.assert_array_equal(base[:, -1, 12, 13, 0], 8.)
        np.testing.assert_array_equal(scaled[:, -1, 12, 13, 0], 6.)
        np.testing.assert_array_equal(scaled[0], scaled[1])
        np.testing.assert_array_equal(scaled[0, :2, 12, 12, 0], [-1., .5])

    def test_peak_normalization_handles_empty_and_negative_centres(self):
        raw = np.zeros((2, 2, 16, 49, 49), np.float32)
        raw[1, 1] = 1.
        raw[1, 0] = -.25
        scaled = verify.images(raw, normalize_peak=True)
        self.assertTrue(np.isfinite(scaled).all())
        np.testing.assert_array_equal(scaled[0], 0.)
        self.assertEqual(scaled[1, -1, 12, 12, 0], -6.)

    def test_strongest_night_warning_separate_from_shape(self):
        y, x = np.mgrid[-24:25, -24:25]
        star = np.exp(-(x*x+y*y)/(2*2.2**2))
        psi = np.ones((16, 1, 1))*star
        self.assertEqual(verify.diagnostics(psi, np.ones_like(psi), 6.)[0], [False]*4)
        psi[0] *= 10
        self.assertEqual(verify.diagnostics(psi, np.ones_like(psi), 6.)[0], [False]*3+[True])


class MetricTests(unittest.TestCase):
    def test_paired_comparison_keeps_strong_and_faint_separate(self):
        data = dict(score=np.tile([5.5, 6., 7., 8.], 2), y=np.tile([1, 0, 1, 0], 2).astype(bool),
                    tile=np.repeat([0, 1], 4))
        before = np.tile([True, True, False, False], 2)
        result = peak_comparison.differences(data, before, ~before)
        self.assertEqual(result["faint_rejection"]["ci"], [1., 1.])
        self.assertEqual(result["strong_retention"]["gains"], 2)
        self.assertEqual(result["faint_retention"]["losses"], 2)
        self.assertEqual(result["faint_retention"]["delta"], -1.)

    def test_same_faint_rank_cut_applies_to_strong_examples(self):
        # Keeping 19 of 20 faint injections requires a threshold of 1. The
        # scores of the strong injections must play no part in choosing it.
        data = dict(score=np.r_[np.full(21, 6.), 7., 8.],
                    y=np.r_[np.ones(20, bool), False, True, True])
        predictions = dict(dual=np.r_[np.arange(20), .5, .9, 1.])
        row = verify.matched_retention(data, predictions, include_strong=True)["95"]["dual"]
        self.assertEqual((row["kept"], row["rejected"]), (19, 1))
        self.assertEqual((row["strong"]["kept"], row["strong"]["positives"]), (1, 2))

    def test_scores_balanced_and_unmatched_bins_skipped(self):
        scores = np.array([5.5, 5.51, 5.52, 6.5, 7., 7.])
        y = np.array([1, 0, 0, 0, 0, 1], bool)
        np.testing.assert_allclose(verify.balance(scores, y), [.5, .25, .25, 0., 0., 0.])
        np.testing.assert_array_equal(verify.primary(scores), scores < 7.)

    def test_strictest_inclusive_retention_with_ties(self):
        x = np.arange(99)
        self.assertEqual(verify.threshold(x, 99), 0)
        self.assertEqual(verify.threshold(x, 95), 4)
        self.assertEqual(verify.threshold(np.arange(100), 95), 5)
        self.assertEqual(verify.threshold(np.zeros(100), 99), 0)
        with self.assertRaises(ValueError):
            verify.threshold([], 95)

    def test_bootstrap_preserves_tiles(self):
        use = np.ones(6, bool)
        ids = np.array([0, 0, 1, 1, 2, 2])
        np.testing.assert_equal(verify.bootstrap(use, np.arange(6) % 2, ids), [.5, .5])

    def test_descriptive_comparison_uses_only_primary_injections(self):
        data = dict(score=np.array([6., 6., 6., 6., 8.]), y=np.array([1, 1, 0, 0, 1], bool))
        scores = dict(cnn=np.array([.1, .5, .2, .4, .9]))
        current = np.array([0, 1, 1, 1, 1], bool)
        result = verify.matched_retention(data, scores, current)
        self.assertEqual(result["current"]["cnn"], dict(kept=1, positives=2, rejected=2, negatives=2))
        self.assertEqual(result["99"]["cnn"]["rejected"], 0)

    def test_ranking_keeps_same_tile_detections_separate(self):
        with tempfile.TemporaryDirectory() as d:
            root = Path(d)
            (root / "verify").mkdir()
            records = [dict(tile="t+00+00", score=6., flags=[])]*2
            (root / "verify_clean.json").write_text(json.dumps(records))
            y, x = np.mgrid[-24:25, -24:25]
            psi = np.ones((16, 1, 1))*np.exp(-(x*x+y*y)/(2*2.2**2))
            for i in range(2):
                np.savez(root / "verify" / f"t+00+00_{i}.npz", psi=psi, phi=np.ones_like(psi))
            with patch.object(verify, "predict", return_value={"cnn": np.array([-2., 1.])}):
                ranked = verify.rank(root, root)
            self.assertEqual([r["stamp"] for r in ranked], ["t+00+00_1", "t+00+00_0"])
