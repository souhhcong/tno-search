"""field.filter_frames on synthetic frames: the v1 band median and the v2 other-nights template."""
import sys
import unittest
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import field  # noqa: E402


def frames_with_source(nights, at=(40, 40), flux=400., size=81, seed=5):
    """Noise frames; a slow source sits at one place on the first night and elsewhere later."""
    rng = np.random.default_rng(seed)
    rows, fr = [], []
    for n, count in enumerate(nights):
        for _ in range(count):
            img = rng.normal(0, 1, (size, size)).astype(np.float32)
            y, x = at[0], at[1] + 12*n
            yy, xx = np.mgrid[:size, :size]
            img += (flux/(2*np.pi*1.5**2)*np.exp(-((yy-y)**2 + (xx-x)**2)/(2*1.5**2))).astype(np.float32)
            fr.append(img)
            rows.append(dict(band="V", night=f"2015-04-{17+n}", fwhm=3.5))
    return rows, np.stack(fr)


class Templates(unittest.TestCase):
    def test_v2_keeps_a_slow_source_on_its_busy_night(self):
        for nights in ([8, 6, 6], [10, 4, 4]):        # the busy night holds 40% and 56% of the frames
            rows, fr = frames_with_source(nights)
            v1, _ = field.filter_frames(rows, fr.copy(), "band_median")
            v2, _ = field.filter_frames(rows, fr.copy(), "other_nights")
            n = nights[0]
            sig1 = np.mean(np.nan_to_num(v1[:n, 40, 40]))   # masked as a static source counts as lost
            sig2 = np.mean(np.nan_to_num(v2[:n, 40, 40]))
            self.assertGreater(sig2, 1.3*sig1)        # v1 subtracts or masks the source on its own night

    def test_v1_band_with_one_exposure_has_zero_noise(self):
        rows, fr = frames_with_source([3, 3])
        rows.append(dict(band="z", night="2015-04-19", fwhm=3.5))
        fr = np.concatenate([fr, fr[:1]])
        with np.errstate(divide="ignore", invalid="ignore"):
            _, f = field.filter_frames(rows, fr.copy(), "band_median")
        self.assertFalse(np.isfinite(f[-1]).any() and np.all(f[-1][np.isfinite(f[-1])] > 0))

    def test_v2_drops_a_band_with_one_night(self):
        rows, fr = frames_with_source([3, 3])
        rows.append(dict(band="z", night="2015-04-19", fwhm=3.5))
        fr = np.concatenate([fr, fr[:1]])
        p, f = field.filter_frames(rows, fr.copy(), "other_nights")
        self.assertTrue(np.isnan(p[-1]).all() and np.isnan(f[-1]).all())
        self.assertTrue(np.isfinite(p[:-1]).any(axis=(1, 2)).all())
        for i in range(len(p) - 1):                   # one constant weight per frame, as the scan requires
            w = f[i][np.isfinite(f[i])]
            self.assertTrue(np.all(w == w[0]) and w[0] > 0)

    def test_v2_needs_min_other_exposures_per_pixel(self):
        rows, fr = frames_with_source([2, 2])
        p, _ = field.filter_frames(rows, fr.copy(), "other_nights", min_other=3)
        self.assertTrue(np.isnan(p).all())             # each night has only 2 others
        p, _ = field.filter_frames(rows, fr.copy(), "other_nights", min_other=2)
        self.assertTrue(np.isfinite(p).any())


class StackMedian(unittest.TestCase):
    def test_matches_masked_median_bit_for_bit(self):
        """Odd and even counts, partly and fully invalid pixels, infinities, one frame, float32 and float64."""
        rng = np.random.default_rng(11)
        for n in (1, 2, 3, 6, 7, 26):
            for dtype in (np.float32, np.float64):
                st = rng.normal(0, 1, (n, 30, 40)).astype(dtype)
                st[rng.random(st.shape) < .3] = np.nan
                st[rng.random(st.shape) < .02] = np.inf
                st[:, 0, 0] = np.nan
                st[:, 1, 1] = -0.0                                 # NumPy sums from +0: the median is +0
                st[:, 1, 2] = np.r_[-0.0, rng.normal(0, 1, n-1)] if n > 1 else -0.0
                ref, count = field.stack_median(st)
                masked = np.ma.masked_invalid(st)
                want = np.ma.median(masked, axis=0).filled(np.nan)
                self.assertEqual(ref.dtype, want.dtype)
                self.assertEqual(ref.tobytes(), want.tobytes(), (n, dtype))
                self.assertTrue(np.array_equal(count, masked.count(axis=0)))
                self.assertTrue(np.isnan(ref[0, 0]))


if __name__ == "__main__":
    unittest.main()
