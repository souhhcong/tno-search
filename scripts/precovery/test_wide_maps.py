import sys
import unittest
from pathlib import Path

import numpy as np
sys.path.insert(0, str(next(p for p in Path(__file__).resolve().parents if p.name == "scripts")))
import codepaths; codepaths.add()  # noqa: E401,E402
import wide_maps as W
from track_maps import filtered


class Steps(unittest.TestCase):
    def setUp(self):
        rng = np.random.default_rng(1)
        self.images = [rng.normal(size=(500, 500)).astype(np.float32) for _ in range(6)]
        for k, i in enumerate(self.images):
            i[40 * k:40 * k + 90, 100:300] = np.nan

    def test_fixed_sky_is_the_median_of_the_chosen_images(self):
        use = [1, 0, 1, 1, 1, 0]
        chosen = np.array([i for i, u in zip(self.images, use) if u])
        seen = np.isfinite(chosen).sum(0) >= W.MIN_TEMPLATE
        got = W.fixed_sky(self.images, use)
        np.testing.assert_array_equal(np.isfinite(got), seen)
        np.testing.assert_allclose(got[seen], np.nanmedian(chosen, 0)[seen], atol=1e-6)

    def test_matched_filter_agrees_with_track_maps(self):
        y, x = np.mgrid[-12:13, -12:13] * 0.25
        psf = np.exp(-(x**2 + y**2) / 2 / 0.45**2) * (1 + 0.3 * x)  # lopsided, so that a flip would show
        psf /= psf.sum()
        noise = np.full((500, 500), 2.0, np.float32)
        noise[:, 250:] = 3
        difference, fixed = self.images[0], np.nan_to_num(self.images[1]) + 5
        psi, phi, sky = W.matched(difference, fixed, noise, psf)
        edge = int(W.EDGE / W.STEP)
        cut = (slice(edge, -edge, W.THIN),) * 2
        want_psi, want_phi = (v[cut] for v in filtered(difference, noise, psf))
        want_sky = filtered(np.where(np.isfinite(difference), fixed, np.nan), noise, psf)[0][cut]
        np.testing.assert_array_equal(phi > 0, want_phi > 0)
        for got, want in ((psi, want_psi), (phi, want_phi), (sky, want_sky)):
            np.testing.assert_allclose(got, want, atol=3e-5)

    def test_crowded_drops_a_trail_and_keeps_a_star(self):
        snr, root = np.zeros((300, 300), np.int8), np.full((300, 300), 90, np.uint8)
        snr[100:106] = 124
        y, x = np.mgrid[:300, :300]
        snr[np.hypot(x - 150, y - 220) < 3] = 124
        bad = W.crowded(snr, root)
        self.assertTrue(bad[100:106].all())
        self.assertFalse(bad[200:240].any())


if __name__ == "__main__":
    unittest.main()
