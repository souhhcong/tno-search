"""Real Metal parity against the original double-precision map operations."""
import unittest

import numpy as np

import v10_prep_gpu
import v19_maps


class MapParity(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.reference = v10_prep_gpu.Backend()
        cls.metal = v19_maps.Backend()

    def exact(self, a, b):
        self.assertEqual(a.dtype, b.dtype)
        np.testing.assert_array_equal(a.view(np.uint32), b.view(np.uint32))

    def test_release(self):
        with self.metal.frame((128, 128)) as frame:
            frame.pixels.fill(1)
            self.metal.release()
            self.assertEqual(frame.pixels.sum(), 128 * 128)
        self.assertGreater(self.metal.release(), 0)
        self.assertEqual(self.metal.release(), 0)

    def test_invalid_coadd(self):
        images = [np.ones((4, 4), dtype="f")]
        with self.assertRaises(ValueError):
            self.metal.combine(images, [], np.ones(1))
        with self.assertRaises(ValueError):
            self.metal.combine(images, np.ones(1, dtype="f"), np.ones(2))


    def test_coadd(self):
        rng = np.random.default_rng(1517)
        k = np.exp(-np.arange(-5, 6)**2 / 8)
        k /= k.sum()
        for n in (1, 2, 3, 4, 8):
            with self.subTest(n=n):
                images = rng.normal(size=(n, 217, 339)).astype("f")
                images[images > 1.65] = np.nan
                images[:, :16] = np.nan
                images[0, 32::7] = 100
                sigma = rng.uniform(.1, 2, n).astype("f")
                for kernel in (np.ones(1), k):
                    ref = self.reference.combine(images, sigma, kernel)
                    got = self.metal.combine(images, sigma, kernel)
                    for a, b in zip(ref, got, strict=True):
                        self.exact(a, b)

    def test_mask_corners_and_strip_boundaries(self):
        # Narrow Gaussian wings at a masked corner can have subnormal
        # rounding residuals in phi. The rows cross two 384-row seams.
        rng = np.random.default_rng(23)
        r = np.arange(-8, 9) ** 2
        psf = np.exp(-(r[None, :] + r[:, None]) / (2 * (1.6 / 2.3548 / .5)**2))
        k = (psf / psf.sum()).sum(0)
        for _ in range(12):
            images = rng.normal(size=(4, 900, 850)).astype("f")
            sigma = rng.uniform(.2, 60, 4).astype("f")
            images[:, ::25, :] = np.nan
            for image in images:
                mask = rng.random((36, 34)) > .52
                image[mask.repeat(25, 0).repeat(25, 1)] = np.nan
            ref = self.reference.combine(images, sigma, k)
            got = self.metal.combine(images, sigma, k)
            for a, b in zip(ref, got, strict=True):
                self.exact(a, b)

    def test_resampling(self):
        rng = np.random.default_rng(17)
        data = rng.normal(size=(512, 640)).astype("f")
        data[data > 2.7] = np.nan
        v, u = np.mgrid[-5:519:18j, -3:650:24j]
        v += rng.normal(size=v.shape)
        u += rng.normal(size=u.shape)
        gy = np.linspace(0, 17, 433, dtype="f")
        gx = np.linspace(0, 23, 496, dtype="f")

        def place(be, crop):
            out = np.full((len(gy), len(gx)+12), -42, "f")
            args = (1.2, v, u, gy, gx, 1.237826474, out[:, 3:-9])
            if crop:
                with be.frame(data.shape) as frame:
                    frame.pixels[:] = data
                    frame.crop((10, 634, 15, 499))
                    frame.place(*args)
            else:
                be.place(data, *args)
            return out

        for crop in (True, False):
            self.exact(place(self.reference, crop), place(self.metal, crop))


if __name__ == "__main__":
    unittest.main()
