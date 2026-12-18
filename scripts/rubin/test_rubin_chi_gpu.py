"""rubin_chi_gpu: same thinning decisions and links as the NumPy code. Needs a Metal GPU."""
import itertools
import unittest

import numpy as np

from scripts.rubin import rubin_chi_gpu as C
from scripts.rubin import rubin_link_snr as R
from scripts.rubin.test_rubin_link_gpu import run, sky


def all_ids(nights):
    return np.concatenate([n.ids for n in nights])


class ChiGpuTest(unittest.TestCase):
    def setUp(self):
        R.GPU_MIN = 0  # exercise the GPU path on small test skies

    def tearDown(self):
        R.GPU_CHI = True
        R.GPU_MIN = 20_000

    def test_chi_matches_float64(self):
        """Random combinations (mostly hopeless) and the true movers: float32 chi within C.REL of float64."""
        rng = np.random.default_rng(11)
        for near in (False, True):
            nights = sky(4, 1500)[:4]
            ids = all_ids(nights)
            R.set_sigma(ids, rng.uniform(.14, .5, len(ids)))
            m = 200_000
            cols = [np.r_[np.arange(3), rng.integers(0, len(n.t), m)] for n in nights]
            sig = [R._sig(n) for n in nights]
            c32, ratio = C.gpu_chi(nights, cols, sig, near)
            xy = np.stack([n.xy[c] for n, c in zip(nights, cols)], 1)
            t = np.stack([n.t[c] for n, c in zip(nights, cols)], 1)
            e = np.stack([n.earth[c] for n, c in zip(nights, cols)], 1)
            w = 1 / np.stack([s[c] for s, c in zip(sig, cols)], 1) ** 2
            c64, sound = R.points_chi_w(xy, t, e, near, w)
            ok = sound & np.isfinite(c64) & (ratio > C.SOUND)
            rel = np.abs(c32[ok] - c64[ok]) / np.maximum(c64[ok], 1)
            self.assertGreater(ok.mean(), .99)
            self.assertLess(rel.max(), C.REL / 3, f"near {near}")
            self.assertTrue(np.all(c64[:3] < 20))  # the movers themselves

    def test_fit_quantities_match_float64(self):
        """g, var(g), |velocity| and the velocity covariance trace against rubin_link_snr's exact fit, without cuts."""
        from scripts.rubin.rubin_link import AS, MU, point
        rng = np.random.default_rng(13)
        for near in (False, True):
            nights = sky(4, 1500)[:4]
            ids = all_ids(nights)
            R.set_sigma(ids, rng.uniform(.14, .5, len(ids)))
            cols = [np.r_[np.arange(3), rng.integers(0, len(n.t), 2000)] for n in nights]
            o = C.gpu_fit(nights, cols, [R._sig(n) for n in nights], near)
            for r in range(len(cols[0])):
                pts = [point(n, int(c[r])) for n, c in zip(nights, cols)]
                xy, t, e, pid = zip(*pts)
                xy, t, e = map(np.asarray, (xy, t, e))
                s2 = np.repeat([R.SIGMA[int(i)] for i in pid], 2)
                par = xy * e[:, 2:] - AS * e[:, :2]
                a = np.column_stack((np.kron(np.c_[np.ones(len(t)), t], np.eye(2)), par.ravel()))
                g0 = np.clip(np.linalg.norm(xy[-1] - xy[0]) / max(1., np.linalg.norm(par[-1] - par[0])), 1 / 2200,
                             1 / 20 if near else 1 / 150)
                mat = np.vstack((a / s2[:, None], np.eye(5)[2:4] / (AS * np.sqrt(MU) * g0 ** 1.5)))
                st = np.linalg.lstsq(mat, np.r_[xy.ravel() / s2, 0., 0.], rcond=None)[0]
                cov = np.linalg.inv(mat.T @ mat)
                scale = abs(st[4]) + 2.5 * np.sqrt(cov[4, 4])
                self.assertLess(abs(o[r, 2] - st[4]) / scale, C.FIT_REL / 3)
                self.assertLess(abs(o[r, 3] - cov[4, 4]) / cov[4, 4], C.FIT_REL / 3)
                u = np.linalg.norm(st[2:4])
                self.assertLess(abs(o[r, 4] - u) / max(u, 1e-3), C.FIT_REL / 3)
                tu = np.trace(cov[2:4, 2:4])
                self.assertLess(abs(o[r, 5] - tu) / tu, C.FIT_REL / 3)

    def test_skipped_seeds_never_fit(self):
        from scripts.rubin.rubin_link import point
        rng = np.random.default_rng(14)
        for seed, near in ((3, False), (5, True)):
            nights = sky(seed, 2000)[:4]
            ids = all_ids(nights)
            R.set_sigma(ids, rng.uniform(.14, .3, len(ids)))
            cols = [np.r_[np.arange(3), rng.integers(0, len(n.t), 20000)] for n in nights]
            skip = C.surely_unfit(nights, cols, [R._sig(n) for n in nights], near)
            self.assertGreater(skip.mean(), .5)
            for r in range(3):  # a mover is skipped only when its exact fit fails (seed 5's far movers in the near band)
                if R._exact_fit_w([point(n, r) for n in nights], near=near) is not None:
                    self.assertFalse(skip[r])
            for r in np.flatnonzero(skip)[:3000]:
                self.assertIsNone(R._exact_fit_w([point(n, int(c[r])) for n, c in zip(nights, cols)], near=near))

    def test_ordered_balls_equal_gpu_balls(self):
        """Same counts and indices as rubin_link_gpu.gpu_balls, including points placed exactly on the radius."""
        from scripts.rubin import rubin_link_gpu as G
        rng = np.random.default_rng(15)
        for background in (2000, 20000):
            n = sky(4, background)[2]
            for m, rad in ((5000, 2.), (200_000, 3.), (50_000, 30.)):
                c = n.xy[rng.integers(0, len(n.t), m)] + rng.normal(0, rad, (m, 2))
                r = rad * rng.uniform(.5, 1.5, m)
                edge = rng.integers(0, len(n.t), m // 10)  # queries whose radius is a nearby point's exact distance
                c[:m // 10] = n.xy[edge] + rng.normal(0, rad, (m // 10, 2))
                r[:m // 10] = np.linalg.norm(n.xy[edge] - c[:m // 10], axis=1)
                a, b = G.gpu_balls(n, c, r), C.gpu_balls(n, c, r)
                self.assertTrue(np.array_equal(a[0], b[0]) and np.array_equal(a[1], b[1]), f"{background} {m} {rad}")

    def test_hopeless_same_decisions(self):
        rng = np.random.default_rng(12)
        for seed, near in ((3, False), (5, True)):
            nights = sky(seed, 2000)[:4]
            ids = all_ids(nights)
            R.set_sigma(ids, rng.uniform(.14, .3, len(ids)))
            for sub in itertools.combinations(nights, 3):
                cols = [np.r_[np.arange(3), rng.integers(0, len(n.t), 100_000)] for n in sub]
                for limit in (4 * 3, 4 * 5):
                    want = R._hopeless_w_cpu(sub, cols, near, limit)
                    got = C.hopeless(sub, cols, near, limit, R._hopeless_w_cpu, [R._sig(n) for n in sub])
                    self.assertTrue(np.array_equal(want, got))
                    self.assertFalse(want[:3].any())

    def test_links_equal_numpy(self):
        for seed, background, near in ((3, 400, False), (4, 1500, False), (5, 300, True)):
            nights = sky(seed, background)
            ids = all_ids(nights)
            R.set_sigma(ids, np.random.default_rng(seed).uniform(.14, .3, len(ids)))
            for m in (3, 4):
                R.GPU_CHI = True
                gpu = run(R.link, nights, "metal", m, near)
                R.GPU_CHI = False
                R.set_sigma(ids, [R.SIGMA[int(i)] for i in ids])  # clears remembered fits
                cpu = run(R.link, nights, "metal", m, near)
                self.assertEqual(gpu, cpu, f"seed {seed}, near {near}, min_nights {m}")


if __name__ == "__main__":
    unittest.main()
