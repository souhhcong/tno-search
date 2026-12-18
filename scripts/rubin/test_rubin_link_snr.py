"""rubin_link_snr: same links as rubin_link_gpu at uniform sigma; exact weighted chi-square. Needs a Metal GPU."""
import unittest

import numpy as np

from scripts.rubin import rubin_link_snr as R
from scripts.rubin.rubin_link_gpu import link as gpu_link
from scripts.rubin.test_rubin_link_gpu import run, sky


def all_ids(nights):
    return np.concatenate([n.ids for n in nights])


class SnrLinkTest(unittest.TestCase):
    def test_uniform_sigma_equals_gpu(self):
        for seed, background, near in ((3, 400, False), (4, 1500, False), (5, 300, True)):
            nights = sky(seed, background)
            R.set_sigma(all_ids(nights), np.full(len(all_ids(nights)), R.FLOOR))
            for m in (3, 4):
                self.assertEqual(run(R.link, nights, "metal", m, near), run(gpu_link, nights, "metal", m, near),
                                 f"seed {seed}, background {background}, near {near}, min_nights {m}")

    def test_anchored_uses_first_night(self):
        nights = sky(3, 400)
        R.set_sigma(all_ids(nights), np.full(len(all_ids(nights)), R.FLOOR))
        got = list(R.link(nights[:5], nights[5:], device="metal", min_nights=4, anchored=True))
        self.assertTrue(got)
        first = set(map(int, nights[0].ids))
        self.assertTrue(all(first & set(s.ids) for s, _ in got))
        movers = {(int(i) - 2**59) // 10 for _, b in got for i in b.ids if int(i) < 2**60}
        self.assertEqual(movers, {0, 1, 2})

    def test_closed_form_matches_fit(self):
        nights = sky(3, 0)
        ids = all_ids(nights)
        rng = np.random.default_rng(7)
        R.set_sigma(ids, rng.uniform(.14, .4, len(ids)))
        for obj in range(3):
            pts = [(n.xy[obj], n.t[obj], n.earth[obj], n.ids[obj]) for n in nights]
            f = R._exact_fit_w(pts)
            self.assertIsNotNone(f)
            w = np.array([[1 / R.SIGMA[int(p[3])] ** 2 for p in pts]])
            chi, sound = R.points_chi_w(np.array([[p[0] for p in pts]]), np.array([[p[1] for p in pts]]),
                                        np.array([[p[2] for p in pts]]), False, w)
            self.assertTrue(sound[0])
            self.assertAlmostEqual(chi[0], f.chi, delta=1e-6 * max(1, f.chi))

    def test_larger_sigma_accepts_noisy_point(self):
        nights = sky(3, 0)
        ids = all_ids(nights)
        pts = [(n.xy[0] + (np.array([1.2, 0.]) if k == 2 else 0), n.t[0], n.earth[0], n.ids[0])
               for k, n in enumerate(nights)]
        R.set_sigma(ids, np.full(len(ids), R.FLOOR))
        self.assertIsNone(R._exact_fit_w(pts))
        R.set_sigma(ids, [.5 if i == nights[2].ids[0] else R.FLOOR for i in ids])
        self.assertIsNotNone(R._exact_fit_w(pts))


if __name__ == "__main__":
    unittest.main()
