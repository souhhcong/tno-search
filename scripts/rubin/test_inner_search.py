"""The 130-180 AU search on synthetic nights. CPU linker, no survey inputs."""
import unittest

import numpy as np

from scripts.rubin import inner_search as I
from scripts.rubin.rubin_link import Night, link, observer
from scripts.rubin.rubin_pilot import FRAME, simulate

T0 = 61217.41
TIMES = np.array([0., 4., 11., 15., 18., 125.6, 141.6])
DISTANCES = np.array([130., 150., 180.])


def movers(seed):
    template = [Night(np.zeros((1, 2)), np.array([t]), e[None, :], np.array([0]))
                for t, e in zip(TIMES, observer(T0 + TIMES, FRAME))]
    return simulate(np.random.default_rng(seed), template, DISTANCES, (-3652.5, observer(T0 - 3652.5, FRAME)))[0]


class InnerSearch(unittest.TestCase):
    def test_scaled_nights_recover_true_distances(self):
        for seed in range(5):
            nights = I.scaled(movers(seed))
            found = [best for _, best in link(nights[:5], nights[5:], device="cpu")]
            self.assertEqual([len(f.ids) for f in found], [7, 7, 7])
            fitted = sorted(f.distance / I.SCALE for f in found)
            np.testing.assert_allclose(fitted, DISTANCES, rtol=.03)

    def test_scaling_keeps_an_orbit_bound(self):
        from scripts.rubin.rubin_link import MU

        distance, speed = 130., np.sqrt(2 * MU / 130.)
        self.assertAlmostEqual(speed * I.SCALE / I.TIME, np.sqrt(2 * MU / (distance * I.SCALE)), places=12)

    def test_slid_nights_keep_dates_and_break_movers(self):
        nights = I.scaled(movers(0))
        moved = I.slid(nights, np.random.default_rng(3))
        for a, b in zip(nights, moved):
            np.testing.assert_array_equal(a.t, b.t)
            np.testing.assert_allclose(np.diff(a.xy, axis=0), np.diff(b.xy, axis=0), atol=1e-6)
        self.assertEqual(list(link(moved[:5], moved[5:], device="cpu")), [])

    def test_overlapping_links_keep_the_longest(self):
        links = [dict(ids=["a", "b", "c"], nights=3, chi=1.), dict(ids=["c", "d", "e", "f"], nights=4, chi=9.),
                 dict(ids=["g", "h", "i"], nights=3, chi=2.)]
        patches = [dict(index=1, min3=dict(links=links[:2])), dict(index=2, min3=dict(links=links[1:]))]
        self.assertEqual([x["ids"][0] for x in I.links_of(patches, 3)], ["c", "g"])

    def test_recovery_counts_eligible_clean_links(self):
        truth = [dict(obj=o, distance=130., best_window=w) for o, w in ((0, 4), (1, 4), (2, 3))]
        link_ = dict(nights=4, chi=1., distance_au=131., brightness_p=.5)
        links = [dict(link_, fakes=[0]), dict(link_, fakes=[1, -1]), dict(link_, fakes=[2]), dict(link_, fakes=[-1])]
        got = I.recovery(truth, links, 4)
        self.assertEqual((got["130"]["eligible"], got["130"]["recovered"], got["mixed"]), (2, 1, 1))


if __name__ == "__main__":
    unittest.main()
