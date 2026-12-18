"""Checks for night_merge on small hand-made nights. No data files."""
import unittest

import numpy as np

from scripts.rubin.night_merge import BASE, RATE, groups, merge
from scripts.rubin.rubin_link import Night


def night(xy, t, ids=None):
    xy, t = np.asarray(xy, float), np.asarray(t, float)
    return Night(xy, t, np.zeros((len(t), 3)) + [0, 0, 1], np.arange(len(t)) + 1 if ids is None else np.asarray(ids))


class NightMergeTest(unittest.TestCase):
    def test_mover_across_visits_is_one_group(self):
        # 30 visits over 0.2 day, moving at 20"/day with 0.1" scatter: one group, kept at the median time.
        rng = np.random.default_rng(1)
        t = np.linspace(0, .2, 30)
        xy = np.c_[20 * t, np.zeros(30)] + rng.normal(0, .1, (30, 2))
        (n,), members = merge([night(xy, t)])
        self.assertEqual(len(n.t), 1)
        self.assertEqual(n.t[0], t[14])
        self.assertEqual(sorted(members[int(n.ids[0])]), list(range(1, 31)))

    def test_same_visit_never_joined(self):
        lab = groups(np.array([[0., 0.], [.5, 0.]]), np.array([.1, .1]), RATE)
        self.assertNotEqual(lab[0], lab[1])

    def test_limit_grows_with_time(self):
        dt = .05
        edge = BASE + RATE * dt
        t = np.array([0., dt])
        self.assertEqual(len(set(groups(np.array([[0., 0.], [edge * .99, 0.]]), t, RATE))), 1)
        self.assertEqual(len(set(groups(np.array([[0., 0.], [edge * 1.01, 0.]]), t, RATE))), 2)

    def test_far_sources_kept_apart(self):
        xy = np.array([[0., 0.], [100., 0.], [0., 100.]])
        (n,), members = merge([night(xy, [0., .01, .02])])
        self.assertEqual(len(n.t), 3)
        self.assertEqual(members, {})

    def test_near_band_joins_faster_motion(self):
        t = np.array([0., .1])
        xy = np.array([[0., 0.], [20., 0.]])  # 200"/day: beyond the far band's cap, inside the near band's
        self.assertEqual(len(merge([night(xy, t)])[0][0].t), 2)
        self.assertEqual(len(merge([night(xy, t)], near=True)[0][0].t), 1)


if __name__ == "__main__":
    unittest.main()
