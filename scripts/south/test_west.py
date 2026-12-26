"""The rest of the search area; .venv/bin/python -B -m unittest scripts.south.test_west"""
import unittest

import numpy as np

from scripts.south import coverage as V
from scripts.south import west as W
from scripts.south.catalogue import GROUPS, OUT


class West(unittest.TestCase):
    def test_tiles_cover_the_missing_sky_and_no_more_than_needed(self):
        rng, tiles = np.random.default_rng(1), W.missing_tiles()
        ra, dec = rng.uniform(179, 271, 50000), np.degrees(np.arcsin(rng.uniform(*np.sin(np.radians([-51, -29])), 50000)))
        have = np.any([p.holds(ra, dec) for g in GROUPS.values() for p in g if (OUT / p.name / "tile00.parquet").is_file()] or [np.zeros(len(ra), bool)], axis=0)
        times = sum(((ra >= r0) & (ra < r1) & (dec >= d0) & (dec < d1)).astype(int) for r0, r1, d0, d1 in tiles.values())
        self.assertGreater((times[V.searched(ra, dec) & ~have] == 1).mean(), 0.995)
        self.assertLessEqual(times.max(), 1)

    def test_no_query_starts_that_could_pass_the_limit(self):
        budget = W.Budget()
        while budget.open():
            for _ in range(W.C.STREAMS):
                budget.add(9e6)
        self.assertLessEqual(budget.spent, W.MOST_BYTES)
        self.assertGreater(budget.spent, 0.85 * W.MOST_BYTES)


if __name__ == "__main__":
    unittest.main()
