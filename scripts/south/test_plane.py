"""The tiles around the Milky Way; .venv/bin/python -B -m unittest scripts.south.test_plane"""
import unittest

from scripts.south import coverage as V
from scripts.south import plane as P

E2 = 9.5, -44.0         # the sealed field


class Plane(unittest.TestCase):
    def test_tiles_are_whole_and_apart(self):
        t = P.tiles()
        self.assertEqual(t.role.value_counts().to_dict(), dict(search=282, second=300, develop_a=9, develop_b=9))
        self.assertFalse(t.path.duplicated().any())
        t = t[t.role != "second"]       # those come from another grid and may overlap the first at their edges
        for r in t.itertuples():
            over = (t.ra0 < r.ra1 - 1e-6) & (t.ra1 > r.ra0 + 1e-6) & (t.dec0 < r.dec1 - 1e-6) & (t.dec1 > r.dec0 + 1e-6)
            self.assertEqual(int(over.sum()), 1)

    def test_the_sealed_field_is_left_out(self):
        e = P.exposures()
        self.assertGreater(V.apart(e.ra.values, e.dec.values, *E2).min(), 2)


if __name__ == "__main__":
    unittest.main()
