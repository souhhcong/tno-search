"""CPU fixtures for the retired-field diagnostic."""
from types import SimpleNamespace
import unittest

import numpy as np
from v33_cross_report import matches, stage
from v33_cross_score import fixed


class CrossScore(unittest.TestCase):
    def test_matches_wrap(self):
        a = [[359.9999, 0., 8.], [2., 0., 8.]]
        b = [[0., 0., 8.]]
        self.assertEqual(matches(a,b),(1,1))
        self.assertEqual(matches(a,[]),(0,0))

    def test_path_is_distinct_from_position(self):
        row = dict(same=[[7.,250.,50.,100.]],linked=1,seeds=1)
        self.assertEqual(stage(row,7.5),"different_path")
        row["same"][0][2] = .4
        self.assertEqual(stage(row,7.5),"similar_below")
        self.assertEqual(stage(row,6.5),"pass")
        row["same"] = []
        self.assertEqual(stage(row,7.5),"removed")
        row["linked"] = 0
        self.assertEqual(stage(row,7.5),"no_nearby_link")
        row["seeds"] = 0
        self.assertEqual(stage(row,7.5),"no_nearby_seed")

    def test_direct_and_interpolated(self):
        def layer(z):
            return SimpleNamespace(psi=np.full((6,11,11),z,np.float32),phi=np.ones((6,11,11),np.float32),
                                   pix=.5,origin_e=0,origin_n=0,season_ids=np.arange(6)%3)
        c = dict(e0=0,n0=0,ve=0,vn=0,dist_au=2000.)
        maps = [layer(2),layer(2)]
        times = np.zeros((3,12))
        r = fixed(c,maps,*times)
        self.assertAlmostEqual(r["raw"],2*np.sqrt(12))
        self.assertEqual(r["raw"],r["linear"])
        self.assertIsNone(fixed(c,[layer(0),layer(0)],*times)["raw"])
        for m in maps:
            m.psi[:,:,4] = 0
        r = fixed(dict(c,e0=.125),maps,*times)
        self.assertAlmostEqual(r["raw"],2*np.sqrt(12))
        self.assertAlmostEqual(r["linear"],1.5*np.sqrt(12))


if __name__=="__main__":
    unittest.main()
