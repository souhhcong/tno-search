"""Synthetic checks for the grid-coincidence filter. No detector or images."""
import unittest

import numpy as np

from v34_report import apply, best, calibrate, counts, matched_hits, points


class GridFilter(unittest.TestCase):
    def test_confirmation(self):
        a = points([[0,0,8.2],[10,0,8.1],[20,0,7.95],[30,0,8.5]])
        b = points([[0,1.9,8.1],[0,0,7.],[10,0,7.7],[20,0,8.1],[32,0,9.]])
        base,strict,loose,matched = apply(a,b,8,8,-.1)
        self.assertEqual(base[:,0].tolist(),[0,10,30])
        self.assertEqual(strict[:,0].tolist(),[0])
        self.assertEqual(loose[:,0].tolist(),[0,10])
        self.assertEqual(matched[:,0].tolist(),[0,20])
        self.assertTrue(np.isneginf(best(a[:,:2],points([]))).all())

    def test_confirm_before_truth(self):
        # Both catalogues recover an injection but their peaks are too far apart.
        a,b = points([[-1.5,0,8]]),points([[1.5,0,8]])
        _,strict,*_ = apply(a,b,7,7,0)
        scores = matched_hits([dict(e0=0,n0=0)],[a,b,strict])
        self.assertEqual(np.isfinite(scores).tolist(),[[True,True,False]])

    def test_calibration(self):
        pairs = [(points([[0,0,9-i*.1]]),points([[0,0,8+i*.1]])) for i in range(10)]
        cuts = calibrate(pairs,.4)
        self.assertEqual(counts(pairs,cuts),[2,0,0,2])
        with self.assertRaises(ValueError):
            calibrate([(a,points([])) for a,_ in pairs],.4)


if __name__=="__main__":
    unittest.main()
