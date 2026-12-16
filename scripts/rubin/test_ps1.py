"""Offline tests for warp processing and local-only cache declarations."""
import tempfile
import unittest
from pathlib import Path

import numpy as np
from scripts.common.image_cache import Cache, CacheError
from scripts.rubin.ps1_peaks import peaks, select


class WarpTest(unittest.TestCase):
    def test_masked_centroid(self):
        y,x = np.indices((96,96))
        data = np.random.default_rng(41).normal(size=x.shape)
        data += 24*np.exp(-((x-43.2)**2+(y-50.6)**2)/(2*1.7**2))
        data[:8] = np.nan
        data[0,0] = 1e6
        result = peaks(data)
        self.assertEqual(result.shape,(1,3))
        np.testing.assert_allclose(result[0,:2],[43.2,50.6],atol=.1)
        self.assertEqual(peaks(data*np.nan).shape,(0,3))

    def test_gate(self):
        prior = dict(ra=15,dec=60,cov=np.diag([.2,.1])**2)
        points = np.array([[15,60+.3/3600,20],[15+.8/3600,60,6]])
        self.assertEqual(select(points,prior)[2],6)
        self.assertIsNone(select(points,prior,east=10))
        self.assertIsNone(select(points[:0],prior))

    def test_local_cache(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            cache = Cache(root)
            path = 'data/rubin/rubin_known/history/progressive/ps1/ps1_fixture.fits'
            self.assertEqual(cache.files([path],known=True),[path])
            with self.assertRaises(CacheError):
                cache.need([path],dry=True)
            with self.assertRaises(CacheError):
                cache.files([path],{'N1'})


if __name__=='__main__':
    unittest.main()
