import tempfile
import unittest
from pathlib import Path

import numpy as np

from demo import fixture
from search import BANDS, basis, observer, search, stack, templates, windows


class TestShortStack(unittest.TestCase):
    def test_demo_and_control(self):
        with tempfile.TemporaryDirectory() as d:
            fixture(Path(d))
            peak = search(Path(d)/"planet.npz", 6, 8)["candidates"][0]
            self.assertEqual((peak["x"], peak["y"], peak["side"]), (403,48,1))
            self.assertLess(abs(peak["au"]-600), 5)
            self.assertFalse(search(Path(d)/"noise.npz",6,8)["candidates"])

    def test_images(self):
        from maps import matched
        kernel = np.array([[[0., .1, 0.], [.1, .5, .2], [0., .1, 0.]]])
        img = np.zeros((1,9,9))
        img[:,3:6,3:6] = 12*kernel
        img[0,0,0] = np.nan
        p, f = matched(img, np.ones_like(img)*2, kernel)
        self.assertAlmostEqual(p[0,4,4]/f[0,4,4],12)
        self.assertEqual(f[0,0,0],0)

    def test_boundaries(self):
        for lo, hi, span in BANDS:
            t = np.linspace(0,span,7)
            self.assertEqual(list(windows(t, np.floor(t), span)),[slice(0,7)])
            self.assertFalse(list(windows(t, t>2, span)))
            t[-1] += .001
            self.assertFalse(list(windows(t,np.floor(t),span)))
            dt = np.linspace(-span/2,span/2,7)
            u, axes = basis(90,23.44)
            obs = observer(60665+np.r_[dt,0])
            tracks = list(templates(dt, obs, u, axes, lo, hi))
            self.assertAlmostEqual(tracks[0][0],lo)
            self.assertAlmostEqual(tracks[-1][0],hi)
            self.assertEqual({v for _,v,_ in tracks}, {-1,0,1})
            for _,_,offset in tracks:
                np.testing.assert_allclose(offset[3],0,atol=1e-8)

    def test_weights_mask_and_edges(self):
        p = np.ones((8,6,6))*2
        phi = p*2
        xy = np.array([[[1,3]],[[1,3]]])
        night = np.array([1,1,1,2,2,2,2,3])
        delta = np.zeros((8,2))
        delta[0,0] = -2
        phi[-1,3,3] = 0
        score,hits,count = stack(p,phi,night,xy,delta)
        np.testing.assert_array_equal(hits,[[7,7]])
        np.testing.assert_array_equal(count,[[3,2]])
        self.assertAlmostEqual(score[0,0],np.sqrt(7))
        self.assertEqual(score[0,1],-np.inf)

    def test_off_opposition_and_bad_order(self):
        with tempfile.TemporaryDirectory() as d:
            path = Path(d)/"input.npz"
            data = dict(ra=270, dec=-23, pix=.263, psi=np.ones((7,8,8)),
                        phi=np.ones((7,8,8)), mjd=60665+np.arange(7), night=np.arange(7))
            np.savez(path,**data)
            result = search(path,1,8)
            self.assertGreater(result["eligible_windows"],0)
            self.assertEqual(result["motion_trials"],0)
            data["mjd"] = data["mjd"][::-1]
            np.savez(path,**data)
            with self.assertRaises(ValueError):
                search(path,1,8)
