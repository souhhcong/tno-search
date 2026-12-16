"""Independent checks of derivatives, observation gating and propagation."""
import unittest

import numpy as np

from scripts.rubin.rubin_progressive import replay
from scripts.rubin.rubin_link import basis
from scripts.common.rubin_orbit import Dynamics, Observation, Orbit, regions, sample_directions


class OrbitTests(unittest.TestCase):
    def setUp(self):
        frame = basis(330.,-12.)
        self.obs = [Observation.make(frame,'W84',t,330.,-12.,.15,str(i))
                    for i,t in enumerate([61000.,60900.,57500.])]
        self.model = Dynamics(frame,self.obs[0].t,device='cpu')
        self.state = np.array([100.,-30.,6.,-1.,1/60,.00001])
        self.orbit = Orbit(self.state,np.diag([.01,.01,.001,.001,1e-10,1e-12]),0.,True)

    def test_light_time_jacobian(self):
        _,j = self.model.evaluate(self.state,self.obs)
        for k,step in enumerate([1.,1.,.01,.01,1e-6,1e-7]):
            shift = np.eye(6)[k]*step
            a = self.model.evaluate(self.state+shift,self.obs)[0]
            b = self.model.evaluate(self.state-shift,self.obs)[0]
            np.testing.assert_allclose(j[:,:,k],(a-b)/(2*step),rtol=2e-5,atol=1e-4)

    def test_no_position_leakage_on_miss(self):
        for o in self.obs:
            o.xy = np.array([1e5,1e5])
        scores = list(replay('fixture','test',self.model,[],self.orbit,self.obs))
        for row in scores:
            self.assertEqual(row['hit'],0)
            self.assertEqual(row['prior_matches'],0)
            self.assertAlmostEqual(row['area'],row['direct_area'],places=3)

    def test_propagated_draws_agree_in_zero_width_limit(self):
        fixed = Orbit(self.state,np.zeros((6,6)),0.,True)
        samples = list(sample_directions(self.model,fixed,self.obs[1:],
                                         np.random.default_rng(4),count=4))
        expected = self.model.evaluate(self.state,self.obs[1:])[0]
        for rays,xy in zip(samples,expected,strict=True):
            projected = 206264.80624709636*rays[0,:2]/rays[0,2]
            np.testing.assert_allclose(projected,xy,atol=.0001,rtol=0)

    def test_predictive_floor(self):
        zero = Orbit(self.state,np.zeros((6,6)),0.,True)
        for region in regions(self.model,zero,self.obs):
            self.assertAlmostEqual(region['major'],region['minor'])
            self.assertGreater(region['minor'],.15)


if __name__=='__main__':
    unittest.main()
