"""Numerical invariants for post-selection astrometry."""
import unittest
import numpy as np
import sys
from pathlib import Path
sys.path.insert(0, str(next(p for p in Path(__file__).resolve().parents if p.name == "scripts")))
import codepaths; codepaths.add()  # noqa: E401,E402
from s2_common import offsets
from v5.measure import Motion,interpolate,fit_motion

class JointFit(unittest.TestCase):
    def test_model_and_derivatives(self):
        times=np.arange(57680.,57724.,3.1)
        point=(34.4757,-4.9295)
        q=np.array([12.,-17.,.2,-.4,.0025])
        m=Motion(times,57702.,point)
        expected=q[:2]+offsets(times,57702.,q[4],q[2:4],*point)
        np.testing.assert_allclose(m.track(q),expected,atol=1e-8)
        for k,h in enumerate([1e-4,1e-4,1e-5,1e-5,1e-8]):
            delta=np.eye(5)[k]*h
            numeric=(m.track(q+delta)-m.track(q-delta))/(2*h)
            np.testing.assert_allclose(numeric.ravel(),m.jacobian(q)[:,k],atol=1e-6,rtol=1e-6)

    def test_gradient(self):
        y,x=np.mgrid[:30,:30]
        img=np.stack([x*x+3*y-.1*y*x]*3)
        xy=np.array([[4.1,7.2],[9.7,11.4],[16.8,13.6]])
        val,grad=interpolate(img,np.arange(3),xy)
        x,y=xy.T
        np.testing.assert_allclose(val,x*x+3*y-.1*y*x)
        np.testing.assert_allclose(grad,np.column_stack((2*x-.1*y,3-.1*x)))

    def test_insufficient_data(self):
        m=Motion(np.arange(57700.,57705.),57702.,(34.,-5.))
        q=np.array([0.,0.,0.,0.,.001])
        img=np.zeros((5,96,96))
        out,status=fit_motion(m,img,img,.5,q)
        np.testing.assert_array_equal(q,out)
        self.assertEqual(status,'coverage')
