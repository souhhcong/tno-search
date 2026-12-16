"""Exercise the experimental projector with synthetic images and an actual S1 WCS."""
from pathlib import Path
import unittest
import numpy as np
from astropy.wcs import WCS
from astropy.io import fits
from v2.resample import project

def frame(size, pixel, center=(42.82,0)):
    w = WCS(naxis=2)
    w.wcs.ctype = ['RA---TAN','DEC--TAN']
    w.wcs.crval = center
    w.wcs.crpix = [size/2+.5]*2
    w.wcs.cdelt = [-pixel/3600,pixel/3600]
    return w

class Project(unittest.TestCase):
    def test_flux_centroid(self):
        y,x = np.indices((128,128))
        image = np.exp(-((x-63.1)**2+(y-64.3)**2)/(2*1.7**2)).astype('f')
        out,weight = project(image,frame(128,.25),frame(64,.5),(64,64))
        self.assertAlmostEqual(out.sum()*4/image.sum(),1.,delta=.001)
        self.assertAlmostEqual((out*np.arange(64)).sum()/out.sum(),31.3,delta=.002)
        self.assertAlmostEqual((out.T*np.arange(64)).sum()/out.sum(),31.9,delta=.002)

    def test_mask_and_constant(self):
        image = np.full((128,128),7.,np.float32)
        image[60:69,60:69]=np.nan
        out,weight = project(image,frame(128,.25),frame(64,.5),(64,64))
        self.assertLess(weight[32,32],.99)
        np.testing.assert_allclose(out[weight>.99],7,atol=1e-5)

    def test_real_mesh(self):
        path = sorted(Path('data/decam_single_season/s1_blind/raw').glob('*_img.fits'))[0]
        h = fits.getheader(path,1)
        src = WCS(h)
        target = frame(512,.5,src.all_pix2world([[1024,2048]],0)[0])
        y,x = np.indices((512,512))
        u,v = src.all_world2pix(*target.all_pix2world(x,y,0),0)
        a = np.empty((h['NAXIS2'],h['NAXIS1']),np.float32)
        for axis,expected in [(1,u),(0,v)]:
            a[:] = np.arange(a.shape[axis]).reshape((-1,1) if axis==0 else (1,-1))
            got,mask = project(a,src,target,x.shape)
            self.assertGreater(mask.min(),.99)
            self.assertLess(np.max(np.abs(got-expected)),.005)

class NativeInjection(unittest.TestCase):
    def test_moffat_flux_preserves_masks_and_edges(self):
        from v2.native_test import render
        im = np.zeros((120,120),np.float32)
        render(im,60.2,60.4,1.,4.8)
        self.assertAlmostEqual(float(im.sum()),1.,delta=.0001)
        y,x = np.indices(im.shape)
        self.assertAlmostEqual((im*x).sum()/im.sum(),60.2,delta=.001)
        self.assertAlmostEqual((im*y).sum()/im.sum(),60.4,delta=.001)
        im[:]=0
        im[0,0]=np.nan
        render(im,0,0,1.,4.8)
        self.assertTrue(np.isnan(im[0,0]))
        self.assertTrue(.2<np.nansum(im)<.5)

class Gate(unittest.TestCase):
    def test_decision(self):
        from v2.compare import decision
        import copy
        a=dict(overall=dict(hits=20),track=dict(hits=19),faint=dict(hits=2),clean=dict(count=0),seconds=100)
        b=copy.deepcopy(a)
        self.assertFalse(all(decision(a,b).values()))
        b['overall']['hits']+=1
        b['seconds']-=1
        self.assertTrue(all(decision(a,b).values()))
        for k in ('track','faint','clean'):
            worse=copy.deepcopy(b)
            if k=='clean':
                worse[k]['count']+=1
            else:
                worse[k]['hits']-=1
            self.assertFalse(all(decision(a,worse).values()))

    def test_pair_alignment(self):
        from v2.compare import paired
        def hit(mag,found):
            return dict(mag=mag,dist_au=300.,recovered=found,fitted_rms_arcsec=.4 if found else None)
        a=[hit(23,True),hit(24,False)]
        b=[hit(23,True),hit(24,True)]
        self.assertEqual(paired(a,b)['gained'],1)
        self.assertEqual(paired(a,b)['mutual'],1)
        with self.assertRaises(AssertionError):
            paired(a,b[::-1])

class Recenter(unittest.TestCase):
    def test_consistency_and_no_score_inflation(self):
        from v3.polish import polish,consistent
        from scipy.stats import chi2
        limits=chi2.isf(.001,np.arange(10))
        dt=np.arange(-4.,5.)
        y,x=np.mgrid[:40,:40]
        psi=np.array([10*np.exp(-((x-20.5)**2+(y-19.5)**2)/4) for _ in dt])
        phi=np.ones_like(psi)
        for sign in (1,-1):
            score=np.array([10.,10.,6.])
            pos=np.full((3,2),20.)
            vel=np.zeros_like(pos)
            paths=np.zeros((3,2,9))
            tracks=np.full((3,2,9),20)
            p=np.full((3,9),10.)
            p[[0,2],0]=100.
            f=np.ones_like(p)
            self.assertEqual(consistent(p,f,limits).tolist(),[False,True,False])
            changed=polish(psi*sign,phi,dt,.5,score,pos,vel,paths,p,f,tracks,sign,limits,1.6)
            self.assertEqual(changed,[0])
            self.assertTrue(consistent(p,f,limits)[0])
            self.assertLessEqual(score[0],10.)
            np.testing.assert_array_equal(pos[1:],20.)
            np.testing.assert_array_equal(pos[0],[20.5,19.5])
