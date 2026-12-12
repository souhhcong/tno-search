"""Anti-alias the native image and interpolate smooth WCS coordinates on a mesh."""
import numpy as np
from scipy import ndimage

SIGMA = 0.8

def mesh(source, target, shape):
    """Source coordinates on sparse knots, and the output positions between them."""
    def knots(n):
        return np.unique(np.r_[np.arange(0,n,32),n-1])
    h,w = shape
    y,x = knots(h),knots(w)
    xx,yy = np.meshgrid(x,y)
    u,v = source.all_world2pix(*target.all_pix2world(xx,yy,0),0,quiet=True)
    if not (np.isfinite(u).all() and np.isfinite(v).all()):
        raise ValueError("invalid CCD mesh")
    gy = np.interp(np.arange(h),y,np.arange(len(y)))
    gx = np.interp(np.arange(w),x,np.arange(len(x)))
    return v,u,gy,gx

def project(data, source, target, shape, prep=None):
    v,u,gy,gx = mesh(source,target,shape)
    if prep and prep.backend:
        coords = prep.backend.mesh(v, u, gy, gx)
    else:
        idx = np.array(np.meshgrid(gy,gx,indexing='ij'),dtype=np.float32)
        coords = [ndimage.map_coordinates(a,idx,order=1,output=np.float32) for a in (v,u)]
    if prep:
        prep.tick("coordinate_mesh")
        return prep.resample(data, coords)
    valid = np.isfinite(data)
    den = ndimage.gaussian_filter(valid.astype(np.float32),SIGMA)
    num = ndimage.gaussian_filter(np.where(valid,data,0),SIGMA)
    weight = ndimage.map_coordinates(den,coords,order=1)
    value = ndimage.map_coordinates(num,coords,order=1)
    return value/np.maximum(weight,1e-6),weight
