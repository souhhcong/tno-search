"""Extract peaks on linear-flux single-epoch PS1 cutouts before association."""
import numpy as np
from astropy.io import fits
from astropy.wcs import WCS
from scipy.ndimage import gaussian_filter, maximum_filter

from scripts.common.rubin_orbit import Q95


def peaks(data, width=1.7):
    """Return subpixel x,y and filtered contrast in robust background sigmas."""
    valid = np.isfinite(data)
    if valid.sum() < 1024:
        return np.empty((0,3))
    sky = np.median(data[valid])
    smooth = gaussian_filter(np.where(valid,data-sky,0.).astype(float),width)
    support = gaussian_filter(valid.astype(float),width,mode='constant') > .99
    if support.sum() < 1024:
        return np.empty((0,3))
    smooth -= np.median(smooth[support])
    noise = 1.4826*np.median(np.abs(smooth[support]))
    if not noise > 0:
        return np.empty((0,3))
    maxima = support & (smooth>=5*noise) & (smooth==maximum_filter(smooth,5))
    y,x = np.nonzero(maxima)
    def offset(dx,dy):
        a,b,c = smooth[y-dy,x-dx],smooth[y,x],smooth[y+dy,x+dx]
        return .5*(c-a)/np.maximum(2*b-a-c,1e-12)
    return np.column_stack((x+offset(1,0),y+offset(0,1),smooth[y,x]/noise))


def read_warp(path, utc):
    """Caller holds an image_cache pin. Check exposure ID against the visit time."""
    data, header = fits.getdata(path,header=True)
    if abs(header['MJD-OBS']-utc.mjd)*86400 > 75:
        raise ValueError(f'wrong exposure {path}')
    wcs = WCS(header, naxis=2)
    points = peaks(data)
    return wcs,np.column_stack((wcs.all_pix2world(points[:,:2],0),points[:,2])),np.isfinite(data)


def select(points, ellipse, east=0., north=0.):
    """Nearest eligible peak in Mahalanobis distance. Offsets are in arcseconds."""
    delta = (points[:,:2]-[ellipse['ra'],ellipse['dec']])*3600
    delta[:,0] *= np.cos(np.radians(ellipse['dec']))
    delta -= [east,north]
    d2 = np.sum(delta*np.linalg.solve(ellipse['cov'],delta.T).T,axis=1)
    if len(d2) and d2.min()<=Q95:
        return points[d2.argmin()]
    return None
