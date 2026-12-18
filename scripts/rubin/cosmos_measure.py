"""Forced matched-filter photometry of paired bound trajectories on calibrated, masked DECam CCDs."""
import sys
import json
import warnings
import numpy as np
from astropy.io import fits
from astropy.wcs import WCS
from scipy.ndimage import gaussian_filter, map_coordinates
from scripts.common.image_cache import Cache
from scripts.planet_x2.colab_worker import Reader, read_header, data_span, datasum
from scripts.rubin.cosmos_fetch import files, OUT, read


def verify(row):
    for kind,p in files(row).items():
        with p.open('rb') as f:
            stream=Reader(iter(lambda:f.read(1024*1024),b''))
            _,primary=read_header(stream)
            stream.copy_summed(data_span(primary))
            hdr,meta=read_header(stream)
            computed=stream.copy_summed(data_span(meta))
            if not stream.at_end() or datasum(hdr)!=computed or meta.get('EXTNAME')!=row['ext']:
                raise ValueError((p.name,kind,meta.get('EXTNAME'),datasum(hdr),computed))
        with fits.open(p) as h:
            if len(h)!=2 or h[0].header['EXPNUM']!=row['expnum'] or h[1].shape!=(4094,2046):
                raise ValueError((p.name,h[0].header['EXPNUM'],h[1].shape))
            if kind=='img':
                print(row['key'],row['ext'],row['band'],h[0].header.get('MAGZERO'),h[0].header.get('FWHM'),row['seeing'],flush=True)


def preflight(rows):
    paths=[str(p) for r in rows for p in files(r).values()]
    if len(paths)!=len(set(paths)) or not all(p.is_file() for r in rows for p in files(r).values()):
        raise ValueError('missing or duplicate files')
    cache=Cache()
    cache.need(paths,dry=True)
    return cache.images(*paths)


def sample(row,sky,offset=(0.,0.)):
    """Gaussian forced flux in units of a 25 mag source. Equal effective PSF across epochs."""
    paths=files(row)
    with fits.open(paths['img']) as h:
        w=WCS(h[1].header)
        zp=float(h[0].header['MAGZERO'])
        img=h[1].data.astype('f')
    with fits.open(paths['dqm']) as h:
        good=h[1].data==0
    with fits.open(paths['wt']) as h:
        good &= h[1].data>0
    good &= np.isfinite(img)
    med=np.nanmedian(np.where(good[::8,::8],img[::8,::8],np.nan))
    psf=row['seeing']/2.35482/.263
    sigma=2.65
    kernel=np.sqrt(sigma**2-psf**2)
    image=np.where(good,img-med,0.)
    sm=gaussian_filter(image,kernel)
    cover=gaussian_filter(good.astype('f'),kernel)
    # Remove broad residuals using a second kernel. Normalize the response to unit source flux.
    broad=7.
    bg=gaussian_filter(image,np.sqrt(broad**2-psf**2))
    bgcover=gaussian_filter(good.astype('f'),np.sqrt(broad**2-psf**2))
    sm-=bg
    sm*=2*np.pi/(sigma**-2-broad**-2)*10**(.4*(25-zp))
    sm[(cover<.9)|(bgcover<.75)|(~good)]=np.nan
    flux=np.full(sky.shape[1:],np.nan,dtype='f')
    for j in range(sky.shape[1]):
        a,b=sky[:,j]
        # Use an interpolated WCS over this small patch and test its accuracy against exact samples.
        from scipy.interpolate import RectBivariateSpline
        xs=np.linspace(a.min(),a.max(),12)
        ys=np.linspace(b.min(),b.max(),12)
        gx,gy=np.meshgrid(xs,ys,indexing='ij')
        x,y=w.all_world2pix(gx,gy,0)
        if x.max()<0 or y.max()<0 or x.min()>2046 or y.min()>4094: continue
        xx,yy=[RectBivariateSpline(xs,ys,v).ev(a,b) for v in (x,y)]
        test=w.all_world2pix(a[0,::250],b[0,::250],0)
        if np.max(np.abs(np.array(test)-[xx[0,::250],yy[0,::250]]))>.01:
            raise ValueError("WCS approximation exceeds .01 pixel")
        flux[j]=map_coordinates(sm,[yy+offset[1],xx+offset[0]],order=1,cval=np.nan)
    return flux


def measure(lead,dense=False):
    rows=read(OUT/f'ccds_{lead}.json')
    draws=np.load(OUT/(f'dense_{lead}.npz' if dense else f'{lead}.npz'))
    offsets=np.r_[0,np.arange(-60,0,6),np.arange(6,61,6)]
    if dense: offsets=np.array([0])
    # All exposures sample the same set of sky positions for stationary-source comparisons.
    sky=np.stack([draws[r['key']] for r in rows],axis=1)[:,:,None,:]+np.array([np.zeros_like(offsets),offsets])[:,None,:,None]/3600
    with preflight(rows):
        for row in rows: verify(row)
        for j,row in enumerate(rows):
            dest=OUT/(("dense_" if dense else "")+f'flux_{lead}_{j}.npy')
            if not dest.exists():
                f=sample(row,sky)
                np.save(dest,f)
                print(lead,j,'valid',round(np.isfinite(f[j,0]).mean(),3),flush=True)


if __name__=='__main__':
    dense = "--dense" in sys.argv
    for lead in sys.argv[1:]:
        if lead != "--dense": measure(lead,dense)
