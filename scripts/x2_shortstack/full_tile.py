"""Local 10 arcminute E1 mosaic with independent native-CCD injections."""
import json
from pathlib import Path
import tempfile
from time import perf_counter

import numpy as np
from astropy.io import fits
from astropy.time import Time
from astropy.wcs import WCS
from scipy import ndimage as nd
from scipy.interpolate import RectBivariateSpline

from e1_trial import PIX, SEEDS, geometry, population, filter_frames, orbits
from e1_inputs import RAW, images, extract_star_library
from psf_stamps import render_star_stamp
from search import OUT

RADIUS = round(300/PIX)
SIZE = 2*RADIUS+1
X, Y = RADIUS+215, RADIUS+110
CENTER = (6.96761164415641, -42.67626666666666)


def coords(w, grid):
    # Smooth TAN-to-TPV mapping on a coarse mesh, checked at off-grid points.
    y,x = np.mgrid[-Y:Y:61j,-X:X:71j]
    src = w.all_world2pix(*grid.all_pix2world(x*PIX,y*PIX,0),0)
    sy,sx = np.arange(-Y,Y+1),np.arange(-X,X+1)
    xx,yy = [RectBivariateSpline(y[:,0],x[0],z)(sy,sx) for z in src]
    k = np.s_[7::51,9::49]
    ty,tx = np.meshgrid(sy[7::51],sx[9::49],indexing="ij")
    actual = w.all_world2pix(*grid.all_pix2world(tx*PIX,ty*PIX,0),0)
    np.testing.assert_allclose([xx[k],yy[k]],actual,rtol=0,atol=.002)
    return yy,xx


def prepare():
    start = perf_counter()
    plan = json.loads((RAW/"plan.json").read_text())
    files = [RAW/f"{key}_{c}_{kind}.fits" for key,_,_,want in plan
             for _,c in want for kind in ("img","dqm")]
    if len(set(files))!=240 or not all(f.is_file() and f.stat().st_size for f in files):
        raise RuntimeError("Missing inputs, refusing any transfer")
    rows = [dict(key=key,band=im["ifilter"][0],ccds=[c for _,c in want],
                 mjd=float(Time(im["dateobs_center"].rstrip("Z")).mjd))
            for key,im,_,want in plan[:19] if im["ifilter"][0] in "iz"]
    t,mid,u,axes,grid = geometry(rows)
    out = Path(tempfile.mkdtemp(dir=OUT,prefix="full_"))
    print(out,flush=True)
    tan = WCS(naxis=2)
    tan.wcs.crval = CENTER
    tan.wcs.crpix = [1,1]
    tan.wcs.ctype = ["RA---TAN","DEC--TAN"]
    tan.wcs.cdelt = [1/3600]*2
    rngs = {s:np.random.default_rng(s+1000) for s in SEEDS}
    truth = {s:population(s,t,mid,u,axes,RADIUS) for s in SEEDS}
    worlds = {}
    for s,objects in truth.items():
        xy = np.array([o["track"] for o in objects])
        worlds[s] = tan.all_pix2world(xy[:,:,0],xy[:,:,1],0)
    shape = (15,2*Y+1,2*X+1)
    frames = {s:np.full(shape,np.nan,np.float32) for s in [0,*SEEDS]}
    with images(RAW):
        for j,row in enumerate(rows):
            key = row["key"]
            widths = []
            row["stars"] = {}
            for c in row["ccds"]:
                with fits.open(RAW/f"{key}_{c}_img.fits") as z:
                    h = z[1].header.copy()
                    zp = float(z[0].header.get("MAGZERO") or h["MAGZERO"])
                    raw = z[1].data.astype(np.float32)
                with fits.open(RAW/f"{key}_{c}_dqm.fits") as z:
                    raw[z[1].data!=0] = np.nan
                w = WCS(h)
                yy,xx = coords(w,tan)
                iy,ix = np.where((xx>=0)&(xx<raw.shape[1]-1)&(yy>=0)&(yy<raw.shape[0]-1))
                if not len(iy):
                    continue
                widths.append(float(h["FWHM"]))
                sky = float(np.nanmedian(raw[::4,::4]))
                lib = extract_star_library(raw-sky,widths[-1],float(h["SATURATE"])-sky)
                if not lib.stars or lib.used_fallback:
                    raise RuntimeError(f"{key} {c}: no empirical stars")
                row["stars"][c] = len(lib.stars)
                loc = np.stack([yy[iy,ix],xx[iy,ix]])
                for s,frame in frames.items():
                    data = raw.copy() if s else raw
                    if s:
                        ra,dec = worlds[s]
                        cx,cy = w.all_world2pix(ra[:,j],dec[:,j],0)
                        for x,y,o in zip(cx,cy,truth[s]):
                            mag = orbits.band_mean_mag(o["mag"],*o["colors"],row["band"])-orbits.KBO_BRIGHTER
                            render_star_stamp(data,x,y,10**(.4*(zp-mag)),lib,rngs[s],4.)
                    vals = nd.map_coordinates(data,loc,order=1)
                    frame[j,iy,ix] = (vals-np.nanmedian(vals))*10**(.4*(25-zp))
            row["fwhm"] = float(np.median(widths))
            print(key,row["stars"],round(perf_counter()-start,1),flush=True)
    for s,frame in frames.items():
        p,f = filter_frames(rows,frame)
        bound = 5*np.sqrt(f)
        np.clip(p,-bound,bound,out=p)
        np.save(out/f"{s}_p.npy",p)
        np.save(out/f"{s}_f.npy",f)
        print("maps",s,round(perf_counter()-start,1),flush=True)
    elapsed = perf_counter()-start
    (out/"fixture.json").write_text(json.dumps(dict(rows=rows,truth=truth,seconds=elapsed,
        center=CENTER,pix=PIX,size=SIZE),default=lambda v:v.tolist(),allow_nan=False))


if __name__ == "__main__":
    prepare()
