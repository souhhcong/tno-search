"""Exploratory paired, blind-in-position scan on a retired DECam background."""
import argparse
import ctypes
import itertools
import json
from pathlib import Path
import subprocess
import sys
import tempfile
from time import perf_counter

import numpy as np
from astropy.io.fits import Header
from astropy.wcs import WCS
from scipy import ndimage as nd
from scipy.spatial import cKDTree

from search import OUT, ASEC, OB, POLE, observer, basis, templates, stack
sys.path.insert(0, str(Path(__file__).resolve().parents[1]/"common"))
import orbits
from psf_stamps import load_star_library, render_star_stamp

PIX = .526
R = 105
N = 2*R+1
Y,X = 215,322
SEEDS = [26121701,26121702,26121703,26121704]


def geometry(rows):
    t = np.array([row["mjd"] for row in rows])
    assert len(t)==15 and np.ptp(t)<=28 and np.all(np.diff(t)>0)
    assert np.unique(np.floor(t-.625),return_counts=True)[1].tolist()==[3]*5
    assert ''.join(row['band'] for row in rows)=='izz'*5
    mid = (t[0]+t[-1])/2
    obs = observer(np.r_[t,mid])
    direction = obs[-1]/np.linalg.norm(obs[-1])
    u, axes = basis(np.rad2deg(np.arctan2(direction[1],direction[0])),
                    np.rad2deg(np.arcsin(direction[2])))
    grid = list(templates(t-mid,obs,u,axes,500,800))
    return t,mid,u,axes,grid


def population(seed,t,mid,u,axes,radius=R):
    rng = np.random.default_rng(seed)
    times = np.r_[t,mid]
    observers,_ = orbits.observer_ephemeris(times)
    sun,sv = orbits.sun_posvel(mid)
    colors = orbits.kbo_colors()
    objects = []
    while len(objects)<150:
        xy = rng.uniform(-radius+4,radius-4,2)*PIX
        if any(np.linalg.norm(xy-o["xy"])<4 for o in objects):
            continue
        d = rng.uniform(500,800)
        a = rng.uniform((d+200)/2,500)
        inc = np.deg2rad(rng.uniform(1,15))
        aim = u+xy@axes/ASEC
        aim /= np.linalg.norm(aim)
        origin = observers[-1]-sun
        rho = np.sqrt(d*d-origin@origin+(origin@aim)**2)-origin@aim
        radial = (origin+rho*aim)/d
        east = np.cross(POLE,radial)
        cos_pa = np.cos(inc)/np.linalg.norm(east)
        east /= np.linalg.norm(east)
        tang = cos_pa*east+rng.choice([-1,1])*np.sqrt(1-cos_pa**2)*np.cross(radial,east)
        vt = np.sqrt(orbits.MU*(400-40000/a))/d
        vr = rng.choice([-1,1])*np.sqrt(max(0,orbits.MU*(2/d-1/a)-vt**2))
        ra,dec = orbits.integrate_gravity(sun+d*radial,sv+vt*tang+vr*radial,mid,times,observers)
        dirs = np.array([basis(a0,d0)[0] for a0,d0 in zip(ra,dec)])
        track = ASEC*(dirs@axes.T)/(dirs@u)[:,None]
        if np.max(abs(track[-1]))>(radius-3)*PIX or any(np.linalg.norm(track[-1]-o["xy"])<4 for o in objects):
            continue
        objects.append(dict(xy=track[-1],track=track[:-1],d=d,mag=rng.uniform(23,26),
                            colors=colors[rng.integers(len(colors))]))
    return objects


def prepare(folder,rows):
    grid = WCS(naxis=2)
    grid.wcs.crval = rows[0]['center']
    grid.wcs.crpix = [1,1]
    grid.wcs.ctype = ["RA---TAN","DEC--TAN"]
    grid.wcs.cdelt = [1/3600]*2
    y,x = np.mgrid[-Y:Y+1,-X:X+1]
    ra,dec = grid.all_pix2world(x*PIX,y*PIX,0)
    for row in rows:
        key = row['key']
        img = np.load(folder/f"{key}.npy")
        lib = load_star_library(folder/f"{key}_stars.npz")
        assert img.shape==(1520,1040) and lib.stars and not lib.used_fallback
        for s in lib.stars:
            s.x_ccd -= row['x0']
            s.y_ccd -= row['y0']
        w = WCS(Header.fromstring(row['wcs']))
        xx,yy = w.all_world2pix(ra,dec,0)
        coord = np.stack([yy-row['y0'],xx-row['x0']])
        if (coord.min()<16 or coord[0].max()>1503 or coord[1].max()>1023):
            raise ValueError((key,coord.min(),coord.max()))
        row.update(img=img,lib=lib,coord=coord,w=w)
    return grid


def maps(rows,grid,objects,seed):
    rng = np.random.default_rng(seed+1000)
    frames = []
    if objects:
        tracks = np.stack([o['track'] for o in objects])
        ra,dec = grid.all_pix2world(tracks[:,:,0],tracks[:,:,1],0)
    for j,row in enumerate(rows):
        data = row['img'].copy()
        if objects:
            xx,yy = row['w'].all_world2pix(ra[:,j],dec[:,j],0)
            for x,y,o in zip(xx,yy,objects):
                mag = orbits.band_mean_mag(o['mag'],*o['colors'],row['band'])-orbits.KBO_BRIGHTER
                flux = 10**(.4*(row['zp']-mag))
                ok = render_star_stamp(data,x-row['x0'],y-row['y0'],flux,row['lib'],rng,4.)
                assert ok
        proj = nd.map_coordinates(data,row['coord'],order=1)
        frames.append((proj-np.nanmedian(proj))*10**(.4*(25-row['zp'])))
    return filter_frames(rows, np.stack(frames))


def filter_frames(rows, frames):
    p,f = np.empty_like(frames),np.empty_like(frames)
    for band in 'iz':
        ids = [i for i,r in enumerate(rows) if r['band']==band]
        ref = np.ma.median(np.ma.masked_invalid(frames[ids]),axis=0).filled(np.nan)
        static = nd.maximum_filter(ref>6*1.4826*np.nanmedian(abs(ref)),size=9)
        for i in ids:
            diff = frames[i]-ref
            bad = static | nd.maximum_filter(~np.isfinite(diff),size=5)
            sig = rows[i]['fwhm']/2.355/2
            amp = nd.gaussian_filter(np.nan_to_num(diff),sig)*4*np.pi*sig**2
            amp -= np.median(amp[~bad])
            err = 1.4826*np.median(abs(amp[~bad]))
            scale = 10**(.4*(.28 if band=='i' else .43))
            p[i] = amp*scale/err**2
            f[i] = scale**2/err**2
            p[i,bad] = f[i,bad] = np.nan
    return p,f


def library(run):
    so = run/"scan.dylib"
    subprocess.run(["clang","-O3","-shared","-fPIC",str(Path(__file__).with_name("e1_scan.c")),
                    "-o",str(so)],check=True)
    fn = ctypes.CDLL(str(so)).scan
    fn.argtypes = [ctypes.c_int]*4+[ctypes.c_void_p]*5
    fn.restype = None
    return fn


def scan(fn,p,f,deltas):
    start = perf_counter()
    offsets = np.ascontiguousarray(deltas,dtype=np.float64)
    assert offsets.shape[1:]==(15,2) and np.all(np.max(abs(offsets),axis=(0,1))+R+1<[X,Y])
    assert p.shape==f.shape==(15,2*Y+1,2*X+1)
    assert p.dtype==f.dtype==np.float32 and p.flags.c_contiguous and f.flags.c_contiguous
    best = np.full((N,N),-np.inf,dtype=np.float32)
    ids = np.full((N,N),-1,dtype=np.int32)
    fn(*p.shape[1:],N,len(offsets),*[a.ctypes.data for a in (p,f,offsets,best,ids)])
    return best,ids,perf_counter()-start


def check(fn,p,f,deltas):
    y,x = np.mgrid[-R:R+1:7,-R:R+1:7]
    for d in deltas[::100]:
        actual,_,_ = scan(fn,p,f,d[None])
        ref = stack(p,f,np.arange(15)//3,np.stack([x+X,y+Y]),d)[0]
        np.testing.assert_allclose(actual[::7,::7],ref,atol=2e-5,rtol=2e-5)


def run_trial(folder, mode):
    run = Path(tempfile.mkdtemp(dir=OUT,prefix=mode+"_"))
    print(run,flush=True)
    fn = library(run)
    rows = json.loads((folder/"inputs.json").read_text())
    t,mid,u,axes,grid = geometry(rows)
    tan = prepare(folder,rows)
    motions = np.array([v[2] for v in grid])/PIX
    arms = {"one":np.arange(1,len(grid),3),"three":np.arange(len(grid))}
    def process(objects,seed):
        p,f = maps(rows,tan,objects,seed)
        if mode=="clipped":
            bound = 5*np.sqrt(f)
            np.clip(p,-bound,bound,out=p)
        return p,f
    clean = process([],0)
    check(fn,*clean,motions)
    print("reference check passed",np.ptp(t),len(grid),flush=True)
    permutations = list(itertools.permutations(range(5)))[1:]
    order = np.random.default_rng(261217).choice(len(permutations),30,replace=False)
    controls = {name:[] for name in arms}
    times = {name:[] for name in arms}
    for i in [-1,*order]:
        idx = np.arange(15) if i==-1 else np.arange(15).reshape(5,3)[list(permutations[i])].ravel()
        p,f = (a[idx] for a in clean)
        for name,inds in arms.items():
            best,_,sec = scan(fn,p,f, motions[inds]*(-1 if i==-1 else 1))
            times[name].append(sec)
            controls[name].append(float(best.max()))
        if len(times['one'])%5==1:
            print("control",len(times['one']),sec,flush=True)
    cuts = {name:max(scores) for name,scores in controls.items()}
    print("cuts",cuts,flush=True)
    results = []
    for seed in SEEDS:
        objects = population(seed,t,mid,u,axes)
        p,f = process(objects,seed)
        records = [dict(seed=seed,mag=o['mag'],d=o['d']) for o in objects]
        for name,inds in arms.items():
            best,ids,sec = scan(fn,p,f,motions[inds])
            y,x = np.where((best>cuts[name]) & (best==nd.maximum_filter(best,size=5)))
            positions = np.column_stack((x-R,y-R))*PIX
            matched = set()
            for j,xy in enumerate(positions):
                track = grid[inds[ids[y[j],x[j]]]][2]+xy
                for k in cKDTree([o['xy'] for o in objects]).query_ball_point(xy,1.5):
                    rms = np.sqrt(np.mean(np.sum((objects[k]['track']-track)**2,axis=1)))
                    if rms<=1.5:
                        matched.add(k)
            for k,record in enumerate(records):
                record[name] = k in matched
            print(seed,name,len(matched),"matched of 150,",len(x),"peaks",flush=True)
        results.extend(records)
    # Explicit reference grid: two orthogonal rates out to escape speed,
    # with <=0.1 arcsec half-step error per axis at the window endpoints.
    dv = .2/(np.ptp(t)/2)
    broad = 0
    for i in arms["one"]:
        limit = ASEC*np.sqrt(2*orbits.MU/grid[i][0]**3)/dv
        axis = np.arange(-np.ceil(limit),np.ceil(limit)+1)
        broad += int((axis[:,None]**2+axis**2<=limit**2).sum())
    summary = dict(mode=mode,inputs=folder.name,days=float(np.ptp(t)),seeds=SEEDS,grid_count_only=broad,
                   trials={k:len(v) for k,v in arms.items()},cuts=cuts,control_max=controls,
                   seconds=times,results=results)
    (run/"report.json").write_text(json.dumps(summary,indent=2,allow_nan=False))
    print("grid",broad,"seconds", {n:np.median(v) for n,v in times.items()})


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("folder",type=Path)
    parser.add_argument("--device",choices=["cpu"],required=True)
    parser.add_argument("--mode",choices=["original","clipped"],required=True)
    args = parser.parse_args()
    run_trial(args.folder,args.mode)
