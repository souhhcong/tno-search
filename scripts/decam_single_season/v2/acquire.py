"""Download only public survey inputs for a preselected field. No candidate data involved."""
import concurrent.futures as cf
import json
from pathlib import Path
import shutil
import sys
import numpy as np
from astropy.time import Time
sys.path.insert(0, str(next(p for p in Path(__file__).resolve().parents if p.name == "scripts")))
import codepaths  # noqa: E402
from fields import RA,DEC,LO,HI,RAW_DIR
from s2_common import offsets, D_MIN,D_MAX,BOX_ARCMIN,V_ORB_MAX

codepaths.add(len(sys.path))
import validation_data as vd
import validation_download as download
from known_query import ccd_wcs

raw = Path(RAW_DIR)
assert str(raw).startswith("data/decam_single_season/v2/")
vd.RAW = download.RAW = raw
vd.RA,vd.DEC = RA,DEC

def plan():
    raw.mkdir(exist_ok=True,parents=True)
    images = vd.query("image")
    masks = {Path(m["archive_filename"]).name.replace("_ood_", "_ooi_"):m for m in vd.query("dqmask")}
    rows = {}
    for im in sorted(images,key=lambda i:i["archive_filename"]):
        name = Path(im['archive_filename']).name
        if im["ifilter"][0] in 'riz' and name in masks and LO<=Time(im["dateobs_center"].rstrip('Z')).mjd<=HI:
            key = name.split('_ooi_')[0]
            rows[key] = (key,im,masks[name])
    print(len(rows),"exposures with masks",flush=True)
    if not rows:
        raise ValueError("No paired exposures")
    ref = (LO+HI)/2
    result = []
    with cf.ThreadPoolExecutor(5) as pool:
        for entry in pool.map(vd.header,rows.values()):
            if not entry:
                continue
            key,im,_,want = entry
            t = im['mjd_obs']
            if not LO<=t<=HI:
                continue
            base = np.array([offsets([t],ref,1/d,ra0=RA,dec0=DEC)[0] for d in (D_MIN,D_MAX)])
            margin = BOX_ARCMIN*30 + 30 + V_ORB_MAX*abs(t-ref)
            low, high = base.min(0)-margin,base.max(0)+margin
            for i,h in enumerate(json.loads((raw/f"{key}_hdr.json").read_text())[1:],1):
                w,nx,ny = ccd_wcs(h)
                ra,dec = w.all_pix2world([0,nx,0,nx,nx/2],[0,0,ny,ny,ny/2],0)
                en = np.array([(ra-RA)*np.cos(np.radians(DEC)),dec-DEC])*3600
                if (en.max(1)>low).all() and (en.min(1)<high).all():
                    want.append([i,h["EXTNAME"]])
            if want:
                result.append(entry)
    if len({int(e[1]['mjd_obs']-.625) for e in result})<5:
        raise ValueError('insufficient nights')
    with (raw/'plan.json').open('x') as stream:
        json.dump(result,stream,indent=1)

def fetch(job):
    if shutil.disk_usage('.').free<24_000_000_000:
        raise RuntimeError('disk reserve')
    download.retrieve(job)

if __name__=='__main__':
    if not (raw/'plan.json').exists():
        plan()
    jobs = []
    for key,im,mk,want in json.loads((raw/'plan.json').read_text()):
        for kind,rec in [('img',im),('dqm',mk)]:
            need = {i:ext for i,ext in want if not (raw/f'{key}_{ext}_{kind}.fits').exists()}
            if need:
                jobs.append((key,kind,rec['md5sum'],need))
    print(len(jobs),'batches',flush=True)
    with cf.ThreadPoolExecutor(5) as pool:
        list(pool.map(fetch,jobs))
