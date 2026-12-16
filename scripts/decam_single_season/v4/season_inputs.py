"""Extend an already acquired, centered 44-day season to 88 days. Reuse cached CCDs."""
import sys
from pathlib import Path
import json
import os
import shutil
import concurrent.futures as cf
import numpy as np
from astropy.time import Time
import requests
sys.path.insert(0, str(next(p for p in Path(__file__).resolve().parents if p.name == "scripts")))
import codepaths  # noqa: E402

codepaths.add()
import validation_data as vd
import validation_download as dl
from known_query import ccd_wcs
from s2_common import offsets

def acquire(short,raw,ra0,dec0):
    raw.mkdir(parents=True,exist_ok=True)
    vd.RAW=dl.RAW=raw
    for p in short.glob('*.fits'):
        dest=raw/p.name
        if not dest.exists():
            dest.symlink_to(os.path.relpath(p,raw))
    if not (raw/'plan.json').exists():
        def query(prod):
            path=raw/f'{prod}.json'
            if not path.exists():
                payload=dict(outfields=['md5sum','archive_filename','ifilter','exposure','dateobs_center',
                          'ra_center','dec_center','filesize'],
                         search=[['instrument','decam'],['proc_type','instcal'],['prod_type',prod],
                                 ['ra_center',ra0-.06,ra0+.06],['dec_center',dec0-.06,dec0+.06],
                                 ['caldat','2016-09-26','2016-12-24'],['exposure',89,1000]])
                r=requests.post(vd.API+'/adv_search/find/?limit=1000',json=payload,timeout=120)
                r.raise_for_status()
                res=r.json()[1:]
                if len(res)>=999:
                    raise ValueError('pagination required')
                with path.open('x') as out:
                    json.dump(res,out)
            return json.loads(path.read_text())
        imgs=query('image')
        masks={Path(m['archive_filename']).name.replace('_ood_','_ooi_'):m for m in query('dqmask')}
        entries={}
        for im in sorted(imgs,key=lambda i:i['archive_filename']):
            name=Path(im['archive_filename']).name
            t=Time(im['dateobs_center'].rstrip('Z')).mjd
            if name in masks and im['ifilter'][0] in 'riz' and 57658<=t<=57746 and not 57680<=t<=57724:
                key=name.split('_ooi_')[0]
                entries[key]=(key,im,masks[name])
        print(len(entries),'additional exposures to check',flush=True)
        rows=json.loads((short/'plan.json').read_text())
        initial=len(rows)
        with cf.ThreadPoolExecutor(4) as pool:
            for row in pool.map(vd.header,entries.values()):
                if not row:
                    continue
                key,im,_,want=row
                t=im['mjd_obs']
                if not (57658<=t<=57746) or 57680<=t<=57724:
                    continue
                base=np.stack([offsets([t],57702,1/d,ra0=ra0,dec0=dec0)[0] for d in (250,2000)])
                margin=330+.5*abs(t-57702)
                low,high=base.min(0)-margin,base.max(0)+margin
                headers=json.loads((raw/f'{key}_hdr.json').read_text())
                for i,h in enumerate(headers[1:],1):
                    w,nx,ny=ccd_wcs(h)
                    ra,dec=w.all_pix2world([0,nx,0,nx,nx/2],[0,0,ny,ny,ny/2],0)
                    en=np.array([(ra-ra0)*np.cos(np.radians(dec0)),dec-dec0])*3600
                    if (en.max(1)>low).all() and (en.min(1)<high).all():
                        want.append([i,h['EXTNAME']])
                if want:
                    rows.append(row)
        if len(rows)==initial or len(set(r[0] for r in rows))!=len(rows):
            raise ValueError('empty extension or overlapping keys')
        print(len(rows)-initial,'additional exposures selected',flush=True)
        with (raw/'plan.pending').open('x') as out:
            json.dump(sorted(rows,key=lambda row:row[0]),out,indent=1)
        (raw/'plan.pending').rename(raw/'plan.json')
    jobs=[]
    for key,im,mask,want in json.loads((raw/'plan.json').read_text()):
        for kind,rec in [('img',im),('dqm',mask)]:
            need={i:ext for i,ext in want if not (raw/f'{key}_{ext}_{kind}.fits').exists()}
            if need:
                jobs.append((key,kind,rec['md5sum'],need))
    def fetch(job):
        if shutil.disk_usage('.').free<27_000_000_000:
            raise RuntimeError('disk reserve')
        dl.retrieve(job)
    print(len(jobs),'batches',flush=True)
    with cf.ThreadPoolExecutor(4) as pool:
        list(pool.map(fetch,jobs))
if __name__=='__main__':
    acquire(Path('data/decam_single_season/v2/x1/raw'),Path('data/decam_single_season/v4/long_x1/raw'),34.4757,-4.9295)
