"""Choose DECam CCDs by propagated support. Retrieve individual HDUs under the shared cap."""
import sys
import fcntl
import json
import concurrent.futures as cf
import numpy as np
from astropy.wcs import WCS
from scripts.common.decam_download import hdr_from_json
from scripts.rubin.cosmos_archive import OUT,read,get,charge


def files(row):
    name = row['key']+'_'+row['ext']
    return {'img':OUT/'raw'/f'{name}_img.fits','dqm':OUT/'raw'/f'{name}_dqm.fits',
            'wt':OUT/'weight'/f'{name}_img.fits'}


def choose(l):
    rows=read(OUT/f'{l}.json')
    draws=np.load(OUT/f'{l}.npz')
    products=[]
    for row in rows:
        h=read(OUT/'headers'/(row['key']+'.json'))
        ra,dec=draws[row['key']]
        for i,head in enumerate(h[1:],1):
            if 'CRVAL1' not in head: continue
            w=WCS(hdr_from_json(head))
            center=w.all_pix2world([[1023,2047]],0)[0]
            if np.hypot(center[0]-ra.mean(),center[1]-dec.mean())>.31: continue
            x,y=w.all_world2pix(ra,dec,0)
            cover=(x>15)&(x<head['NAXIS1']-16)&(y>15)&(y<head['NAXIS2']-16)
            if cover.mean()>=.005:
                products.append(dict(row,hdu=i,ext=head['EXTNAME'],expnum=h[0]['EXPNUM'],coverage=float(cover.mean())))
    (OUT/f'ccds_{l}.json').write_text(json.dumps(products,indent=1))
    print(l,len(products),[(r['date'][5:],r['ext'],round(r['coverage'],3)) for r in products],flush=True)


def pull(job):
    r,t=job
    p=files(r)[t]
    try:
        get(p,f"/retrieve/{r['products'][t]}/?hdus={r['hdu']}",ceiling=36000000)
        print(p.parent.name,p.name,p.stat().st_size,flush=True)
    except Exception as exc:
        print('FAILED',p.name,exc,flush=True)


if __name__=='__main__':
    action,*leads=sys.argv[1:]
    if action=='choose':
        for l in leads: choose(l)
    elif action=='get':
        with (OUT/'.lock').open('a') as f, cf.ThreadPoolExecutor(8) as pool:
            fcntl.flock(f,fcntl.LOCK_EX | fcntl.LOCK_NB)
            jobs=[(r,t) for l in leads for r in read(OUT/f'ccds_{l}.json') for t in ('img','dqm','wt')]
            list(pool.map(pull,jobs))
            print(charge(0,'get'))
