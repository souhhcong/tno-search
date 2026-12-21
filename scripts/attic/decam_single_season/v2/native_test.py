"""Separate S1 development stress test. Render finite-wing sources in calibrated CCDs."""
from pathlib import Path
import json
import os
import shutil
import subprocess
import sys
import time
import hashlib
import numpy as np
from astropy.wcs import WCS

BETA=3.5
SEED=20261216
N=120
ROOT=Path('data/decam_single_season/v2/native_s1')
BASE=Path('data/decam_single_season/v2/x2')

def render(img,x,y,flux,fwhm):
    # Integrated Moffat profile, 2x2 subpixel quadrature, no renormalization at masks or edges.
    radius=int(np.ceil(8*fwhm))
    if x < -radius or x>=img.shape[1]+radius or y < -radius or y>=img.shape[0]+radius:
        return
    i,j=int(round(x)),int(round(y))
    l,r=max(0,i-radius),min(img.shape[1],i+radius+1)
    b,t=max(0,j-radius),min(img.shape[0],j+radius+1)
    yy,xx=np.ogrid[b:t,l:r]
    a2=(fwhm/2)**2/(2**(1/BETA)-1)
    for dy in (-.25,.25):
        for dx in (-.25,.25):
            img[b:t,l:r]+=flux*(BETA-1)/(4*np.pi*a2)*(1+((xx+dx-x)**2+(yy+dy-y)**2)/a2)**(-BETA)

def catalogue(fakes,plan,grid,nx,ny,pix,ref,offsets):
    times=[im['mjd_obs'] for _,im,_,_ in plan]
    paths=np.array([offsets(times,ref,f['inv_d'],(f['ve'],f['vn']))+[f['e0'],f['n0']] for f in fakes])
    ra,dec=grid.all_pix2world(nx/2-.5-paths[:,:,0]/pix,ny/2-.5+paths[:,:,1]/pix,0)
    return {key:(ra[:,i],dec[:,i]) for i,(key,*_) in enumerate(plan)}

def inject(data,w,sky,fakes,fwhm_px):
    x,y=w.all_world2pix(*sky,0,quiet=True)
    for i,f in enumerate(fakes):
        if np.isfinite(x[i]+y[i]):
            render(data,x[i],y[i],10**(-.4*(f['mag']-25)),fwhm_px)

def build(version):
    folder=ROOT/version
    code=folder/'code'
    code.mkdir(parents=True)
    for src in (BASE/version/'code').iterdir():
        if src.is_file():
            shutil.copyfile(src,code/src.name)
    shutil.copyfile(__file__,code/'native_test.py')
    path=code/'s2_process.py'
    s=path.read_text()
    first=s.index('rng = np.random.default_rng')
    last=s.index('for f in fakes:',first)
    generation=s[first:last]
    s=s[:first]+s[s.index('json.dump(fakes',last):]
    s=s.replace('with ThreadPoolExecutor(','''from native_test import inject, catalogue
'''+generation+'''sky = catalogue(fakes,plan,grid,NX,NY,PIX,REF,offsets)

with ThreadPoolExecutor(''')
    assert s.count('        w_in = WCS(h)')==1
    s=s.replace('        w_in = WCS(h)','''        w_in = WCS(h)
        inject(data,w_in,sky[key],fakes,h.get("FWHM") or fwhm/.263)''')
    path.write_text(s)
    p=code/'fields.py'
    p.write_text(p.read_text().replace('Path("data/decam_single_season/v2")/FIELD','Path("data/decam_single_season/v2/native_s1")'))
    return code

def main():
    ROOT.mkdir()
    codes={v:build(v) for v in ('baseline','trial')}
    hashes={str(p):hashlib.sha256(p.read_bytes()).hexdigest() for code in codes.values() for p in code.iterdir()}
    (ROOT/'design.json').write_text(json.dumps(dict(hashes=hashes,seed=SEED,n=N,beta=BETA),indent=2))
    result={}
    for v,code in codes.items():
        folder=code.parent/f'seed_{SEED}'
        folder.mkdir()
        maps=folder/f'nightly_fakes{N}.npz'
        env=dict(os.environ,TNO_FIELD='s1',TNO_VERSION=v,TMPDIR=str(Path('data/decam_single_season/v2/tmp').resolve()))
        t=time.monotonic()
        for step,args in [('process',['--seed',str(SEED),'--fakes',str(N)]),('stack',[str(maps)]),('evaluate',[str(maps)])]:
            print(v,step,flush=True)
            with (folder/(step+'.log')).open('x') as stream:
                subprocess.run([sys.executable,'-B',str(code/f's2_{step}.py'),*args],env=env,stdout=stream,stderr=subprocess.STDOUT,check=True)
        d=json.loads((folder/f'evaluation_wide_nightly_fakes{N}.json').read_text())
        rows=d['recovery']
        result[v]=dict(timing=time.monotonic()-t,cut=d['threshold'],hits=sum(r['recovered'] for r in rows),
            track=sum(r['track_recovered'] for r in rows),faint=sum(r['mag']>=24.5 and r['recovered'] for r in rows),
            n_faint=sum(r['mag']>=24.5 for r in rows),unmatched=len(d['candidates']))
        print(result[v],flush=True)
    assert (ROOT/'baseline'/f'seed_{SEED}/fakes.json').read_bytes()==(ROOT/'trial'/f'seed_{SEED}/fakes.json').read_bytes()
    (ROOT/'result.json').write_text(json.dumps(result,indent=2))

if __name__=='__main__':
    main()
