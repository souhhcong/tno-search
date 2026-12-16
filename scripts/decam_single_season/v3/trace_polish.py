"""Post-seal audit. Reconstruct winning models only at archived local maxima near misses."""
import json
import os
from pathlib import Path
import sys
import numpy as np
from scipy.ndimage import maximum_filter
from scipy.stats import chi2

ROOT=Path('data/decam_single_season/v2/x2')
os.environ.update(TNO_FIELD='x2',TNO_VERSION='trial')
sys.path.insert(0,str((ROOT/'trial/code').resolve()))
from fast_stack import prepare,search
from polish import polish
from refine import grid_tracks,refine,subpixel,extended

def check(seed,changes):
    folder=ROOT/'trial'/f'seed_{seed}'
    truth=json.loads((folder/'fakes.json').read_text())
    scores=np.load(folder/'best_snr_pos_wide_nightly_fakes120.npy')
    maxima=(scores==maximum_filter(scores,size=9))&(scores>=5.)
    y,x=np.nonzero(maxima)
    z=np.load(folder/'nightly_fakes120.npz')
    p,f=z['psi'],z['phi']
    t=z['mjd']
    dt=t-float(z['ref'])
    pix=float(z['pix'])
    coarse=prepare(p[:,::2,::2],f[:,::2,::2])
    shifts,params,models=grid_tracks(t,float(z['ref']),1.,1.25)
    rows=[]
    for ch in changes:
        if ch['seed']!=seed or ch['outcome']!='loss':
            continue
        src=truth[ch['id']]
        target=[1319.5-src['e0']/pix,919.5+src['n0']/pix]
        d=np.hypot((x+360)*2-target[0],(y+160)*2-target[1])*pix
        diag=dict(ch,nearest_max_arcsec=float(d.min()),seeds=[])
        for k in np.flatnonzero(d<5):
            xx,yy=x[k]+360,y[k]+160
            high,ix=search(*coarse,shifts,xx,yy,1,1)[1]
            np.testing.assert_allclose(high[0,0],scores[y[k],x[k]],atol=3e-5)
            idx=ix[0,0]
            v=params[[idx],1:]*[-1,1]
            a=np.array([[xx,yy]])*2
            _,pos,vel,*_=refine(p,f,dt,pix,a,models[[idx]],v,1)
            path=models[[idx]]+(vel-v)[...,None]*dt
            score,fit,slope,ps,fs,ij=subpixel(p,f,dt,pix,pos,path,vel,1)
            paths=path+(slope-vel)[...,None]*dt
            if not extended(p,f,ij,pix,1,1.6,.2)[0]:
                polish(p,f,dt,pix,score,fit,slope,paths,ps,fs,ij,1,chi2.isf(.001,np.arange(len(t)+1)),1.6)
            broad=extended(p,f,ij,pix,1,1.6,.2)[0]
            good=fs[0]>0
            pp,ff=ps[0,good],fs[0,good]
            flux=pp.sum()/ff.sum()
            q=np.sum((pp/np.sqrt(ff)-flux*np.sqrt(ff))**2/(1+.25**2*flux**2*ff))
            diag['seeds'].append(dict(distance=float(d[k]),pre=float(high[0,0]),post=float(score[0]),
                   separation=float(np.linalg.norm(fit[0]-target)*pix),broad=bool(broad),
                   nights=len(pp),consistency_p=float(chi2.sf(q,len(pp)-1)),
                   saturated=int(np.sum(pp>4*np.sqrt(ff)))))
        rows.append(diag)
    return rows

if __name__=='__main__':
    assert (ROOT/'sealed.json').is_file()
    changes=json.loads((ROOT/'coverage.json').read_text())['changed']
    diag=sum([check(s,changes) for s in (20261214,20261215)],[])
    assert len(diag)==5
    with (ROOT/'polish_diagnostic.json').open('x') as f:
        json.dump(diag,f,indent=2,allow_nan=False)
    for x in diag:
        print(x['id'],x['nearest_max_arcsec'],x['seeds'][:2])
