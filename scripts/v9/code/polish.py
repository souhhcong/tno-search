"""Recenter high-confidence but inconsistent clipped detections, with a bounded influence fit."""
import numpy as np
from refine import subpixel, extended
from fast_stack import CAP

def consistent(p,f,limits):
    good=(f>0)&np.isfinite(p)&np.isfinite(f)
    p=np.where(good,p,0.).astype(float)
    f=np.where(good,f,0.).astype(float)
    flux=p.sum(1)/f.sum(1).clip(1.e-30)
    residual=p/np.sqrt(f.clip(1.e-30))-flux[:,None]*np.sqrt(f)
    chisq=(residual**2/(1+.25**2*flux[:,None]**2*f)).sum(1)
    return (good.sum(1)>=5)&(chisq<=limits[good.sum(1)-1])

def polish(full_p,full_f,dt,pix,score,pos,vel,paths,p,f,tracks,sign,limits,fwhm,vmax):
    # Only inspect strong, previously failed hypotheses. Never increase original scores.
    clipped=(p>CAP*np.sqrt(f.clip(0)))&(f>0)
    ids=np.flatnonzero((score>7.)&(clipped.sum(1)>=3)&~consistent(p,f,limits))
    if not len(ids):
        return []
    _,xy,v,ps,fs,ij=subpixel(full_p,full_f,dt,pix,pos[ids],paths[ids],vel[ids],sign,cap=16.,vmax=vmax[ids])
    good=(fs>0)&np.isfinite(fs)&np.isfinite(ps)
    fs0=np.where(good,fs,0.)
    bound=CAP*np.sqrt(fs0)
    capped=np.clip(np.where(good,ps,0.),-bound,bound).sum(1)/np.sqrt(fs0.sum(1).clip(1.e-30))
    accept=(capped>7.)&consistent(ps,fs,limits)&~extended(full_p,full_f,ij,pix,sign,fwhm,.2)
    use=ids[accept]
    score[use]=np.minimum(score[use],capped[accept])
    pos[use],vel[use],p[use],f[use],tracks[use]=xy[accept],v[accept],ps[accept],fs[accept],ij[accept]
    return use.tolist()
