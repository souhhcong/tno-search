"""Exploratory multi-night consistency check with twenty translated track banks."""
import json
import sys
import warnings
import numpy as np
from scripts.rubin.cosmos_archive import OUT, read


def robust(x):
    m=np.nanmedian(x)
    return m,1.4826*np.nanmedian(np.abs(x-m))


def analyze(lead,dense=False,prefix=''):
    rows=read(OUT/f'ccds_{lead}.json')
    flux=np.stack([np.load(OUT/f'{prefix}flux_{lead}_{j}.npy') for j in range(len(rows))])
    # The dense recheck uses the original translated controls without rescaling them.
    if dense:
        bank=np.stack([np.load(OUT/f'{prefix}dense_flux_{lead}_{j}.npy') for j in range(len(rows))])
        flux=np.concatenate([bank[:,:,0],flux[:,:,1:].reshape(len(rows),len(rows),-1)],axis=-1)[:,:,None]
    ntrial=65536 if dense else 8192
    def split(a):
        return a.reshape(-1)[:ntrial],a.reshape(-1)[ntrial:].reshape(20,8192)
    # (measurement exposure, coordinate set, declination offset, orbit)
    dates=np.array([r['date'] for r in rows])
    nights=list(dict.fromkeys(dates))
    diff=[]
    raw=[]
    for i,day in enumerate(dates):
        other=flux[dates!=day,i]
        ref=np.nanmedian(other,axis=0)
        ref[np.isfinite(other).sum(axis=0)<2]=np.nan
        raw.append(flux[i,i])
        diff.append(flux[i,i]-ref)
    out={}
    for name,data in [('raw',raw),('difference',diff)]:
        data=np.array(data)
        z=[]; rms=[]; f=[]
        for day in nights:
            pair=data[dates==day]
            assert len(pair)==2
            mean=pair.mean(axis=0)
            med,scale=robust(split(mean)[1])
            if not np.isfinite(scale) or scale<=0: continue
            z.append((mean-med)/scale)
            rms.append(float(scale))
            f.append(day)
        z=np.array(z)
        n=np.isfinite(z).sum(axis=0)
        # Cap a single night's influence so one subtraction residual cannot carry a track.
        stat=np.nansum(np.clip(z,-5,5),axis=0)/np.sqrt(np.maximum(1,n))
        stat[n<3]=np.nan
        med,scale=robust(split(stat)[1])
        stat=(stat-med)/scale
        consistent=(z>=2).sum(axis=0)>=3
        good=np.where(consistent,stat,np.nan)
        max_control=np.nanmax(split(good)[1],axis=1)
        if dense:
            n,stat,z,good=[a[...,:ntrial] for a in (n,stat,z,good)]
        if not np.any(n[0]>=3):
            print(lead,name,'insufficient',f,np.unique(n[0],return_counts=True))
            continue
        top=np.nanargmax(stat[0])
        out[name]=dict(nights=f,coverage=float((n[0]>=3).mean()),median_nights=float(np.median(n[0])),
                       night_noise=rms,stat_scale=float(scale),max_score=float(stat[0,top]),
                       top_snr=z[:,0,top].tolist(),top=int(top),best_consistent=float(np.nanmax(good[0])),
                       n_passing=int(np.sum(good[0]>=5)),control_max=max_control.tolist(),
                       control_passes=int(np.sum(max_control>=5)))
        print(lead,name,f,'coverage',round(out[name]['coverage'],3),'median nights',np.median(n[0]),
              'rms',np.round(rms,2),'best',round(stat[0,top],2),'night z',np.round(z[:,0,top],1),
              'consistent',round(np.nanmax(good[0]),2),'passes',out[name]['n_passing'],
              'controls',np.round(max_control,1),flush=True)
    def finite(v):
        if isinstance(v,dict): return {k:finite(x) for k,x in v.items()}
        if isinstance(v,list): return [finite(x) for x in v]
        if isinstance(v,float) and not np.isfinite(v): return None
        return v
    (OUT/(prefix+("dense_" if dense else "")+f'score_{lead}.json')).write_text(json.dumps(finite(out),indent=1,allow_nan=False))


if __name__=='__main__':
    with warnings.catch_warnings():
        warnings.filterwarnings('ignore',message='All-NaN slice encountered')
        for l in sys.argv[1:]:
            if l != "--dense": analyze(l,"--dense" in sys.argv)
