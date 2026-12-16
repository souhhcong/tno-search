"""Offline Rubin catalogue test. Run from root with python -m scripts.rubin.rubin_pilot --device cpu."""
import argparse
from collections import Counter, defaultdict
import hashlib
import json
from pathlib import Path
import time

import numpy as np
from scipy.integrate import solve_ivp

from scripts.rubin.rubin_link import AS, MU, Night, basis, link, observer, project

ROOT = Path('data/rubin/fink_pilot')
DIST = (180,250,500,1000,2000)
SEED = 20261214
FRAME = basis(330.,-12.4)
FILES = ('south330wide.json','south330hist.json')


def load():
    rows = {}
    for name in FILES:
        for r in json.loads((ROOT/name).read_text()):
            if r['r:psfFlux'] > 0 and not r['r:isNegative']:
                rows[r['r:diaSourceId']] = r
    groups = defaultdict(list)
    for k,r in rows.items():
        groups[str(r['r:visit'])[:8]].append((k,r))
    if sorted(groups) != '20260625 20260629 20260706 20260710 20260713 20261029 20261114'.split():
        raise ValueError('unexpected cadence')
    t0 = min(r['r:midpointMjdTai'] for r in rows.values())
    nights = []
    for day in sorted(groups):
        ids, rr = zip(*groups[day])
        t = np.array([r['r:midpointMjdTai'] for r in rr])
        unique, idx = np.unique(t, return_inverse=True)
        e = observer(unique, FRAME)[idx]
        xy = project(np.array([basis(r['r:ra'],r['r:dec'])[2] for r in rr])@FRAME.T)
        nights.append(Night(xy,t-t0,e,np.array(ids,dtype=np.int64)))
    return t0,nights


def simulate(rng, nights, distance, old):
    """Inject supplied astrometry only. Orbit generation is independent of link fitting."""
    count = len(distance)
    theta = rng.uniform(0,2*np.pi,count)
    # Centre the 5 arcmin disc on the half-reflex offset to keep both ends inside.
    xy = np.sqrt(rng.random(count))[:,None]*300*np.c_[np.cos(theta),np.sin(theta)]
    xy += .5*AS*(nights[-1].earth[0,:2]-nights[0].earth[0,:2])/distance[:,None]
    unit = np.c_[xy/AS,np.ones(count)]
    unit /= np.linalg.norm(unit,axis=1)[:,None]
    e0 = nights[0].earth[0]
    dot = unit@e0
    pos = e0 + unit*(np.sqrt(distance**2-e0@e0+dot**2)-dot)[:,None]
    angle = rng.uniform(-np.pi,np.pi,count)
    speed = np.sqrt(MU/distance)*rng.uniform(.45,1.22,count)
    vel = speed[:,None]*np.c_[np.cos(angle),np.sin(angle),rng.uniform(-.45,.45,count)]
    y = np.c_[pos,vel].ravel()
    def rhs(t,z):
        state=z.reshape(-1,6)
        p=state[:,:3]
        return np.c_[state[:,3:],-MU*p/np.linalg.norm(p,axis=1)[:,None]**3].ravel()
    def integrate(t):
        sol=solve_ivp(rhs,(0,t),y,rtol=1e-11,atol=1e-13,dense_output=True)
        if not sol.success:
            raise RuntimeError(sol.message)
        return sol.sol
    future=integrate(145)
    past=integrate(old[0])(old[0]).reshape(-1,6)
    truth=project(past[:,:3]-old[1])
    fake=[]
    for i,n in enumerate(nights):
        # Use the most represented visit. This is a cadence proxy, not a footprint.
        t=Counter(n.t).most_common(1)[0][0]
        e=n.earth[np.where(n.t==t)[0][0]]
        xy=project(future(t).reshape(-1,6)[:,:3]-e)
        xy+=rng.normal(0,.12,xy.shape)
        if (np.linalg.norm(xy,axis=1)>1800).any():
            raise ValueError('outside cone')
        fake.append(Night(xy,np.full(count,t),np.tile(e,(count,1)),-(np.arange(count)*10+i+1)))
    return fake,truth


def inject(nights,fake,mask):
    out=[]
    for n,f,m in zip(nights,fake,mask):
        out.append(Night(*(np.concatenate((getattr(n,k),getattr(f,k)[m])) for k in ('xy','t','earth','ids'))))
    return out


def owner(ids):
    keys={(-k-1)//10 if k<0 else None for k in ids}
    return keys.pop() if len(keys)==1 else 'mixed'


def stats(values):
    return None if not values else np.percentile(values,[50,90]).round(4).tolist()


def main(device):
    start=time.monotonic()
    t0,nights=load()
    old=(-3652.5,observer(t0-3652.5,FRAME))
    rng=np.random.default_rng(SEED)
    def run(ns):
        return list(link(ns[:5],ns[5:],device=device))
    def tally(pairs):
        return [len(pairs),sum(len(b.ids)>len(a.ids) for a,b in pairs),
                sum(len(b.ids)==len(a.ids)+2 for a,b in pairs)]
    report=dict(seed=SEED,positive=[len(n.t) for n in nights],background=tally(run(nights)),
                sha256={str(p):hashlib.sha256(p.read_bytes()).hexdigest() for p in
                        [*(ROOT/x for x in FILES),Path(__file__),Path('scripts/rubin/rubin_link.py')]})
    controls=[]
    for _ in range(100):
        shuffled=[]
        for n,j in zip(nights,rng.permutation(7)):
            other=nights[j]
            shuffled.append(Night(other.xy,
                                  np.full(len(other.t),np.median(n.t)),
                                  np.tile(np.median(n.earth,axis=0),(len(other.t),1)),other.ids))
        controls.append(tally(run(shuffled)))
    report['null_total']=np.sum(controls,axis=0).tolist()
    print(report,flush=True)
    records=[]
    distance=np.repeat(DIST,4)
    for batch in range(150):
        fake,truth=simulate(rng,nights,distance,old)
        mask=np.ones((7,len(distance)),dtype=bool)
        for mode in ('all','missing'):
            if mode=='missing':
                for j in range(len(distance)):
                    mask[rng.integers(5),j]=False
                    mask[rng.integers(5,7),j]=False
            found={}
            for early,best in run(inject(nights,fake,mask)):
                key=owner(early.ids)
                if key is None or key=='mixed' or owner(best.ids)!=key:
                    label='background' if owner(best.ids) is None else 'mixed'
                    report[mode+'_'+label]=report.get(mode+'_'+label,0)+1
                if isinstance(key,int):
                    found[key]=(early,best)
            for j,d in enumerate(distance):
                row=dict(mode=mode,batch=batch,track=j,au=int(d),early=j in found,late=0)
                if j in found:
                    a,b=found[j]
                    row['early_pct']=100*abs(a.distance/d-1)
                    if owner(b.ids)==j and len(b.ids)>len(a.ids):
                        row.update(late=len(b.ids)-len(a.ids),pct=100*abs(b.distance/d-1),
                                   back_arcsec=float(np.linalg.norm(b.position(*old)-truth[j])))
                records.append(row)
    for mode in ('all','missing'):
        report[mode]={}
        for d in DIST:
            rows=[r for r in records if r['au']==d and r['mode']==mode]
            result=dict(total=len(rows),early=sum(r['early'] for r in rows),
                        late=sum(r['late']>=1 for r in rows),both=sum(r['late']==2 for r in rows),
                        **{k:stats([r[k] for r in rows if k in r]) for k in ('early_pct','pct','back_arcsec')})
            print(mode,d,result,flush=True)
            report[mode][d]=result
    report['elapsed_s']=time.monotonic()-start
    out=ROOT/'simulation'
    out.mkdir(exist_ok=True)
    (out/'summary.json').write_text(json.dumps(report,indent=2)+'\n')
    (out/'trials.json').write_text(json.dumps(records)+'\n')
    print('elapsed',report['elapsed_s'])


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--device',choices=['cpu'],required=True)
    main(p.parse_args().device)
