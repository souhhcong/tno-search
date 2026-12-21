"""Use truth positions only after development searches, to locate losses before peak selection."""
from pathlib import Path
import sys
import json
import numpy as np
from scipy.ndimage import map_coordinates
sys.path.insert(0, str(next(p for p in Path(__file__).resolve().parents if p.name == "scripts")))
import codepaths  # noqa: E402
codepaths.add()
from validated_search import FIELDS,read
from s2_common import offsets

def measure(folder,field):
    truth=read(folder/'fakes.json')
    z=np.load(folder/'nightly_fakes120.npz')
    t,ref=z['mjd'],float(z['ref'])
    xy=np.stack([offsets(t,ref,f['inv_d'],(f['ve'],f['vn']),*FIELDS[field][:2])+[f['e0'],f['n0']] for f in truth])
    x,y=(xy*[-1,1]/float(z['pix'])+[z['nx']/2-.5,z['ny']/2-.5]).transpose(2,0,1)
    def sample(data):
        return np.stack([map_coordinates(a,[y[:,i],x[:,i]],order=1) for i,a in enumerate(data)],axis=1)
    p,f=sample(z['psi']),sample(z['phi'])
    ok=(f>0)&np.isfinite(p)&np.isfinite(f)
    p,f=np.where(ok,p,0.),np.where(ok,f,0.)
    lim=4*np.sqrt(f)
    scores=np.clip(p,-lim,lim).sum(1)/np.sqrt(f.sum(1).clip(1e-30))
    result=read(folder/'evaluation_wide_nightly_fakes120.json')
    rows=[]
    for r,i in zip(result['recovery'],np.argsort([f['mag'] for f in truth]),strict=True):
        assert r['mag']==truth[i]['mag']
        rows.append(dict(mag=r['mag'],score=float(scores[i]),recovered=r['recovered'],
                         valid=int(ok[i].sum()),above=bool(scores[i]>result['threshold'])))
    return rows

def summarize(rows):
    def metrics(g):
        eligible=[r for r in g if r['valid']>=5]
        return dict(n=len(g),hits=sum(r['recovered'] for r in g),positive_weight_nights_ge5=len(eligible),
                    median_score=float(np.median([r['score'] for r in eligible])) if eligible else None,
                    above_at_truth=sum(r['above'] for r in eligible),
                    strong_misses=sum(r['above'] and not r['recovered'] for r in eligible))
    return {f'{lo:.1f}':metrics([r for r in rows if lo<=r['mag']<lo+.5]) for lo in np.arange(22.5,25.5,.5)}
if __name__=='__main__':
    folder=Path(sys.argv[1])
    rows=sum([measure(folder/f'seed_{s}','x1') for s in [20261217,20261218]],[])
    summary=summarize(rows)
    out=Path('data/decam_single_season/v4')/sys.argv[2]
    with out.open('x') as f:
        json.dump(dict(summary=summary,rows=rows),f,allow_nan=False,indent=2)
    for k,v in summary.items():
        print(k,v)
