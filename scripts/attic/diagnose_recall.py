"""Development only. Sample stored matched-filter maps at injected trajectories."""
import json
from pathlib import Path
import numpy as np
from scipy.ndimage import map_coordinates
from s2_common import offsets

root = Path('data/v2')
def measure(folder, field, rows):
    truth = json.loads((folder/'fakes.json').read_text())
    z = np.load(folder/'nightly_fakes120.npz')
    times, ref = z['mjd'],float(z['ref'])
    psi,phi = z['psi'],z['phi']
    xy = np.stack([offsets(times,ref,f['inv_d'],(f['ve'],f['vn']),*field)
                   + [f['e0'],f['n0']] for f in truth])
    xy = xy*[-2,2]+[z['nx']/2-.5,z['ny']/2-.5]
    def sample(arr):
        return np.stack([map_coordinates(a,xy[:,i,::-1].T,order=1) for i,a in enumerate(arr)],axis=1)
    p,f = sample(psi),sample(phi)
    ok = (f>0)&np.isfinite(p)&np.isfinite(f)
    f = np.where(ok,f,0.)
    p = np.clip(np.where(ok,p,0.),-4*np.sqrt(f),4*np.sqrt(f))
    scores = p.sum(1)/np.sqrt(f.sum(1).clip(1e-30))
    groups = {}
    for r in rows['injections']:
        i = r['injection_id']
        reason = ('hit' if r['recovered'] else 'coverage' if r['silicon_nights']<5 else
                  'masked' if ok[i].sum()<5 else 'weak' if scores[i]<=rows['threshold'] else 'strong_miss')
        key = 'faint' if r['mag']>=24.5 else 'bright'
        groups.setdefault(key,{}).setdefault(reason,[]).append(dict(id=i,score=float(scores[i]),mag=r['mag']))
    assert sum(len(v) for g in groups.values() for v in g.values())==120
    print({k:{a:len(b) for a,b in g.items()} for k,g in groups.items()})
    return groups

if __name__=='__main__':
    d=json.loads(Path('data/s1_blind/results.json').read_text())
    result=dict(s1=measure(Path('data/s1_blind/seed_20261213'),(42.82,0.),d['s1']),
                s2=measure(Path('data/s2_work/seed_20261212'),(41.1937,-.9884),d['s2']['120']))
    (root/'diagnosis.json').write_text(json.dumps(result,indent=2))
