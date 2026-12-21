"""Benchmark speed with exact, whole-map both-sign and argmax checks."""
from pathlib import Path
import hashlib
import sys
import time
import json
import numpy as np
sys.path.insert(0, str(next(p for p in Path(__file__).resolve().parents if p.name == "scripts")))
import codepaths  # noqa: E402
codepaths.add()
import fast_stack
from v2.kernel import fast_stack as trial
from refine import grid_tracks
import refine
import s2_common

def bench(field):
    if field=='s1':
        path=Path('data/decam_single_season/s1_blind/seed_20261213/nightly_fakes120.npz')
        refine.offsets=lambda t,ref,inv:s2_common.offsets(t,ref,inv,ra0=42.82,dec0=0.)
    else:
        path=Path('data/decam_single_season/s2_work/seed_20261212/nightly_fakes120.npz')
        refine.offsets=s2_common.offsets
    with np.load(path) as z:
        a,b=fast_stack.prepare(z['psi'][:,::2,::2],z['phi'][:,::2,::2])
        shifts=grid_tracks(z['mjd'],float(z['ref']),1.,1.25)[0]
    times={'base':[],'trial':[]}
    methods={'base':fast_stack,'trial':trial}
    for module in methods.values():
        module.kernel()
    first=None
    for name in ('base','trial','trial','base'):
        t=time.monotonic()
        result=methods[name].search(a,b,shifts,360,160,600,600,threads=8)
        dt=time.monotonic()-t
        times[name].append(dt)
        print(field,name,dt,flush=True)
        if first is None:
            first=result
        for sign in (-1,1):
            for u,v in zip(result[sign],first[sign]):
                np.testing.assert_array_equal(u,v)
    hashes=[hashlib.sha256(a).hexdigest() for sign in (1,-1) for a in first[sign]]
    with Path(f'data/decam_single_season/v2/full_kernel_{field}.json').open('x') as out:
        json.dump(dict(seconds=times,n_tracks=len(shifts),exact=True,sha256=hashes,
                       width=600,rows=600,threads=8,speedup=sum(times['base'])/sum(times['trial'])),out,indent=2)

if __name__=='__main__':
    for field in ('s2','s1'):
        bench(field)
