"""Compare CPU search kernels using a frozen, injection-free map. Reject any output discrepancy."""
import hashlib
import importlib.util
import json
from pathlib import Path
import sys
import time
import numpy as np

ROOT=Path('data/decam_single_season/v2/x1')
sys.path.insert(0,str((ROOT/'baseline/code').resolve()))
import fast_stack
from refine import grid_tracks

def main():
    manifest=json.loads((ROOT/'freeze.json').read_text())
    for p,h in manifest['hashes'].items():
        assert hashlib.sha256(Path(p).read_bytes()).hexdigest()==h
    seal=json.loads((ROOT/'sealed.json').read_text())
    maps=ROOT/'baseline/seed_0/nightly.npz'
    record=maps.parent/'process.json'
    assert hashlib.sha256(record.read_bytes()).hexdigest()==seal['hashes'][str(record)]
    assert hashlib.sha256(maps.read_bytes()).hexdigest()==json.loads(record.read_text())['hashes'][str(maps)]
    spec=importlib.util.spec_from_file_location('trial_kernel',ROOT/'kernel/fast_stack.py')
    trial=importlib.util.module_from_spec(spec)
    spec.loader.exec_module(trial)
    with np.load(maps) as z:
        p,f=fast_stack.prepare(z['psi'][:,::2,::2],z['phi'][:,::2,::2])
        shifts=grid_tracks(z['mjd'],float(z['ref']),1.,1.25)[0]
    modules={'baseline':fast_stack,'trial':trial}
    for module in modules.values():
        module.kernel()
    times={name:[] for name in modules}
    first=None
    comparisons=[]
    for name in ['baseline','trial','trial','baseline','baseline','trial']:
        start=time.monotonic()
        got=modules[name].search(p,f,shifts,360,160,600,600,threads=8)
        times[name].append(time.monotonic()-start)
        if first is None:
            first=got
        comparisons.append([int(np.count_nonzero(x!=y)) for sign in (1,-1) for x,y in zip(got[sign],first[sign])])
    speed=float(np.median(times['baseline'])/np.median(times['trial']))
    out=dict(seconds=times,speedup=speed,tracks=len(shifts),discrepancies=comparisons,
             retain=bool(speed>1.05 and np.sum(comparisons)==0))
    with (ROOT/'kernel.json').open('x') as f:
        json.dump(out,f,indent=2)
    print(out)

if __name__=='__main__':
    main()
