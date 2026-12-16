"""Single-thread equivalence and speed on archived S2 maps. No output catalog."""
from pathlib import Path
import sys
import time
import json
import numpy as np
sys.path.insert(0, str(next(p for p in Path(__file__).resolve().parents if p.name == "scripts")))
import codepaths  # noqa: E402
codepaths.add()
import fast_stack
from refine import grid_tracks
from v2.kernel_40 import fast_stack as trial

def main():
    with np.load('data/decam_single_season/s2_work/seed_20261212/nightly_fakes120.npz') as z:
        a,b=fast_stack.prepare(z['psi'][:,::2,::2],z['phi'][:,::2,::2])
        shifts=grid_tracks(z['mjd'],float(z['ref']),1.,1.25)[0]
    times={'base':[],'trial':[]}
    methods={'base':fast_stack,'trial':trial}
    for module in methods.values():
        module.kernel()
    for width in (24,137,600):
        first=None
        for name in ('base','trial','trial','base'):
            t=time.monotonic()
            result=methods[name].search(a,b,shifts,360,260,width,6)
            dt=time.monotonic()-t
            if width==600:
                times[name].append(dt)
            if first is None:
                first=result
            for sign in (-1,1):
                for u,v in zip(result[sign],first[sign]):
                    np.testing.assert_array_equal(u,v)
    print(times)
    with Path(sys.argv[1]).open('x') as out:
        json.dump(dict(seconds=times,n_tracks=len(shifts),exact=True,widths=[24,137,600],rows=6),out,indent=2)
if __name__=='__main__':
    main()
