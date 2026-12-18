"""Paired full-tile CPU/Metal benchmark. Explicit device selection, no fallback."""
import argparse
from concurrent.futures import ThreadPoolExecutor
import itertools
import json
from pathlib import Path
import tempfile
from time import perf_counter

import numpy as np
from scipy.ndimage import maximum_filter

from e1_trial import geometry, library, PIX, SEEDS
from full_tile import SIZE, X, Y, RADIUS
from search import OUT


def inputs(folder,seed):
    p,f = [np.load(folder/f"{seed}_{name}.npy") for name in "pf"]
    for arr in (p,f):
        if arr.shape!=(15,2*Y+1,2*X+1) or arr.dtype!=np.float32 or not arr.flags.c_contiguous:
            raise ValueError("Bad map geometry")
    return p,f


def cpu(run):
    fn = library(run)
    def scan(p,f,offsets):
        best = np.full((SIZE,SIZE),-np.inf,np.float32)
        ids = np.full(best.shape,-1,np.int32)
        fn(*p.shape[1:],SIZE,len(offsets),*[a.ctypes.data for a in (p,f,offsets,best,ids)])
        return best,ids
    return scan


def controls():
    perms = list(itertools.permutations(range(5)))[1:]
    yield np.arange(15),-1
    for i in np.random.default_rng(261217).choice(len(perms),30,replace=False):
        yield np.arange(15).reshape(5,3)[list(perms[i])].ravel(),1


def bench(folder,device):
    meta = json.loads((folder/'fixture.json').read_text())
    grid = geometry(meta["rows"])[-1]
    shifts = np.ascontiguousarray([g[2]/PIX for g in grid],np.float64)
    if not np.all(np.max(abs(shifts),axis=(0,1))+RADIUS+1<[X,Y]):
        raise ValueError("Insufficient map margins")
    run = Path(tempfile.mkdtemp(dir=OUT,prefix=device+"_"))
    print(run,flush=True)
    start = perf_counter()
    if device=="cpu":
        scan = cpu(run)
    else:
        from metal import Metal
        scan = Metal(run,SIZE)
    summary = dict(device=device,folder=folder.name,setup=perf_counter()-start,seconds={},trials=len(grid))
    for seed in [0,*SEEDS]:
        p,f = inputs(folder,seed)
        start = perf_counter()
        best,ids = scan(p,f,shifts)
        summary['seconds'][seed] = perf_counter()-start
        print(seed,summary['seconds'][seed],flush=True)
        np.save(run/f"{seed}_best.npy",best)
        np.save(run/f"{seed}_ids.npy",ids)
    p,f = inputs(folder,0)
    def control(item):
        order,sign = item
        return float(scan(p[order],f[order],shifts*sign)[0].max())
    start = perf_counter()
    with ThreadPoolExecutor(max_workers=4 if device=="cpu" else 1) as pool:
        scores = []
        for v in pool.map(control,controls()):
            scores.append(v)
            print("control",len(scores),round(perf_counter()-start,1),flush=True)
    summary.update(controls=scores,control_seconds=perf_counter()-start)
    (run/'times.json').write_text(json.dumps(summary,indent=2,allow_nan=False))


if __name__=="__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('folder',type=Path)
    parser.add_argument('--device',choices=['cpu','metal'],required=True)
    args = parser.parse_args()
    bench(args.folder,args.device)
