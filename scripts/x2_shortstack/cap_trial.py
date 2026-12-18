"""Exploratory paired Metal ablation on the existing full-tile development fixture."""
import argparse
import json
from pathlib import Path
import tempfile
from time import perf_counter

import numpy as np

from benchmark import inputs, controls
from compare import score
from e1_trial import PIX, SEEDS, geometry
from full_tile import SIZE
from metal import Metal
from search import OUT


def run(baseline):
    original = json.loads((baseline/"comparison.json").read_text())
    folder = OUT/original["inputs"]
    meta = json.loads((folder/"fixture.json").read_text())
    grid = geometry(meta["rows"])[-1]
    shifts = np.ascontiguousarray([g[2]/PIX for g in grid],np.float64)
    out = Path(tempfile.mkdtemp(dir=OUT,prefix="cap35_"))
    print(out,flush=True)
    scan = Metal(out,SIZE)
    times,control = {},[]
    for seed in [0,*SEEDS]:
        p,f = inputs(folder,seed)
        # Substitute 3.5 for 5 in the existing clip, before interpolation.
        bound = 3.5*np.sqrt(f)
        np.clip(p,-bound,bound,out=p)
        start = perf_counter()
        best,ids = scan(p,f,shifts)
        times[seed] = perf_counter()-start
        np.save(out/f"{seed}_best.npy",best)
        np.save(out/f"{seed}_ids.npy",ids)
        if seed==0:
            for order,sign in controls():
                control.append(float(scan(p[order],f[order],sign*shifts)[0].max()))
    cut = max(control)
    rows = score(out,meta,grid,cut)
    changes = {"gained":[],"lost":[]}
    for new,old in zip(rows,original["objects"],strict=True):
        seed = old["seed"]
        assert new["seed"]==seed
        for key,a,b in [("gained",new,old),("lost",old,new)]:
            for k in sorted(set(a["found"])-set(b["found"])):
                changes[key].append([seed,k,meta["truth"][str(seed)][k]["mag"]])
    result = dict(inputs=folder.name,baseline=baseline.name,cap=3.5,controls=control,cut=cut,
                  seconds=times,recovered=sum(len(r["found"]) for r in rows),**changes)
    print(result["recovered"],cut,[(r["peaks"],len(r["found"])) for r in rows],times,changes)
    (out/"comparison.json").write_text(json.dumps(dict(**result,objects=rows),indent=2,allow_nan=False))


if __name__=="__main__":
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("baseline",type=Path)
    ap.add_argument("--device",choices=["metal"],required=True)
    run(ap.parse_args().baseline)
