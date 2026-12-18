"""Paired FAR-5 sensitivity check and unused permutation audit on retired E1."""
import argparse
import itertools
import json
from pathlib import Path
import tempfile

import numpy as np
from scipy.ndimage import maximum_filter

from benchmark import inputs, controls
from compare import score
from e1_trial import PIX, geometry
from full_tile import SIZE
from metal import Metal
from search import OUT


def run(trial):
    config = json.loads((trial/"comparison.json").read_text())
    folder = OUT/config["inputs"]
    meta = json.loads((folder/"fixture.json").read_text())
    grid = geometry(meta['rows'])[-1]
    shifts = np.array([g[2]/PIX for g in grid])
    out = Path(tempfile.mkdtemp(dir=OUT,prefix="capcontrols_"))
    print(out,flush=True)
    scan = Metal(out,SIZE)
    selected = list(controls())
    seen = {tuple(order) for order,_ in selected}
    others = [idx for perm in itertools.permutations(range(5))
              if tuple(idx:=np.arange(15).reshape(5,3)[list(perm)].ravel()) not in seen]
    assert len(others)==89
    results = {}
    for cap,path in [(5, OUT/config["baseline"]),(3.5,trial)]:
        p,f = inputs(folder,0)
        bound = cap*np.sqrt(f)
        np.clip(p,-bound,bound,out=p)

        def peaks(order,sign):
            best,_ = scan(p[order],f[order],sign*shifts)
            return best[(best==maximum_filter(best,size=5))&np.isfinite(best)]

        pooled = np.concatenate([peaks(idx,s) for idx,s in selected])
        zero = float(pooled.max())
        assert zero==json.loads((path/"comparison.json").read_text())["cut"]
        # Nominal 10 arcmin box times 31 controls. At most four peaks allowed.
        k = int(5*len(selected)/36)
        cut = float(np.sort(pooled)[-1-k])
        rows = score(path,meta,grid,cut)
        result = dict(cut=cut,peaks=int((pooled>cut).sum()),clean=rows[0]["peaks"],
                      recovered=sum(len(row['found']) for row in rows),rows=rows)
        other = np.concatenate([peaks(idx,1) for idx in others])
        result.update(extra_above_zero=int((other>zero).sum()),extra_above_far5=int((other>cut).sum()))
        results[cap] = result
        print(cap,{k:v for k,v in result.items() if k!='rows'},flush=True)
    old,new = [set((r['seed'],i) for r in results[c]['rows'] for i in r['found']) for c in [5,3.5]]
    print('gained',len(new-old),'lost',len(old-new))
    (out/"audit.json").write_text(json.dumps(results,indent=2))


if __name__=="__main__":
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("trial",type=Path)
    ap.add_argument("--device",choices=["metal"],required=True)
    run(ap.parse_args().trial)
