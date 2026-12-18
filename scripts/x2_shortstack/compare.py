"""Require matching full score maps, winners, controls and recovered injections."""
import argparse
import json
from pathlib import Path

import numpy as np
from scipy.ndimage import maximum_filter
from scipy.spatial import cKDTree

from e1_trial import SEEDS, PIX, geometry
from full_tile import SIZE, RADIUS
from search import OUT


def score(folder, meta, grid, cut):
    rows = []
    for seed in [0,*SEEDS]:
        best,ids = [np.load(folder/f"{seed}_{key}.npy") for key in ('best','ids')]
        y,x = np.where((best>cut)&(best==maximum_filter(best,size=5)))
        matches = set()
        if seed:
            objects = meta['truth'][str(seed)]
            tree = cKDTree([o['xy'] for o in objects])
            for j,i in zip(y,x):
                mid = (np.array([i,j])-RADIUS)*PIX
                track = mid+grid[ids[j,i]][2]
                for k in tree.query_ball_point(mid,1.5):
                    rms = np.sqrt(np.mean(np.sum((track-objects[k]['track'])**2,axis=1)))
                    if rms<=1.5:
                        matches.add(k)
        rows.append(dict(seed=seed,peaks=len(x),found=sorted(matches)))
    return rows


def compare(cpu,metal):
    a,b = [json.loads((root/'times.json').read_text()) for root in (cpu,metal)]
    if (a["device"],b["device"])!=("cpu","metal") or a["folder"]!=b["folder"]:
        raise ValueError("Expected paired CPU and Metal runs")
    meta = json.loads((OUT/a['folder']/'fixture.json').read_text())
    grid = geometry(meta['rows'])[-1]
    if (len(a["controls"])!=31 or a["controls"]!=b["controls"] or
            a["trials"]!=b["trials"] or len(grid)!=a["trials"]):
        raise ValueError("Control scores or trials differ")
    for seed in [0,*SEEDS]:
        for key in ('best','ids'):
            name = f"{seed}_{key}.npy"
            left,right = [np.load(root/name) for root in (cpu,metal)]
            if left.shape!=(SIZE,SIZE) or not np.array_equal(left,right):
                raise ValueError(f"{name}: different scores or winning tracks")
    cut = max(a['controls'])
    rows = score(cpu,meta,grid,cut)
    if rows!=score(metal,meta,grid,cut):
        raise ValueError("Recovered object mismatch")
    bins = {}
    for mag in range(23,26):
        flags = [k in row["found"] for row in rows[1:]
                 for k,o in enumerate(meta["truth"][str(row['seed'])]) if mag<=o["mag"]<mag+1]
        bins[mag] = [sum(flags),len(flags)]
    med = [float(np.median([run["seconds"][str(s)] for s in SEEDS])) for run in (a,b)]
    report = dict(cpu=cpu.name,metal=metal.name,inputs=a["folder"],seconds=med,
                  speedup=med[0]/med[1],cut=cut,matched_pixels=SIZE**2*len(rows),
                  recovered=sum(len(r["found"]) for r in rows),by_mag=bins,
                  per_map=[(r["seed"],r["peaks"],len(r["found"])) for r in rows])
    print(json.dumps(report,indent=2))
    (metal/"comparison.json").write_text(json.dumps(dict(**report,objects=rows),indent=2))


if __name__=="__main__":
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("cpu",type=Path)
    ap.add_argument("metal",type=Path)
    args = ap.parse_args()
    compare(args.cpu,args.metal)
