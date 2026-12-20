"""Summarize local paired C2 trajectories and shuffled detections from v33_cross_score."""
from collections import Counter
import json
from pathlib import Path
import sys

import numpy as np
from astropy.coordinates import SkyCoord


def read(path):
    return json.loads(path.read_text())


def matches(a,b):
    if not a or not b:
        return 0,0
    def sky(entries):
        return SkyCoord(*np.array(entries)[:,:2].T,unit="deg")
    d = sky(a)[:,None].separation(sky(b)).arcsec
    return int(sum(d.min(axis=1)<2)), int(sum(d.min(axis=0)<2))


def stage(r,cut):
    if any(d[0]>cut for d in r["same"]):
        return "pass"
    if any(d[2]<2 for d in r["same"]):
        return "similar_below"
    if r["same"]:
        return "different_path"
    if r["linked"]:
        return "removed"
    return "no_nearby_link" if r["seeds"] else "no_nearby_seed"


def audit(run):
    groups = [read(run.parents[2]/"multiseason_v27/c2_report.json"),read(run/"leads.json")]
    folder = run/"track_audit"
    wanted = sorted({c["tile"] for group in groups for c in group})
    controls = np.zeros((10,4),int)
    unpaired, rows = [], [[],[]]
    for tile in wanted:
        pair = [read(folder/f"{tile}_{j}.json") for j in range(2)]
        if any(abs(d["best"]-d["original_best"])>.00051 for d in pair):
            raise ValueError(f"{tile} peak score drift")
        if any(pair[0][k]!=pair[1][k] for k in ("nights","orders")):
            unpaired.append(tile)
        else:
            for j,(a,b) in enumerate(zip(*(p["shuffles"] for p in pair),strict=True)):
                controls[j] += [len(a),len(b),*matches(a,b)]
        targets = [(i,c) for i,group in enumerate(groups) for c in group if c["tile"]==tile]
        for (i,c),a,b in zip(targets,*(p["results"] for p in pair),strict=True):
            src,dst = (a,b) if i==0 else (b,a)
            cut = pair[1-i]["cut"]
            if not any(abs(d[0]-c["score"])<.00051 for d in src["same"]):
                raise ValueError(f"{tile} failed to replay source lead")
            rows[i].append(dict(tile=tile,stage=stage(dst,cut),margin=c["score"]-c["cutoff"],
                old_score_clears_other=c["score"]>cut,forced_clears=dst["forced"]>cut,
                source_error=src["forced"]-c["score"],geo_error=b["max_error"],
                path_delta=dst["clean"]-src["clean"],source_score=c["score"],
                source_raw=src["fixed"]["raw"],dest_raw=dst["fixed"]["raw"],
                source_interp=src["fixed"]["linear"],dest_interp=dst["fixed"]["linear"],
                dest_score=dst["forced"],dest_cut=cut,source_cut=c["cutoff"],
                changed_mask=src["masked"]!=src["clean"] or dst["masked"]!=dst["clean"]))
    result = dict(tiles=len(wanted),unpaired=unpaired,controls=controls.sum(axis=0).tolist(),
                  per_shuffle=controls.tolist())
    for name,items in zip(("tile_to_field","field_to_tile"),rows):
        lost = [x for x in items if x["stage"]!="pass"]
        summary = dict(stages=dict(Counter(x["stage"] for x in items)),
            max_registration=float(max(x["geo_error"] for x in items)),
            max_source_error=max(abs(x["source_error"]) for x in items),
            lost_at_fixed_score=sum(not x["old_score_clears_other"] for x in lost),
            forced_above_among_missed=sum(x["forced_clears"] for x in lost),
            median_abs_path_change=float(np.median([abs(x["path_delta"]) for x in lost])))
        for k in ("raw","interp"):
            changes = [x["dest_"+k]-x["source_"+k] for x in lost
                       if x["dest_"+k] is not None and x["source_"+k] is not None]
            if changes:
                summary[k]=[len(changes),float(np.median(changes)),float(np.median(np.abs(changes)))]
        result[name]=summary
    (folder/"details.json").write_text(json.dumps(rows,indent=2,allow_nan=False))
    (folder/"summary.json").write_text(json.dumps(result,indent=2,allow_nan=False))
    return result


if __name__=="__main__":
    print(json.dumps(audit(Path(sys.argv[1]).resolve()),indent=2))

