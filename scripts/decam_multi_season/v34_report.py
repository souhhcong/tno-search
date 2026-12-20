"""Score position-coincidence filters with disjoint calibration and test orders."""
from pathlib import Path
import json

import numpy as np
from scipy.spatial import cKDTree

from metrics import BOX_AREA_DEG2, far_threshold, fit_m50

RULES = ("base","strict","loose","matched")
BANDS = ("main","near")


def points(rows):
    return np.asarray(rows,float).reshape(-1,3)


def best(xy, candidates):
    """Highest counterpart score inside 2 arcsec. A missing peak never confirms."""
    out = np.full(len(xy),-np.inf)
    if len(xy) and len(candidates):
        links = cKDTree(xy).sparse_distance_matrix(cKDTree(candidates[:,:2]),2.,output_type="coo_matrix")
        ok = links.data<2.
        np.maximum.at(out,links.row[ok],candidates[links.col[ok],2])
    return out


def margins(a,b,ca,cb):
    x = a[:,2]-ca
    y = best(a[:,:2],b)-cb
    return x,np.minimum(x,y),np.minimum(x,y+.5)


def apply(a,b,ca,cb,joint):
    x,strict,loose = margins(a,b,ca,cb)
    return [a[m>0] for m in (x,strict,loose,strict-joint)]


def cutoff(values,area):
    scores = np.asarray(values)
    scores = scores[np.isfinite(scores)]
    if len(scores)<=int(5*area):
        raise ValueError("insufficient control peaks")
    return far_threshold(scores,area,5.)[0]


def calibrate(pairs,area):
    ca,cb = [cutoff(np.concatenate([pair[j][:,2] for pair in pairs]),area) for j in range(2)]
    joint = cutoff(np.concatenate([margins(a,b,ca,cb)[1] for a,b in pairs]),area)
    if min(ca+joint,cb+joint,cb-.5,ca)<=6:
        raise ValueError("threshold below control logging floor")
    return ca,cb,joint


def counts(pairs,cuts):
    return np.sum([[len(group) for group in apply(a,b,*cuts)] for a,b in pairs],axis=0).tolist()


def matched_hits(truth,catalogues):
    xy = np.array([[r["e0"],r["n0"]] for r in truth])
    return np.column_stack([best(xy,c) for c in catalogues])


def describe(data):
    mag = data[:,0]
    flags = np.isfinite(data[:,2:])
    baseline = flags[:,0]
    result = {}
    for name,subset in (("all",np.ones(len(data),bool)),("faint",mag>=25.),
                        ("marginal",baseline & (data[:,1]<=.6))):
        result[name] = dict(injected=int(subset.sum()))
        for rule,hit in zip(RULES,flags.T,strict=True):
            s = dict(found=int(sum(hit & subset)),lost=int(sum(baseline & ~hit & subset)),
                     gained=int(sum(~baseline & hit & subset)))
            if name=="all":
                s["m50"] = fit_m50(mag,hit.astype(float))
            result[name][rule] = s
    return result


def read(p):
    return json.loads(p.read_text())


def truth_rows(source,key,seed):
    doc = read(source/key/f"reference/round_{seed}/2016/truth.json")
    if (doc["meta"]["orbit_mode"]!="gravity" or doc["meta"]["color_mode"]!="kbo"
            or doc["meta"]["seed"]!=seed or len(doc["fakes"])!=150):
        raise ValueError("invalid truth")
    return [dict(e0=f["e0"]-f["ve"]*f["dist_au"]/173.1446,
                 n0=f["n0"]-f["vn"]*f["dist_au"]/173.1446,mag=f["mag_r"]) for f in doc["fakes"]]


def original_pair(source):
    """Separate check of actual tile vs field catalogue intersection, at original cutoffs."""
    old = read(source/"report.json")
    result = {}
    for band in BANDS:
        out = []
        for key,item in read(source/"freeze.json")["tiles"].items():
            ca,cb = [old["per_tile"][key][arm]["cut"] for arm in ("field","tile")]
            for seed in item[band]:
                truth = truth_rows(source,key,seed)
                a,b = [points(read(source/key/f"{arm}_{seed}.json")["real"]) for arm in ("field","tile")]
                x,y = margins(a,b,ca,cb)[:2]
                hits = matched_hits(truth,[a[x>0],a[y>0],b[b[:,2]>cb]])
                out.append(np.isfinite(hits))
        f,j,t = np.vstack(out).T
        if [int(sum(t)),int(sum(f))]!=[old["paired"][band][k] for k in ("base","new")]:
            raise ValueError("failed to reproduce v33")
        result[band] = dict(field=int(sum(f)),tile=int(sum(t)),both_truth=int(sum(t&f)),confirmed=int(sum(j)))
    return result


def report(root):
    source = root.parent/"validate_v33_field"
    by_tile = {}
    pooled = {b:[] for b in BANDS}
    for key,item in read(source/"freeze.json")["tiles"].items():
        base,shift = [read(root/key/f"{arm}_0.json") for arm in ("base","shift")]
        if (base["ids"]!=shift["ids"] or base["orders"]!=shift["orders"] or
                len(set(map(str,base["orders"])))!=256):
            raise ValueError("unpaired orders")
        pairs = [(points(a),points(b)) for a,b in zip(base["controls"],shift["controls"],strict=True)]
        if len(pairs)!=256:
            raise ValueError("incomplete controls")
        area = 128*BOX_AREA_DEG2*read(source/key/"tile_0.json")["covered"]
        cuts = calibrate(pairs[:128],area)
        stats = by_tile[key] = dict(cuts=cuts,area=area,cal=counts(pairs[:128],cuts),
                                    test=counts(pairs[128:],cuts),
                                    sky=counts([(points(base["real"]),points(shift["real"]))],cuts))
        if stats["cal"][0]!=stats["cal"][3]:
            raise ValueError("unmatched calibration rates")
        for band in BANDS:
            obs = []
            for seed in item[band]:
                truth = truth_rows(source,key,seed)
                a,b = read(source/key/f"field_{seed}.json"),read(root/key/f"shift_{seed}.json")
                if a["ids"]!=b["ids"]:
                    raise ValueError("night mismatch")
                hits = matched_hits(truth,apply(points(a["real"]),points(b["real"]),*cuts))
                obs.append(np.column_stack(([t["mag"] for t in truth],hits[:,0]-cuts[0],hits)))
            stats[band] = describe(np.vstack(obs))
            pooled[band].extend(obs)
    area = sum(s["area"] for s in by_tile.values())
    summary = {k:dict(zip(RULES,np.sum([s[k] for s in by_tile.values()],axis=0).tolist()))
               for k in ("cal","test","sky")}
    summary.update(area=area,far={k:n/area for k,n in summary["test"].items()})
    for band in BANDS:
        summary[band] = describe(np.vstack(pooled[band]))
    summary["combined"] = describe(np.vstack(pooled["main"]+pooled["near"]))
    return dict(summary=summary,per_tile=by_tile,original_pair=original_pair(source))


if __name__=="__main__":
    root = Path(__file__).resolve().parents[2]/"data/decam_multi_season/bench/dev_grid_phase_retry"
    result = report(root)
    (root/"report.json").write_text(json.dumps(result,indent=2,allow_nan=False))
    print(json.dumps(result["summary"],indent=2))

