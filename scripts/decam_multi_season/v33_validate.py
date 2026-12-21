"""Paired validation of v22 blocked maps against v20 per-tile maps, with v27_three in both arms.

Use a local plan. 'freeze' pins the code and input manifests. 'run' checks the
freeze on entry and exit and resumes only complete saved arm/round files.
"""
import argparse
from contextlib import contextmanager, nullcontext
import gc
import os
import json
from pathlib import Path
import tempfile

import numpy as np

import v33_field as grid
import v22_paired as paired
import v22_field as field
import v22_blocks as blocks
from v21_compare import parallax, transport
from v32_evaluate import CODE

HERE = Path(__file__).resolve().parent
EXTRA = ["v33_field.py", "v33_validate.py", "v22_blocks.py", "controls.py",
         "v17_template.py", "v13_gpu.py", "fields.py", "v17_clean.py"]
BANDS = ("main", "near")


def save(path, data):
    tmp = path.with_suffix(".part")
    tmp.write_text(json.dumps(data, allow_nan=False, default=lambda x: x.item()))
    tmp.replace(path)


def read(path):
    return json.loads(path.read_text())


def snapshot(plan_path, rows, night, plan):
    paths = {HERE.parent/p for p in CODE+paired.CODE}
    paths.update(HERE/name for name in EXTRA)
    paths.update(HERE.parent/"common"/p for p in ("image_cache.py", "kbo_colors.json"))
    paths.update((HERE.parent/"common/v9/code").glob("*.py"))
    paths.update((HERE.parent/"common/v9/code").glob("*.c"))
    paths.update((HERE.parent/"common").glob("v10_*.*"))
    paths.update((HERE.parent/"common").glob("v16_*.*"))
    manifests = {night.HOME/"tiles.json"}
    for key, item in plan["tiles"].items():
        r = rows[key]
        if r["field"] not in ("e1","x3") or r["seasons"] != 3:
            raise ValueError("unsupported validation field")
        for t in (r["tile"], item["context"]):
            manifests.add(night.home(r["field"])/t/"raw/plan.json")
        manifests.add(night.DATA/adjacent(night, r)[1])
    return dict(plan=paired.digest(plan_path), tiles=plan["tiles"],
                code={str(p.relative_to(HERE.parent)): paired.digest(p) for p in sorted(paths)},
                manifests={str(p.relative_to(night.DATA)):paired.digest(p) for p in sorted(manifests)})


def adjacent(night, row):
    return night.E1_15_17 if row["field"]=="e1" else night.OTHERS[row["field"]][0]


@contextmanager
def pinned(night, row, context):
    from v19_bench_maps import check_files

    raw = [night.home(row["field"])/t/"raw" for t in (row["tile"], context)]
    _, plan, source = adjacent(night, row)
    paths = list(map(str, [*raw, night.DATA/source]))
    cache = night.Cache()
    if any(not (cache.root/f).is_file() for f in cache.files(paths, known=True)):
        raise FileNotFoundError("missing local inputs, no transfers allowed")
    with night.images(*paths):
        for path in raw:
            check_files(path, read(path/"plan.json"))
        for key, *_ in read(night.DATA/plan)["plan"]:
            images = list((night.DATA/source).glob(f"{key}_*_img.fits"))
            if not images:
                raise ValueError(f"missing exposure {key}")
            for im in images:
                if not im.stat().st_size or not im.with_name(im.name.replace("_img.", "_dqm.")).stat().st_size:
                    raise ValueError(f"incomplete pair {im}")
        yield


def mosaic(night, rows, folder):
    """Use a real adjacent window and the union of its and the target's CCDs."""
    plans = {"2016": {}, "15_17": {}}
    for row in rows:
        night.use(row, folder=str(folder/row["tile"]))
        for name, catalog in plans.items():
            raw = night._raw_for(name, night.t5.T.others)
            for key, im, mask, chips in read(raw/"plan.json"):
                a, b, files = catalog.setdefault(key, (im, mask, {}))
                if (a,b) != (im,mask):
                    raise ValueError("changed CCD metadata")
                for _, chip in chips:
                    files[chip] = (raw/f"{key}_{chip}_img.fits").resolve(strict=True)
    centre, pad = field.layout([(r["ra"],r["dec"]) for r in rows])
    union = field.union
    try:
        field.union = lambda name, tiles: plans[name]
        layers = {name:blocks.BlockLayer(name, rows, centre, pad) for name in plans}
    finally:
        field.union = union
    return centre, layers


def search(night, row, maps, full, centre, reference):
    cfg = night.CFG
    masked, _ = night.mask_static_residuals(list(maps), z_thr=cfg.static_z_thr, dilate_px=cfg.static_dilate_px,
                                            var_slack=cfg.static_var_slack, in_place=True)
    local = row["ra"], row["dec"]
    ids = [list(map(int, field.night_ids(x.mjd))) for x in masked]
    if reference and reference["ids"] != ids:
        raise ValueError(f"unmatched night schedule: {ids} vs {reference['ids']}")
    orders = (reference["orders"] if reference else night.t5.layer_perms(masked)) if full else []
    if full and len(orders)!=30:
        raise ValueError("incomplete controls")
    out = dict(ids=ids, orders=orders, covered=night._covered_fraction(row, masked[0]))
    from dataclasses import replace
    cfg = replace(cfg, static_mask=False)
    with parallax(local, centre) if centre else nullcontext(), night.ControlBatch(masked, grid.THREE) as batch:
        real = night._run_v17(masked, cfg, batch=batch)
        xy = np.array([[c["e0"], c["n0"]] for c in real], float).reshape(-1,2)
        if centre and len(xy):
            xy = paired.to_local(transport(local, centre), xy)
        out["real"] = [[float(x),float(y),float(c["score"])] for (x,y),c in zip(xy,real,strict=True)]
        if full:
            out["controls"] = [[float(c["score"]) for c in night._run_v17(
                masked, cfg, batch=batch, anti=order is None, order=order)] for order in [None,*orders]]
    return out


def run_tile(night, worker, rows, key, item, root, plan):
    from v20_builder import Builder

    row = rows[key]
    other = rows[row["field"]+"_"+item["context"]]
    out = root/key
    out.mkdir(exist_ok=True)
    with pinned(night, row, other["tile"]), tempfile.TemporaryDirectory(dir=out) as temp:
        centre, layers = mosaic(night, [row, other], Path(temp))
        night.use(row, folder=str(out/"reference"))
        design = dict(plan, seeds={row["tile"]:item}, noise_seeds=item)
        with Builder(keep=False) as builder:
            for band, i, seed in [("clean",0,0)]+[(b,j,s) for b in BANDS for j,s in enumerate(item[b])]:
                p, q = [out/f"{arm}_{seed}.json" for arm in ("tile","field")]
                if q.exists() and p.exists():
                    continue
                truth = paired.truth_for(design, layers, row, band, i) if seed else None
                if not p.exists():
                    paths = night._build_round(seed, truth or dict(meta={},fakes=[]),night.t5.T.others,builder)
                    builder.release()
                    if builder.fallbacks:
                        raise RuntimeError("reference restarted")
                    save(p, search(night,row,night.load_fast(paths),not seed,None,None))
                    night.v17_maps.unlink_maps(paths)
                    gc.collect()
                def visit(tile, maps, load):
                    return search(night,row,maps,not seed,centre,read(p))
                stats = grid.stream(list(layers.values()), [row["tile"]], worker, out, visit, truth, seed)
                save(q, stats["tiles"][row["tile"]])
                print(key, band, seed, "paired", flush=True)


def recover(cands, truth, cutoff):
    from scipy.spatial import cKDTree
    real = np.array(cands, float).reshape(-1,3)
    points = real[real[:,2]>cutoff,:2]
    if not len(points):
        return np.zeros(len(truth),bool)
    return cKDTree(points).query([[r["e0"],r["n0"]] for r in truth])[0]<2.


def report(night, rows, root, plan):
    from decam_multi_season.metrics import far_threshold, BOX_AREA_DEG2
    from harness import paired as compare
    stats, pooled = {}, {b:[] for b in BANDS}
    checks = {}
    for key,item in plan["tiles"].items():
        out = root/key
        night.use(rows[key],folder=str(out/"reference"))
        details = stats[key] = {}
        ref = read(out/"tile_0.json")
        area = ref["covered"]*BOX_AREA_DEG2*31
        for arm in ("tile","field"):
            data = read(out/f"{arm}_0.json")
            if len(data["controls"])!=31 or data["orders"]!=ref["orders"] or data["ids"]!=ref["ids"]:
                raise ValueError("unpaired controls")
            cut, rate, count = far_threshold([s for c in data["controls"] for s in c],area,5.)
            details[arm] = dict(cut=cut,achieved_far=rate,above=count,sky=sum(c[2]>cut for c in data["real"]))
        if details["tile"]["above"]!=details["field"]["above"]:
            raise ValueError("unmatched control rates")
        checks[key+"_sky"] = details["field"]["sky"]<=details["tile"]["sky"]+1
        for band in BANDS:
            obs = []
            for seed in item[band]:
                truth = night.t5.fake_rows((seed,), light_time=True)
                if len(truth)!=150 or len({f["id"] for f in truth})!=150:
                    raise ValueError("missing injections")
                a,b = [recover(read(out/f"{arm}_{seed}.json")["real"],truth,details[arm]["cut"])
                       for arm in ("tile","field")]
                obs.extend(zip(a,b,[f["mag_r"] for f in truth],strict=True))
            details[band] = compare(*map(np.array,zip(*obs)))
            pooled[band].extend(obs)
    for band in BANDS:
        s = pooled[band] = compare(*map(np.array,zip(*pooled[band])))
        checks[band] = s["base"]>0 and s["new"]>=.98*s["base"] and s["p_worse"]>=.05
    return dict(per_tile=stats,paired=pooled,criteria=checks,passed=all(checks.values()))


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("mode",choices=["freeze","run","report"])
    ap.add_argument("plan",type=Path)
    args = ap.parse_args()
    if os.getenv("V10_DEVICE")!="metal":
        raise SystemExit("explicit V10_DEVICE=metal required")
    from v19_bench_maps import night
    import harness
    plan = read(args.plan)
    rows = {r["field"]+"_"+r["tile"]:r for r in read(night.HOME/"tiles.json") if r["field"] in ("e1","x3")}
    root = night.HOME.parent/"bench"/plan["folder"]
    doc = snapshot(args.plan,rows,night,plan)
    if args.mode=="freeze":
        seeds = [s for item in plan["tiles"].values() for b in BANDS for s in item[b]]
        if (set(plan["tiles"]) & set(harness.history()) or len(set(seeds))!=len(seeds)
                or any(len(it[b])!=4 for it in plan["tiles"].values() for b in BANDS)
                or plan["fakes_per_round"]!=150 or plan["orbit_mode"]!="gravity" or plan["color_mode"]!="kbo"
                or plan["dist_au"]!={"main":[250,2000],"near":[180,250]}):
            raise ValueError("invalid or previously used validation sample")
        for key,item in plan["tiles"].items():
            with pinned(night,rows[key],item["context"]):
                pass
        root.mkdir(parents=True, exist_ok=False)
        save(root/"freeze.json",doc)
        print("Frozen",root,len(doc["code"]),"files")
        return
    if doc!=read(root/"freeze.json"):
        raise ValueError("changed freeze")
    if args.mode=="run":
        if (root/"report.json").exists():
            raise SystemExit("completed validation locked")
        with grid.engine() as (runtime, worker):
            if runtime is not night:
                raise RuntimeError("inconsistent search module")
            for key,item in plan["tiles"].items():
                run_tile(night, worker, rows, key, item, root, plan)
        if doc!=snapshot(args.plan,rows,night,plan):
            raise ValueError("changed during run")
    result = report(night,rows,root,plan)
    if args.mode=="run":
        save(root/"report.json",result)
    print(json.dumps(result,indent=2))


if __name__=="__main__":
    main()
