"""Local C1 three-season timing experiment. Use only fully staged image pairs."""
import json
from pathlib import Path
import time
from unittest.mock import patch

import numpy as np

from v19_bench_maps import check_files
from v21_compare import parallax
from v33_field import blocks, clock, engine, field, localize, stream

WIDE = "decam_single_season/overnight/seasons"
ADJ = ("15_17", f"{WIDE}/wide_c1_field/adjacent.json", f"{WIDE}/c1/raw")


def read(path):
    return json.loads(path.read_text())


def add(plan, raw, rows):
    check_files(raw, rows)
    for key, im, mask, chips in rows:
        a, b, paths = plan.setdefault(key, (im,mask,{}))
        if (a,b)!=(im,mask) or not chips:
            raise ValueError(key)
        for _,chip in chips:
            path = (raw/f"{key}_{chip}_img.fits").resolve(strict=True)
            if paths.setdefault(chip,path)!=path:
                raise ValueError("conflicting CCD paths")


def benchmark():
    begin = clock()
    with engine() as (night,worker):
        folder = night.HOME.parent/"bench"/"v35_c1"/time.strftime("%Y%m%d_%H%M%S")
        folder.mkdir(parents=True)
        print(folder,flush=True)
        _,plan,raw = ADJ
        sources = [str(night.DATA/"common/field_runs/c1/raw"),str(night.DATA/raw)]
        cache = night.Cache()
        files = cache.files(sources,known=True)
        if len(files)!=10376 or any(not (cache.root/f).is_file() for f in files):
            raise FileNotFoundError("incomplete C1")
        night.check_disk_reserve(41_000_000_000)
        with night.images(*sources),patch.dict(night.OTHERS,c1=(ADJ,)):
            start = clock()
            wide = {}
            add(wide,night.DATA/raw,read(night.DATA/plan)["plan"])
            alltiles = sorted(night.home("c1").glob("*/raw/plan.json"))
            if len(alltiles)!=135 or len(wide)!=56 or sum(len(v[2]) for v in wide.values())!=3388:
                raise ValueError("unexpected C1 manifest")
            for p in alltiles:
                check_files(p.parent,read(p))
            with patch.object(night,"HOME",folder):
                night.plan(("c1",))
            tiles = {r["tile"]:r for r in read(folder/"tiles.json")}
            if not tiles or any(r["field"]!="c1" or r["seasons"]!=3 for r in tiles.values()):
                raise ValueError("unexpected tile plan")
            print(len(tiles),"eligible",flush=True)
            anchor = {}
            for tile in tiles:
                path = night.home("c1")/tile/"raw"
                add(anchor,path,read(path/"plan.json"))
            centre,pad = field.layout([(r["ra"],r["dec"]) for r in tiles.values()])
            plans = {"2016":anchor,"15_17":wide}
            plan_s = clock()-start
            with patch.object(field,"union",lambda name,rows:plans[name]):
                layers = [blocks.BlockLayer(k,list(tiles.values()),centre,pad) for k in plans]
            counts = [len(x.boxes) for x in layers]
            print("CCDs",counts,flush=True)
            setup = clock()-start

            def visit(tile, maps, load):
                row = tiles[tile]
                local = row["ra"], row["dec"]
                night.use(row, folder=str(folder/tile))
                cfg = night.CFG
                t = clock()
                masked, mask = night.mask_static_residuals(list(maps), z_thr=cfg.static_z_thr,
                    dilate_px=cfg.static_dilate_px, var_slack=cfg.static_var_slack, in_place=True)
                orders = night.t5.layer_perms(masked)
                t1 = clock()
                with parallax(local, centre):
                    cands, cut, info = night.fast_search(row, masked, orders)
                    t2 = clock()
                    passed = night.merge([c for c in cands if cut is not None and c["score"] > cut],
                                         np.concatenate([x.mjd for x in maps]))
                    if passed:
                        clean = [p[0] for p in load()]
                        passed = [night.look(c, clean, folder/"cutouts"/f"c1_{tile}_{i}.png")
                                  for i,c in enumerate(passed)]
                found = localize(passed, local, centre)
                stats = dict(row, **info, cutoff=cut, best=max((c["score"] for c in cands), default=0.),
                             found=found, mask_stats=mask, mask_s=t1-t, search_s=t2-t1, post_s=clock()-t2)
                (folder/f"{tile}.json").write_text(json.dumps(stats, allow_nan=False))
                print(tile, info["controls_run"], "controls", len(found), "leads", round(t2-t1, 2), flush=True)
                return {k:stats[k] for k in ("mask_s","search_s","post_s","controls_run","early_stopped")}

            result = stream(layers, tiles, worker, folder, visit)

            result.update(wall_s=clock()-start,local_s=clock()-begin,setup_s=setup,plan_s=plan_s,
                          centre=centre,ccd_counts=counts)
            if set(result["tiles"])!=set(tiles):
                raise RuntimeError("incomplete run")
            (folder/"timing.json").write_text(json.dumps(result,indent=1,allow_nan=False))
            print("Local wall",result["local_s"],flush=True)


if __name__=="__main__":
    benchmark()

