"""Test C1 lead stability under the v34 half-pixel perturbation. Local inputs only."""
from dataclasses import replace
import json
import time
from unittest.mock import patch

import numpy as np

from v19_bench_maps import check_files
from v21_compare import parallax
from v33_field import blocks, clock, engine, field, localize, stream
from v34_grid import shifted
from v35_c1 import ADJ, add, read


def confirm(night, row, maps, centre):
    cfg = replace(night.CFG,static_mask=False)
    masked,_ = night.mask_static_residuals(list(maps),z_thr=cfg.static_z_thr,
        dilate_px=cfg.static_dilate_px,var_slack=cfg.static_var_slack,in_place=True)
    local = row["ra"],row["dec"]
    orders = night.t5.layer_perms(masked)
    if len(orders)!=30:
        raise ValueError("incomplete controls")
    controls = []
    with parallax(local,centre),night.ControlBatch(masked) as batch:
        candidates = night._run_v17(masked,cfg,batch=batch)
        for order in [None,*orders]:
            hits = night._run_v17(masked,cfg,batch=batch,anti=order is None,order=order)
            controls.append(sorted([float(c["score"]) for c in hits],reverse=True)[:12])
    covered = night._covered_fraction(row,masked[0])
    area = 31*night.BOX_AREA_DEG2*covered
    cut = night.far_threshold([s for order in controls for s in order],area,night.OP_FAR)[0]
    return dict(cut=cut,covered=covered,controls=controls,candidates=localize(candidates,local,centre))


def run():
    begin = clock()
    with engine() as (night,worker):
        source = night.HOME.parent/"bench/v35_c1/20261219_231215"
        old = read(source/"timing.json")
        leads = read(source/"leads.json")
        wanted = {c["tile"]:c for c in leads}
        if len(wanted)!=21 or len(leads)!=21 or any(c["field"]!="c1" for c in leads):
            raise ValueError("unexpected lead set")
        folder = source/"stability"/time.strftime("%Y%m%d_%H%M%S")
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

            tiles = {r["tile"]:r for r in read(source/"tiles.json")}
            if set(tiles)!=set(old["tiles"]) or len(tiles)!=118 or not wanted.keys()<=tiles.keys():
                raise ValueError("field registry changed")
            anchor = {}
            for tile in tiles:
                path = night.home("c1")/tile/"raw"
                add(anchor,path,read(path/"plan.json"))
            centre,pad = shifted([(r["ra"],r["dec"]) for r in tiles.values()])
            plans = {"2016":anchor,"15_17":wide}
            plan_s = clock()-start
            with patch.object(field,"union",lambda name,rows:plans[name]):
                layers = [blocks.BlockLayer(k,list(tiles.values()),centre,pad) for k in plans]
            counts = [len(x.boxes) for x in layers]
            print("CCDs",counts,flush=True)

            if counts!=old["ccd_counts"]:
                raise ValueError("changed CCD footprint")
            def visit(tile,maps,load):
                row = tiles[tile]
                night.use(row,folder=str(folder/tile))
                data = confirm(night,row,maps,centre)
                original = read(source/f"{tile}.json")
                if abs(original["covered"]-data["covered"])>1e-6 or original["nights"]!={m.name:len(m.mjd) for m in maps}:
                    raise ValueError("changed coverage or nights")
                (folder/f"{tile}.json").write_text(json.dumps(data,allow_nan=False))
                c = wanted[tile]
                near = [h for h in data["candidates"] if np.hypot(h["e0"]-c["e0"],h["n0"]-c["n0"])<2]
                best = max(near,key=lambda h:h["score"],default=None)
                margin = best["score"]-data["cut"] if best else None
                print(tile,"margin",margin,flush=True)
                return dict(shifted=best,margin=margin,strict=margin is not None and margin>0,
                            loose=margin is not None and margin>-.5)
            result = stream(layers,wanted,worker,folder,visit)
            for tile,stat in result["tiles"].items():
                for layer,orig in zip(stat["layers"],old["tiles"][tile]["layers"],strict=True):
                    delta = np.abs(np.subtract(layer["origin"],orig["origin"]))
                    np.testing.assert_allclose(delta,[.25,.25],atol=.01,rtol=0)
            result.update(seconds=clock()-begin,centre=centre,plan_s=plan_s)
            result["counts"] = {k:sum(s[k] for s in result["tiles"].values()) for k in ("strict","loose")}
            (folder/"report.json").write_text(json.dumps(result,indent=1,allow_nan=False))
            print(result["counts"],result["seconds"],flush=True)


if __name__=="__main__":
    run()

