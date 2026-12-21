"""Exploratory half-pixel replay on retired three-season v33 injections."""
import os
from dataclasses import replace
from pathlib import Path
import tempfile
from unittest.mock import patch

import numpy as np

import v33_validate as v
from v19_bench_maps import night
from controls import make_derangements

HERE = Path(__file__).resolve().parent
PLAN = HERE/"plans/v33_validate.json"
SOURCE = night.HOME.parent/"bench/validate_v33_field"
OUT = SOURCE.parent/"dev_grid_phase_retry"
N = 128


def shifted(centres):
    (a,d),pad = layout(centres)
    step = v.field.PIX/7200
    return (float(a+step/np.cos(np.radians(d))),d+step),pad


layout = v.field.layout


def extract(row, maps, centre, ref, seed, orders):
    ids = [list(map(int,v.field.night_ids(m.mjd))) for m in maps]
    if ids!=ref["ids"]:
        raise ValueError("night schedule mismatch")
    cfg = replace(night.CFG,static_mask=False)
    masked,_ = night.mask_static_residuals(list(maps),z_thr=cfg.static_z_thr,dilate_px=cfg.static_dilate_px,
                                           var_slack=cfg.static_var_slack,in_place=True)
    local = row["ra"],row["dec"]
    project = v.transport(local,centre)
    def scan(order=None):
        real = night._run_v17(masked,cfg,batch=batch,order=order)
        xyz = np.array([[c["e0"],c["n0"],c["score"]] for c in real],float).reshape(-1,3)
        if len(xyz):
            xyz[:,:2] = v.paired.to_local(project,xyz[:,:2])
        return xyz
    with v.parallax(local,centre),night.ControlBatch(masked, v.grid.THREE) as batch:
        result = dict(ids=ids,real=scan().tolist())
        if not seed:
            if orders is None:
                perms = [make_derangements(m.mjd,N*2,seed=20341219+97*i) for i,m in enumerate(maps)]
                orders = list(zip(*perms,strict=True))
            result.update(orders=orders,controls=[])
            for i,o in enumerate(orders):
                # All v27 final scores at or above six, including subthreshold counterparts.
                hits = scan(o)
                result["controls"].append(hits[hits[:,2]>=6].tolist())
                if (i+1)%64==0:
                    print(row["field"],i+1,"controls",flush=True)
    return result


def run():
    if os.getenv("V10_DEVICE")!="metal":
        raise SystemExit("V10_DEVICE=metal required")
    plan = v.read(PLAN)
    rows = {r["field"]+"_"+r["tile"]:r for r in v.read(night.HOME/"tiles.json") if r["field"] in ("e1","x3")}
    import dev_tiles
    retired = dev_tiles.load()
    if any(t not in retired for t in plan["tiles"]):
        raise ValueError("retired tiles only")
    def check():
        snap = v.snapshot(PLAN,rows,night,plan)
        if snap!=v.read(SOURCE/"freeze.json"):
            raise ValueError("v33 changed")
        return dict(source=v.paired.digest(SOURCE/"freeze.json"),runner=v.paired.digest(Path(__file__)),
                    design=v.paired.digest(OUT/"design.json"))
    stamp = check()
    if not (OUT/"inputs.json").exists():
        v.save(OUT/"inputs.json",stamp)
    if v.read(OUT/"inputs.json")!=stamp:
        raise ValueError("changed inputs")
    with v.grid.engine() as (runtime,worker):
        if runtime is not night:
            raise RuntimeError("module mismatch")
        for key,item in plan["tiles"].items():
            row = rows[key]
            context = rows[row["field"]+"_"+item["context"]]
            dest = OUT/key
            dest.mkdir(exist_ok=True)
            with v.pinned(night,row,context["tile"]),tempfile.TemporaryDirectory(dir=dest) as temp:
                for arm in ("base","shift"):
                    with patch.object(v.field,"layout",layout if arm=="base" else shifted):
                        centre,layers = v.mosaic(night,[row,context],Path(temp))
                    night.use(row,folder=str(dest/"scratch"))
                    design = dict(plan,seeds={row["tile"]:item},noise_seeds=item)
                    rounds = [("clean",0,0)]
                    if arm=="shift":
                        rounds += [(b,i,s) for b in v.BANDS for i,s in enumerate(item[b])]
                    for band,i,seed in rounds:
                        out = dest/f"{arm}_{seed}.json"
                        if out.exists():
                            continue
                        ref = v.read(SOURCE/key/f"field_{seed}.json")
                        truth = v.paired.truth_for(design,layers,row,band,i) if seed else None
                        if seed:
                            prev = v.read(SOURCE/key/f"reference/round_{seed}/2016/truth.json")
                            if (prev["meta"]!=truth["meta"] or any(
                                    any(x[k]!=y[k] for k in ("id","e0","n0","ve","vn","dist_au","mag_r"))
                                    for x,y in zip(prev["fakes"],truth["fakes"],strict=True))):
                                raise ValueError("injection mismatch")
                        orders = v.read(dest/"base_0.json")["orders"] if not seed and arm=="shift" else None
                        def visit(tile,maps,load):
                            return extract(row,maps,centre,ref,seed,orders)
                        stats = v.grid.stream(list(layers.values()),[row["tile"]],worker,dest,visit,truth,seed)
                        result = stats["tiles"][row["tile"]]
                        if arm=="base":
                            np.testing.assert_allclose(result["real"],ref["real"],rtol=0,atol=1e-5)
                        else:
                            delta = np.abs(np.subtract(result["layers"][0]["origin"],ref["layers"][0]["origin"]))
                            np.testing.assert_allclose(delta,[.25,.25],rtol=0,atol=.005)
                        v.save(out,result)
                        print(key,arm,band,seed,"done",flush=True)
    if stamp!=check():
        raise ValueError("changed during run")


if __name__=="__main__":
    run()
