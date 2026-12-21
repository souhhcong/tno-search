"""Exploratory C2 cross-scoring of v27 and v33 leads. No changes to detector settings."""
from contextlib import nullcontext
from dataclasses import replace
import json
from pathlib import Path
import tempfile
import sys
from unittest.mock import patch

import numpy as np
import v33_field as grid
from v21_compare import parallax, transport
from v19_bench_maps import night, check_files
from v20_builder import Builder
from decam_multi_season import v17_search as search, metrics


def read(path):
    return json.loads(path.read_text())


def project_candidate(c, transform):
    if transform is None:
        return dict(c)
    xy = np.array([c["e0"], c["n0"]])
    vel = np.array([c["ve"], c["vn"]])
    e,n = transform(xy)
    ve,vn = (transform(xy+vel)-transform(xy-vel))/2
    return dict(c,e0=e,n0=n,ve=ve,vn=vn)


def tracks(c, dates):
    """Use the actual linker's linear 500 AU parallax model."""
    par = night.track(dict(c,e0=0,n0=0,ve=0,vn=0,dist_au=500.),dates)*500
    return (par/c["dist_au"] + np.array([c["e0"],c["n0"]])
            + np.outer(dates-night.t5.REF,[c["ve"],c["vn"]]))


def fixed(c, layers, dt, pe, pn, *unused, **kwargs):
    """Sample a fixed track using the eval_direct_27 pixel convention, plus bilinear diagnostics."""
    from scipy.ndimage import map_coordinates
    cfg = night.CFG
    if cfg.use_redesc:
        raise ValueError("expected v27 scoring")
    def fma(x,y,z):
        return np.float32(np.float64(np.float32(x))*np.float64(np.float32(y))+np.float64(np.float32(z)))
    k = 0
    samples = []
    for l,layer in enumerate(layers):
        h,w = layer.psi.shape[1:]
        ip = 1./float(np.float32(layer.pix))
        for j,s in enumerate(layer.season_ids):
            def axis(offset,v,p,origin,size,sign):
                base = (size-1)*.5-sign*float(np.float32(origin))*ip
                a = fma(offset,sign*ip,base)
                b = fma(1/c["dist_au"],sign*float(p[k])*ip,a)
                return float(fma(v,sign*float(dt[k])*ip,b))
            x = axis(c["e0"],c["ve"],pe,layer.origin_e,w,-1)
            y = axis(c["n0"],c["vn"],pn,layer.origin_n,h,1)
            k += 1
            ix,iy = int(np.floor(x+.5)),int(np.floor(y+.5))
            if not (0<=ix<w and 0<=iy<h):
                continue
            a,b = [float(m[j,iy,ix]) for m in (layer.psi,layer.phi)]
            u,v = [float(map_coordinates(m[j],[[y],[x]],order=1,cval=0)[0]) for m in (layer.psi,layer.phi)]
            samples.append([int(s),l,a,b,u,v,x-ix,y-iy])
    def score(start):
        sums = {}
        count = other = 0
        for sample in samples:
            s,l = sample[:2]
            a,b = sample[start:start+2]
            if b<=0 or not np.isfinite([a,b]).all():
                continue
            count += 1
            other += l
            cap = search.CAP*np.sqrt(b)
            sums[s] = sums.get(s,np.zeros(2)) + [np.clip(a,-cap,cap),b]
        n = len(sums)
        if not ((n>=3 and count>=12) or (n==2 and cfg.min_seas<=2 and count>=cfg.min_nights_2s and other>=2)):
            return None
        total = sum(sums.values())
        snr = lambda ab: ab[0]/np.sqrt(ab[1])
        if snr(total-max(sums.values(),key=snr))<2.5:
            return None
        return float(snr(total)-(cfg.pen_2s if n==2 else 0.)-
                     cfg.dist_pen_k*np.log(max(1.,search.DEFAULT_D_MAX/c["dist_au"])))
    return dict(raw=score(2),linear=score(4),samples=samples)


def measure(row, maps, original, targets, centre):
    local = row["ra"], row["dec"]
    transform = transport(local,centre) if centre else None
    trials = [project_candidate(c,transform) for c in targets]
    dates = np.concatenate([m.mjd for m in maps])
    expected = [tracks(c,dates) for c in targets]
    cfg = replace(night.CFG,static_mask=False)
    linked = {}
    refine = search.refine_and_vet_v17
    link = search.v17_gpu.link_seeds_gpu

    def record_link(*args,**kwargs):
        output = link(*args,**kwargs)
        linked["inputs"] = np.column_stack(args[:4])
        linked["outputs"] = np.column_stack(output)
        return output

    def record(kept,*args,**kwargs):
        linked["before"] = [dict(c) for c in kept]
        linked["fixed"] = [fixed(c,*args,**kwargs) for c in trials]
        linked["forced"] = refine([dict(c,score=f["raw"] if f["raw"] is not None else -1e9)
                                  for c,f in zip(trials,linked["fixed"],strict=True)],*args,**kwargs)
        return refine(kept,*args,**kwargs)

    with parallax(local,centre) if centre else nullcontext():
        clean = [night.look(c,maps) for c in trials]
        masked,_ = night.mask_static_residuals(list(maps), z_thr=cfg.static_z_thr,
            dilate_px=cfg.static_dilate_px,var_slack=cfg.static_var_slack,in_place=True)
        with night.ControlBatch(masked, grid.THREE) as batch:
            with patch.object(search,"refine_and_vet_v17",record), patch.object(search.v17_gpu,"link_seeds_gpu",record_link):
                real = night._run_v17(masked,cfg,batch=batch)
            best = max(c["score"] for c in real)
            if abs(best-original["best"])>.00051:
                print("best drift",row["tile"],best,original["best"],flush=True)
            cut = original["cutoff"]
            if cut is None:
                scores = []
                for order in [None,*night.t5.layer_perms(masked)]:
                    ctrl = night._run_v17(masked,cfg,batch=batch,anti=order is None,order=order)
                    scores += [c["score"] for c in ctrl]
                area = 31*night._covered_fraction(row,masked[0])*metrics.BOX_AREA_DEG2
                cut = metrics.far_threshold(scores,area,night.OP_FAR)[0]
            shuffles = []
            orders = night.t5.layer_perms(masked)[:10]
            for order in orders:
                ctrl = night._run_v17(masked,cfg,batch=batch,order=order)
                selected = night.merge([c for c in ctrl if c["score"]>cut],dates)
                if centre:
                    selected = grid.localize(selected,local,centre)
                shuffles.append([[c["ra"],c["dec"],c["score"]] for c in selected])
        result = []
        for c, base, xy, forced in zip(trials,clean,expected,linked["forced"],strict=True):
            true = transform(xy) if transform else xy
            path = tracks(c,dates)
            def close(d):
                return np.hypot(d["e0"]-c["e0"],d["n0"]-c["n0"])<2
            def summary(d):
                delta = np.linalg.norm(tracks(d,dates)-path,axis=1)
                return [d["score"],d["dist_au"],float(np.median(delta)),float(max(delta))]
            same = sorted([summary(d) for d in real if close(d)],reverse=True)
            before = sorted([summary(d) for d in linked["before"] if close(d)],reverse=True)
            seeds = linked["inputs"]
            out = linked["outputs"]
            near = np.hypot(seeds[:,0]-c["e0"],seeds[:,1]-c["n0"])
            off = np.hypot(out[:,2]-c["e0"],out[:,3]-c["n0"])
            score = night.look(c,masked)
            result.append(dict(same=same,before=before,forced=forced["score"],fixed=linked["fixed"][len(result)],
                clean=base["path_score"],masked=score["path_score"],nightly=score["nightly"],
                clean_nightly=base["nightly"], max_error=float(np.max(np.linalg.norm(path-true,axis=1))),
                seed_min=float(near.min()),seeds=int(sum(near<2)),linked=int(sum((off<2)&(out[:,0]>=6))),
                dates=dates.tolist()))
        return dict(best=best,original_best=original["best"],cut=cut,results=result,
                    shuffles=shuffles,orders=[[list(map(int,p)) for p in order] for order in orders],
                    nights=[list(map(int,grid.field.night_ids(m.mjd))) for m in maps])


def main(run):
    _,tiles,centre,pad = grid.paired.context()
    home = night.HOME.parent/"multiseason_v27"
    leads = [read(home/"c2_report.json"),read(run/"leads.json")]
    wanted = sorted({c["tile"] for group in leads for c in group})
    import dev_tiles
    retired = dev_tiles.load()
    if not all("c2_"+t in retired for t in tiles) or len(tiles)!=118:
        raise ValueError("retired C2 only")
    folder = run/"track_audit"
    folder.mkdir(exist_ok=True)
    _,plan,raw = night.C2[0]
    sources = [str(night.DATA/"common/field_runs/c2/raw"),str(night.DATA/raw)]
    cache = night.Cache()
    if any(not (cache.root/f).is_file() for f in cache.files(sources,known=True)):
        raise FileNotFoundError("missing inputs")
    night.check_disk_reserve(41_000_000_000)
    print("tiles",len(wanted),flush=True)
    with night.images(*sources),grid.engine() as (runtime,worker):
        if runtime is not night:
            raise RuntimeError("inconsistent module")
        grid.blocks.check_plan(read(night.DATA/plan)["plan"],night.DATA/raw,grid.field.WIDE_DROP)
        for tile in tiles:
            path = night.home("c2")/tile/"raw"
            check_files(path,read(path/"plan.json"))
        def visit(tile,maps,load,shared=True):
            row = tiles[tile]
            night.use(row,folder=str(folder/tile))
            orig = read(run/f"{tile}.json" if shared else home/f"c2_{tile}/result.json")
            targets = [dict(c,source=i) for i,group in enumerate(leads) for c in group if c["tile"]==tile]
            prior = run/"cross_score"/f"{tile}_{int(shared)}.json"
            if prior.exists() and orig["cutoff"] is None and abs(read(prior)["original_best"]-orig["best"])<1e-6:
                orig["cutoff"] = read(prior)["cut"]
            info = measure(row,maps,orig,targets,centre if shared else None)
            dest = folder/f"{tile}_{int(shared)}.json"
            dest.with_suffix(".part").write_text(json.dumps(info,allow_nan=False))
            dest.with_suffix(".part").replace(dest)
            print(tile,int(shared),"done",flush=True)
            return {}
        todo = [t for t in wanted if not (folder/f"{t}_1.json").exists()]
        if todo:
            layers = [grid.blocks.BlockLayer(k,list(tiles.values()),centre,pad) for k in ("2016","15_17")]
            grid.stream(layers,todo,worker,folder,visit)
        with Builder(keep=True) as builder:
            for tile in wanted:
                if (folder/f"{tile}_0.json").exists():
                    continue
                with tempfile.TemporaryDirectory(dir=folder) as temp:
                    night.use(tiles[tile],folder=temp)
                    paths = night._build_round(0,dict(meta={},fakes=[]),night.t5.T.others,builder)
                    builder.release()
                    if builder.fallbacks:
                        raise RuntimeError("reference worker failed")
                    visit(tile,night.load_fast(paths),None,False)


if __name__=="__main__":
    main(Path(sys.argv[1]).resolve())

