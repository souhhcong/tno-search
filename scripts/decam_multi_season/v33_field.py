"""Production two-layer (3-season) streaming search on v22 blocked strips with v27_three."""
from contextlib import contextmanager
import gc
import json
import os
from pathlib import Path
import shutil
import sys
import tempfile
import time

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import codepaths; codepaths.add()  # noqa: E401,E402

import v22_field as field
import v22_blocks as blocks
import v22_paired as paired
from decam_multi_season.detector import THREE

clock = time.perf_counter


def schedule(layer, wanted):
    """Use the original full-field strip boundaries even for a subset of tiles."""
    y0, y1 = map(int, layer.rows())
    rects = [v[0] for v in layer.windows.values()]
    width = max(r[1] for r in rects) - min(r[0] for r in rects) + 2*field.HALO
    core = max(64, int(19_000_000 // width)//2*2 - 2*field.HALO)
    for i, ((a, b), _) in enumerate(field.strips(y1-y0, core)):
        a, b = a+y0, b+y0
        if any(layer.windows[t][0][2] < b and layer.windows[t][0][3] > a for t in wanted):
            rect = layer.rect((max(0, a-field.HALO), min(layer.dims[1], b+field.HALO)))
            if rect is None:
                raise ValueError("missing strip footprint")
            yield i, (a, b), rect


def build(layer, job, builder, root, truth, seed, log):
    from v19_bench_maps import night

    i, core, rect = job
    work = root / layer.name / f"strip_{i:02d}"
    start = clock()
    night.check_disk_reserve(24_000_000_000)
    code, count = layer.stage(work, rect, truth)
    path, mjd = None, np.zeros(0)
    if code is not None:
        n = len(truth["fakes"]) if truth else 0
        args = ["--seed", str(seed)] + (["--fakes-file", str(work/"fakes_input.json")] if n else ["--fakes", "0"])
        builder.build("v16", code, args, work/"process.log")
        path = work/f"seed_{seed}"/(f"nightly_fakes{n}.npz" if n else "nightly.npz")
        profile = json.loads(path.with_name("profile.json").read_text())
        if builder.fallbacks or profile["device"] != "metal" or profile.get("metal_restarted"):
            raise RuntimeError("Metal worker failed or restarted")
        with np.load(path) as z:
            mjd = z["mjd"]
        if len(mjd) == 1 and np.isnan(mjd[0]):
            path, mjd = None, np.zeros(0)
        elif not len(mjd) or not np.isfinite(mjd).all():
            raise ValueError("bad night times")
    elapsed = clock()-start
    log.append(dict(layer=layer.name, strip=i, core=core, ccds=count, nights=len(mjd), seconds=elapsed,
                    bytes=path.stat().st_size if path else 0))
    print(layer.name, i, "strip", round(elapsed, 2), flush=True)
    return dict(core=core, rect=rect, path=path, mjd=mjd, work=work)


def assemble(layer, tile, active):
    from decam_multi_season.v13_multiseason import SeasonLayer, _season_id_from_mjd

    mjd, psi, phi, info = blocks.assemble(tile, layer, active)
    if info["covered"] <= 0:
        raise ValueError("empty map")
    return SeasonLayer(layer.name, mjd, psi, phi, *info["origin"], field.PIX, _season_id_from_mjd(mjd)), info


def stream(layers, wanted, builder, folder, visit, truth=None, seed=0):
    """Advance just far enough in each layer to deliver the next pair of windows."""
    order = sorted(wanted, key=lambda t: (layers[0].windows[t][0][3], t))
    jobs = [iter(schedule(layer, order)) for layer in layers]
    active = [[], []]
    logs, stats, peak = [], {}, 0
    with tempfile.TemporaryDirectory(dir=folder) as tmp:
        for j, tile in enumerate(order):
            for layer, it, live in zip(layers, jobs, active, strict=True):
                end = layer.windows[tile][0][3]
                while not live or live[-1]["core"][1] < end:
                    live.append(build(layer, next(it), builder, Path(tmp), truth, seed, logs))
            peak = max(peak, sum(s["path"].stat().st_size for live in active for s in live if s["path"]))
            def load():
                return [assemble(layer, tile, live) for layer, live in zip(layers, active, strict=True)]
            start = clock()
            maps, meta = zip(*load())
            elapsed = clock()-start
            stat = visit(tile, maps, load)
            stats[tile] = dict(stat, assemble_s=elapsed, layers=meta)
            del maps
            gc.collect()
            for layer, live in zip(layers, active, strict=True):
                first = min((layer.windows[t][0][2] for t in order[j+1:]), default=layer.dims[1])
                while live and live[0]["core"][1] <= first:
                    shutil.rmtree(live.pop(0)["work"])
    return dict(tiles=stats, strips=logs, peak_strip_bytes=peak)


@contextmanager
def engine():
    """The night-search module and a block-writing map worker. Searches pass THREE to fast_search or ControlBatch."""
    import multiseason_search_v17 as night
    from v22_builder import Builder

    if os.environ.get("V10_DEVICE") != "metal":
        raise SystemExit("V10_DEVICE=metal required")
    THREE.library()  # fail before building maps, not after

    class BlockBuilder(Builder):
        program = str(Path(blocks.__file__).resolve())
    os.environ["V22_BLOCK_WORKER"] = "1"
    with BlockBuilder(keep=True) as worker:
        yield night, worker


def localize(cands, local, centre):
    from v21_compare import transport
    from decam_multi_season.v17_search import s2_common

    if not cands:
        return []
    project = transport(local, centre)
    xy = np.array([[c["e0"], c["n0"]] for c in cands])
    vel = np.array([[c["ve"], c["vn"]] for c in cands])
    pos = paired.to_local(project, xy)
    speed = (paired.to_local(project, xy+vel) - paired.to_local(project, xy-vel))/2
    ra, dec = s2_common.tangent_sky(*local, *pos.T)
    return [dict(c, e0=float(e), n0=float(n), ve=float(ve), vn=float(vn), ra=float(a), dec=float(d))
            for c, (e, n), (ve, vn), a, d in zip(cands, pos, speed, ra, dec, strict=True)]


def benchmark():
    from v19_bench_maps import check_files
    from v21_compare import parallax

    with engine() as (night, worker):
        _, tiles, centre, pad = paired.context()
        import dev_tiles
        retired = dev_tiles.load()
        if len(tiles) != 118 or any(f"c2_{t}" not in retired or r["seasons"] != 3 for t,r in tiles.items()):
            raise ValueError("expected 118 retired three-season C2 tiles")
        folder = night.HOME.parent/"bench"/"v33_field"/time.strftime("%Y%m%d_%H%M%S")
        folder.mkdir(parents=True)
        print(folder, flush=True)
        _, plan, raw = night.C2[0]
        sources = [str(night.DATA/"common/field_runs/c2/raw"), str(night.DATA/raw)]
        cache = night.Cache()
        if any(not (cache.root/f).is_file() for f in cache.files(sources, known=True)):
            raise FileNotFoundError("missing local inputs")
        night.check_disk_reserve(41_000_000_000)
        with night.images(*sources):
            start = clock()
            blocks.check_plan(json.loads((night.DATA/plan).read_text())["plan"], night.DATA/raw, field.WIDE_DROP)
            for tile in tiles:
                path = night.home("c2")/tile/"raw"
                check_files(path, json.loads((path/"plan.json").read_text()))
            layers = [blocks.BlockLayer(k, list(tiles.values()), centre, pad) for k in ("2016", "15_17")]
            if [len(x.boxes) for x in layers] != [1920, 3328]:
                raise ValueError("C2 CCD manifest changed")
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
                    cands, cut, info = night.fast_search(row, masked, orders, THREE)
                    t2 = clock()
                    passed = night.merge([c for c in cands if cut is not None and c["score"] > cut],
                                         np.concatenate([x.mjd for x in maps]))
                    if passed:
                        clean = [p[0] for p in load()]
                        passed = [night.look(c, clean, folder/"cutouts"/f"c2_{tile}_{i}.png")
                                  for i,c in enumerate(passed)]
                found = localize(passed, local, centre)
                stats = dict(row, **info, cutoff=cut, best=max((c["score"] for c in cands), default=0.),
                             found=found, mask_stats=mask, mask_s=t1-t, search_s=t2-t1, post_s=clock()-t2)
                (folder/f"{tile}.json").write_text(json.dumps(stats, allow_nan=False))
                print(tile, info["controls_run"], "controls", len(found), "leads", round(t2-t1, 2), flush=True)
                return {k:stats[k] for k in ("mask_s","search_s","post_s","controls_run","early_stopped")}

            result = stream(layers, tiles, worker, folder, visit)
            result.update(wall_s=clock()-start, setup_s=setup, centre=centre)
            if len(result["tiles"]) != 118:
                raise RuntimeError("incomplete run")
            (folder/"timing.json").write_text(json.dumps(result, indent=1, allow_nan=False))
            print("Field wall", result["wall_s"], flush=True)


if __name__ == "__main__":
    benchmark()
