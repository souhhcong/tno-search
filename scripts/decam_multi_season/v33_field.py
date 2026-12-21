"""Production two-layer (3-season) streaming search on field strips with v27_three."""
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

import field_strips as strips
from sky_grid import PIX
from decam_multi_season.detector import THREE

clock = time.perf_counter


def schedule(layer, wanted):
    """Use the original full-field strip boundaries even for a subset of tiles."""
    y0, y1 = map(int, layer.rows())
    rects = [v[0] for v in layer.windows.values()]
    width = max(r[1] for r in rects) - min(r[0] for r in rects) + 2*strips.HALO
    core = max(64, int(19_000_000 // width)//2*2 - 2*strips.HALO)
    for i, ((a, b), _) in enumerate(strips.strips(y1-y0, core)):
        a, b = a+y0, b+y0
        if any(layer.windows[t][0][2] < b and layer.windows[t][0][3] > a for t in wanted):
            rect = layer.rect((max(0, a-strips.HALO), min(layer.dims[1], b+strips.HALO)))
            if rect is None:
                raise ValueError("missing strip footprint")
            yield i, (a, b), rect


def build(layer, job, builder, root, truth, seed, log):
    import multiseason_search_v17 as night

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

    mjd, psi, phi, info = strips.assemble(tile, layer, active)
    if info["covered"] <= 0:
        raise ValueError("empty map")
    return SeasonLayer(layer.name, mjd, psi, phi, *info["origin"], PIX, _season_id_from_mjd(mjd)), info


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

    class StripBuilder(Builder):
        program = str(Path(strips.__file__).resolve())
    with StripBuilder(keep=True) as worker:
        yield night, worker
