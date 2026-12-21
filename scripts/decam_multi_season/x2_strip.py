"""Three-layer (2016/15_17/14_18) blocked-strip streaming builder for Planet X2 fields.

Uses column-blocked strip output on top of v20_builder / v38_process (zero-copy Metal GPU
median up to 256 exposures/band, EDGE_BORDER=32, MIN_TMPL_N=3) and a 36M-pixel strip cap
so strips are taller than a DECam CCD (fewer double-decoded CCDs and strip seams).

Invoked through `x2_three.py run <field> --mode strip [--skip-preflight] [TILE ...]`.
"""
from __future__ import annotations

from collections import defaultdict
from concurrent.futures import ThreadPoolExecutor
from contextlib import contextmanager
import gc
import hashlib
import json
import os
from pathlib import Path
import shutil
import sys
import tempfile
import time

import numpy as np

HERE = Path(__file__).resolve().parent
SCRIPTS = HERE.parent
if str(SCRIPTS) not in sys.path:
    sys.path.insert(0, str(SCRIPTS))
import codepaths  # noqa: E402

codepaths.add()
if str(HERE) not in sys.path:
    sys.path.insert(0, str(HERE))

DIMS_3 = {
    "2016": (2640, 1840),
    "15_17": (5000, 3800),
    "14_18": (6200, 4600),
}
LAYER_ORDER = ("2016", "15_17", "14_18")
STRIP_PIXELS = 36_000_000
RESERVE_BYTES = 16_000_000_000
clock = time.perf_counter


def serve_worker() -> None:
    """Block-writing v20_builder worker (uses v38_process zero-copy Metal median up to depth 256)."""
    import v20_builder
    import v20_stream
    import v22_blocks

    write = v20_stream.save_maps

    def blocked(path, *, psi, phi, **metadata):
        trim = json.loads((Path(path).parent.parent / "trim.json").read_text())
        metadata["ny"] -= sum(trim)
        write(path, psi=v22_blocks.Planes(psi, trim), phi=v22_blocks.Planes(phi, trim), **metadata)

    v20_stream.save_maps = blocked
    v20_builder.serve()


@contextmanager
def block_builder():
    """Launch this module as a persistent v20/v38 Metal block-writing subprocess."""
    import v20_builder

    class X2BlockBuilder(v20_builder.Builder):
        program = str(Path(__file__).resolve())

    prev = os.environ.get("X2_STRIP_WORKER")
    os.environ["X2_STRIP_WORKER"] = "1"
    try:
        with X2BlockBuilder(keep=True) as builder:
            yield builder
    finally:
        if prev is None:
            os.environ.pop("X2_STRIP_WORKER", None)
        else:
            os.environ["X2_STRIP_WORKER"] = prev


def schedule(layer, wanted, strip_pixels: int = STRIP_PIXELS):
    """Yield (strip_idx, (y_lo, y_hi), rect) covering all wanted tiles using full-field strip boundaries."""
    import v22_field

    y0, y1 = map(int, layer.rows())
    rects = [v[0] for v in layer.windows.values()]
    width = max(r[1] for r in rects) - min(r[0] for r in rects) + 2 * v22_field.HALO
    core = max(64, int(strip_pixels // width) // 2 * 2 - 2 * v22_field.HALO)
    for i, ((a, b), _) in enumerate(v22_field.strips(y1 - y0, core)):
        a, b = a + y0, b + y0
        if any(layer.windows[t][0][2] < b and layer.windows[t][0][3] > a for t in wanted):
            rect = layer.rect((max(0, a - v22_field.HALO), min(layer.dims[1], b + v22_field.HALO)))
            if rect is None:
                raise ValueError("missing strip footprint")
            yield i, (a, b), rect


def _manifest_hash(plan: dict) -> str:
    items = sorted(f"{k}:{','.join(sorted(chips))}" for k, (_, _, chips) in plan.items())
    return hashlib.sha1("\n".join(items).encode()).hexdigest()


def _make_x2_block_layer_class():
    import v21_grid
    import v22_blocks
    import v22_field
    import x2_three as x3

    class X2BlockLayer(v22_blocks.BlockLayer):
        def __init__(self, field_name: str, layer_name: str, rows_for_layer: list[dict], tiles: list[dict], centre, pad):
            self.field_name = field_name
            self.name = layer_name
            self.centre = centre
            self.size = DIMS_3[layer_name]
            self.dims = tuple(int(n) for n in np.array(self.size) + 2 * pad)
            self.target = v21_grid.grid(centre, self.dims)
            self.windows = {}
            for row in tiles:
                (ys, xs), origin = v21_grid.window(centre, self.dims, (row["ra"], row["dec"]), self.size)
                self.windows[row["tile"]] = tuple(int(v) for v in (xs.start, xs.stop, ys.start, ys.stop)), origin
            plan: dict[str, tuple[dict, dict, dict]] = {}
            for r in rows_for_layer:
                im = dict(mjd_obs=r["mjd"], ifilter=r["filter"], exposure=r["exptime"])
                _, _, chips = plan.setdefault(r["key"], (im, {}, {}))
                chips[r["ccd"]] = (x3.REPO / r["path"]).resolve(strict=True)
            self.plan = plan
            v22_field.check_inputs(self.plan)

            cache_key = {
                "field": field_name,
                "layer": layer_name,
                "dims": list(self.dims),
                "centre": [round(float(c), 8) for c in centre],
                "n_exps": len(self.plan),
                "manifest_sha1": _manifest_hash(self.plan),
            }
            cache_path = x3.OUT / field_name / f"strip_footprints_{layer_name}.json"
            loaded = False
            if cache_path.is_file():
                try:
                    doc = json.loads(cache_path.read_text())
                    if doc.get("key") == cache_key:
                        self.boxes = {
                            (k, c): tuple(v) for k, by_c in doc["boxes"].items() for c, v in by_c.items()
                        }
                        self.seeing = defaultdict(list, {k: list(v) for k, v in doc["seeing"].items()})
                        loaded = True
                except (KeyError, ValueError, TypeError):
                    loaded = False

            if not loaded:
                jobs = [(key, chip, path) for key, (_, _, chips) in self.plan.items() for chip, path in chips.items()]
                with ThreadPoolExecutor(8) as pool:
                    found = list(pool.map(lambda j: v22_field.footprint(j[2], self.target), jobs))
                self.boxes = {(key, chip): box for (key, chip, _), (box, _) in zip(jobs, found)}
                self.seeing = defaultdict(list)
                for (key, chip, _), (_, s) in zip(jobs, found):
                    if s is not None:
                        self.seeing[key].append(s)
                boxes_json: dict[str, dict[str, list[int]]] = {}
                for (k, c), box in self.boxes.items():
                    boxes_json.setdefault(k, {})[c] = [int(x) for x in box]
                cache_path.parent.mkdir(parents=True, exist_ok=True)
                cache_path.write_text(
                    json.dumps({"key": cache_key, "boxes": boxes_json, "seeing": dict(self.seeing)})
                )

            nights = defaultdict(set)
            for key, (im, _, _) in self.plan.items():
                if self.sharp(key):
                    nights[im["ifilter"][0]].add(int(np.floor(im["mjd_obs"] - 0.625)))
            self.band_nights = {band: len(n) for band, n in sorted(nights.items())}

        def stage(self, work: Path, rect, truth=None):
            import multiseason_search_v17 as night

            t5 = night.t5
            raw = work / "raw"
            raw.mkdir(parents=True)
            x0, x1, y0, y1 = rect
            plan = []
            for key, (im, mk, chips) in self.plan.items():
                want = []
                for chip, path in chips.items():
                    a, b, c, d = self.boxes[key, chip]
                    if a >= x1 or b <= x0 or c >= y1 or d <= y0:
                        continue
                    for src in (path, path.with_name(path.name.replace("_img.fits", "_dqm.fits"))):
                        (raw / src.name).symlink_to(src)
                    want.append([0, chip])
                if want:
                    plan.append([key, im, mk, sorted(want, key=lambda w: w[1])])
            usable = defaultdict(int)
            for key, im, _, _ in plan:
                if self.sharp(key):
                    usable[im["ifilter"][0]] += 1
            if not any(n >= 2 and self.band_nights.get(b, 0) >= 4 for b, n in usable.items()):
                return None, sum(len(r[3]) for r in plan)
            (raw / "plan.json").write_text(json.dumps(plan))
            (raw / "fwhm.json").write_text(json.dumps({k: self.seeing.get(k, []) for k, *_ in plan}))
            (raw / "band_nights.json").write_text(json.dumps(self.band_nights))
            if night._max_exps_per_band(raw / "plan.json") > 256:
                raise ValueError("v38 template depth (>256) exceeded")
            fakes = truth["fakes"] if truth else []
            keys = {r[0] for r in plan}
            (work / "truth.json").write_text(
                json.dumps(
                    dict(
                        meta=truth["meta"] if truth else {},
                        fakes=[{**f, "exposures": {k: v for k, v in f["exposures"].items() if k in keys}} for f in fakes],
                    )
                )
            )
            (work / "fakes_input.json").write_text(
                json.dumps(
                    [
                        {k: f[k] for k in ("e0", "n0", "ra0", "dec0", "inv_d", "ve", "vn", "mag")}
                        | {"ra": f["ra0"], "dec": f["dec0"]}
                        for f in fakes
                    ]
                )
            )
            cfg = t5.FieldConfig(self.field_name, *self.centre, t5.LO, t5.HI, raw)
            code = t5._stage_code(
                work,
                cfg,
                work / "truth.json",
                keep_dq7=False,
                d_min=night.D_MIN if self.name != "2016" else None,
            )
            origin, extent = v22_field.map_origin(self.dims, rect)
            with (code / "fields.py").open("a") as f:
                f.write(f"MAP_ORIGIN = {origin!r}\nMAP_EXTENT = {extent!r}\n")
            lo, hi = self.rows()
            trim = (
                min(v22_field.HALO, lo) if rect[2] == 0 else v22_field.HALO,
                min(v22_field.HALO, self.dims[1] - hi) if rect[3] == self.dims[1] else v22_field.HALO,
            )
            (work / "trim.json").write_text(json.dumps(trim))
            return code, sum(len(r[3]) for r in plan)

    return X2BlockLayer


def build_strip(layer, job, builder, root: Path, truth, seed: int, log: list[dict], reserve_bytes: int = RESERVE_BYTES) -> dict:
    import multiseason_search_v17 as night

    i, core, rect = job
    work = root / layer.name / f"strip_{i:02d}"
    start = clock()
    night.check_disk_reserve(reserve_bytes)
    code, count = layer.stage(work, rect, truth)
    path, mjd = None, np.zeros(0)
    if code is not None:
        n = len(truth["fakes"]) if truth else 0
        args = ["--seed", str(seed)] + (["--fakes-file", str(work / "fakes_input.json")] if n else ["--fakes", "0"])
        builder.build("v10", code, args, work / "process.log")
        path = work / f"seed_{seed}" / (f"nightly_fakes{n}.npz" if n else "nightly.npz")
        profile = json.loads(path.with_name("profile.json").read_text())
        if builder.fallbacks or profile["device"] != "metal" or profile.get("metal_restarted"):
            raise RuntimeError("Metal worker failed or restarted")
        with np.load(path) as z:
            mjd = z["mjd"]
        if len(mjd) == 1 and np.isnan(mjd[0]):
            path, mjd = None, np.zeros(0)
        elif not len(mjd) or not np.isfinite(mjd).all():
            raise ValueError("bad night times")
    elapsed = clock() - start
    nbytes = path.stat().st_size if path else 0
    log.append(
        dict(
            layer=layer.name,
            strip=i,
            core=list(core),
            rect=list(rect),
            ccds=count,
            nights=len(mjd),
            seconds=round(elapsed, 2),
            bytes=nbytes,
        )
    )
    print(
        f"  strip {layer.name:5s} #{i:02d} core={core} rect={rect} ccds={count:4d} "
        f"nights={len(mjd)} {elapsed:5.2f}s {nbytes / 1e6:6.1f} MB",
        flush=True,
    )
    return dict(core=core, rect=rect, path=path, mjd=mjd, work=work)


def drop_empty_nights(layer, meta: dict):
    """Keep only nights with at least one valid pixel in this tile's window.

    Strips span the whole field width, so v22_field.assemble hands every tile each night found anywhere in the
    strips it overlaps, as all-zero planes when that night misses the tile. Those planes count as anchor nights
    in covered_fraction (min(5, max(3, nights - 1)) valid nights), which zeroed the search area of f219-02 t-04+02
    (4 real anchor nights, 7 counted), and enter the night shuffles. The per-tile builder only has nights that
    touch the tile.
    """
    from decam_multi_season.v13_multiseason import SeasonLayer

    keep = np.flatnonzero((layer.phi > 0).reshape(len(layer.mjd), -1).any(axis=1))
    if len(keep) == len(layer.mjd):
        return layer, meta
    if not len(keep):
        raise ValueError(f"layer {layer.name}: no night has valid pixels in this tile")
    out = SeasonLayer(
        layer.name, layer.mjd[keep], layer.psi[keep], layer.phi[keep],
        layer.origin_e, layer.origin_n, layer.pix, np.asarray(layer.season_ids)[keep],
    )
    return out, dict(meta, nights=len(keep), empty_nights_dropped=len(layer.mjd) - len(keep))


def stream_layers(
    layers,
    wanted: list[str],
    builder,
    folder: Path,
    visit,
    truth=None,
    seed: int = 0,
    strip_pixels: int = STRIP_PIXELS,
    reserve_bytes: int = RESERVE_BYTES,
) -> dict:
    """Build strips lazily across all 3 layers, serving wanted tiles and evicting finished strips."""
    import v33_field

    order = sorted(wanted, key=lambda t: (layers[0].windows[t][0][3], t))
    jobs = [iter(schedule(layer, order, strip_pixels=strip_pixels)) for layer in layers]
    active: list[list[dict]] = [[] for _ in layers]
    logs: list[dict] = []
    stats: dict[str, dict] = {}
    peak = 0
    folder.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=folder) as tmp:
        for j, tile in enumerate(order):
            for layer, it, live in zip(layers, jobs, active, strict=True):
                end = layer.windows[tile][0][3]
                while not live or live[-1]["core"][1] < end:
                    live.append(build_strip(layer, next(it), builder, Path(tmp), truth, seed, logs, reserve_bytes))
            cur = sum(s["path"].stat().st_size for live in active for s in live if s["path"])
            peak = max(peak, cur)

            def load():
                return [
                    drop_empty_nights(*v33_field.assemble(layer, tile, live))
                    for layer, live in zip(layers, active, strict=True)
                ]

            start = clock()
            maps, meta = zip(*load())
            asm_s = clock() - start
            stat = visit(tile, maps, load)
            stats[tile] = dict(stat, assemble_s=round(asm_s, 3), layers=list(meta))
            del maps
            gc.collect()
            for layer, live in zip(layers, active, strict=True):
                first = min((layer.windows[t][0][2] for t in order[j + 1 :]), default=layer.dims[1])
                while live and live[0]["core"][1] <= first:
                    shutil.rmtree(live.pop(0)["work"])
    return dict(tiles=stats, strips=logs, peak_strip_bytes=peak)


def _split_layers(name: str):
    import x2_three as x3

    info = json.loads((x3.OUT / name / "layout.json").read_text())
    all_tiles = json.loads((x3.OUT / name / "tiles.json").read_text())
    rows = x3.inventory(name)
    lo, hi = info["lo"], info["hi"]
    by_layer: dict[str, list[dict]] = {"2016": [r for r in rows if lo <= r["mjd"] <= hi]}
    for r in rows:
        y = int(x3.season(r["mjd"]))
        if y != info["anchor_season"]:
            by_layer.setdefault({1: "15_17", 2: "14_18"}[abs(y - info["anchor_season"])], []).append(r)
    return info, all_tiles, rows, by_layer


def run_field(
    name: str,
    tiles: list[str] | None = None,
    *,
    output: Path | None = None,
    strip_pixels: int = STRIP_PIXELS,
    disable_early_stop_tiles: set[str] | None = None,
) -> dict:
    """Run a 3-layer blocked-strip search on Planet X2 field `name`, writing standard tile result.json files."""
    if os.environ.get("V10_DEVICE") != "metal":
        raise SystemExit("V10_DEVICE=metal required")
    import v21_compare
    import v21_grid
    import v33_field
    import x2_three as x3
    from decam_multi_season.detector import THREE

    output = output or (x3.OUT / name / "search")
    output.mkdir(parents=True, exist_ok=True)
    (output / "cutouts").mkdir(parents=True, exist_ok=True)

    info, all_tiles, _, by_layer = _split_layers(name)
    tiles_by_name = {r["tile"]: r for r in all_tiles}
    requested = list(tiles) if tiles else [r["tile"] for r in all_tiles]
    wanted = [t for t in requested if not (output / f"{name}_{t}" / "result.json").is_file()]
    if not wanted:
        print(f"strip: all {len(requested)} requested tiles already have result.json under {output}", flush=True)
        return dict(wall_s=0.0, tiles_run=0, peak_strip_bytes=0, strips=[])

    THREE.library()  # fail before building maps, not after
    centre, pad = v21_grid.layout([(r["ra"], r["dec"]) for r in all_tiles])
    X2BlockLayer = _make_x2_block_layer_class()
    t_start = clock()
    with x3.ported(name) as ns, block_builder() as builder:
        t_setup = clock()
        layers = [X2BlockLayer(name, k, by_layer[k], all_tiles, centre, pad) for k in LAYER_ORDER]
        setup_s = clock() - t_setup
        print(f"strip setup ({name}): {setup_s:.2f}s | CCDs={[len(x.boxes) for x in layers]} | wanted={len(wanted)}", flush=True)

        def visit(tile, maps, load):
            row = tiles_by_name[tile]
            local = (row["ra"], row["dec"])
            tile_dir = output / f"{name}_{tile}"
            tile_dir.mkdir(parents=True, exist_ok=True)
            ns.use(row, folder=str(tile_dir))
            t0 = clock()
            cfg = ns.CFG
            masked, mask_stats = ns.mask_static_residuals(
                list(maps),
                z_thr=cfg.static_z_thr,
                dilate_px=cfg.static_dilate_px,
                var_slack=cfg.static_var_slack,
                in_place=True,
            )
            orders = x3.burst_perms(masked)
            stop = ns.can_stop
            if disable_early_stop_tiles and tile in disable_early_stop_tiles:
                ns.can_stop = lambda *a: None
            try:
                with v21_compare.parallax(local, centre):
                    cands, thr, cinfo = ns.fast_search(row, masked, orders, THREE)
                    mjd = np.concatenate([L.mjd for L in masked])
                    passed = ns.merge([c for c in cands if thr is not None and c["score"] > thr], mjd)
                    if passed:
                        clean = [p[0] for p in load()]
                        passed = [
                            ns.look(c, clean, output / "cutouts" / f"{name}_{tile}_{i}.png")
                            for i, c in enumerate(passed)
                        ]
            finally:
                ns.can_stop = stop
            found = v33_field.localize(passed, local, centre)
            elapsed = clock() - t0
            res = dict(
                row,
                cutoff=None if thr is None else round(thr, 3),
                mask_stats=mask_stats,
                **cinfo,
                best=round(max((c["score"] for c in cands), default=0.0), 3),
                found=found,
                seconds=round(elapsed, 1),
            )
            out_path = tile_dir / "result.json"
            part = out_path.with_suffix(".part")
            part.write_text(json.dumps(res, indent=1) + "\n")
            part.replace(out_path)
            cut_s = f"{thr:.2f}" if thr is not None else "None"
            print(
                f"  tile {tile} cov={cinfo['covered']:.3f} cut={cut_s} ctrl={cinfo['controls_run']} "
                f"found={len(found)} {elapsed:.1f}s amf={mask_stats.get('anchor_masked_frac', 0):.3f}",
                flush=True,
            )
            return dict(
                covered=cinfo["covered"],
                cutoff=thr,
                controls_run=cinfo["controls_run"],
                above=len(found),
                mask_stats=mask_stats,
                seconds=round(elapsed, 1),
            )

        res = stream_layers(layers, wanted, builder, output, visit, strip_pixels=strip_pixels)

    wall_s = clock() - t_start
    return dict(
        field=name,
        strip_pixels=strip_pixels,
        setup_s=round(setup_s, 2),
        wall_s=round(wall_s, 2),
        tiles_run=len(wanted),
        peak_strip_bytes=res["peak_strip_bytes"],
        strips=res["strips"],
        tiles=res["tiles"],
    )


if __name__ == "__main__":
    if os.environ.get("X2_STRIP_WORKER") == "1":
        serve_worker()
    elif len(sys.argv) >= 2:
        run_field(sys.argv[1], sys.argv[2:] or None)
    else:
        raise SystemExit(__doc__)
