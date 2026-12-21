"""Field-wide strip map builder, benchmarked on every retired C2 tile. Exploratory, local maps only.

Each layer gets one tangent plane at the field centre. It is built in row
strips by the v20 worker. Each strip lists only the CCDs that reach it, plus a
halo of rows for the smoothing kernels. Exposure seeing is fixed for the whole
field. Each tile's window, as in v21_grid.window, is then cut from the strip
cores. Finished strips are deleted once every tile that needs them is served.

Per-strip statistics remain local: exposure noise, star threshold, night
normalization, night timestamps and the four-night band rule. Tiles that span
strips therefore join maps normalized separately.

    V10_DEVICE=metal .venv/bin/python -B scripts/decam_multi_season/v22_field.py [--compare TILE ...]
"""
from __future__ import annotations

import argparse
from collections import defaultdict
from contextlib import nullcontext
import gc
import json
import os
from pathlib import Path
import shutil
from tempfile import TemporaryDirectory
import time

import numpy as np

from v21_grid import DIMS, PIX, grid, layout, window

HALO = 32  # rows and columns: homogenization radius 16, star mask 6, matched filter 8, rounded up
WIDE_DROP = "c4d_151105_021918"  # damaged 2015 exposure, excluded as in the C2 night run
EDGE = np.linspace(0, 1, 33)


def strips(rows, size, halo=HALO):
    """Core row ranges of at most size rows, and their halo-padded build ranges within [0, rows)."""
    out = []
    for start in range(0, rows, size):
        stop = min(rows, start + size)
        out.append(((start, stop), (max(0, start - halo), min(rows, stop + halo))))
    return out


def map_origin(dims, rect):
    """MAP_ORIGIN and MAP_EXTENT (arcsec) placing rect = (x0, x1, y0, y1) of the field grid in s2_process."""
    (nx, ny), (x0, x1, y0, y1) = map(int, dims), map(int, rect)
    w, h = x1 - x0, y1 - y0
    east = (nx / 2 - x0 - w / 2) * PIX
    north = (h / 2 - ny / 2 + y0) * PIX
    return (float(east), float(north)), (float(w * PIX / 2), float(h * PIX / 2))


def strip_grid(centre, dims, rect):
    """The grid s2_process builds from map_origin, for checks."""
    (east, north), (ext_e, ext_n) = map_origin(dims, rect)
    nx, ny = int(2 * ext_e / PIX), int(2 * ext_n / PIX)
    w = grid(centre, (nx, ny))
    w.wcs.crpix = [nx / 2 + 0.5 + east / PIX, ny / 2 + 0.5 - north / PIX]
    return w


def headers(path):
    """Primary and image header of a Rice-compressed CCD, without opening the table HDU."""
    from astropy.io import fits

    with open(path, "rb") as f:
        primary = fits.Header.fromfile(f)
        image = fits.Header.fromfile(f)
    if image.get("ZIMAGE"):
        for name in ("NAXIS", "NAXIS1", "NAXIS2"):
            image[name] = image["Z" + name]
    return primary, image


def footprint(path, target):
    """Bounding box (x0, x1, y0, y1) of a CCD on the field grid with s2_process's 16-pixel margin, and its seeing."""
    import warnings

    from astropy.wcs import WCS

    ph, h = headers(path)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        w = WCS(h)
    ny, nx = h["NAXIS2"], h["NAXIS1"]
    zero, one = np.zeros_like(EDGE), np.ones_like(EDGE)
    u = np.concatenate((EDGE, EDGE, zero, one)) * nx
    v = np.concatenate((zero, one, EDGE, EDGE)) * ny
    x, y = target.all_world2pix(*w.all_pix2world(u, v, 0), 0)
    seeing = h["FWHM"] * 0.263 if (ph.get("MAGZERO") or h.get("MAGZERO")) is not None and h.get("FWHM") else None
    return (int(x.min()) - 16, int(x.max()) + 17, int(y.min()) - 16, int(y.max()) + 17), seeing


def union(layer, tiles):
    """Every exposure and CCD of the layer, as {key: (meta, mask_meta, {chip: image path})}."""
    from v19_bench_maps import night

    out = {}
    if layer == "2016":
        for row in tiles:
            raw = night.home("c2") / row["tile"] / "raw"
            for key, im, mk, chips in json.loads((raw / "plan.json").read_text()):
                a, b, merged = out.setdefault(key, (im, mk, {}))
                if (a, b) != (im, mk):
                    raise ValueError(f"inconsistent exposure {key}")
                for _, chip in chips:
                    merged.setdefault(chip, (raw / f"{key}_{chip}_img.fits").resolve(strict=True))
        return out
    (name, plan, raw), = night.C2
    if name != layer:
        raise ValueError(layer)
    raw = night.DATA / raw
    for key, im, mk, _ in json.loads((night.DATA / plan).read_text())["plan"]:
        chips = {p.name.split("_")[3]: p.resolve(strict=True) for p in sorted(raw.glob(f"{key}_*_img.fits"))}
        if key == WIDE_DROP:
            if chips:
                raise ValueError("C2 exposure set changed")
            continue
        out[key] = (im, mk, chips)
    return out


def check_inputs(plan):
    for _, _, chips in plan.values():
        for path in chips.values():
            mask = path.with_name(path.name.replace("_img.fits", "_dqm.fits"))
            for p in (path, mask):
                if not p.is_file() or not p.stat().st_size:
                    raise FileNotFoundError(p)


class Layer:
    """Geometry, CCD footprints and tile windows of one layer on the field grid."""

    def __init__(self, name, tiles, centre, pad):
        from concurrent.futures import ThreadPoolExecutor

        self.name, self.centre = name, centre
        self.size = DIMS[name]
        self.dims = tuple(int(n) for n in np.array(self.size) + 2 * pad)
        self.target = grid(centre, self.dims)
        self.windows = {}
        for row in tiles:
            (ys, xs), origin = window(centre, self.dims, (row["ra"], row["dec"]), self.size)
            self.windows[row["tile"]] = tuple(int(v) for v in (xs.start, xs.stop, ys.start, ys.stop)), origin
        self.plan = union(name, tiles)
        check_inputs(self.plan)
        jobs = [(key, chip, path) for key, (_, _, chips) in self.plan.items() for chip, path in chips.items()]
        with ThreadPoolExecutor(8) as pool:
            found = list(pool.map(lambda j: footprint(j[2], self.target), jobs))
        self.boxes = {(key, chip): box for (key, chip, _), (box, _) in zip(jobs, found)}
        self.seeing = defaultdict(list)
        for (key, chip, _), (_, s) in zip(jobs, found):
            if s is not None:
                self.seeing[key].append(s)
        nights = defaultdict(set)
        for key, (im, _, _) in self.plan.items():
            if self.sharp(key):
                nights[im["ifilter"][0]].add(int(np.floor(im["mjd_obs"] - 0.625)))
        self.band_nights = {band: len(n) for band, n in sorted(nights.items())}

    def sharp(self, key):
        """The script's seeing cut on the field-wide value (TARGET_FWHM 1.6 arcsec)."""
        seen = self.seeing.get(key)
        return bool(seen) and float(np.median(seen)) <= 1.6

    def rows(self):
        y0 = min(r[2] for r, _ in self.windows.values())
        y1 = max(r[3] for r, _ in self.windows.values())
        return y0, y1

    def rect(self, build):
        """Strip rectangle: rows of the build range, columns of every tile window it meets plus a halo."""
        b0, b1 = build
        xs = [(r[0], r[1]) for r, _ in self.windows.values() if r[2] < b1 and r[3] > b0]
        if not xs:
            return None
        x0 = max(0, int(min(a for a, _ in xs)) - HALO)
        x1 = min(self.dims[0], int(max(b for _, b in xs)) + HALO)
        return x0, x1, int(b0), int(b1)

    def stage(self, work, rect, truth=None):
        """Raw links, plan, field seeing and staged code for one strip. Returns (code, CCD count).

        truth (draw_population output, possibly several tiles merged) is injected into the raw CCDs. Every strip
        gets every fake, so a CCD decoded for two strips receives the same fakes and the same noise.
        """
        from v19_bench_maps import night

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
        # The script keeps a band with four nights in the field and two exposures here. Without one, it is empty.
        usable = defaultdict(int)
        for key, im, _, _ in plan:
            if self.sharp(key):
                usable[im["ifilter"][0]] += 1
        if not any(n >= 2 and self.band_nights.get(b, 0) >= 4 for b, n in usable.items()):
            return None, sum(len(r[3]) for r in plan)
        (raw / "plan.json").write_text(json.dumps(plan))
        (raw / "fwhm.json").write_text(json.dumps({k: self.seeing.get(k, []) for k, *_ in plan}))
        (raw / "band_nights.json").write_text(json.dumps(self.band_nights))
        if night._max_exps_per_band(raw / "plan.json") > 32:
            raise ValueError("V16 template depth exceeded")
        fakes = truth["fakes"] if truth else []
        keys = {r[0] for r in plan}
        (work / "truth.json").write_text(json.dumps(dict(meta=truth["meta"] if truth else {}, fakes=[
            {**f, "exposures": {k: v for k, v in f["exposures"].items() if k in keys}} for f in fakes])))
        # The same fields as tile5.stage hands to s2_process through --fakes-file.
        (work / "fakes_input.json").write_text(json.dumps([
            {k: f[k] for k in ("e0", "n0", "ra0", "dec0", "inv_d", "ve", "vn", "mag")} | {"ra": f["ra0"], "dec": f["dec0"]}
            for f in fakes]))
        cfg = t5.FieldConfig("c2", *self.centre, t5.LO, t5.HI, raw)
        code = t5._stage_code(work, cfg, work / "truth.json", keep_dq7=False,
                              d_min=night.D_MIN if self.name != "2016" else None)
        origin, extent = map_origin(self.dims, rect)
        with (code / "fields.py").open("a") as f:
            f.write(f"MAP_ORIGIN = {origin!r}\nMAP_EXTENT = {extent!r}\n")
        return code, sum(len(r[3]) for r in plan)


def night_ids(mjd):
    return np.floor(np.asarray(mjd) - 0.625).astype(int)


def assemble(tile, layer, built):
    """One tile window from the strip cores that cover it: (mjd, psi, phi, stats)."""
    from v17_maps import read_npz
    from v21_compare import read_window

    (x0, x1, y0, y1), origin = layer.windows[tile]
    parts = [s for s in built if s["core"][0] < y1 and s["core"][1] > y0]
    empty = sum(min(y1, s["core"][1]) - max(y0, s["core"][0]) for s in parts if s["path"] is None)
    nights = {}
    for s in parts:
        for i, (n, t) in enumerate(zip(night_ids(s["mjd"]), s["mjd"])):
            nights.setdefault(int(n), []).append((s, i, float(t)))
    order = sorted(nights)
    h, w = y1 - y0, x1 - x0
    psi = np.zeros((len(order), h, w), np.float32)
    phi = np.zeros((len(order), h, w), np.float32)
    weights = defaultdict(float)
    for s in parts:
        a, b = max(y0, s["core"][0]), min(y1, s["core"][1])
        sx0, _, sy0, _ = s["rect"]
        if x0 < s["rect"][0] or x1 > s["rect"][1]:
            raise ValueError(f"strip columns do not cover {tile}")
        if s["path"] is None:
            continue
        arrays = read_npz(s["path"], mmap=True)
        sl = slice(a - sy0, b - sy0), slice(x0 - sx0, x1 - sx0)
        index = {int(n): i for i, n in enumerate(night_ids(s["mjd"]))}
        for name, out in (("psi", psi), ("phi", phi)):
            cube = read_window(arrays[name], sl)
            for j, n in enumerate(order):
                if n in index:
                    out[j, a - y0:b - y0] = cube[index[n]]
            del cube
        for n in index:
            weights[n, id(s)] += b - a
        del arrays
    mjd, spread = [], 0.0
    for n in order:
        times = [(t, weights[n, id(s)]) for s, _, t in nights[n]]
        mjd.append(sum(t * k for t, k in times) / sum(k for _, k in times))
        spread = max(spread, max(t for t, _ in times) - min(t for t, _ in times))
    stats = dict(nights=len(order), strips=len(parts), empty_rows=int(empty), mjd_spread_hours=spread * 24,
                 covered=float(np.mean(phi > 0)), origin=[float(v) for v in origin])
    return np.array(mjd), psi, phi, stats


def serve(layer, pending, built, tiles, done, on_tile):
    """Assemble every pending tile whose rows end before done, hand it to on_tile, then drop strips no tile
    still needs."""
    for tile, ((_, _, ty0, ty1), _) in list(pending.items()):
        if ty1 > done:
            continue
        t = time.perf_counter()
        mjd_t, psi, phi, info = assemble(tile, layer, built)
        info["assemble_s"] = time.perf_counter() - t
        if on_tile:
            on_tile(tile, layer, mjd_t, psi, phi, info)
        tiles[tile] = info
        del pending[tile], psi, phi
        gc.collect()
    needed = min((r[2] for r, _ in pending.values()), default=layer.dims[1])
    for s in [s for s in built if s["core"][1] <= needed]:
        if s["path"]:
            shutil.rmtree(s["path"].parent.parent)
        built.remove(s)


def build_layer(layer, folder, builder, strip_pixels, on_tile=None, wanted=None, truth=None, seed=0):
    """Build the strips of one layer, serving and dropping tiles as soon as their rows are complete.

    wanted limits the tiles served, and skips strips that none of them needs. The strip geometry still comes
    from every tile, so a wanted tile's maps do not depend on which others are wanted.
    """
    from v19_bench_maps import night

    y0, y1 = layer.rows()
    width = max(r[1] for r, _ in layer.windows.values()) - min(r[0] for r, _ in layer.windows.values()) + 2 * HALO
    core = max(64, int(strip_pixels // width) // 2 * 2 - 2 * HALO)
    y0, y1 = int(y0), int(y1)
    plan = [((a + y0, b + y0), (max(0, a + y0 - HALO), min(layer.dims[1], b + y0 + HALO)))
            for (a, b), _ in strips(y1 - y0, core)]
    pending = {k: v for k, v in layer.windows.items() if wanted is None or k in wanted}
    built, stats, tiles = [], [], {}
    peak = 0
    for i, (core_rows, build_rows) in enumerate(plan):
        rect = layer.rect(build_rows)
        if rect is None or not any(r[2] < core_rows[1] and r[3] > core_rows[0] for r, _ in pending.values()):
            continue
        work = folder / layer.name / f"strip_{i:02d}"
        t = time.perf_counter()
        code, ccds = layer.stage(work, rect, truth)
        staged = time.perf_counter() - t
        if code is None:
            shutil.rmtree(work)
            built.append(dict(core=core_rows, rect=rect, path=None, mjd=np.zeros(0)))
            stats.append(dict(strip=i, rect=list(rect), core=list(core_rows), ccds=ccds, nights=0, empty=True,
                              stage_s=staged, build_s=0.0))
            print(layer.name, stats[-1], flush=True)
            serve(layer, pending, built, tiles, core_rows[1], on_tile)
            continue
        night.check_disk_reserve(26_000_000_000)
        n_fakes = len(truth["fakes"]) if truth else 0
        args = ["--seed", str(seed)] + (["--fakes-file", str(work / "fakes_input.json")] if n_fakes else ["--fakes", "0"])
        seconds = builder.build("v16", code, args, work / "process.log")
        if builder.fallbacks:
            raise RuntimeError("Metal worker restarted; stopping")
        path = work / f"seed_{seed}" / (f"nightly_fakes{n_fakes}.npz" if n_fakes else "nightly.npz")
        profile = json.loads(path.with_name("profile.json").read_text())
        with np.load(path) as z:
            mjd = z["mjd"]
        if np.isnan(mjd).any():
            if len(mjd) != 1:
                raise ValueError("unexpected blank night")
            path.unlink()
            path, mjd = None, np.zeros(0)
        built.append(dict(core=core_rows, rect=rect, path=path, mjd=mjd))
        shutil.rmtree(work / "raw")
        shutil.rmtree(work / "code")
        if path is None:
            shutil.rmtree(work)
        disk = sum(s["path"].stat().st_size for s in built if s["path"])
        peak = max(peak, disk)
        calls = profile["calls"]
        stats.append(dict(strip=i, rect=list(rect), core=list(core_rows), ccds=ccds, nights=len(mjd),
                          stage_s=staged, build_s=seconds, worker_wall_s=profile["wall"],
                          decode_full=calls.get("decode_full", 0), decode_window=calls.get("decode_window", 0),
                          placed=calls.get("place", 0), exposures=calls.get("homogenize", 0),
                          pixels=int((rect[1] - rect[0]) * (rect[3] - rect[2])), empty=path is None,
                          strip_bytes=path.stat().st_size if path else 0))
        print(layer.name, stats[-1], flush=True)
        serve(layer, pending, built, tiles, core_rows[1], on_tile)
    if pending:
        raise RuntimeError(f"tiles not served: {sorted(pending)}")
    for s in built:
        if s["path"]:
            shutil.rmtree(s["path"].parent.parent)
    return dict(strips=stats, tiles=tiles, peak_strip_bytes=peak, core_rows=core,
                dims=list(layer.dims), rows=[int(y0), int(y1)])


def independent(rows, folder, builder):
    """Reference v20 maps of chosen tiles, built one tile at a time as in the night run."""
    from v19_bench_maps import night

    out = {}
    for row in rows:
        night.t5._CENTRES.clear()
        night.use(row, folder=str(folder / row["tile"]))
        t = time.perf_counter()
        paths = night._build_round(0, {"meta": {}, "fakes": []}, night.t5.T.others, builder)
        if builder.fallbacks:
            raise RuntimeError("Metal worker restarted; stopping")
        out[row["tile"]] = dict(paths={k: str(v) for k, v in paths.items()}, seconds=time.perf_counter() - t)
        print("independent", row["tile"], round(out[row["tile"]]["seconds"], 2), flush=True)
    return out


def compare_tile(ref_path, shared_path, layer, local, centre):
    """Signal-to-noise at the same sky positions, as v21_compare.inspect_maps, on an assembled window."""
    from scipy.ndimage import map_coordinates

    from v17_maps import read_npz

    a, b = read_npz(ref_path), np.load(shared_path)
    w, h = DIMS[layer.name]
    (x0, _, y0, _), _ = layer.windows[local[2]]
    ids_a, ids_b = night_ids(a["mjd"]), night_ids(b["mjd"])
    y, x = np.mgrid[12:h - 12:19, 12:w - 12:19].reshape(2, -1)
    sky = grid(local[:2], (w, h)).all_pix2world(x, y, 0)
    bx, by = layer.target.all_world2pix(*sky, 0)
    bx, by = bx - x0, by - y0
    u, v, mismatch, dt = [], [], 0, []
    for i, n in enumerate(ids_a):
        hit = np.flatnonzero(ids_b == n)
        if not len(hit):
            continue
        j = hit[0]
        dt.append(abs(a["mjd"][i] - b["mjd"][j]) * 24)
        p, q = a["psi"][i, y, x], a["phi"][i, y, x]
        r, s = [map_coordinates(z[j], [by, bx], order=1, prefilter=False) for z in (b["psi"], b["phi"])]
        mismatch += np.count_nonzero((q > 0) != (s > 0))
        good = (q > 0) & (s > 0)
        u.append(p[good] / np.sqrt(q[good]))
        v.append(r[good] / np.sqrt(s[good]))
    u, v = np.concatenate(u), np.concatenate(v)
    return dict(nights_ref=len(ids_a), nights_shared=len(ids_b), nights_common=len(dt),
                max_mjd_offset_hours=float(max(dt)), n=len(u), snr_correlation=float(np.corrcoef(u, v)[0, 1]),
                abs_delta_snr_p50_p95=np.percentile(abs(u - v), [50, 95]).tolist(),
                support_disagreement=mismatch / (len(x) * len(dt)))


def baseline():
    """Build walls and decodes of the C2 night run (kept v17_fast worker), from its saved profiles."""
    from v19_bench_maps import night

    root = night.HOME.with_name("multiseason_v17_fast")
    out = defaultdict(lambda: dict(wall_s=0.0, decodes=0, tiles=0))
    for path in root.glob("c2_t*/round_0/*/seed_0/profile.json"):
        p = json.loads(path.read_text())
        b = out[path.parts[-3]]
        b["wall_s"] += p["wall"]
        b["decodes"] += p["calls"].get("decode_full", 0) + p["calls"].get("decode_window", 0)
        b["tiles"] += 1
    return dict(out)


def main():
    from v19_bench_maps import night
    from v22_builder import Builder

    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--strip-pixels", type=float, default=19e6, help="pixels per strip including halo")
    ap.add_argument("--compare", nargs="*", default=[], help="tiles to rebuild independently and compare")
    ap.add_argument("--layers", nargs="*", default=list(DIMS))
    ap.add_argument("--tiles", nargs="*", help="serve only these tiles and build only the strips they need")
    ap.add_argument("--keep", type=Path, help="new folder that keeps the compared tile maps instead of a temporary one")
    a = ap.parse_args()
    if os.environ.get("V10_DEVICE") != "metal":
        raise SystemExit("V10_DEVICE=metal required")
    import dev_tiles
    retired = dev_tiles.load()
    tiles = [r for r in json.loads((night.HOME / "tiles.json").read_text()) if r["field"] == "c2"]
    if len(tiles) != 118 or any(f"c2_{r['tile']}" not in retired or r["seasons"] != 3 for r in tiles):
        raise ValueError("expected the 118 retired three-season C2 tiles")
    out = night.HOME.parent / "bench" / "v22_field"
    out.mkdir(parents=True, exist_ok=True)
    report = out / time.strftime("c2_%Y%m%d_%H%M%S.json")
    night.check_disk_reserve(36_000_000_000)
    result = dict(baseline=baseline(), args=vars(a), layers={})
    # The tile folders hold links into these. The cache does not manage v4/c2/short/raw, so it cannot evict it.
    sources = [str(night.DATA / "common/field_runs/c2/raw"), str(night.DATA / night.C2[0][2])]
    cache = night.Cache()
    if any(not (cache.root / f).is_file() for f in cache.files(sources, known=True)):
        raise FileNotFoundError("local images required")
    centre, pad = layout([(r["ra"], r["dec"]) for r in tiles])
    result["centre"] = centre
    if a.keep:
        a.keep.mkdir(parents=True)  # fails if it exists, so earlier maps are never mixed in
    with (nullcontext(str(a.keep)) if a.keep else TemporaryDirectory(dir=out)) as tmp, night.images(*sources):
        folder = Path(tmp).resolve()
        saved = folder / "tiles"
        saved.mkdir()
        start = time.perf_counter()
        layers = {}

        def keep_compared(tile, layer, mjd, psi, phi, info):
            if tile in a.compare:
                np.savez(saved / f"{tile}_{layer.name}.npz", mjd=mjd, psi=psi, phi=phi, origin=np.array(info["origin"]))

        with Builder(keep=True) as builder:
            for name in a.layers:
                t = time.perf_counter()
                layers[name] = Layer(name, tiles, centre, pad)
                setup = time.perf_counter() - t
                print(name, "setup", round(setup, 2), "s,", len(layers[name].boxes), "CCDs, grid", layers[name].dims,
                      flush=True)
                t = time.perf_counter()
                r = build_layer(layers[name], folder, builder, a.strip_pixels, keep_compared,
                                wanted=set(a.tiles) if a.tiles else None)
                r.update(setup_s=setup, wall_s=time.perf_counter() - t, ccds=len(layers[name].boxes))
                result["layers"][name] = r
                report.write_text(json.dumps(result, indent=2, default=lambda v: v.item() if hasattr(v, "item") else str(v)))
        result["field_wall_s"] = time.perf_counter() - start
        print("field wall", round(result["field_wall_s"], 1), flush=True)
        if a.compare:
            rows = [r for r in tiles if r["tile"] in a.compare]
            from v20_builder import Builder as Reference

            with Reference(keep=True) as builder:
                ref = independent(rows, folder / "independent", builder)
            result["independent"] = {k: v["seconds"] for k, v in ref.items()}
            result["compare"] = {}
            for row in rows:
                for name, layer in layers.items():
                    c = compare_tile(ref[row["tile"]]["paths"][name], saved / f"{row['tile']}_{name}.npz", layer,
                                     (row["ra"], row["dec"], row["tile"]), centre)
                    result["compare"][f"{row['tile']}/{name}"] = c
                    print(row["tile"], name, c, flush=True)
        report.write_text(json.dumps(result, indent=2, default=lambda v: v.item() if hasattr(v, "item") else str(v)))
    print("Saved", report)


if __name__ == "__main__":
    main()
