"""Build one layer of a whole field in row strips, and cut tile windows out of them.

Each strip lists only the CCDs that reach it, plus a halo of rows for the smoothing kernels. Exposure seeing and the
four-night band rule are fixed for the whole field. Exposure noise, star thresholds and night times stay per strip.
Strips are stored as (block, row, column) planes, so a tile reads only the blocks it needs.

Run as a program, this is the map worker of des_strips.engine().
"""
from __future__ import annotations

from collections import defaultdict
from concurrent.futures import ThreadPoolExecutor
import hashlib
import inspect
import json
import os
from pathlib import Path
import sys

import numpy as np

sys.path.insert(0, str(next(p for p in Path(__file__).resolve().parents if p.name == "scripts")))
import codepaths; codepaths.add()  # noqa: E401,E402

from sky_grid import DIMS, PIX, grid, window

HALO = 32  # rows and columns: homogenization radius 16, star mask 6, matched filter 8, rounded up
EDGE = np.linspace(0, 1, 33)
BLOCK = 512
DATA = Path(__file__).resolve().parents[3] / "data"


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


def header_zero_point(path):
    primary, image = headers(path)
    return primary.get("MAGZERO") or image.get("MAGZERO")


def footprint(path, target):
    """Bounding box (x0, x1, y0, y1) of a CCD on the field grid with s2_process's 16-pixel margin, and its seeing."""
    import warnings

    from astropy.wcs import WCS

    _, h = headers(path)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        w = WCS(h)
    ny, nx = h["NAXIS2"], h["NAXIS1"]
    zero, one = np.zeros_like(EDGE), np.ones_like(EDGE)
    u = np.concatenate((EDGE, EDGE, zero, one)) * nx
    v = np.concatenate((zero, one, EDGE, EDGE)) * ny
    x, y = target.all_world2pix(*w.all_pix2world(u, v, 0), 0)
    seeing = h["FWHM"] * 0.263 if h.get("FWHM") else None
    return (int(x.min()) - 16, int(x.max()) + 17, int(y.min()) - 16, int(y.max()) + 17), seeing


def footprints(paths, target, dims):
    """footprint() of many CCDs. Those of project images are kept on disk: 3,720 took 18 s at every start.

    A file that changed, another grid or an edit to footprint() is measured again.
    """
    grid_key = repr((target.to_header_string(relax=True), tuple(dims), inspect.getsource(footprint), inspect.getsource(headers)))
    store = DATA / "common/footprints" / f"{hashlib.sha256(grid_key.encode()).hexdigest()[:16]}.json"
    known = json.loads(store.read_text()) if store.is_file() else {}

    def identity(path):
        real = path.resolve()
        stat = real.stat()
        return str(real), [stat.st_size, stat.st_mtime_ns]

    ids = [identity(p) for p in paths]
    todo = [i for i, (name, stamp) in enumerate(ids) if known.get(name, [None])[0] != stamp]
    with ThreadPoolExecutor(8) as pool:
        measured = dict(zip(todo, pool.map(lambda i: footprint(paths[i], target), todo)))
    out = [measured[i] if i in measured else (tuple(known[name][1]), known[name][2]) for i, (name, _) in enumerate(ids)]
    new = {ids[i][0]: [ids[i][1], *measured[i]] for i in todo if Path(ids[i][0]).is_relative_to(DATA)}
    if new:
        store.parent.mkdir(parents=True, exist_ok=True)
        part = store.with_suffix(f".{os.getpid()}.part")
        part.write_text(json.dumps(known | new))
        part.replace(store)
    return out


def check_inputs(plan):
    for _, _, chips in plan.values():
        for path in chips.values():
            mask = path.with_name(path.name.replace("_img.fits", "_dqm.fits"))
            for p in (path, mask):
                if not p.is_file() or not p.stat().st_size:
                    raise FileNotFoundError(p)


def night_ids(mjd):
    return np.floor(np.asarray(mjd) - 0.625).astype(int)


class Layer:
    """Geometry, CCD footprints and tile windows of one layer on the field grid.

    plan: {exposure key: (metadata, mask metadata, {chip: image path})}.
    stored: number type of the strips on disk. float16 halves them, for readers that go through strip_tiles.
    season: fake_tiles.Field with the dates of the anchor season, whose middle is the epoch of the maps. None: DES 2016.
    """

    def __init__(self, name, tiles, centre, pad, plan, *, size=None, stored="float32", season=None):
        from fake_tiles import DES

        self.name, self.centre, self.stored, self.season = name, centre, stored, season or DES
        self.size = DIMS[name] if size is None else size
        self.dims = tuple(int(n) for n in np.array(self.size) + 2 * pad)
        self.target = grid(centre, self.dims)
        self.windows = {}
        for row in tiles:
            (ys, xs), origin = window(centre, self.dims, (row["ra"], row["dec"]), self.size)
            self.windows[row["tile"]] = tuple(int(v) for v in (xs.start, xs.stop, ys.start, ys.stop)), origin
        self.plan = plan
        check_inputs(self.plan)
        jobs = [(key, chip, path) for key, (_, _, chips) in self.plan.items() for chip, path in chips.items()]
        found = footprints([path for _, _, path in jobs], self.target, self.dims)
        self.boxes = {(key, chip): box for (key, chip, _), (box, _) in zip(jobs, found)}
        self.unused = sum(s is None for _, s in found)
        if self.unused:
            print(f"WARNING: {name}: {self.unused} of {len(found)} CCDs have no seeing, so the maps leave them out", flush=True)
        self.seeing = defaultdict(list)
        for (key, chip, _), (_, s) in zip(jobs, found):
            if s is not None:
                self.seeing[key].append(s)
        nights = defaultdict(set)
        for key, (im, _, _) in self.plan.items():
            if self.sharp(key):
                nights[im["ifilter"][0]].add(int(np.floor(im["mjd_obs"] - 0.625)))
        self.band_nights = {band: len(n) for band, n in sorted(nights.items())}
        self.zero_points = self.season.zero_points(name, {
            key: (im["ifilter"][0], list(chips.values())) for key, (im, _, chips) in self.plan.items() if self.sharp(key)})

    def season_ids(self, mjd):
        return self.season.season_ids(mjd)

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
        import search_tile as night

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
        # The same fields as fake_tiles.stage hands to s2_process through --fakes-file.
        (work / "fakes_input.json").write_text(json.dumps([
            {k: f[k] for k in ("e0", "n0", "ra0", "dec0", "inv_d", "ve", "vn", "mag")} | {"ra": f["ra0"], "dec": f["dec0"]}
            for f in fakes]))
        cfg = t5.FieldConfig("c2", *self.centre, self.season.lo, self.season.hi, raw)
        code = t5._stage_code(work, cfg, work / "truth.json", keep_dq7=False,
                              d_min=night.D_MIN if self.name != "2016" else None, zero_points=self.zero_points)
        origin, extent = map_origin(self.dims, rect)
        with (code / "fields.py").open("a") as f:
            f.write(f"MAP_ORIGIN = {origin!r}\nMAP_EXTENT = {extent!r}\n")
        # Outer strips can have a clipped halo on either side of the grid.
        lo, hi = self.rows()
        trim = min(HALO, lo) if rect[2] == 0 else HALO, (
            min(HALO, self.dims[1] - hi) if rect[3] == self.dims[1] else HALO)
        (work / "trim.json").write_text(json.dumps(trim))
        (work / "stored.json").write_text(json.dumps(self.stored))
        return code, sum(len(r[3]) for r in plan)


class Planes:
    """Adapt the v20 streaming writer without stacking nights in memory."""

    def __init__(self, images, trim=(0, 0), dtype=None):
        self.images = images
        self.dtype = dtype
        self.trim = trim

    def __len__(self):
        return len(self.images)

    def __getitem__(self, index):
        image = self.images[index]
        before, after = self.trim
        image = image[before:len(image)-after]
        h, w = image.shape
        out = np.empty(((w + BLOCK - 1) // BLOCK, h, BLOCK), dtype=self.dtype or image.dtype)
        full, rest = divmod(w, BLOCK)
        out[:full] = image[:, :full * BLOCK].reshape(h, full, BLOCK).transpose(1, 0, 2)
        if rest:
            out[-1, :, :rest] = image[:, full * BLOCK:]
            out[-1, :, rest:] = 0
        return out


def worker():
    import strip_builder
    import v20_stream

    write = v20_stream.save_maps

    def blocked(path, *, psi, phi, **metadata):
        trim = json.loads((Path(path).parent.parent / "trim.json").read_text())
        dtype = np.dtype(json.loads((Path(path).parent.parent / "stored.json").read_text()))
        metadata["ny"] -= sum(trim)
        write(path, psi=Planes(psi, trim, dtype), phi=Planes(phi, trim, dtype), **metadata)

    # Only the disposable child writes blocked scratch files.
    v20_stream.save_maps = blocked
    strip_builder.serve()


def copy_rows(cube, src, dest, indices, y, x):
    """Copy a rectangular slice from a stored block cube into possibly reordered nights."""
    if cube.ndim != 4 or not cube.flags.c_contiguous or cube.dtype != dest.dtype:
        raise ValueError("expected a contiguous blocked cube")
    n, blocks, h, width = cube.shape
    if not (0 <= y.start < y.stop <= h and 0 <= x.start < x.stop <= blocks * width):
        raise ValueError("strip does not cover requested rectangle")
    if dest.shape[1:] != (y.stop - y.start, x.stop - x.start):
        raise ValueError("tile slice has the wrong shape")
    buf = np.empty((dest.shape[1], width), cube.dtype)
    for i, j in enumerate(indices):
        if i >= n or not 0 <= j < len(dest):
            raise ValueError("invalid night index")
        for b in range(x.start // width, (x.stop-1) // width + 1):
            left, right = max(x.start, b*width), min(x.stop, (b+1)*width)
            src.seek(cube.offset + i*cube.strides[0] + b*cube.strides[1] + y.start*cube.strides[2])
            view = memoryview(buf).cast("B")
            while view:
                got = src.readinto(view)
                if not got:
                    raise OSError("truncated strip")
                view = view[got:]
            dest[j, :, left-x.start:right-x.start] = buf[:, left-b*width:right-b*width]


def join(tile, layer, built):
    """The strips under a tile, its nights in order ({night id: index}), their row-weighted times and a summary."""
    (x0, x1, y0, y1), _ = layer.windows[tile]
    parts = [s for s in built if s["core"][0] < y1 and s["core"][1] > y0]
    times = defaultdict(list)
    cursor = y0
    empty = 0
    for s in parts:
        a, b = max(y0, s["core"][0]), min(y1, s["core"][1])
        if a != cursor or s["rect"][0] > x0 or s["rect"][1] < x1:
            raise ValueError(f"gap or overlap assembling {tile}")
        cursor = b
        if s["path"] is None:
            empty += b - a
            continue
        ids = night_ids(s["mjd"])
        if len(set(ids)) != len(ids) or not np.isfinite(s["mjd"]).all():
            raise ValueError("invalid strip night times")
        for key, t in zip(ids, s["mjd"], strict=True):
            times[key].append((float(t), b - a))
    if cursor != y1 or not times:
        raise ValueError(f"missing tile data for {tile}")
    index = {key: j for j, key in enumerate(sorted(times))}
    mjd = np.array([sum(t*w for t, w in times[k])/sum(w for _, w in times[k]) for k in index])
    spread = max(np.ptp([t for t, _ in ts]) for ts in times.values())
    return parts, index, mjd, dict(nights=len(index), strips=len(parts), empty_rows=empty,
                                   mjd_spread_hours=float(spread*24))


def assemble(tile, layer, built, *, dest=None):
    """Join each core once, using zero fill, night order and row-weighted timestamps."""
    from map_files import read_npz

    (x0, x1, y0, y1), origin = layer.windows[tile]
    parts, index, mjd, summary = join(tile, layer, built)
    shape = (len(index), y1-y0, x1-x0)
    if dest is None:
        psi = np.zeros(shape, np.float32)
        phi = np.zeros_like(psi)
    else:
        psi, phi = dest
        for cube in (psi, phi):
            if cube.shape != shape or cube.dtype != np.float32:
                raise ValueError(f"unexpected destination for {tile}, expected {shape} float32")
            cube.fill(0)
    for s in parts:
        if s["path"] is None:
            continue
        a, b = max(y0, s["core"][0]), min(y1, s["core"][1])
        sx, ex, sy, ey = s["rect"]
        cubes = read_npz(s["path"], mmap=True)
        indices = [index[k] for k in night_ids(s["mjd"])]
        with open(s["path"], "rb", buffering=0) as src:
            for name, dest in (("psi", psi), ("phi", phi)):
                cube = cubes[name]
                core0, core1 = s["core"]
                if cube.shape != (len(indices), (ex-sx+BLOCK-1)//BLOCK, core1-core0, BLOCK):
                    raise ValueError("unexpected blocked plane size")
                copy_rows(cube, src, dest[:, a-y0:b-y0], indices, slice(a-core0, b-core0), slice(x0-sx, x1-sx))
    info = dict(summary, covered=np.count_nonzero(phi > 0)/phi.size, origin=list(map(float, origin)))
    return mjd, psi, phi, info


if __name__ == "__main__":
    worker()
