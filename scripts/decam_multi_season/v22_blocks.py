"""C2 field benchmark with column-blocked strip storage. Local clean maps only.

The frozen v22 worker computes the maps. Each scratch NPY plane is stored as
(block, row, column), with zeros padding the rightmost block. Only blocks
intersecting the requested tile are read, directly into bounded scratch space.
"""
from __future__ import annotations

from collections import defaultdict
import json
import os
from pathlib import Path
import sys
import tempfile
import time

import numpy as np

from v22_field import HALO, Layer

BLOCK = 512


class Planes:
    """Adapt the v20 streaming writer without stacking nights in memory."""

    def __init__(self, images, trim=(0, 0)):
        self.images = images
        self.trim = trim

    def __len__(self):
        return len(self.images)

    def __getitem__(self, index):
        image = self.images[index]
        before, after = self.trim
        image = image[before:len(image)-after]
        h, w = image.shape
        out = np.empty(((w + BLOCK - 1) // BLOCK, h, BLOCK), dtype=image.dtype)
        full, rest = divmod(w, BLOCK)
        out[:full] = image[:, :full * BLOCK].reshape(h, full, BLOCK).transpose(1, 0, 2)
        if rest:
            out[-1, :, :rest] = image[:, full * BLOCK:]
            out[-1, :, rest:] = 0
        return out


class BlockLayer(Layer):
    def stage(self, work, rect, truth=None):
        code, count = super().stage(work, rect, truth)
        if code is not None:
            # Outer strips can have a clipped halo on either side of the grid.
            lo, hi = self.rows()
            trim = min(HALO, lo) if rect[2] == 0 else HALO, (
                min(HALO, self.dims[1] - hi) if rect[3] == self.dims[1] else HALO)
            (work / "trim.json").write_text(json.dumps(trim))
        return code, count


def worker():
    import v22_builder
    import v20_stream

    write = v20_stream.save_maps

    def blocked(path, *, psi, phi, **metadata):
        trim = json.loads((Path(path).parent.parent / "trim.json").read_text())
        metadata["ny"] -= sum(trim)
        write(path, psi=Planes(psi, trim), phi=Planes(phi, trim), **metadata)

    # Only the disposable child writes blocked scratch files.
    v20_stream.save_maps = blocked
    v22_builder.serve()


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


def assemble(tile, layer, built):
    """Join each core once, using v22's zero fill, night order and row-weighted timestamps."""
    from v17_maps import read_npz
    from v22_field import night_ids

    (x0, x1, y0, y1), origin = layer.windows[tile]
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
    psi = np.zeros((len(index), y1-y0, x1-x0), np.float32)
    phi = np.zeros_like(psi)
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
    info = dict(nights=len(index), strips=len(parts), empty_rows=empty, mjd_spread_hours=float(spread*24),
                covered=np.count_nonzero(phi > 0)/phi.size, origin=list(map(float, origin)))
    return mjd, psi, phi, info


def check_plan(plan, raw, dropped):
    """Require each manifest pair including masks, excluding only the known damaged exposure."""
    from v19_bench_maps import check_files

    if sum(key == dropped for key, *_ in plan) != 1:
        raise ValueError("unexpected C2 exclusion list")
    for row in plan:
        key, _, _, chips = row
        if key == dropped:
            if any(raw.glob(f"{key}_*_*.fits")):
                raise ValueError("excluded exposure changed")
            continue
        if not chips or len({c for _, c in chips}) != len(chips):
            raise ValueError(f"invalid chip list for {key}")
        check_files(raw, [row])
        if {p.name for p in raw.glob(f"{key}_*_img.fits")} != {f"{key}_{c}_img.fits" for _, c in chips}:
            raise ValueError(f"CCD set changed for {key}")


def benchmark():
    from v19_bench_maps import night
    from v22_builder import Builder
    import v22_field as field

    class BlockBuilder(Builder):
        program = str(Path(__file__).resolve())

    tiles = [r for r in json.loads((night.HOME / "tiles.json").read_text()) if r["field"] == "c2"]
    import dev_tiles
    retired = dev_tiles.load()
    names = {r["tile"] for r in tiles}
    if len(tiles) != 118 or len(names) != 118 or any(
            f"c2_{r['tile']}" not in retired or r["seasons"] != 3 for r in tiles):
        raise ValueError("expected all 118 retired C2 tiles")
    _, plan, raw = night.C2[0]
    sources = [str(night.DATA / "common/field_runs/c2/raw"), str(night.DATA / raw)]
    cache = night.Cache()
    if any(not (cache.root / f).is_file() for f in cache.files(sources, known=True)):
        raise FileNotFoundError("local images required")
    out = night.HOME.parent / "bench" / "v22_field"
    out.mkdir(parents=True, exist_ok=True)
    report = out / time.strftime("blocks_%Y%m%d_%H%M%S.json")
    baseline = field.baseline()
    if any(baseline[k]["tiles"] != len(names) for k in field.DIMS):
        raise ValueError("incomplete historical baseline")
    night.check_disk_reserve(36_000_000_000)
    centre, pad = field.layout([(r["ra"], r["dec"]) for r in tiles])
    result = dict(baseline=baseline, block=BLOCK, strip_pixels=19_000_000, centre=centre, layers={})
    print("Report", report, flush=True)
    # Keep the frozen research modules unchanged. The CLI is a separate process.
    original = field.assemble
    field.assemble = assemble
    try:
        with tempfile.TemporaryDirectory(dir=out) as tmp, night.images(*sources), BlockBuilder(keep=True) as builder:
            start = time.perf_counter()
            check_plan(json.loads((night.DATA / plan).read_text())["plan"], night.DATA / raw, field.WIDE_DROP)
            for name in field.DIMS:
                t = time.perf_counter()
                layer = BlockLayer(name, tiles, centre, pad)
                ready = time.perf_counter()
                stats = field.build_layer(layer, Path(tmp), builder, result["strip_pixels"])
                stats.update(setup_s=ready-t, wall_s=time.perf_counter()-ready, ccds=len(layer.boxes))
                if set(stats["tiles"]) != names or any(
                        not 0 < v["covered"] <= 1 for v in stats["tiles"].values()):
                    raise ValueError("incomplete map coverage")
                result["layers"][name] = stats
                print(name, len(names), "tiles", round(stats["wall_s"], 2), "s", flush=True)
                report.write_text(json.dumps(result, indent=2, allow_nan=False))
        result["field_wall_s"] = time.perf_counter()-start
        report.write_text(json.dumps(result, indent=2, allow_nan=False))
        print("field wall", round(result["field_wall_s"], 2), "s", flush=True)
    finally:
        field.assemble = original


if __name__ == "__main__":
    if os.environ.get("V10_DEVICE") != "metal":
        raise SystemExit("V10_DEVICE=metal required")
    if len(sys.argv) != 1:
        raise SystemExit(__doc__)
    # v19_builder starts its kept worker without command line arguments.
    if os.environ.get("V22_BLOCK_WORKER") == "1":
        worker()
    else:
        os.environ["V22_BLOCK_WORKER"] = "1"
        benchmark()
