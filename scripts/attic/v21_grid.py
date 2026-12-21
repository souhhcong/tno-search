"""Exploratory joint tangent plane for two retired C2 tiles. Local clean maps only."""
from __future__ import annotations

import json
import os
from pathlib import Path
from time import perf_counter

import numpy as np
from astropy.wcs import WCS

PIX = 0.5
# Full pixel dimensions in the 180 AU search. The 2016 anchor uses the 250 AU grid.
DIMS = {"2016": (2640, 1840), "15_17": (5000, 3800)}


def grid(centre, size):
    w = WCS(naxis=2)
    w.wcs.ctype = ["RA---TAN", "DEC--TAN"]
    w.wcs.crval = centre
    w.wcs.crpix = np.array(size) / 2 + .5
    w.wcs.cdelt = [-PIX / 3600, PIX / 3600]
    return w


def layout(centres):
    centre = np.mean(centres, axis=0)
    projected = grid(centre, (2, 2)).all_world2pix(centres, 0) - .5
    # Round outwards to a whole arcsecond in each half-size.
    pad = 2 * np.ceil((np.abs(projected).max(axis=0) + 2) / 2).astype(int)
    return tuple(map(float, centre)), pad


def window(centre, dims, local, size):
    """Slice the shared arrays, retaining the fractional origin in shared east/north."""
    xy = grid(centre, dims).all_world2pix([local], 0)[0]
    corner = xy - (np.array(size) - 1) / 2
    start = np.rint(corner).astype(int)
    stop = start + size
    if np.any(start < 0) or np.any(stop > dims):
        raise ValueError("shared grid does not cover tile")
    origin = (start - corner) * [-PIX, PIX]
    return (slice(start[1], stop[1]), slice(start[0], stop[0])), origin


def union_plan(sources, out):
    """Preserve exposure order, require identical metadata and link each CCD pair once."""
    out.mkdir(parents=True)
    plan = {}
    for folder in sources:
        for key, im, mask, chips in json.loads((folder / "plan.json").read_text()):
            a, b, merged = plan.setdefault(key, (im, mask, {}))
            if (a, b) != (im, mask):
                raise ValueError(f"inconsistent exposure {key}")
            for number, chip in chips:
                if merged.setdefault(chip, number) != number:
                    raise ValueError(f"inconsistent CCD index for {key} {chip}")
                for suffix in ("img", "dqm"):
                    name = f"{key}_{chip}_{suffix}.fits"
                    src = (folder / name).resolve(strict=True)
                    dest = out / name
                    if not dest.is_symlink():
                        dest.symlink_to(src)
                    elif not dest.samefile(src):
                        raise ValueError(f"conflicting inputs for {name}")
    merged = [[key, im, mask, sorted([n, c] for c, n in chips.items())]
              for key, (im, mask, chips) in plan.items()]
    (out / "plan.json").write_text(json.dumps(merged))
    return sum(len(r[3]) for r in merged)


def inputs():
    from v19_bench_maps import TILES, night, preflight

    if os.environ.get("V10_DEVICE") != "metal":
        raise SystemExit("V10_DEVICE=metal required")
    rows = {f"{r['field']}_{r['tile']}": r for r in json.loads((night.HOME / "tiles.json").read_text())}
    rows = {name: rows[name] for name in TILES}
    if len(rows) != 2 or any(r["field"] != "c2" or r["seasons"] != 3 for r in rows.values()):
        raise ValueError("expected the two C2 development tiles")
    preflight(rows)
    return rows


def build(folder, rows, shared):
    from v19_bench_maps import night
    from v20_builder import Builder

    t5 = night.t5
    start = perf_counter()
    folder.mkdir(parents=True)
    centre, pad = layout([(r["ra"], r["dec"]) for r in rows.values()])
    sources = [str(night.home("c2") / r["tile"] / "raw") for r in rows.values()]
    sources.append(str(night.DATA / night.C2[0][2]))
    cache = night.Cache()
    if any(not (cache.root / f).is_file() for f in cache.files(sources, known=True)):
        raise FileNotFoundError("local images required")
    paths, stats = {}, {}
    with night.images(*sources), Builder(keep=True) as builder:
        # Both arms get exactly the same staged tile manifests, preflight and worker type.
        raw = {layer: [] for layer in DIMS}
        for name, row in rows.items():
            night.use(row, folder=str(folder / name))
            for layer in DIMS:
                raw[layer].append(night._raw_for(layer, t5.T.others))
        if shared:
            for layer, size in DIMS.items():
                work = folder / "pair" / layer
                chips = union_plan(raw[layer], work / "raw")
                stats[layer] = dict(chips=chips, shape=(np.array(size) + 2*pad).tolist())
                cfg = t5.FieldConfig("c2", *centre, t5.LO, t5.HI, work / "raw")
                truth = work / "truth.json"
                truth.write_text('{"meta": {}, "fakes": []}')
                code = t5._stage_code(work, cfg, truth, keep_dq7=False,
                                      d_min=night.D_MIN if layer != "2016" else None)
                extent = tuple(int(n // 4) for n in stats[layer]["shape"])
                with (code / "fields.py").open("a") as f:
                    f.write(f"MAP_ORIGIN = (0, 0)\nMAP_EXTENT = {extent!r}\n")
                night.check_disk_reserve(26_000_000_000)
                if night._max_exps_per_band(work / "raw" / "plan.json") > 32:
                    raise ValueError("V16 template depth exceeded")
                elapsed = builder.build("v16", code, ["--seed", "0", "--fakes", "0"], work / "process.log")
                stats[layer]["seconds"] = elapsed
                paths[layer] = work / "seed_0" / "nightly.npz"
                print("shared", layer, stats[layer], flush=True)
        else:
            for name, row in rows.items():
                night.use(row, folder=str(folder / name))
                t = perf_counter()
                paths[name] = night._build_round(0, {"meta": {}, "fakes": []}, t5.T.others, builder)
                stats[name] = dict(seconds=perf_counter()-t)
                print("independent", name, stats[name], flush=True)
            for layer, dirs in raw.items():
                stats[layer] = dict(chips=sum(len(r[3]) for d in dirs for r in json.loads((d/"plan.json").read_text())))
        if builder.fallbacks:
            raise RuntimeError("unexpected worker restart")
    stats["seconds"] = perf_counter()-start
    print(folder.name, "wall", stats["seconds"], flush=True)
    return paths, stats


def build_pair(folder, shared_first):
    from v19_bench_maps import night

    rows = inputs()
    night.check_disk_reserve(36_000_000_000)
    results = {"rows": rows}
    for shared in (shared_first, not shared_first):
        night.t5._CENTRES.clear()
        label = "shared" if shared else "independent"
        paths, stats = build(folder / label, rows, shared)
        results[label] = dict(paths=paths, stats=stats)
    (folder / "build.json").write_text(json.dumps(results, default=str, indent=2))
