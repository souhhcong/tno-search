"""Benchmark kept workers on two retired C2 tiles. No downloads or night-result writes."""
import argparse
import hashlib
import json
import os
from pathlib import Path
import tempfile
import time
import zipfile

import multiseason_search_v17 as night
from v19_builder import Builder

TILES = ("c2_t+01+02", "c2_t+00+02")


def digests(paths):
    """Hash full NPY members (including dtype and shape), excluding ZIP timestamps."""
    values = {}
    for layer, path in paths.items():
        with zipfile.ZipFile(path) as z:
            for member in z.namelist():
                with z.open(member) as f:
                    values[layer, member] = hashlib.file_digest(f, "sha256").hexdigest()
    return values


def preflight(rows):
    import dev_tiles
    retired = dev_tiles.load()
    for name in TILES:
        if name not in retired:
            raise ValueError(f"unregistered tile {name}")
        row = rows[name]
        raw = night.home(row["field"]) / row["tile"] / "raw"
        check_files(raw, json.loads((raw / "plan.json").read_text()))
    _, plan, raw = night.C2[0]
    # Same damaged exposure excluded from the original field search.
    entries = json.loads((night.DATA / plan).read_text())["plan"]
    check_files(night.DATA / raw, [r for r in entries if r[0] != "c4d_151105_021918"])
    if list((night.DATA / raw).glob("c4d_151105_021918_*_img.fits")):
        raise ValueError("C2 exposure set changed")


def check_files(raw, entries):
    for key, _, _, chips in entries:
        for _, chip in chips:
            for suffix in ("img", "dqm"):
                path = raw / f"{key}_{chip}_{suffix}.fits"
                if not path.is_file() or not path.stat().st_size:
                    raise FileNotFoundError(path)


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--metal-first", action="store_true")
    ap.add_argument("--maps-only", action="store_true")
    ap.add_argument("--stream", action="store_true", help="test the v20 streaming worker")
    args = ap.parse_args()
    if os.environ.get("V10_DEVICE") != "metal":
        raise SystemExit("V10_DEVICE=metal required")
    original = night.HOME
    rows = {f"{r['field']}_{r['tile']}": r for r in json.loads((original / "tiles.json").read_text())}
    preflight(rows)
    records = {}
    candidate = Builder
    if args.stream:
        from v20_builder import Builder as candidate
    variants = [("reference", night.Builder), ("stream" if args.stream else "metal", candidate)]
    if args.metal_first:
        variants.reverse()
    failures = []
    for label, cls in variants:
        with cls(keep=True) as builder:
            for name in TILES:
                with tempfile.TemporaryDirectory(dir=original.parent) as tmp:
                    night.HOME = Path(tmp) / original.name
                    row = rows[name]
                    folder = night.HOME.with_name("multiseason_v17_fast") / name
                    night.use(row, folder=str(folder))
                    start = time.perf_counter()
                    paths = night.build_maps(row, local_only=True, builder=builder)
                    elapsed = time.perf_counter() - start
                    if builder.fallbacks:
                        raise RuntimeError("worker restarted")
                    print(label, name, "build", round(elapsed, 3), flush=True)
                    for layer, path in paths.items():
                        p = json.loads(path.with_name("profile.json").read_text())
                        print(layer, {k: round(p["seconds"][k], 3) for k in
                                      ("place", "coadd", "exposures_wall", "combine_wall", "save", "differences", "template")}, flush=True)
                    values = digests(paths)
                    print(name, len(values), "members", flush=True)
                    if name in records:
                        ref = records[name]
                        failures.extend((name, k) for k in values.keys() | ref.keys() if values.get(k) != ref.get(k))
                    records[name] = values
                    if label != "reference" and not args.maps_only:
                        # search() reuses the just-built files in this private directory.
                        result = night.search(row, fast=True, builder=builder)
                        saved = original.with_name("multiseason_v17_fast") / name / "result.json"
                        reference = json.loads(saved.read_text())
                        reference.pop("seconds")
                        print(name, "search", result.pop("seconds"), flush=True)
                        if json.loads(json.dumps(result)) != reference:
                            failures.append((name, "search"))
    night.HOME = original
    if failures:
        raise SystemExit(str(failures))
    print("PASS: all map bytes match" + ("" if args.maps_only else " and search fields match saved results except time"))


if __name__ == "__main__":
    main()
