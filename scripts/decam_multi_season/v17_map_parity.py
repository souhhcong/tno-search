"""Check that the v17_fast map handoff gives the same bytes as the original runner. Development tiles only.

    V10_DEVICE=metal .venv/bin/python -B scripts/decam_multi_season/v17_map_parity.py e1_t-04+02 e1_t-02+02
    V10_DEVICE=metal .venv/bin/python -B scripts/decam_multi_season/v17_map_parity.py e1_t+03-02 --fixture-seed 20261216

For each tile in order, builds the maps twice from the same raw images and fake population: once as the original
runner does (a fresh v16_process.py per layer, np.load, then a copy), once as v17_fast does (one
v17_build_worker process for every layer of every tile, read_npz). One worker serves the whole list, so later
tiles exercise its kept headers, WCS and CCD backgrounds. Every array of every layer must match byte for byte.
"""
from __future__ import annotations

import argparse
import json
import os
import tempfile
from pathlib import Path
from time import perf_counter

import numpy as np

import multiseason_search_v17 as night

t5 = night.t5
DEVELOPMENT = json.loads(Path(__file__).with_name("development.json").read_text())


def compare_npz(a: Path, b: Path) -> list[str]:
    bad = []
    with np.load(a) as x, np.load(b) as y:
        if sorted(x.files) != sorted(y.files):
            return [f"members {x.files} != {y.files}"]
        for k in x.files:
            u, v = x[k], y[k]
            if u.dtype != v.dtype or u.shape != v.shape or u.tobytes() != v.tobytes():
                bad.append(k)
    return bad


def compare_layers(a: list, b: list) -> list[str]:
    bad = []
    for x, y in zip(a, b, strict=True):
        for k in ("name", "pix", "origin_e", "origin_n"):
            if getattr(x, k) != getattr(y, k):
                bad.append(f"{x.name}.{k}")
        for k in ("mjd", "psi", "phi", "season_ids"):
            u, v = getattr(x, k), getattr(y, k)
            if u.dtype != v.dtype or u.shape != v.shape or not np.array_equal(u.view(np.uint8), v.view(np.uint8)):
                bad.append(f"{x.name}.{k}")
    return bad


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("tiles", nargs="+")
    ap.add_argument("--seasons", type=int, choices=(3, 5))
    ap.add_argument("--fixture-seed", type=int, default=0)
    a = ap.parse_args()
    if os.environ.get("V10_DEVICE") != "metal":
        raise SystemExit("set V10_DEVICE=metal")
    rows = {f"{r['field']}_{r['tile']}": r for r in json.loads((night.HOME / "tiles.json").read_text())}
    failures = 0
    with night.Builder(keep=True) as builder:
        for name in a.tiles:
            if name not in DEVELOPMENT:
                raise SystemExit(f"{name} is not a registered development tile")
            row = dict(rows[name], seasons=a.seasons) if a.seasons else rows[name]
            with tempfile.TemporaryDirectory(dir=night.HOME.parent) as one, tempfile.TemporaryDirectory(dir=night.HOME.parent) as two:
                night.use(row, folder=one)
                t = perf_counter()
                original = night.build_maps(row, fixture_seed=a.fixture_seed)
                t_orig = perf_counter() - t
                night.use(row, folder=two)
                t = perf_counter()
                fast = night.build_maps(row, fixture_seed=a.fixture_seed, builder=builder)
                t_fast = perf_counter() - t
                bad = [f"{layer}: {k}" for layer in t5.LAYERS for k in compare_npz(original[layer], fast[layer])]
                layers = t5.LAYERS
                try:
                    for layer in layers:  # one layer at a time keeps memory low
                        t5.LAYERS = (layer,)
                        bad += compare_layers(night._load_layers_from_paths(original), night.load_fast(fast))
                finally:
                    t5.LAYERS = layers
                failures += bool(bad)
                print(name, f"seed {a.fixture_seed}", "EXACT" if not bad else f"DIFFER {bad}",
                      f"original build {t_orig:.1f} s, worker build {t_fast:.1f} s, worker fallbacks {builder.fallbacks}",
                      flush=True)
    print("PASS" if not failures else f"FAIL on {failures} tiles")
    raise SystemExit(1 if failures else 0)


if __name__ == "__main__":
    main()
