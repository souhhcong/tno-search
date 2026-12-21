"""Reusable exact-parity set for speed changes to the v17 night search.

    V10_DEVICE=metal .venv/bin/python -B scripts/decam_multi_season/evaluate/parity_set.py record          # once
    V10_DEVICE=metal .venv/bin/python -B scripts/decam_multi_season/evaluate/parity_set.py check --quick   # while iterating
    V10_DEVICE=metal .venv/bin/python -B scripts/decam_multi_season/evaluate/parity_set.py check           # before a speed claim

The rounds are fixed in parity_set.json: used Evaluation 3 tiles, each clean and with 150 raw-image gravity fakes
(KBO colours) at 250-2000 AU and at 180-250 AU. record runs the plain v17 search once on every round and keeps
fingerprints: of the masked maps, of the real-map search and of each of the 31 controls. check rebuilds the maps
the way the fast runner does (build worker, map_files, masking in place), refuses any round whose map fingerprint
changed, then runs only the current fast path: night.fast_search, followed
by every control it skipped. Every search must match its reference fingerprint. Either the fast cutoff must equal
the reference cutoff, or the early-stop bound must be at most that cutoff with no real peak above it.
This checks execution parity only. It is not a recovery test and never replaces fresh-sky validation of a change
to scientific outputs.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import tempfile
import time
from dataclasses import replace
from pathlib import Path
import sys
from time import perf_counter
from unittest.mock import patch

import numpy as np

sys.path.insert(0, str(next(p for p in Path(__file__).resolve().parents if p.name == "scripts")))
import codepaths; codepaths.add()  # noqa: E401,E402

import search_tile as night

t5 = night.t5
REPO = t5.REPO_ROOT
SET = Path(__file__).with_name("parity_set.json")
OUT = REPO / "data/decam_multi_season/bench/parity_set"
REF = OUT / "reference.json"
CODE = ["run/search_tile.py", "detect/linker.py", "detect/linker_gpu.py", "maps/star_mask.py", "detect/presets.py",
        "detect/linker.c", "detect/linker_gpu.m", "detect/linker_gpu.metal", "evaluate/metrics.py"]
WORKER = ["maps/build_worker.py", "maps/median_template.py", "maps/median_template.m", "maps/median_template.metal",
          "maps/map_files.py"]


def code_hashes(names: list[str] = CODE) -> dict[str, str]:
    stages = Path(__file__).resolve().parents[1]
    return {name: hashlib.sha256((stages / name).read_bytes()).hexdigest() for name in names}


def digest(obj) -> str:
    return hashlib.sha256(json.dumps(obj, sort_keys=True).encode()).hexdigest()


def map_digest(layers: list) -> str:
    h = hashlib.sha256()
    for layer in layers:
        h.update(layer.name.encode())
        for a in (layer.mjd, layer.psi, layer.phi):
            a = np.ascontiguousarray(a)
            h.update(f"{a.dtype}{a.shape}".encode())
            h.update(a.data)
    return h.hexdigest()


def rounds(spec: dict) -> list[tuple[str, dict, str, int, tuple[float, float]]]:
    out = []
    for t in spec["tiles"]:
        key = f"{t['field']}_{t['tile']}"
        out += [(f"{key}/clean", t, "clean", 0, tuple(spec["far_range_au"])),
                (f"{key}/far", t, "far", t["far_seed"], tuple(spec["far_range_au"])),
                (f"{key}/near", t, "near", t["near_seed"], tuple(spec["near_range_au"]))]
    return out


def build(row: dict, seed: int, dist: tuple[float, float], n_fakes: int, builder=None) -> dict[str, Path]:
    """night.build_maps with a chosen distance range; seed 0 means clean maps. builder: the fast runner's."""
    sources = [str(night.home(row["field"]) / row["tile"] / "raw"), *{str(night.DATA / o[2]) for o in t5.T.others}]
    cache = night.Cache()
    if any(not (cache.root / f).is_file() for f in cache.files(sources, known=True)):
        raise FileNotFoundError("missing inputs; run image_cache.py need --dry-run on them first")
    with night.images(*sources):
        night.check_disk_reserve(26_000_000_000 if len(t5.LAYERS) == 3 else 24_000_000_000)
        plans = [p for L in t5.LAYERS for p in json.loads((night._raw_for(L, t5.T.others) / "plan.json").read_text())]
        truth = night.draw_population(
            n=n_fakes if seed else 0, seed=seed, orbit_mode="gravity",
            field_ra=t5.RA, field_dec=t5.DEC, mjd_ref=t5.REF,
            exp_keys=[p[0] for p in plans],
            mjds=np.array([p[1]["mjd_obs"] for p in plans], dtype=float),
            bands=[p[1]["ifilter"][0] for p in plans],
            mag_range=t5.MAG_RANGE, dist_range=dist, color_mode="kbo",
        )
        return night._build_round(seed, truth, t5.T.others, builder=builder)


def prepare(row: dict, seed: int, dist, n_fakes: int, fast: bool = False):
    """The masked maps, shuffles and map fingerprint. fast builds, loads and masks them as night.search(fast=True):
    in one build worker, with map_files and masking in place."""
    how = dict(z_thr=night.CFG.static_z_thr, dilate_px=night.CFG.static_dilate_px, var_slack=night.CFG.static_var_slack)
    if fast:
        with night.Builder() as builder:
            paths = build(row, seed, dist, n_fakes, builder)
        if builder.fallbacks:
            raise RuntimeError("the build worker failed and fell back to fresh processes")
        layers = night.load_fast(paths)
        night.map_files.unlink_maps(paths)
        masked, _ = night.mask_static_residuals(layers, **how, in_place=True)
    else:
        paths = build(row, seed, dist, n_fakes)
        layers = night.load_fast(paths)
        night.map_files.unlink_maps(paths)
        masked, _ = night.mask_static_residuals(layers, **how)
    return masked, t5.layer_perms(layers), map_digest(masked)


def cutoff_area(row: dict, masked: list) -> float:
    return (1 + t5.SHUFFLES) * night._covered_fraction(row, masked[0]) * night.BOX_AREA_DEG2


def reference_searches(masked: list, perms: list) -> list[list[dict]]:
    """The plain path: no batch. Order: real, anti, shuffle_0 ... shuffle_29."""
    cfg = replace(night.CFG, static_mask=False)
    return [night._run_v17(masked, cfg), night._run_v17(masked, cfg, anti=True),
            *(night._run_v17(masked, cfg, order=p) for p in perms)]


def fast_searches(row: dict, masked: list, perms: list) -> tuple[list[list[dict]], float | None, dict, float]:
    """The production fast path, then every control it skipped, so all 32 searches can be compared."""
    original, calls = night._run_v17, []

    def record(*args, **kwargs):
        calls.append(original(*args, **kwargs))
        return calls[-1]

    with patch.object(night, "_run_v17", record):
        start = perf_counter()
        _, threshold, info = night.fast_search(row, masked, perms)
        sec = perf_counter() - start
    cfg = replace(night.CFG, static_mask=False)
    with night.ControlBatch(masked) as batch:
        for k in range(info["controls_run"], 1 + len(perms)):  # control k is shuffle k-1
            calls.append(original(masked, cfg, order=perms[k - 1], batch=batch))
    return calls, threshold, info, sec


def judge(ref: dict, got: dict) -> dict:
    """Compare one round against its reference. Pure, so it is tested without a GPU."""
    if got["maps"] != ref["maps"]:
        return dict(maps=False, exact=False)
    searches = [a == b for a, b in zip(got["searches"], ref["searches"])] if len(got["searches"]) == len(ref["searches"]) else [False]
    if got["cutoff"] is None:
        cutoff_ok = got["bound"] is not None and got["bound"] <= ref["cutoff"] and ref["best"] <= ref["cutoff"]
    else:
        cutoff_ok = got["cutoff"] == ref["cutoff"]
    return dict(maps=True, searches=all(searches), mismatched=[i for i, ok in enumerate(searches) if not ok],
                cutoff=bool(cutoff_ok), exact=all(searches) and bool(cutoff_ok))


def run_rounds(keys: list[str] | None, fn) -> None:
    spec = json.loads(SET.read_text())
    rows = {(r["field"], r["tile"]): r for r in json.loads((night.HOME / "tiles.json").read_text())}
    todo = [r for r in rounds(spec) if keys is None or r[0] in keys]
    by_tile: dict[str, list] = {}
    for r in todo:
        by_tile.setdefault(r[0].split("/")[0], []).append(r)
    for tile_rounds in by_tile.values():
        t = tile_rounds[0][1]
        row = rows[(t["field"], t["tile"])]
        with tempfile.TemporaryDirectory(dir=night.HOME.parent) as folder:
            night.use(row, folder=folder)
            for key, _, _, seed, dist in tile_rounds:
                fn(key, row, seed, dist, spec["n_fakes"])


def save(path: Path, doc: dict) -> None:
    part = path.with_suffix(".part")
    part.write_text(json.dumps(doc, indent=1) + "\n")
    part.replace(path)


def record() -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    ref = json.loads(REF.read_text()) if REF.exists() else dict(created_at=time.strftime("%Y-%m-%dT%H:%M:%S%z"),
                                                                    code_hashes=code_hashes(), rounds={})
    if ref["code_hashes"] != code_hashes():
        raise SystemExit("code changed since recording began; finish with the same code or start a new reference")

    def one(key, row, seed, dist, n_fakes):
        if key in ref["rounds"]:
            return
        start = perf_counter()
        masked, perms, maps = prepare(row, seed, dist, n_fakes)
        built = perf_counter() - start
        start = perf_counter()
        runs = reference_searches(masked, perms)
        sec = perf_counter() - start
        area = cutoff_area(row, masked)
        cutoff = float(night.far_threshold([float(c["score"]) for r in runs[1:] for c in r], area, night.OP_FAR)[0])
        ref["rounds"][key] = dict(maps=maps, searches=[digest(r) for r in runs], cutoff=cutoff,
                                  best=max((float(c["score"]) for c in runs[0]), default=0.0),
                                  real_candidates=len(runs[0]), control_candidates=sum(map(len, runs[1:])),
                                  seed=seed, dist_au=list(dist), build_s=round(built, 1), search_s=round(sec, 1))
        save(REF, ref)
        print(key, "recorded", round(sec, 1), "s", flush=True)

    run_rounds(None, one)
    print(len(ref["rounds"]), "rounds recorded in", REF)


def check(quick: bool) -> bool:
    ref = json.loads(REF.read_text())
    spec = json.loads(SET.read_text())
    keys = spec["quick"] if quick else [r[0] for r in rounds(spec)]
    missing = [k for k in keys if k not in ref["rounds"]]
    if missing:
        raise SystemExit(f"no reference for {missing}; run record first")
    results = {}

    def one(key, row, seed, dist, n_fakes):
        masked, perms, maps = prepare(row, seed, dist, n_fakes, fast=True)
        r = ref["rounds"][key]
        if maps != r["maps"]:
            results[key] = dict(maps=False, exact=False)
        else:
            runs, threshold, info, sec = fast_searches(row, masked, perms)
            got = dict(maps=maps, searches=[digest(x) for x in runs], cutoff=threshold, bound=info["cutoff_lower_bound"])
            results[key] = judge(r, got) | dict(fast_s=round(sec, 1), reference_s=r["search_s"],
                                                 controls_run=info["controls_run"])
        print(key, json.dumps(results[key]), flush=True)

    run_rounds(keys, one)
    ok = len(results) == len(keys) and all(x["exact"] for x in results.values())
    OUT.mkdir(parents=True, exist_ok=True)
    save(OUT / f"check_{time.strftime('%Y%m%d_%H%M%S')}.json",
         dict(quick=quick, code_hashes=code_hashes(CODE + WORKER), reference_code=ref["code_hashes"], results=results, passed=ok))
    print(f"{'round':20} {'exact':5} {'ref s':>7} {'fast s':>7} {'ctrl':>5}")
    for k, x in results.items():
        print(f"{k:20} {str(x['exact']):5} {x.get('reference_s', 0):7.1f} {x.get('fast_s', 0):7.1f} {x.get('controls_run', '-'):>5}"
              + ("" if x["maps"] else "  maps differ from the reference"))
    print("PASS" if ok else "FAIL", f"({len(results)} of {len(keys)} rounds{', quick' if quick else ''})")
    return ok


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("action", choices=("record", "check"))
    ap.add_argument("--quick", action="store_true", help="only the rounds listed under quick in parity_set.json")
    a = ap.parse_args()
    if a.action == "record":
        record()
    else:
        raise SystemExit(0 if check(a.quick) else 1)
