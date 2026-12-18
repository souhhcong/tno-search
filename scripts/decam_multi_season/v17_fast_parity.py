"""Exact-parity sweep: the original v17 night search against v17_fast on used Evaluation 3 tiles.

    V10_DEVICE=metal .venv/bin/python -B scripts/decam_multi_season/v17_fast_parity.py freeze
    V10_DEVICE=metal .venv/bin/python -B scripts/decam_multi_season/v17_fast_parity.py run
    .venv/bin/python -B scripts/decam_multi_season/v17_fast_parity.py report

Each tile runs three rounds: clean maps, 150 gravity fakes at 250-2000 AU and 150 at 180-250 AU, all with
KBO colours injected into the raw images (and so into the shuffled controls too). For every round both
runners search the same masked arrays with the same shuffle schedule. The sweep checks real candidates,
every control (including those the fast path skipped, run afterwards outside its timing), the cutoff or
early-stop bound, and the merged detections. Speed checks only: nothing here measures recovery.
"""
from __future__ import annotations

import hashlib
import json
import shutil
import sys
import tempfile
import time
from dataclasses import replace
from pathlib import Path
from time import perf_counter
from unittest.mock import patch

import numpy as np

import multiseason_search_v17 as night

t5 = night.t5
REPO = t5.REPO_ROOT
OUT = REPO / "data/decam_multi_season/bench/v17_fast_parity"
PLAN = OUT / "plan.json"
RESULTS = OUT / "results.json"

# Five Evaluation 3 tiles that the night runner's plan contains. The five-season tile runs first, when the
# disk has the most room. s1 t+01+02 is left out because the night runner never searches one-season tiles;
# x1 t+01+02 and x2 t-02+01 are not in its tile plan.
TILES = [
    dict(field="e1", tile="t+04+00", far_seed=20261701, near_seed=20261711),
    dict(field="e1", tile="t+01+02", far_seed=20261702, near_seed=20261712),
    dict(field="c3", tile="t+03-03", far_seed=20261703, near_seed=20261713),
    dict(field="x2", tile="t-03+01", far_seed=20261704, near_seed=20261714),
    dict(field="x1", tile="t+01+01", far_seed=20261705, near_seed=20261715),
]
N_FAKES = 150
CODE = [
    "scripts/decam_multi_season/v17_fast_parity.py",
    "scripts/decam_multi_season/multiseason_search_v17.py",
    "scripts/decam_multi_season/v17_search.py",
    "scripts/decam_multi_season/v17_gpu.py",
    "scripts/decam_multi_season/v17_clean.py",
    "scripts/decam_multi_season/v17_bench.py",
    "scripts/decam_multi_season/v17_kernel.c",
    "scripts/decam_multi_season/v17_metal.m",
    "scripts/decam_multi_season/v17_metal.metal",
    "scripts/decam_multi_season/metrics.py",
]
CRITERIA = {
    "real": "fast real-map candidates equal the original's exactly, all fields and order",
    "controls": "each control the fast path ran equals the original's; each control it skipped, rerun after, also equals it",
    "cutoff": "without early stop the fast cutoff equals the original full cutoff exactly; with early stop its lower bound is <= the full cutoff",
    "detections": "merged detections above the cutoff are identical (empty when stopped early)",
    "complete": "all 15 rounds (5 tiles x clean, far, near) finish on Metal; an error or GPU failure fails the sweep",
    "verdict": "the sweep passes only if every round meets every check; any mismatch is reported, never rerun away",
}


def hashes() -> dict[str, str]:
    return {p: hashlib.sha256((REPO / p).read_bytes()).hexdigest() for p in CODE}


def freeze() -> None:
    if PLAN.exists():
        raise SystemExit(f"{PLAN} exists; frozen plans are never rewritten")
    OUT.mkdir(parents=True, exist_ok=True)
    PLAN.write_text(json.dumps(dict(
        created_at=time.strftime("%Y-%m-%dT%H:%M:%S%z"),
        purpose="exact-parity speed check of v17_fast against the original v17 night search; not a recovery test",
        pick_rule="Evaluation 3 tiles (already used, no fresh sky) that the night runner's tile plan contains, "
                  "spanning e1 five-season, e1 three-season, c3 (14-night 2016), x1 and x2",
        tiles=TILES, n_fakes=N_FAKES, orbit_mode="gravity", color_mode="kbo",
        far_range_au=[250.0, 2000.0], near_range_au=[night.D_MIN, 250.0],
        criteria=CRITERIA, code_hashes=hashes(),
    ), indent=1) + "\n")
    print("froze", PLAN)


def build(row: dict, seed: int, dist: tuple[float, float]) -> dict[str, Path]:
    """night.build_maps with a chosen distance range; seed 0 means clean maps."""
    sources = [str(night.home(row["field"]) / row["tile"] / "raw"), *{str(night.DATA / o[2]) for o in t5.T.others}]
    cache = night.Cache()
    if any(not (cache.root / f).is_file() for f in cache.files(sources, known=True)):
        raise FileNotFoundError("missing inputs; preflight first")
    with night.images(*sources):
        night.check_disk_reserve(26_000_000_000 if len(t5.LAYERS) == 3 else 24_000_000_000)
        plans = [p for L in t5.LAYERS for p in json.loads((night._raw_for(L, t5.T.others) / "plan.json").read_text())]
        truth = night.draw_population(
            n=N_FAKES if seed else 0, seed=seed, orbit_mode="gravity",
            field_ra=t5.RA, field_dec=t5.DEC, mjd_ref=t5.REF,
            exp_keys=[p[0] for p in plans],
            mjds=np.array([p[1]["mjd_obs"] for p in plans], dtype=float),
            bands=[p[1]["ifilter"][0] for p in plans],
            mag_range=t5.MAG_RANGE, dist_range=dist, color_mode="kbo",
        )
        return night._build_round(seed, truth, t5.T.others)


def compare(row: dict, layers: list) -> dict:
    masked, _ = night.mask_static_residuals(
        layers, z_thr=night.CFG.static_z_thr, dilate_px=night.CFG.static_dilate_px,
        var_slack=night.CFG.static_var_slack,
    )
    perms = t5.layer_perms(layers)
    cfg = replace(night.CFG, static_mask=False)
    mjd = np.concatenate([layer.mjd for layer in layers])
    original = night._run_v17
    calls: list = []

    def record(*args, **kwargs):
        calls.append(original(*args, **kwargs))
        return calls[-1]

    with patch.object(night, "_run_v17", record):
        start = perf_counter()
        cutoff, _ = night.cutoff(row, masked, perms)
        real = night._run_v17(masked, cfg)
        t_orig = perf_counter() - start
        controls, calls = calls[:-1], []
        start = perf_counter()
        cands, threshold, info = night.fast_search(row, masked, perms)
        t_fast = perf_counter() - start
    done = info["controls_run"]
    fast_controls = calls[1:]
    skipped_ok = all(original(masked, cfg, order=perms[i - 1]) == controls[i] for i in range(done, len(controls)))
    expected = night.merge([c for c in real if c["score"] > cutoff], mjd)
    actual = night.merge([c for c in cands if threshold is not None and c["score"] > threshold], mjd)
    if threshold is None:
        cutoff_ok = info["cutoff_lower_bound"] <= cutoff and not expected
    else:
        cutoff_ok = threshold == cutoff
    checks = dict(
        real=cands == real,
        controls=fast_controls == controls[:done] and len(fast_controls) == done and skipped_ok,
        cutoff=bool(cutoff_ok),
        detections=actual == expected,
    )
    return dict(
        checks=checks, exact=all(checks.values()),
        layers=len(layers), nights={L.name: len(L.mjd) for L in layers},
        original_s=round(t_orig, 2), fast_s=round(t_fast, 2),
        controls_run=done, controls_total=len(controls), early_stopped=info["early_stopped"],
        cutoff=cutoff, fast_cutoff=threshold, lower_bound=info["cutoff_lower_bound"],
        real_candidates=len(real), control_candidates=sum(map(len, controls)),
        detections=len(expected),
    )


def run() -> None:
    plan = json.loads(PLAN.read_text())
    if plan["code_hashes"] != hashes():
        raise SystemExit("code changed since freeze; make a new frozen plan instead")
    if night.os.environ.get("V10_DEVICE") != "metal":
        raise SystemExit("set V10_DEVICE=metal")
    results = json.loads(RESULTS.read_text()) if RESULTS.exists() else {}
    rows = json.loads((night.HOME / "tiles.json").read_text())
    for t in plan["tiles"]:
        row = next(r for r in rows if (r["field"], r["tile"]) == (t["field"], t["tile"]))
        key = f"{t['field']}_{t['tile']}"
        rounds = [("clean", 0, (250.0, 2000.0)), ("far", t["far_seed"], tuple(plan["far_range_au"])),
                  ("near", t["near_seed"], tuple(plan["near_range_au"]))]
        if all(f"{key}/{name}" in results for name, _, _ in rounds):
            continue
        with tempfile.TemporaryDirectory(dir=night.HOME.parent) as folder:
            night.use(row, folder=folder)
            for name, seed, dist in rounds:
                rk = f"{key}/{name}"
                if rk in results:
                    continue
                start = perf_counter()
                paths = build(row, seed, dist)
                layers = night._load_layers_from_paths(paths)
                built = perf_counter() - start
                print(rk, "built in", round(built, 1), "s", flush=True)
                res = dict(compare(row, layers), seed=seed, dist_au=list(dist), build_s=round(built, 1))
                print(rk, json.dumps(res), flush=True)
                results[rk] = res
                part = RESULTS.with_suffix(".part")
                part.write_text(json.dumps(results, indent=1) + "\n")
                part.replace(RESULTS)
                del layers
                shutil.rmtree(Path(folder) / f"round_{seed}", ignore_errors=True)
    report()


def report() -> None:
    results = json.loads(RESULTS.read_text())
    print(f"{'round':24} {'exact':5} {'orig s':>7} {'fast s':>7} {'ctrl':>6} {'real':>6} {'ctrl cands':>10} {'det':>4}")
    for k, r in results.items():
        print(f"{k:24} {str(r['exact']):5} {r['original_s']:7.1f} {r['fast_s']:7.1f} "
              f"{r['controls_run']:>2}/{r['controls_total']:<3} {r['real_candidates']:6} {r['control_candidates']:10} {r['detections']:4}")
    n = len(TILES) * 3
    ok = len(results) == n and all(r["exact"] for r in results.values())
    print(f"{len(results)} of {n} rounds, verdict:", "PASS" if ok else "FAIL" if len(results) == n else "incomplete")


if __name__ == "__main__":
    {"freeze": freeze, "run": run, "report": report}[sys.argv[1]]()
