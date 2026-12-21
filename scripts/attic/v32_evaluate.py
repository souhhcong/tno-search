"""Frozen evaluation of the unchanged v27 "three" search against exact v23, after validation 2 passed.

    .venv/bin/python -B scripts/decam_multi_season/v32_evaluate.py plan     # writes plans/v32_three_evaluation.json
    .venv/bin/python -B scripts/decam_multi_season/v32_evaluate.py freeze
    V10_DEVICE=metal .venv/bin/python -B scripts/decam_multi_season/v32_evaluate.py run
    .venv/bin/python -B scripts/decam_multi_season/v32_evaluate.py report

Both arms search the same masked maps. Per tile there is one clean round (real search, reversed parallax and 30
night shuffles, timed) that sets each arm's own cutoff at 5 false alarms per square degree. Then four rounds of
150 raw-image fakes at 250-2,000 AU and four at 180-250 AU (gravity orbits, KBO colours, empirical star shapes),
matched within 2 arcsec at their light-time positions. The baseline is v17_fast with the exact v23 anchor scan.
The first validation (plans/v27_three_validation.json) failed near_no_loss; the user chose on 19 Dec 2026 to
accept up to a 5% loss at 180-250 AU; validation 2 (plans/v31_three_validation.json) passed with those criteria.
This evaluation uses the same criteria on a separate fresh sample. The search code is unchanged.
"""
from __future__ import annotations

from contextlib import contextmanager
import hashlib
import json
import os
from pathlib import Path
import statistics
import sys
import time

import numpy as np

HERE = Path(__file__).resolve().parent
PLAN = HERE / "plans" / "v32_three_evaluation.json"
BENCH = HERE.parents[1] / "data" / "decam_multi_season" / "bench"
FREEZE = PLAN.with_suffix(".freeze.json")
CODE = [
    "decam_multi_season/v32_evaluate.py", "decam_multi_season/v27_bands.py", "decam_multi_season/v26_search.py",
    "decam_multi_season/v26_direct.metal", "decam_multi_season/v26_local.m", "decam_multi_season/v26_bench.py",
    "decam_multi_season/v25_bench.py", "decam_multi_season/v24_dev.py", "decam_multi_season/v23_gpu.py",
    "decam_multi_season/v23_metal.m", "decam_multi_season/v23_metal.metal",
    "decam_multi_season/v17_gpu.py", "decam_multi_season/v17_metal.m", "decam_multi_season/v17_metal.metal",
    "decam_multi_season/v17_search.py", "decam_multi_season/v17_clean.py", "decam_multi_season/v17_kernel.c",
    "decam_multi_season/v17_bench.py", "decam_multi_season/v13_gpu.py", "decam_multi_season/v13_multiseason.py",
    "decam_multi_season/v17_build_worker.py", "decam_multi_season/v17_template.py", "decam_multi_season/v17_maps.py",
    "decam_multi_season/multiseason_search_v17.py", "decam_multi_season/tile5.py", "decam_multi_season/prepare.py",
    "decam_multi_season/metrics.py", "decam_multi_season/harness.py", "common/orbits.py", "common/psf_stamps.py",
    "common/v16_process.py", "common/v10_process.py", "common/v10_prep_gpu.py", "common/v10_prep.m",
    "common/v10_prep.metal", "common/v9/code/s2_process.py", "common/v9/code/s2_common.py",
]
TILES = ("e1_t-05+02", "e1_t-03+03", "e1_t+00+00", "e1_t-02+00", "c3_t-03+01", "c3_t-05+03")
CRITERIA = {
    "main_no_loss": "250-2,000 AU fakes, all tiles pooled: three finds at least 98% as many as v23 and the one-sided "
                    "paired test of three finding fewer has p_worse >= 0.05",
    "near_bounded_loss": "180-250 AU fakes, all tiles pooled: three finds at least 95% as many as v23",
    "clean_sky": "on every tile, three has at most one more real-sky detection above its cutoff than v23",
    "speed": "the median over tiles of v23 clean-round seconds / three clean-round seconds (real search plus all "
             "31 controls, same process, same maps) is at least 5",
}


def scripts():
    return HERE.parent


def digest(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def seeds(i):
    """Distinct fixed seeds per tile. Main rounds then near rounds."""
    first = 20294100 + 10 * (i + 1)
    return list(range(first + 1, first + 5)), list(range(first + 5, first + 9))


def make_plan():
    from v27_bands import ARMS

    if PLAN.exists():
        raise SystemExit("plan exists")
    plan = dict(
        folder="evaluate_v27_three",
        version="v27_three",
        baseline="v17_fast with the exact v23 anchor scan (parity set 15/15)",
        setting=ARMS["three"],
        status="evaluation: fresh sky; a pass makes v27_three eligible for production, which still needs the user's yes",
        previous="validation 1 failed near_no_loss; validation 2 (plans/v31_three_validation.json) passed with these criteria",
        pick_rule=("Fixed before any run, 19 Dec 2026, after validation 2: tiles with every image on this Mac and no "
                   "entry in development.json, any freeze or any earlier plan, two per regime, highest coverage first. "
                   "E1 five-season (every unused one borders a used tile): e1_t-05+02 (87%) and e1_t-03+03 (84%), not "
                   "adjacent to each other. E1 three-season, no used tile within one tile: e1_t+00+00 and e1_t-02+00 "
                   "(87%); e1_t+00+04 (87%) was skipped because 60 of its images are not on this Mac. Non-E1: the only "
                   "unused tiles at least two tiles from any used one at >= 40% coverage, c3_t-03+01 (47%) and "
                   "c3_t-05+03 (43%), which also test partly covered tiles. Six tiles give 3,600 fakes per band. They "
                   "cannot show how C2 behaves."),
        tiles={t: dict(zip(("main", "near"), seeds(i))) for i, t in enumerate(TILES)},
        fakes_per_round=150, dist_au=dict(main=[250.0, 2000.0], near=[180.0, 250.0]), orbit_mode="gravity",
        color_mode="kbo", op_far_per_deg2=5.0, match_arcsec=2.0, light_time=True, shuffles=30,
        criteria=CRITERIA,
        verdict="v27_three passes this evaluation only if all four criteria pass. Depth and per-tile results are reported without criteria.",
    )
    PLAN.write_text(json.dumps(plan, indent=1) + "\n")
    print("wrote", PLAN)


def freeze():
    if FREEZE.exists():
        raise SystemExit("already frozen")
    plan = json.loads(PLAN.read_text())
    if plan["criteria"] != CRITERIA or list(plan["tiles"]) != list(TILES):
        raise SystemExit("plan and runner disagree")
    dev = json.loads((HERE / "development.json").read_text())
    if used := [t for t in TILES if t in dev]:
        raise SystemExit(f"development tiles: {used}")
    files = {f: digest(scripts() / f) for f in CODE}
    doc = dict(plan=digest(PLAN), code=files, at=time.strftime("%Y-%m-%d %H:%M:%S"))
    FREEZE.write_text(json.dumps(doc, indent=1) + "\n")
    out = output(plan)
    out.mkdir(parents=True, exist_ok=False)
    # harness.history() reads bench/*/freeze.json, so later plans see these tiles as used.
    (out / "freeze.json").write_text(json.dumps(dict(doc, tiles={t: plan["folder"] for t in TILES}), indent=1) + "\n")
    print("frozen", len(files), "files")


def check_frozen():
    if not FREEZE.exists():
        raise SystemExit("freeze the plan first")
    saved = json.loads(FREEZE.read_text())
    changed = [f for f, h in saved["code"].items() if digest(scripts() / f) != h]
    if digest(PLAN) != saved["plan"] or changed:
        raise SystemExit(f"changed since freeze: plan={digest(PLAN) != saved['plan']} code={changed}")


def output(plan):
    return BENCH / plan["folder"]


def run():
    if os.environ.get("V10_DEVICE") != "metal" or os.environ.get("V24_LIBRARY", "v23") != "v23":
        raise SystemExit("V10_DEVICE=metal and the v23 reference are required")
    check_frozen()
    plan = json.loads(PLAN.read_text())
    if (output(plan) / "report.json").exists():
        raise SystemExit("finished runs are locked")
    import v26_bench
    import v27_bands
    from decam_multi_season import v13_gpu

    dev = v26_bench.configure()  # v23 reference library, v26 bank and linker, no CPU fallback
    if v13_gpu.scan_anchor_gpu.__name__ != "reject":
        raise RuntimeError("the CPU anchor fallback is still reachable")
    regular = dev.knobs

    @contextmanager
    def knobs(setting):
        with regular(setting) as cfg, v27_bands.enabled(setting):
            yield cfg

    dev.knobs, dev.VARIANTS = knobs, {"base": {}, "three": plan["setting"]}
    if dev.VARIANTS["three"] != v27_bands.ARMS["three"]:
        raise RuntimeError("setting differs from v27_bands")
    dev.OUT = output(plan)
    draw = dev.night.draw_population
    near = set()

    def population(**kwargs):
        if kwargs["seed"] in near:
            if kwargs["n"] != plan["fakes_per_round"]:
                raise ValueError("unexpected injection request")
            return draw(**(kwargs | {"dist_range": tuple(plan["dist_au"]["near"])}))
        return draw(**kwargs)

    dev.night.draw_population = population
    with dev.night.Builder(keep=True) as builder:
        for i, tile in enumerate(TILES):
            check_frozen()
            dev.night.check_disk_reserve(27_000_000_000)
            s = plan["tiles"][tile]
            near.clear()
            near.update(s["near"])
            dev.FAKE_SEEDS = tuple(s["main"] + s["near"])
            order = list(dev.VARIANTS)
            dev.run_tile(tile, builder, order[i % 2:] + order[:i % 2])
            if builder.fallbacks:
                raise RuntimeError("map worker restarted")
    report(save=True)


def report(save=False):
    import v24_dev as dev
    from decam_multi_season.metrics import BOX_AREA_DEG2, far_threshold
    from harness import paired

    plan = json.loads(PLAN.read_text())
    out = output(plan)
    rows = {f"{r['field']}_{r['tile']}": r for r in json.loads((dev.night.HOME / "tiles.json").read_text())}
    found = {a: dict(main=[], near=[]) for a in ("base", "three")}
    mags = dict(main=[], near=[])
    tiles = {}
    for tile in TILES:
        s = plan["tiles"][tile]
        dev.night.use(rows[tile], folder=str(out / tile / "rounds"))
        stats = tiles[tile] = {}
        fakes = {g: dev.t5.fake_rows(tuple(s[g]), light_time=True) for g in ("main", "near")}
        for g, fs in fakes.items():
            lo, hi = plan["dist_au"][g]
            if len(fs) != 4 * plan["fakes_per_round"] or any(not lo <= f["dist_au"] <= hi for f in fs):
                raise ValueError(f"{tile}: wrong {g} injections")
            mags[g] += [f["mag_r"] for f in fs]
        for arm in ("base", "three"):
            clean = json.loads((out / tile / arm / "round_0.json").read_text())
            parts = clean["parts"]
            if set(parts) != {"real", "anti", *(f"shuffle_{i}" for i in range(plan["shuffles"]))}:
                raise ValueError("incomplete controls")
            ctrl = [c["score"] for label, cs in parts.items() if label != "real" for c in cs]
            cut, achieved, n = far_threshold(ctrl, 31 * clean["covered"] * BOX_AREA_DEG2, plan["op_far_per_deg2"])
            stats[arm] = dict(seconds=clean["seconds"], covered=clean["covered"], cutoff=round(float(cut), 3),
                              controls_above=n, achieved_far=achieved,
                              sky_above=sum(c["score"] > cut for c in parts["real"]))
            for g, fs in fakes.items():
                by = {seed: json.loads((out / tile / arm / f"round_{seed}.json").read_text())["parts"]["real"]
                      for seed in s[g]}
                hit = [any(c["score"] > cut and np.hypot(c["e0"] - f["e0"], c["n0"] - f["n0"]) < plan["match_arcsec"]
                           for c in by[f["seed"]]) for f in fs]
                found[arm][g] += hit
                stats[arm][f"found_{g}"] = int(sum(hit))
        stats["speedup"] = stats["base"]["seconds"] / stats["three"]["seconds"]
    pair = {g: paired(np.array(found["base"][g]), np.array(found["three"][g]), np.array(mags[g])) for g in ("main", "near")}
    speed = statistics.median(t["speedup"] for t in tiles.values())
    verdict = dict(
        main_no_loss=pair["main"]["new"] >= .98 * pair["main"]["base"] and pair["main"]["p_worse"] >= .05,
        near_bounded_loss=pair["near"]["new"] >= .95 * pair["near"]["base"],
        clean_sky=all(t["three"]["sky_above"] <= t["base"]["sky_above"] + 1 for t in tiles.values()),
        speed=speed >= 5.0,
    )
    result = dict(plan=plan["folder"], paired=pair, median_speedup=speed, criteria=verdict, passed=all(verdict.values()),
                  tiles=tiles)
    if save:
        (out / "report.json").write_text(json.dumps(result, indent=1) + "\n")
    print(json.dumps(result, indent=1))
    return result


if __name__ == "__main__":
    sys.path.insert(0, str(HERE))
    commands = dict(plan=make_plan, freeze=freeze, run=run, report=report)
    if sys.argv[1:2] and sys.argv[1] in commands:
        commands[sys.argv[1]]()
    else:
        raise SystemExit(__doc__)
