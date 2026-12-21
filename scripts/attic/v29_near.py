"""Development sweep to fix v27_three's 180-250 AU loss. Six registered development tiles. Local, exploratory.

    V10_DEVICE=metal .venv/bin/python -B scripts/decam_multi_season/v29_near.py run
    .venv/bin/python -B scripts/decam_multi_season/v29_near.py report RUN

base and three are copied from their earlier identical runs (v28 and the failed validation) and every new arm runs
on rebuilt maps with the same seeds. Each arm cuts at its own 5 false alarms per deg² from its own 31 controls.
"""
from __future__ import annotations

from contextlib import contextmanager
import json
from pathlib import Path
import shutil
import sys
import time

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))

from v27_bands import ARMS as BANDS  # noqa: E402

THREE = BANDS["three"]


def near_band(**first):
    bands = [list(b) for b in THREE["bands"]]
    bands[0] = [first.get("upper", 350), first.get("spacing", 3.), first.get("shortlist", 7500), first.get("count", 1800)]
    return bands


ARMS = {
    "base": {},
    "three": THREE,
    "p5": {k: v for k, v in THREE.items() if k != "planes"},
    "p5k8": {k: v for k, v in THREE.items() if k not in ("planes", "k0")},
    "near_big": dict(THREE, bands=near_band(shortlist=15000, count=3600)),
    "near_fine": dict(THREE, bands=near_band(spacing=2.)),
}
OLD = ("c2_t-04+00", "c2_t+02+06", "c3_t+03-03")
NEW = ("e1_t-03+02", "e1_t-01+02", "x3_t-03-04")
BENCH = HERE.parents[1] / "data" / "decam_multi_season" / "bench"  # tile5.BENCH moves with night.use()


def seeds(tile):
    if tile in OLD:
        return [20291101, 20291102, 20291103, 20291104], [20291201, 20291202, 20291203, 20291204]
    plan = json.loads((HERE / "plans" / "v27_three_validation.json").read_text())
    return plan["tiles"][tile]["main"], plan["tiles"][tile]["near"]


def sources(bench, tile):
    """Earlier saved rounds for base and three: (folder, seed) per round file."""
    main, near = seeds(tile)
    if tile in OLD:
        m, n = bench / "v28_radial" / "20261219_164041" / tile, bench / "v28_near" / "20261219_164922" / tile
        return {0: m, **{s: m for s in main}, **{s: n for s in near}}
    v = bench / "validate_v27_three" / tile
    return {s: v for s in (0, *main, *near)}


def run():
    import os
    if os.environ.get("V10_DEVICE") != "metal":
        raise SystemExit("V10_DEVICE=metal required")
    import v26_bench
    import v27_bands

    dev = v26_bench.configure()
    for tile in (*OLD, *NEW):
        if tile not in dev.DEVELOPMENT:
            raise SystemExit(f"{tile} is not a registered development tile")
    regular = dev.knobs

    @contextmanager
    def knobs(setting):
        with regular(setting) as cfg, v27_bands.enabled(setting):
            yield cfg

    dev.knobs, dev.VARIANTS = knobs, ARMS
    bench = dev.OUT.parent
    dev.OUT = bench / "v29_near" / time.strftime("%Y%m%d_%H%M%S")
    dev.OUT.mkdir(parents=True)
    print("Run", dev.OUT, flush=True)
    (dev.OUT / "settings.json").write_text(json.dumps(ARMS, indent=1) + "\n")
    draw = dev.night.draw_population
    near = set()

    def population(**kwargs):
        return draw(**(kwargs | {"dist_range": (180., 250.)})) if kwargs["seed"] in near else draw(**kwargs)

    dev.night.draw_population = population
    from v20_builder import Builder  # byte-identical maps (v20_parity on C2 and five-season E1)

    with Builder(keep=True) as builder:
        for i, tile in enumerate((*OLD, *NEW)):
            dev.night.check_disk_reserve(27_000_000_000)
            main, nr = seeds(tile)
            near.clear()
            near.update(nr)
            dev.FAKE_SEEDS = tuple(main + nr)
            for seed, folder in sources(bench, tile).items():
                for arm in ("base", "three"):
                    target = dev.OUT / tile / arm
                    target.mkdir(parents=True, exist_ok=True)
                    shutil.copyfile(folder / arm / f"round_{seed}.json", target / f"round_{seed}.json")
            order = [a for a in ARMS if a not in ("base", "three")]
            dev.run_tile(tile, builder, order[i % len(order):] + order[:i % len(order)] + ["base", "three"])
            if builder.fallbacks:
                raise RuntimeError("map worker restarted")
    report(dev.OUT.name)


def report(run):
    import v24_dev as dev
    from decam_multi_season.metrics import BOX_AREA_DEG2, far_threshold
    from harness import paired

    out = BENCH / "v29_near" / run
    rows = {f"{r['field']}_{r['tile']}": r for r in json.loads((dev.night.HOME / "tiles.json").read_text())}
    found = {a: dict(main=[], near=[]) for a in ARMS}
    mags = dict(main=[], near=[])
    tiles = {}
    for tile in (*OLD, *NEW):
        main, nr = seeds(tile)
        groups = dict(main=main, near=nr)
        dev.night.use(rows[tile], folder=str(out / tile / "rounds"))
        fakes = {g: dev.t5.fake_rows(tuple(s), light_time=True) for g, s in groups.items()}
        for g, fs in fakes.items():
            lo, hi = (180, 250) if g == "near" else (250, 2000)
            if len(fs) != 600 or any(not lo <= f["dist_au"] <= hi for f in fs):
                raise ValueError(f"{tile}: wrong {g} injections")
            mags[g] += [f["mag_r"] for f in fs]
        stats = tiles[tile] = {}
        for arm in ARMS:
            clean = json.loads((out / tile / arm / "round_0.json").read_text())
            ctrl = [c["score"] for label, cs in clean["parts"].items() if label != "real" for c in cs]
            cut = far_threshold(ctrl, 31 * clean["covered"] * BOX_AREA_DEG2, 5.0)[0]
            stats[arm] = dict(seconds=clean["seconds"], cutoff=round(float(cut), 3),
                              sky_above=sum(c["score"] > cut for c in clean["parts"]["real"]))
            for g, fs in fakes.items():
                by = {s: json.loads((out / tile / arm / f"round_{s}.json").read_text())["parts"]["real"] for s in groups[g]}
                hit = [any(c["score"] > cut and np.hypot(c["e0"] - f["e0"], c["n0"] - f["n0"]) < 2.0 for c in by[f["seed"]])
                       for f in fs]
                found[arm][g] += hit
                stats[arm][g] = int(sum(hit))
    summary = {}
    for arm in ARMS:
        s = summary[arm] = {g: int(np.sum(found[arm][g])) for g in ("main", "near")}
        s["seconds"] = round(sum(t[arm]["seconds"] for t in tiles.values()), 1)
        s["speed"] = [round(t["base"]["seconds"] / t[arm]["seconds"], 2) for t in tiles.values()]
        s["median_speed"] = float(np.median(s["speed"]))
        s["sky"] = [t[arm]["sky_above"] for t in tiles.values()]
        if arm != "base":
            for g in ("main", "near"):
                s[f"vs_base_{g}"] = paired(np.array(found["base"][g]), np.array(found[arm][g]), np.array(mags[g]))
                if arm != "three":
                    s[f"vs_three_{g}"] = paired(np.array(found["three"][g]), np.array(found[arm][g]), np.array(mags[g]))
    (out / "report.json").write_text(json.dumps(dict(summary=summary, tiles=tiles), indent=1) + "\n")
    for arm, s in summary.items():
        line = f"{arm:10s} main {s['main']:4d} near {s['near']:4d} median speed {s['median_speed']:5.2f}x {s['speed']} sky {s['sky']}"
        for g in ("main", "near"):
            if f"vs_base_{g}" in s:
                p = s[f"vs_base_{g}"]
                line += f" | {g} vs base -{p['lost']}+{p['gained']} p_worse {p['p_worse']:.3g}"
        print(line)
    return summary


if __name__ == "__main__":
    if sys.argv[1:2] == ["run"]:
        run()
    elif sys.argv[1:2] == ["report"] and len(sys.argv) == 3:
        report(sys.argv[2])
    else:
        raise SystemExit(__doc__)
