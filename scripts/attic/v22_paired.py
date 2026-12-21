"""Paired fake recovery: per-tile v20 maps against v22 field strips, with the same fakes and the same v17 search.

Exploratory, on retired C2 tiles. Both arms get identical raw-image fakes (empirical star shapes, KBO colours,
gravity) with identical injection noise, the same night shuffles and the same control area. Each arm sets its own
cutoff at five false alarms per square degree. Fakes are matched with light time.

    .venv/bin/python -B scripts/decam_multi_season/v22_paired.py plan      # writes plans/v22_paired.json
    .venv/bin/python -B scripts/decam_multi_season/v22_paired.py freeze
    V10_DEVICE=metal .venv/bin/python -B scripts/decam_multi_season/v22_paired.py run
    .venv/bin/python -B scripts/decam_multi_season/v22_paired.py report

Tiles in one group must have disjoint 2015/2017 windows, so a v22 field build can carry all their fakes without
any tile seeing another's. Each group is a separate field build per round.
"""
from __future__ import annotations

from dataclasses import replace
import gc
import hashlib
import json
import os
from pathlib import Path
import shutil
import sys
import time

import numpy as np

HERE = Path(__file__).resolve().parent
PLAN = HERE / "plans" / "v22_paired.json"
FREEZE = PLAN.with_suffix(".freeze.json")
CODE = [
    "decam_multi_season/v22_paired.py", "decam_multi_season/v22_field.py", "decam_multi_season/v22_builder.py",
    "decam_multi_season/v21_grid.py", "decam_multi_season/v21_compare.py", "decam_multi_season/v20_builder.py",
    "decam_multi_season/v19_builder.py", "decam_multi_season/v19_bench_maps.py",
    "decam_multi_season/v17_build_worker.py", "decam_multi_season/v17_template.py", "decam_multi_season/v17_maps.py",
    "decam_multi_season/v17_search.py", "decam_multi_season/v17_clean.py", "decam_multi_season/v17_bench.py",
    "decam_multi_season/multiseason_search_v17.py", "decam_multi_season/tile5.py", "decam_multi_season/prepare.py",
    "decam_multi_season/metrics.py", "decam_multi_season/harness.py", "common/orbits.py", "common/psf_stamps.py",
    "common/v20_stream.py", "common/v20_decode.py", "common/v20_decode.c", "common/v19_maps.py",
    "common/v19_maps.m", "common/v19_maps.metal", "common/v16_process.py", "common/v10_process.py",
    "common/v10_prep_gpu.py", "common/v10_prep.m", "common/v10_prep.metal", "common/v9/code/s2_process.py",
    "common/v9/code/s2_common.py",
]


def scripts():
    return HERE.parent


def digest(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


# --- plan ---------------------------------------------------------------------------------------

TILE = "t+02-06"


def make_plan():
    if PLAN.exists():
        raise SystemExit(f"{PLAN} exists; a plan is written once")
    plan = dict(
        folder="v22_paired_c2",
        purpose="Does building maps with the v22 field-wide strip builder lose fakes compared with per-tile v20 "
                "maps, with the same fakes, detector (v17_tier1_v2_d12, the C2 night-search preset), shuffles "
                "and control area?",
        status="exploratory: every C2 tile is a retired development tile; a pass only makes v22 maps eligible "
               "for a fresh-sky validation as a map-builder change",
        pick_rule="One tile, chosen before any fake was injected, as the worst case for v22: t+02-06 is a field "
                  "corner whose 2016 and 2015/2017 windows each span several strips and whose search box held "
                  "blank strip rows before the field-wide band-night rule (the most of any C2 tile in the map-only "
                  "benchmark c2_20261219_104218.json). After that rule its box coverage matches the per-tile maps "
                  "in every night (diag_edge). Seams, per-strip normalization and the edge are all inside its box.",
        groups={"edge": [TILE]},
        seeds={TILE: dict(main=[20290101, 20290102, 20290103, 20290104], near=[])},
        noise_seeds=dict(main=[20290001, 20290002, 20290003, 20290004], near=[]),
        fakes_per_round=150,
        dist_au=dict(main=[250.0, 2000.0], near=[180.0, 250.0]),
        orbit_mode="gravity",
        color_mode="kbo",
        preset="v17_tier1_v2_d12",
        op_far_per_deg2=5.0,
        match_arcsec=2.0,
        light_time=True,
        shuffles=30,
        criteria={
            "main_no_loss": "the 600 fakes at 250-2000 AU: v22 finds at least 98% as many as the per-tile maps, "
                            "and the one-sided paired binomial test of v22 finding fewer has p >= 0.05",
            "clean_sky": "v22 has at most one more real-sky detection above its cutoff than the per-tile maps",
        },
        verdict="v22 maps pass only if both criteria pass. Depth and season-count results are reported without "
                "criteria. One tile cannot show how interior tiles behave.",
    )
    PLAN.write_text(json.dumps(plan, indent=1) + "\n")
    print("wrote", PLAN)


def freeze():
    if FREEZE.exists():
        raise SystemExit("already frozen")
    files = {f: digest(scripts() / f) for f in CODE}
    FREEZE.write_text(json.dumps(dict(plan=digest(PLAN), code=files, at=time.strftime("%Y-%m-%d %H:%M:%S")),
                                 indent=1) + "\n")
    print("frozen", len(files), "files")


def check_frozen():
    if not FREEZE.exists():
        raise SystemExit("freeze the plan first")
    saved = json.loads(FREEZE.read_text())
    changed = [f for f, h in saved["code"].items() if digest(scripts() / f) != h]
    if digest(PLAN) != saved["plan"] or changed:
        raise SystemExit(f"changed since freeze: plan={digest(PLAN) != saved['plan']} code={changed}")


# --- shared pieces ------------------------------------------------------------------------------

def context():
    from v19_bench_maps import night
    from v21_grid import layout

    tiles = {r["tile"]: r for r in json.loads((night.HOME / "tiles.json").read_text()) if r["field"] == "c2"}
    centre, pad = layout([(r["ra"], r["dec"]) for r in tiles.values()])
    return night, tiles, centre, pad


def truth_for(plan, layers, row, part, i):
    """Fakes of one tile and round, drawn over every field exposure. The noise seed is shared by all tiles of
    the round, so both arms draw the same injection noise in each CCD."""
    from common.orbits import draw_population

    from v19_bench_maps import night

    seed = plan["seeds"][row["tile"]][part][i]
    exps = [(k, im) for L in layers.values() for k, (im, _, _) in L.plan.items()]
    truth = draw_population(
        n=plan["fakes_per_round"], seed=seed, field_ra=row["ra"], field_dec=row["dec"], mjd_ref=night.t5.REF,
        exp_keys=[k for k, _ in exps], mjds=np.array([im["mjd_obs"] for _, im in exps], dtype=float),
        bands=[im["ifilter"][0] for _, im in exps], mag_range=night.t5.MAG_RANGE,
        dist_range=tuple(plan["dist_au"][part]), color_mode=plan["color_mode"], orbit_mode=plan["orbit_mode"])
    truth["meta"]["seed"] = plan["noise_seeds"][part][i]
    truth["meta"]["draw_seed"] = seed
    return truth


def merged(truths):
    """One truth for a group: ids made unique by the tile's position in the group."""
    out = dict(meta=dict(truths[0]["meta"]), fakes=[])
    if len({t["meta"]["seed"] for t in truths}) != 1:
        raise ValueError("a round needs one noise seed")
    for k, t in enumerate(truths):
        out["fakes"] += [{**f, "id": 100000 * (k + 1) + f["id"]} for f in t["fakes"]]
    return out


def to_local(project, en):
    """Invert v21_compare.transport (shared to local offsets) by Newton steps. en: (n, 2)."""
    en = np.atleast_2d(np.asarray(en, float))
    guess = en.copy()
    for _ in range(4):
        f = project(guess) - en
        jac = np.empty((len(en), 2, 2))
        for k in range(2):
            step = np.zeros(2)
            step[k] = 1e-3
            jac[:, :, k] = (project(guess + step) - project(guess - step)) / 2e-3
        guess -= np.linalg.solve(jac, f[..., None])[..., 0]
    return guess


def searches(night, row, layers, controls, transform=None):
    """v17 real search on masked maps, plus anti and 30 shuffles when controls. Candidates as tile-local dicts."""
    cfg = night.CFG
    layers, _ = night.mask_static_residuals(layers, z_thr=cfg.static_z_thr, dilate_px=cfg.static_dilate_px,
                                            var_slack=cfg.static_var_slack, in_place=True)
    cfg = replace(cfg, static_mask=False)
    out = {}
    if controls:
        orders = night.t5.layer_perms(layers)
        if len(orders) != 30:
            raise ValueError("expected 30 shuffles")
        with night.ControlBatch(layers) as batch:
            out["clean"] = night._run_v17(layers, cfg, batch=batch)
            out["anti"] = night._run_v17(layers, cfg, anti=True, batch=batch)
            for i, order in enumerate(orders):
                out[f"shuffle_{i}"] = night._run_v17(layers, cfg, order=order, batch=batch)
    else:
        out["fakes"] = night._run_v17(layers, cfg)
    result = {}
    for part, cands in out.items():
        rows = [dict(score=float(c["score"]), e0=float(c["e0"]), n0=float(c["n0"]),
                     dist_au=float(c.get("dist_au", 0.0))) for c in cands]
        if transform and rows:
            local = transform(np.array([[c["e0"], c["n0"]] for c in rows]))
            for c, (e, n) in zip(rows, local):
                c["e0"], c["n0"] = float(e), float(n)
        result[part] = rows
    return result


def save(folder, arm, tile, label, result, seconds):
    path = folder / "runs" / arm / tile / f"{label}.json"
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(dict(seconds=seconds, parts=result)))


def done(folder, arm, tile, label):
    return (folder / "runs" / arm / tile / f"{label}.json").is_file()


def rounds(plan):
    yield "clean", None, 0, 0
    for part in ("main", "near"):
        for i in range(len(plan["noise_seeds"][part])):
            yield f"{part}_{i}", part, i, plan["noise_seeds"][part][i]


# --- arms ---------------------------------------------------------------------------------------

def run_reference(plan, folder, night, tiles, layers):
    """Per-tile v20 builds, as the night run makes them, one round at a time."""
    from v20_builder import Builder

    with Builder(keep=True) as builder:
        for tile in (t for names in plan["groups"].values() for t in names):
            row = tiles[tile]
            for label, part, i, seed in rounds(plan):
                if done(folder, "tile", tile, label):
                    continue
                night.t5._CENTRES.clear()
                night.use(row, folder=str(folder / "tile" / tile))
                truth = {"meta": {}, "fakes": []} if part is None else truth_for(plan, layers, row, part, i)
                t = time.perf_counter()
                paths = night._build_round(seed, truth, night.t5.T.others, builder)
                if builder.fallbacks:
                    raise RuntimeError("Metal worker restarted; stopping")
                build = time.perf_counter() - t
                t = time.perf_counter()
                maps = night.load_fast(paths)
                timing = dict(build=build)
                if part is None:  # one control area for both arms: this tile's own 2016 footprint
                    timing["covered"] = float(night._covered_fraction(row, maps[0]))
                result = searches(night, row, maps, part is None)
                save(folder, "tile", tile, label, result, dict(timing, search=time.perf_counter() - t))
                for p in paths.values():
                    p.unlink()
                gc.collect()
                print("tile", tile, label, round(build, 1), flush=True)


def run_field(plan, folder, night, tiles, layers, centre):
    """v22 field strips, one build per group and round, each tile searched as soon as its windows exist."""
    from decam_multi_season.v13_multiseason import SeasonLayer, _season_id_from_mjd
    from v21_compare import parallax, transport
    from v21_grid import PIX
    from v22_builder import Builder
    from v22_field import build_layer

    with Builder(keep=True) as builder:
        for group, names in plan["groups"].items():
            for label, part, i, seed in rounds(plan):
                if all(done(folder, "field", t, label) for t in names):
                    continue
                truth = None if part is None else merged([truth_for(plan, layers, tiles[t], part, i) for t in names])
                work = folder / "field_work" / group / label
                if work.exists():
                    shutil.rmtree(work)  # an interrupted round starts again
                work.mkdir(parents=True)

                def on_tile(tile, layer, mjd, psi, phi, info):
                    if layer.name == "2016":
                        np.savez(work / f"{tile}_2016.npz", mjd=mjd, psi=psi, phi=phi, origin=info["origin"])
                        return
                    with np.load(work / f"{tile}_2016.npz") as z:
                        first = SeasonLayer("2016", z["mjd"], z["psi"], z["phi"], *map(float, z["origin"]), PIX,
                                            _season_id_from_mjd(z["mjd"]))
                    (work / f"{tile}_2016.npz").unlink()
                    second = SeasonLayer("15_17", mjd, psi, phi, *map(float, info["origin"]), PIX,
                                         _season_id_from_mjd(mjd))
                    row = tiles[tile]
                    local = (row["ra"], row["dec"])
                    night.use(row, folder=str(folder / "field" / tile))
                    t = time.perf_counter()
                    with parallax(local, centre):
                        result = searches(night, row, [first, second], part is None,
                                          transform=lambda en: to_local(transport(local, centre), en))
                    save(folder, "field", tile, label, result,
                         dict(build_group=None, search=time.perf_counter() - t, group=group))
                    print("field", tile, label, flush=True)

                t = time.perf_counter()
                for name in ("2016", "15_17"):
                    build_layer(layers[name], work, builder, 19e6, on_tile, wanted=set(names), truth=truth, seed=seed)
                timing = time.perf_counter() - t
                (folder / "runs" / "field" / f"build_{group}_{label}.json").write_text(json.dumps(dict(seconds=timing)))
                shutil.rmtree(work)
                print("field group", group, label, round(timing, 1), flush=True)


def run():
    from v19_bench_maps import night as _night  # noqa: F401  (sets V10_DEVICE and paths)
    from v22_field import Layer

    if os.environ.get("V10_DEVICE") != "metal":
        raise SystemExit("V10_DEVICE=metal required")
    check_frozen()
    plan = json.loads(PLAN.read_text())
    night, tiles, centre, pad = context()
    folder = night.HOME.parent / "bench" / plan["folder"]
    if (folder / "report.json").exists():
        raise SystemExit("already run; it runs once")
    folder.mkdir(parents=True, exist_ok=True)
    night.check_disk_reserve(36_000_000_000)
    sources = [str(night.DATA / "common/field_runs/c2/raw"), str(night.DATA / night.C2[0][2])]
    with night.images(*sources):
        layers = {name: Layer(name, list(tiles.values()), centre, pad) for name in ("2016", "15_17")}
        run_reference(plan, folder, night, tiles, layers)
        check_frozen()
        run_field(plan, folder, night, tiles, layers, centre)
    check_frozen()
    report(save_report=True)


# --- report -------------------------------------------------------------------------------------

def report(save_report=False, plan=None, folder=None):
    from harness import paired
    from v19_bench_maps import night as _night  # noqa: F401
    from decam_multi_season.metrics import BOX_AREA_DEG2, far_threshold

    plan = plan or json.loads(PLAN.read_text())
    night, tiles, centre, pad = context()
    folder = folder or night.HOME.parent / "bench" / plan["folder"]
    t5 = night.t5
    rows_all, clean_above, per_tile = [], {"tile": 0, "field": 0}, {}
    for group, names in plan["groups"].items():
        for tile in names:
            row = tiles[tile]
            night.use(row, folder=str(folder / "tile" / tile))
            covered = json.loads((folder / "runs" / "tile" / tile / "clean.json").read_text())["seconds"]["covered"]
            area = 31 * covered * BOX_AREA_DEG2
            fakes = {}
            for part in ("main", "near"):
                seeds = [plan["noise_seeds"][part][i] for i in range(len(plan["noise_seeds"][part]))]
                fakes[part] = t5.fake_rows(tuple(seeds), light_time=plan["light_time"])
            stats = dict(group=group)
            for arm in ("tile", "field"):
                base = folder / "runs" / arm / tile
                clean = json.loads((base / "clean.json").read_text())["parts"]
                ctrl = [c["score"] for p, cs in clean.items() if p != "clean" for c in cs]
                cut, far, above = far_threshold(ctrl, area, plan["op_far_per_deg2"])
                real = sum(c["score"] > cut for c in clean["clean"])
                clean_above[arm] += real
                stats[arm] = dict(cutoff=cut, achieved_far=far, controls_above=above, real_above=real)
                for part, rows in fakes.items():
                    by_round = {plan["noise_seeds"][part][i]: json.loads((base / f"{part}_{i}.json").read_text())
                                ["parts"]["fakes"] for i in range(len(plan["noise_seeds"][part]))}
                    for f in rows:
                        best = max((c["score"] for c in by_round[f["seed"]]
                                    if np.hypot(c["e0"] - f["e0"], c["n0"] - f["n0"]) < plan["match_arcsec"]),
                                   default=None)
                        f[f"found_{arm}"] = best is not None and best > cut
                        near = [np.hypot(c["e0"] - f["e0"], c["n0"] - f["n0"]) for c in by_round[f["seed"]]]
                        f[f"offset_{arm}"] = float(min(near, default=np.inf))
            for part, rows in fakes.items():
                for f in rows:
                    f.update(tile=tile, group=group, part=part)
                rows_all += rows
                a = np.array([f["found_tile"] for f in rows], dtype=bool)
                b = np.array([f["found_field"] for f in rows], dtype=bool)
                stats[part] = paired(a, b, np.array([f["mag_r"] for f in rows]))
            per_tile[tile] = stats
            print(tile, group, {k: v for k, v in stats.items() if k != "group"}, flush=True)

    def pooled(sel):
        rows = [f for f in rows_all if sel(f)]
        return paired(np.array([f["found_tile"] for f in rows], dtype=bool),
                      np.array([f["found_field"] for f in rows], dtype=bool),
                      np.array([f["mag_r"] for f in rows]))

    out = dict(rows=rows_all, per_tile=per_tile, clean_above=clean_above, pooled={
        "main": pooled(lambda f: f["part"] == "main"), "near": pooled(lambda f: f["part"] == "near"),
        **{f"main_{g}": pooled(lambda f, g=g: f["part"] == "main" and f["group"] == g) for g in plan["groups"]},
        **{f"main_seasons_{s}": pooled(lambda f, s=s: f["part"] == "main" and f["seasons"] == s) for s in (1, 2, 3)},
    })

    def no_loss(g):
        return g["p_worse"] >= 0.05 and g["new"] >= 0.98 * g["base"]

    checks = dict(main_no_loss=lambda: no_loss(out["pooled"]["main"]),
                  near_no_loss=lambda: no_loss(out["pooled"]["near"]),
                  clean_sky=lambda: clean_above["field"] <= clean_above["tile"] + 1)
    out["criteria"] = {name: checks[name]() for name in plan["criteria"]}
    out["pass"] = all(out["criteria"].values())
    print(json.dumps({k: out[k] for k in ("pooled", "clean_above", "criteria", "pass")}, indent=1))
    if save_report:
        (folder / "report.json").write_text(json.dumps(out, indent=1))


if __name__ == "__main__":
    sys.path.insert(0, str(HERE))
    command = sys.argv[1] if len(sys.argv) > 1 else ""
    {"plan": make_plan, "freeze": freeze, "run": run, "report": lambda: report()}.get(
        command, lambda: sys.exit(__doc__))()
