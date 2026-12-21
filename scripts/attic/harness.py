"""Run a validation or an evaluation from a plan file, against v10_baseline.

    python -B scripts/decam_multi_season/harness.py inventory    # local coverage metadata only
    python -B scripts/decam_multi_season/harness.py check  PLAN   # images present, tiles unused, disk
    python -B scripts/decam_multi_season/harness.py freeze PLAN   # record the plan and every code file
    V10_DEVICE=metal python -B scripts/decam_multi_season/harness.py run PLAN
    python -B scripts/decam_multi_season/harness.py report PLAN   # rescore without changing saved results

PLAN is a JSON file in scripts/decam_multi_season/plans/. A validation has one tile, an evaluation uses a justified sample of fresh tiles.
A run stops if the plan, the images or any frozen code file changes, also between tiles. A stopped
run continues with the first unfinished tile. A finished one cannot be run again.

Rules a plan can use, all at the cutoff for 5 false alarms per square degree:
    more_fakes   group, p_below              more fakes than the baseline, one-sided paired test
    depth        group, min_gain             50% depth at least this much deeper, in magnitudes
    not_worse    group, p_at_least, min_ratio (optional)
    clean_sky    max_peaks                   peaks above the cutoff on clean sky, all tiles together
    steady       min_better                  tiles that must improve, and none significantly worse
    identical    (against compare)           every saved search, clean, controls and fakes, equals the compare version's
    early_stop   (none)                      replaying the night runner's early stop on the clean-sky controls never
                                             stops with a bound above the full cutoff or with a clean peak above it
Groups: all, outside_e1, lt3_seasons, ge3_seasons, and near: the 180-250 AU fakes of the near_seeds rounds.

A plan can name an older version as well: "compare": {"version": ..., "preset": ...}. It searches the same maps
and shuffles, and a criterion with "against": "compare" is judged against it instead of against v10_baseline.
"runner": "fast" searches the new version as the v17_fast night runner does: every search goes through one
ControlBatch per set of masked maps, with indexed shuffles. It needs a v17 preset. The full cutoff is still
computed, since scoring fakes needs it.
"""

from __future__ import annotations

import argparse
import ast
import gc
import hashlib
import json
import os
import re
import sys
import time
from collections import Counter
from dataclasses import asdict, replace
from pathlib import Path

import numpy as np
from scipy.stats import binomtest
sys.path.insert(0, str(next(p for p in Path(__file__).resolve().parents if p.name == "scripts")))
import codepaths  # noqa: E402

REPO_ROOT = Path(__file__).resolve().parents[2]
SCRIPTS = REPO_ROOT / "scripts"
codepaths.add()

import decam_multi_season.prepare as bp  # noqa: E402
import decam_multi_season.tile5 as t5  # noqa: E402
from decam_multi_season.controls import make_derangements, run_detector, run_detector_shuffles_batch  # noqa: E402
from decam_multi_season.fields import check_disk_reserve  # noqa: E402
from decam_multi_season import dev_tiles  # noqa: E402
from decam_multi_season.metrics import _en_from_radec, _make_wcs, fit_m50  # noqa: E402
from common.orbits import draw_population  # noqa: E402
from decam_multi_season.v13_multiseason import SeasonLayer, _season_id_from_mjd  # noqa: E402
from decam_multi_season.v17_bench import PRESETS  # noqa: E402
from decam_multi_season.v17_clean import mask_static_residuals  # noqa: E402
from decam_multi_season.v17_search import ControlBatch, V17Config, search_v17  # noqa: E402
from decam_multi_season.v18_search import V18Config, search_v18  # noqa: E402

BASE = "v10_baseline"
CONFIGS = PRESETS | {"v18": V18Config()}  # what a plan can name as its preset
OP = "far_5"
MIN_FAKES = 600
GROUPS = ("all", "outside_e1", "lt3_seasons", "ge3_seasons", "near")
RULES = {
    "more_fakes": {"group", "p_below"},
    "depth": {"group", "min_gain"},
    "not_worse": {"group", "p_at_least"},
    "clean_sky": {"max_peaks"},
    "steady": {"min_better"},
    "identical": set(),
    "early_stop": set(),
}
RUNNERS = ("plain", "fast")


# --- plan ---------------------------------------------------------------------------------------

def load_plan(path: Path) -> dict:
    plan = json.loads(path.read_text())
    validate(plan)
    return plan


def validate(plan: dict) -> None:
    """Structural checks also apply to old plans used for reporting."""
    for key in ("folder", "version", "preset", "d_min", "pick_rule", "tiles", "criteria"):
        if key not in plan:
            raise SystemExit(f"plan missing {key!r}")
    if not isinstance(plan["tiles"], list) or not plan["tiles"]:
        raise SystemExit("plan needs at least one tile")
    if not isinstance(plan["criteria"], dict) or not plan["criteria"]:
        raise SystemExit("plan needs at least one pass criterion")
    if not isinstance(plan["pick_rule"], str) or not plan["pick_rule"].strip():
        raise SystemExit("describe how the tiles were selected")
    if not re.fullmatch(r"(validate|evaluate)_[\w.+-]+", plan["folder"]):
        raise SystemExit("folder must start with validate_ or evaluate_")
    if plan["preset"] not in CONFIGS:
        raise SystemExit(f"unknown preset {plan['preset']!r}")
    other = plan.get("compare")
    if other is not None and (other["preset"] not in CONFIGS or other["version"] in (BASE, plan["version"])):
        raise SystemExit("compare needs a known preset and a version name of its own")
    for version in [plan["version"]] + ([other["version"]] if other else []):
        if not re.fullmatch(r"[\w+-][\w.+-]*", version):
            raise SystemExit("use a version name without path separators")
    if plan["version"] == BASE:
        raise SystemExit("the new version needs its own name")
    if plan.get("runner", "plain") not in RUNNERS:
        raise SystemExit(f"runner must be one of {RUNNERS}")
    if plan.get("runner") == "fast" and not isinstance(CONFIGS[plan["preset"]], V17Config):
        raise SystemExit("the fast runner needs a v17 preset")
    seen = set()
    centers = set()
    for tile in plan["tiles"]:
        field, name = tile["field"], tile["name"]
        inputs = [tile["raw_2016"], *(src for _, path, raw in tile["others"] for src in (path, raw))]
        for src in inputs:
            if Path(src).is_absolute() or ".." in Path(src).parts or re.search(r"(^|[/_])e2([/_]|$)", src, re.I):
                raise SystemExit(f"{name}: invalid input path or sealed field E2")
        if field.strip().lower() == "e2":
            raise SystemExit("field E2 is sealed")
        if not re.fullmatch("[a-z][0-9]+", field) or not re.fullmatch(r"t[+-]\d{2}[+-]\d{2}", name):
            raise SystemExit("use canonical tile IDs such as e1 t-04+02")
        center = (tile["ra"], tile["dec"])
        if (field, name) in seen or center in centers:
            raise SystemExit(f"duplicate tile {field}_{name}")
        seen.add((field, name))
        centers.add(center)
        if not all(isinstance(tile.get(k), list) for k in ("seeds", "near_seeds")):
            raise SystemExit(f"{name}: provide seeds and near_seeds lists")
        seeds = tile["seeds"] + tile["near_seeds"]
        if any(type(seed) is not int or seed <= 0 for seed in seeds) or len(set(seeds)) != len(seeds):
            raise SystemExit(f"{name}: use distinct positive integer seeds across both rounds")
        if len(tile["seeds"]) * t5.N_FAKES < MIN_FAKES:
            raise SystemExit(f"{tile['name']}: at least {MIN_FAKES} fakes per tile")
    for name, rule in plan["criteria"].items():
        if not isinstance(rule, dict) or not isinstance(rule.get("rule"), str):
            raise SystemExit(f"invalid criterion {name!r}")
        need = RULES.get(rule["rule"])
        if need is None or not need <= rule.keys() or rule.get("group", "all") not in GROUPS:
            raise SystemExit(f"criterion {name!r} is not a known rule with all its settings")
        for key in (need - {"group"}) | ({"min_ratio"} & rule.keys()):
            value = rule[key]
            if type(value) not in (float, int) or not np.isfinite(value):
                raise SystemExit(f"criterion {name!r} needs a finite {key}")
            if key.startswith("p_") and not 0 < value <= 1:
                raise SystemExit(f"criterion {name!r} needs a probability in (0, 1]")
            if key in ("min_better", "max_peaks") and (type(value) is not int or value < 0):
                raise SystemExit(f"criterion {name!r} needs a nonnegative integer {key}")
        if rule.get("against", BASE) not in (BASE, "compare") or ("against" in rule and rule["rule"] in ("clean_sky", "steady", "early_stop")):
            raise SystemExit(f"criterion {name!r} cannot be judged against that")
        if rule["rule"] == "identical" and rule.get("against") != "compare":
            raise SystemExit(f"criterion {name!r} needs \"against\": \"compare\"")
        if rule.get("against") == "compare" and other is None:
            raise SystemExit(f"criterion {name!r} needs a version to compare with")
        if rule.get("group") == "near" and not all(t["near_seeds"] for t in plan["tiles"]):
            raise SystemExit(f"criterion {name!r} needs near_seeds on every tile")
        if rule.get("group") == "outside_e1" and all(t["field"] == "e1" for t in plan["tiles"]):
            raise SystemExit(f"criterion {name!r} needs tiles outside E1")


def tiles(plan: dict) -> dict[str, t5.Tile]:
    """One tile keeps its runs in the plan's folder; several get a subfolder each."""
    out = {}
    for t in plan["tiles"]:
        key = f"{t['field']}_{t['name']}"
        out[key] = t5.Tile(
            field=t["field"], name=t["name"], ra=t["ra"], dec=t["dec"], raw_2016=t["raw_2016"],
            others=tuple(tuple(o) for o in t["others"]), seeds=tuple(t["seeds"]),
            folder=plan["folder"] if len(plan["tiles"]) == 1 else f"{plan['folder']}/{key}",
            near_seeds=tuple(t["near_seeds"]), new=plan["version"], d_min=plan["d_min"], color_mode="kbo",
        )
    if len(out) != len(plan["tiles"]):
        raise SystemExit("a tile is listed twice")
    return out


def use(key: str, tile: t5.Tile) -> None:
    t5.TILES[key] = tile
    t5.use(key)


def history() -> dict[str, set[str]]:
    """Known development tiles and freezes, independent of night-search results."""
    register = dev_tiles.load()
    seen = {name: {"development"} for name in register}
    for tile in t5.TILES.values():
        seen.setdefault(f"{tile.field}_{tile.name}", set()).add(tile.folder)
    for path in t5.BENCH.glob("*/freeze.json"):
        doc = json.loads(path.read_text())
        names = list(doc.get("tiles", {})) + [str(doc.get("tile", "")).replace("/", "_")]
        for name in names:
            seen.setdefault(name, set()).add(path.parent.name)
    return seen


def used_before(plan: dict) -> dict[str, list[str]]:
    seen = history()
    reg = dev_tiles.load()
    out = {}
    for k in tiles(plan):
        other = {s for s in seen.get(k, ()) if s.split("/")[0] != plan["folder"]}
        if dev_tiles.is_retired(k, reg):
            other.add("development")
        if other:
            out[k] = sorted(other)
    return out


def inventory() -> None:
    """Screen coverage metadata only. Verify independence before freezing."""
    seen = history()
    reg = dev_tiles.load()
    path = t5.BENCH.parent / "multiseason_v17" / "tiles.json"
    print("Potential multi-season tiles at >=60% coverage (verify independence and local files)")
    for row in json.loads(path.read_text()):
        key = f"{row['field']}_{row['tile']}"
        if row["field"].lower() != "e2" and key not in seen and not dev_tiles.is_retired(key, reg) and row["seasons"] > 1 and row["coverage"] >= .6:
            print(f"{key}  {row['seasons']} seasons  {row['coverage']:.0%}")


# --- freeze -------------------------------------------------------------------------------------

def code_files() -> list[str]:
    """Every project file a run can use, including lazy imports, map building and GPU code.

    Imports are read from the source, so files imported inside functions count too. Where a name
    exists both in scripts/ and scripts/common/v9/code/, both are listed.
    """
    common = SCRIPTS / "common"
    roots = (SCRIPTS, *(SCRIPTS / g for g in codepaths.GROUPS), common / "v9" / "code")
    todo = [Path(__file__).resolve(), common / "fast_stack.py", common / "kbo_colors.json"]
    for folder, pattern in ((common, "v10_*"), (common, "v16_*"), (common / "v9" / "code", "*")):
        todo += folder.glob(pattern)
    for suffix in ("c", "m", "metal", "json"):
        todo += (SCRIPTS / "decam_multi_season").glob(f"*.{suffix}")
    found: set[Path] = set()
    while todo:
        path = todo.pop()
        if path in found or path.suffix not in (".py", ".c", ".m", ".metal", ".json") or not path.is_file():
            continue
        found.add(path)
        if path.suffix != ".py":
            continue
        names = set()
        for node in ast.walk(ast.parse(path.read_text())):
            if isinstance(node, ast.Import):
                names |= {a.name for a in node.names}
            elif isinstance(node, ast.ImportFrom):
                module = "." .join(filter(None, ("decam_multi_season" if node.level else "", node.module)))
                names |= {module} | {f"{module}.{a.name}" for a in node.names}
        todo += [root / (name.replace(".", "/") + ".py") for name in names for root in roots]
    return sorted(str(p.relative_to(REPO_ROOT)) for p in found)


def sha(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def raw_for(layer: str) -> Path:
    return t5.raw_dir(layer, None if layer == "2016" else t5.layer_extent(layer, t5.T.d_min))


def image_list(layer: str) -> str:
    """Count and hash of the image names and sizes, and of the plan, for one layer."""
    folder = raw_for(layer)
    files = sorted(folder.glob("*.fits*"))
    missing = [p.name for p in files if not p.exists()]
    if missing or not files:
        raise SystemExit(f"{folder}: {len(missing) or 'all'} images missing; run scripts/common/image_cache.py need on it")
    text = "\n".join(f"{p.name} {p.stat().st_size}" for p in files) + sha(folder / "plan.json")
    return f"{len(files)}:{hashlib.sha256(text.encode()).hexdigest()}"


def protocol(plan: dict) -> dict:
    images = {}
    for key, tile in tiles(plan).items():
        use(key, tile)
        images[key] = {layer: image_list(layer) for layer in t5.LAYERS}
    return json.loads(json.dumps(dict(
        plan=plan, tiles=images, config=asdict(CONFIGS[plan["preset"]]),
        **({"compare_config": asdict(CONFIGS[plan["compare"]["preset"]])} if plan.get("compare") else {}), fakes_per_seed=t5.N_FAKES,
        mag_range=t5.MAG_RANGE, shuffles=t5.SHUFFLES, shuffle_seed=t5.SHUFFLE_SEED, match_arcsec=t5.MATCH_ARCSEC,
        sha256={rel: sha(REPO_ROOT / rel) for rel in code_files()},
    )))


def home(plan: dict) -> Path:
    return t5.BENCH / plan["folder"]


def check_frozen(plan: dict) -> None:
    path = home(plan) / "freeze.json"
    if not path.is_file():
        raise SystemExit("not frozen yet; run freeze first")
    then, now = json.loads(path.read_text()), protocol(plan)
    then.pop("created_at", None)
    if then == now:
        return
    files = [f for f in sorted(then["sha256"].keys() | now["sha256"].keys()) if then["sha256"].get(f) != now["sha256"].get(f)]
    parts = [k for k in now if k != "sha256" and then.get(k) != now[k]]
    raise SystemExit(f"changed since the freeze: {', '.join(parts + files)}")


def preflight(plan: dict) -> None:
    validate(plan)
    if plan.get("orbit_mode") != "gravity":
        raise SystemExit('new plans need "orbit_mode": "gravity" (docs/fakes.md)')
    if (home(plan) / "report.json").exists():
        raise SystemExit("completed plan; use report for read-only rescoring")
    if (home(plan) / "freeze.json").exists():
        raise SystemExit("already frozen; use run to resume an unfinished plan")
    if other := plan.get("compare"):
        if mask_settings(CONFIGS[other["preset"]]) != mask_settings(CONFIGS[plan["preset"]]):
            raise SystemExit("comparison versions need matching map masks")
    if old := used_before(plan):
        raise SystemExit(f"not ready: tiles already used: {old}")
    print(f"disk: {check_disk_reserve() / 1e9:.1f} GB free")


def check(plan: dict) -> None:
    preflight(plan)
    for key, tile in tiles(plan).items():
        use(key, tile)
        print(f"  {key}: " + ", ".join(f"{layer} {image_list(layer).split(':')[0]} images" for layer in t5.LAYERS))
    print(f"ready: {len(plan['tiles'])} fresh tiles, all images here")


def freeze(plan: dict) -> None:
    preflight(plan)
    path = home(plan) / "freeze.json"
    doc = dict(created_at=time.strftime("%Y-%m-%dT%H:%M:%S%z")) | protocol(plan)
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("x") as f:
        json.dump(doc, f, indent=1)
        f.write("\n")
    print(f"froze {path} with {len(doc['sha256'])} code files")


# --- run ----------------------------------------------------------------------------------------

def build_round(tile: t5.Tile, seed: int, truth: dict) -> tuple[dict[str, Path], float]:
    check_disk_reserve()
    start, paths = time.perf_counter(), {}
    for layer in t5.LAYERS:
        folder = t5.ROOT / f"round_{seed}" / layer
        out = folder / f"seed_{seed}" / ("nightly.npz" if seed == 0 else f"nightly_fakes{t5.N_FAKES}.npz")
        if out.is_file():
            t5.check_map_metadata(folder, truth)
        else:
            code = t5.stage(folder, layer, truth, d_min=250.0 if layer == "2016" else tile.d_min,
                            extent=t5.layer_extent(layer, tile.d_min))
            if tile.field == "s1" and layer == "2016":
                with (code / "fields.py").open("a") as f:
                    f.write("MAP_ORIGIN = (0, 0)\nMAP_EXTENT = (800, 620)\n")
            plan = json.loads((raw_for(layer) / "plan.json").read_text())
            most = max(Counter(p[1]["ifilter"][0] for p in plan).values())
            args = ["--seed", str(seed)]
            args += ["--fakes-file", str(folder / "fakes_input.json")] if seed else ["--fakes", "0"]
            if most > 32:
                raise SystemExit("GPU median supports at most 32 exposures per band")
            script = SCRIPTS / "common" / "v16_process.py"
            sec = bp._run_process(code, args, folder / "process.log", keep_dq7=False, process=script)
            if not out.is_file():
                raise RuntimeError(f"no maps written for {t5.ROOT.name} {seed} {layer}")
            print(f"  built round {seed} {layer}: {sec:.1f} s", flush=True)
        paths[layer] = out
    return paths, time.perf_counter() - start


def load_layers(paths: dict[str, Path]) -> list[SeasonLayer]:
    layers = []
    for layer, path in paths.items():
        with np.load(path) as z:
            mjd = z["mjd"].copy()
            layers.append(SeasonLayer(name=layer, mjd=mjd, psi=z["psi"].copy(), phi=z["phi"].copy(), origin_e=0.0,
                                      origin_n=0.0, pix=float(z["pix"]), season_ids=_season_id_from_mjd(mjd)))
    return layers


def drop_maps(paths: dict[str, Path]) -> None:
    for path in paths.values():
        path.unlink(missing_ok=True)
    gc.collect()


def save_baseline(tile: t5.Tile, part: str, found: Path, maps: Path, sec: float) -> None:
    with np.load(maps) as z:
        nx, ny, pix = int(z["nx"]), int(z["ny"]), float(z["pix"])
    data = json.loads(found.read_text())
    metric, c = data.get("metric", "score"), data.get("candidates", [])
    en = _en_from_radec(_make_wcs(tile.ra, tile.dec, nx, ny, pix), nx, ny, pix,
                        np.array([x["ra"] for x in c]), np.array([x["dec"] for x in c])) if c else []
    if part == "clean":
        (t5.ROOT / "runs" / BASE / "covered.json").write_text(json.dumps(float(data["boxes"][0]["covered"])))
    t5.save(BASE, part, [dict(score=float(x[metric]), e0=float(e), n0=float(n), dist_au=x["dist_au"], ve=x["v_e"], vn=x["v_n"])
                         for x, (e, n) in zip(c, en)], sec)


def run_baseline(tile: t5.Tile, part: str, maps: Path, anti: bool = False) -> float:
    work = t5.ROOT / "runs" / BASE / "work"
    work.mkdir(parents=True, exist_ok=True)
    found, sec = run_detector("v10", t5.ROOT / "round_0" / "2016" / "code", maps, work / part,
                              anti_parallax=anti, ref_mjd=t5.REF if anti else None)
    save_baseline(tile, part, found, maps, sec)
    return float(sec)


def run_new(tile: t5.Tile, name: str, part: str, layers: list, cfg: V17Config | V18Config, anti: bool = False,
            order: list | None = None, batch: ControlBatch | None = None) -> float:
    start = time.perf_counter()
    where = dict(order=order, anti_parallax=anti, tile_ra=tile.ra, tile_dec=tile.dec, ref_mjd=t5.REF, box_e=(-300.0, 300.0), box_n=(-300.0, 300.0), d_min=tile.d_min)
    if isinstance(cfg, V18Config):
        found = search_v18(layers, cfg, **where)
    else:
        found = search_v17(layers, cfg=cfg, device="gpu", batch=batch, **where)
    sec = time.perf_counter() - start
    t5.save(name, part, found, sec)
    return float(sec)


def unmasked(cfg: V17Config | V18Config) -> V17Config | V18Config:
    if isinstance(cfg, V18Config):
        return replace(cfg, v17=replace(cfg.v17, static_mask=False))
    return replace(cfg, static_mask=False)


def mask_settings(cfg: V17Config | V18Config) -> dict | None:
    v17 = cfg.v17 if isinstance(cfg, V18Config) else cfg
    return dict(z_thr=v17.static_z_thr, dilate_px=v17.static_dilate_px, var_slack=v17.static_var_slack) if v17.static_mask else None


def run_tile(plan: dict, key: str, tile: t5.Tile) -> None:
    start, name = time.perf_counter(), plan["version"]
    configs = {name: CONFIGS[plan["preset"]]}
    if plan.get("compare"):
        configs[plan["compare"]["version"]] = CONFIGS[plan["compare"]["preset"]]
    how = mask_settings(configs[name])
    if any(mask_settings(c) != how for c in configs.values()):
        raise SystemExit("the two versions mask the maps differently, which one run cannot do")
    configs = {n: unmasked(c) for n, c in configs.items()}  # the maps are masked once, here
    exposures = [p for layer in t5.LAYERS for p in json.loads((raw_for(layer) / "plan.json").read_text())]
    common = dict(field_ra=tile.ra, field_dec=tile.dec, mjd_ref=t5.REF, exp_keys=[p[0] for p in exposures],
                  mjds=np.array([p[1]["mjd_obs"] for p in exposures], dtype=float),
                  bands=[p[1]["ifilter"][0] for p in exposures], mag_range=t5.MAG_RANGE, color_mode="kbo",
                  orbit_mode=plan.get("orbit_mode", "sun"))

    def masked(paths: dict) -> list[SeasonLayer]:
        layers = load_layers(paths)
        return mask_static_residuals(layers, **how)[0] if how else layers

    # clean sky, reversed parallax and night shuffles
    paths, sec = build_round(tile, 0, draw_population(n=0, seed=0, dist_range=(250.0, 2000.0), **common))
    builds, maps = [sec], paths["2016"]
    base_sec, base_ctrl = [run_baseline(tile, "clean", maps)], []
    run_baseline(tile, "anti", maps, anti=True)
    with np.load(maps) as z:
        perms = make_derangements(z["mjd"].copy(), t5.SHUFFLES, seed=t5.SHUFFLE_SEED)
    batch = run_detector_shuffles_batch("v10", t5.ROOT / "round_0" / "2016" / "code", maps,
                                        t5.ROOT / "runs" / BASE / "work" / "shuffles_batch", perms)
    for i, (found, sec) in enumerate(batch):
        save_baseline(tile, f"shuffle_{i}", found, maps, sec)
        base_ctrl.append(sec)

    fast = plan.get("runner") == "fast"

    def batch_for(n: str, layers: list) -> ControlBatch | None:
        return ControlBatch(layers) if fast and n == name else None

    sky, new_ctrl, ctrl_secs = masked(paths), [], {}
    drop_maps(paths)
    perms = t5.layer_perms(sky)
    for n, cfg in configs.items():  # one version at a time, so a batch is never interleaved with another search
        batch = batch_for(n, sky)
        try:
            sec = run_new(tile, n, "clean", sky, cfg, batch=batch)
            ctrl = [run_new(tile, n, "anti", sky, cfg, anti=True, batch=batch)]
            ctrl += [run_new(tile, n, f"shuffle_{i}", sky, cfg, order=order, batch=batch) for i, order in enumerate(perms)]
        finally:
            if batch is not None:
                batch.__exit__(None, None, None)
        ctrl_secs[n] = sum(ctrl)
        if n == name:
            new_sec, new_ctrl = [sec], ctrl[1:]
    del sky
    gc.collect()

    for seed in (*tile.seeds, *tile.near_seeds):
        dist = (tile.d_min, 250.0) if seed in tile.near_seeds else (250.0, 2000.0)
        paths, sec = build_round(tile, seed, draw_population(n=t5.N_FAKES, seed=seed, dist_range=dist, **common))
        builds.append(sec)
        base_sec.append(run_baseline(tile, f"fakes_{seed}", paths["2016"]))
        sky = masked(paths)
        drop_maps(paths)
        for n, cfg in configs.items():
            batch = batch_for(n, sky)
            try:
                sec = run_new(tile, n, f"fakes_{seed}", sky, cfg, batch=batch)
            finally:
                if batch is not None:
                    batch.__exit__(None, None, None)
            if n == name:
                new_sec.append(sec)
        del sky
        gc.collect()

    (t5.ROOT / "timings.json").write_text(json.dumps(dict(
        build_secs=builds, base_search_secs=base_sec, new_search_secs=new_sec, base_ctrl_total_sec=sum(base_ctrl),
        new_ctrl_total_sec=sum(new_ctrl), ctrl_total_sec_with_anti=ctrl_secs,
        total_tile_sec=time.perf_counter() - start), indent=1))


def run(plan: dict) -> None:
    validate(plan)
    if os.environ.setdefault("V10_DEVICE", "metal") != "metal" or os.getenv("V10_PREP", "metal") != "metal":
        raise SystemExit("run needs V10_DEVICE=metal and Metal preparation")
    if (home(plan) / "report.json").exists():
        raise SystemExit("this plan has already been run; it runs once")
    if plan.get("orbit_mode") != "gravity":
        raise SystemExit("new runs require gravity orbits")
    for key, tile in tiles(plan).items():
        check_frozen(plan)  # also between tiles, in case a file was edited during the run
        use(key, tile)
        if (t5.ROOT / "timings.json").is_file():
            print(f"{key}: done before, skipping", flush=True)
            continue
        print(f"{key}: {', '.join(t5.LAYERS)}", flush=True)
        run_tile(plan, key, tile)
    check_frozen(plan)
    report(plan, save=True)


# --- report -------------------------------------------------------------------------------------

def paired(base: np.ndarray, new: np.ndarray, mag: np.ndarray) -> dict:
    gained, lost = int((new & ~base).sum()), int((base & ~new).sum())

    def p(x: int, y: int) -> float:
        return float(binomtest(x, x + y, 0.5, alternative="greater").pvalue) if x + y else 1.0

    depth = [fit_m50(mag, a.astype(float)) if len(a) else None for a in (base, new)]
    depth = [None if d is None else round(float(d), 3) for d in depth]
    return dict(fakes=len(base), base=int(base.sum()), new=int(new.sum()), gained=gained, lost=lost, p=p(gained, lost),
                p_worse=p(lost, gained), m50_base=depth[0], m50_new=depth[1],
                dm50=None if None in depth else round(depth[1] - depth[0], 3))


def judge(rule: dict, groups: dict, rows: list[dict], clean: int) -> bool:
    g = groups[rule.get("group", "all")]
    if not g["fakes"]:
        return False
    if rule["rule"] == "more_fakes":
        return g["new"] > g["base"] and g["p"] < rule["p_below"]
    if rule["rule"] == "depth":
        return g["dm50"] is not None and g["dm50"] >= rule["min_gain"]
    if rule["rule"] == "not_worse":
        return g["p_worse"] >= rule["p_at_least"] and g["new"] >= rule.get("min_ratio", 0.0) * g["base"]
    if rule["rule"] == "clean_sky":
        return clean <= rule["max_peaks"]
    return sum(r["new"] > r["base"] for r in rows) >= rule["min_better"] and not any(r["p_worse"] < 0.05 for r in rows)


def saved(name: str, part: str) -> list[dict]:
    return json.loads((t5.ROOT / "runs" / name / f"{part}.json").read_text())["candidates"]


def control_parts() -> list[str]:
    return ["anti"] + [f"shuffle_{i}" for i in range(t5.SHUFFLES)]


def replay_early_stop(name: str) -> dict:
    """Apply the night runner's stopping rule to this version's saved clean-sky runs, in the order it runs them."""
    from decam_multi_season.metrics import BOX_AREA_DEG2, far_threshold
    from decam_multi_season.multiseason_search_v17 import OP_FAR, can_stop

    clean = [float(c["score"]) for c in saved(name, "clean")]
    runs = [[float(c["score"]) for c in saved(name, p)] for p in control_parts()]
    covered = json.loads((t5.ROOT / "runs" / BASE / "covered.json").read_text())
    area = (1 + t5.SHUFFLES) * covered * BOX_AREA_DEG2
    cutoff = float(far_threshold([s for r in runs for s in r], area, OP_FAR)[0])
    scores: list[float] = []
    for i, run in enumerate(runs[:-1]):
        scores += run
        bound = can_stop(max(clean, default=0.0), scores, area)
        if bound is not None:
            safe = bound <= cutoff and not any(s > cutoff for s in clean)
            return dict(controls_run=i + 1, bound=round(float(bound), 4), cutoff=round(cutoff, 4), safe=bool(safe))
    return dict(controls_run=len(runs), bound=None, cutoff=round(cutoff, 4), safe=True)


def summarize(plan: dict) -> dict:
    """Score saved runs without modifying them."""
    validate(plan)
    name, rows, every = plan["version"], [], []
    other = plan["compare"]["version"] if plan.get("compare") else None
    names = (BASE, name, *([other] if other else []))
    found = {g: {n: [] for n in (*names, "mag")} for g in ("main", "near")}
    near, peaks = dict(base=0, new=0, total=0), dict(base=0, new=0)
    for key, tile in tiles(plan).items():
        use(key, tile)
        near_rows = {n: [] for n in names}
        scored = {n: t5.score(n, light_time=plan.get("orbit_mode") == "gravity", near_out=near_rows[n]) for n in names}
        ops = {n: rep["operating_points"][OP] for n, (_, rep) in scored.items()}
        hits = {n: np.array([f["best_score"] is not None and f["best_score"] > ops[n]["threshold"] for f in fk], bool)
                for n, (fk, _) in scored.items()}
        mag = np.array([float(f["mag_r"]) for f in scored[BASE][0]])
        seasons = np.array([int(f["seasons"]) for f in scored[BASE][0]])
        extra = {}
        if other:
            parts = ["clean", *control_parts(), *(f"fakes_{s}" for s in (*tile.seeds, *tile.near_seeds))]
            extra["identical_to_compare"] = all(saved(name, p) == saved(other, p) for p in parts)
        if any(r["rule"] == "early_stop" for r in plan["criteria"].values()):
            extra["early_stop"] = replay_early_stop(name)
        rows.append(dict(tile=key, seasons=list(t5.LAYERS), cutoff_base=ops[BASE]["threshold"], cutoff_new=ops[name]["threshold"],
                         clean_base=ops[BASE]["clean_above"], clean_new=ops[name]["clean_above"], **extra) | paired(hits[BASE], hits[name], mag))
        every.append((hits[BASE], hits[name], mag, seasons, np.full(len(mag), tile.field == "e1")))
        for n in names:
            found["main"][n].append(hits[n])
            if tile.near_seeds:
                fakes = near_rows[n]
                found["near"][n].append(np.array([f["best_score"] is not None and f["best_score"] > ops[n]["threshold"] for f in fakes], bool))
        if tile.near_seeds:
            found["near"]["mag"].append(np.array([float(f["mag_r"]) for f in fakes]))
        for label, n in (("base", BASE), ("new", name)):
            peaks[label] += int(ops[n]["clean_above"])
            if tile.near_seeds:
                got = scored[n][1]["near_180_250"][OP]["overall"]
                near[label] += got["hits"]
                near["total"] += got["total"] if label == "new" else 0
    base, new, mag, seasons, e1 = (np.concatenate(x) for x in zip(*every))
    masks = dict(all=np.ones(len(mag), bool), outside_e1=~e1, lt3_seasons=seasons < 3, ge3_seasons=seasons >= 3)
    groups = {g: paired(base[m], new[m], mag[m]) for g, m in masks.items()}
    sets = {BASE: groups}
    if other:
        old = np.concatenate(found["main"][other])
        sets["compare"] = {g: paired(old[m], new[m], mag[m]) for g, m in masks.items()}
    if found["near"]["mag"]:
        far = {n: np.concatenate(v) for n, v in found["near"].items()}
        for label, n in ((BASE, BASE), *([("compare", other)] if other else [])):
            sets[label]["near"] = paired(far[n], far[name], far["mag"])
    def check(rule: dict) -> bool:
        if rule["rule"] == "identical":
            return all(r["identical_to_compare"] for r in rows)
        if rule["rule"] == "early_stop":
            return all(r["early_stop"]["safe"] for r in rows)
        return judge(rule, sets[rule.get("against", BASE)], rows, peaks["new"])

    checks = {c: bool(check(rule)) for c, rule in plan["criteria"].items()}
    extra = dict(against={other: sets["compare"]}) if other else {}
    return dict(version=name, pooled=groups["all"], groups=groups, **extra, near_180_250=near, clean_peaks=peaks, tiles=rows,
                verdict=dict(checks=checks, passed=bool(checks) and all(checks.values())))


def historical_plan(plan: dict) -> dict:
    """Translate only image paths for read-only replay. Never relax check_frozen."""
    from common.drive_bundles import new_path

    def moved(path: str) -> str:
        return new_path("data/" + path).removeprefix("data/")

    for tile in plan["tiles"]:
        tile["raw_2016"] = moved(tile["raw_2016"])
        tile["others"] = [[layer, moved(path), moved(raw)] for layer, path, raw in tile["others"]]
    return plan


def report(plan: dict, *, save: bool = False) -> None:
    path = home(plan) / "freeze.json"
    frozen = json.loads(path.read_text()).get("plan") if path.is_file() else None
    if not frozen or (frozen != plan and (save or historical_plan(frozen) != plan)):
        raise SystemExit("this plan was not frozen by the harness, so its report is left alone")
    out = summarize(plan)
    if save:
        with (home(plan) / "report.json").open("x") as f:
            json.dump(out, f, indent=1)
            f.write("\n")
    else:
        print("Read-only rescore with current code. The original verdict is unchanged.")
    line = "{:14s}{:>6}{:>6}{:>7}{:>6}{:>9}{:>9}{:>8}"
    print(line.format("", "fakes", BASE[:3], "new", "+", "-", "depth", "gain"))
    for label, r in [(r["tile"], r) for r in out["tiles"]] + list(out["groups"].items()):
        print(line.format(label, r["fakes"], r["base"], r["new"], r["gained"], r["lost"], str(r["m50_new"]), str(r["dm50"])))
    for other, sets in out.get("against", {}).items():
        print(f"against {other}:")
        for label, r in sets.items():
            print(line.format(label, r["fakes"], r["base"], r["new"], r["gained"], r["lost"], str(r["m50_new"]), str(r["dm50"])) + f"   p = {r['p']:.2g}, p_worse = {r['p_worse']:.2g}")
    print(f"180-250 AU: {out['near_180_250']}\nclean peaks: {out['clean_peaks']}")
    for r in out["tiles"]:
        if "identical_to_compare" in r:
            print(f"{r['tile']}: identical to the compare version in every saved search: {r['identical_to_compare']}")
        if "early_stop" in r:
            print(f"{r['tile']}: early-stop replay {r['early_stop']}")
    for check_name, ok in out["verdict"]["checks"].items():
        print(f"  {'pass' if ok else 'FAIL'}  {check_name}")
    print("PASSED" if out["verdict"]["passed"] else "FAILED")


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("action", choices=("inventory", "check", "freeze", "run", "report"))
    ap.add_argument("plan", type=Path, nargs="?")
    a = ap.parse_args()
    if a.action == "inventory":
        if a.plan:
            ap.error("inventory takes no plan")
        return inventory()
    if not a.plan:
        ap.error("provide a plan file")
    dict(check=check, freeze=freeze, run=run, report=report)[a.action](load_plan(a.plan))


if __name__ == "__main__":
    main()
