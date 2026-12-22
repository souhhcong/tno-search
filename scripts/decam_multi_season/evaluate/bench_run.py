"""Single pluggable paired runner for DECam dev benchmarks and frozen holdouts.

    .venv/bin/python -B scripts/decam_multi_season/evaluate/bench_run.py arms
    .venv/bin/python -B scripts/decam_multi_season/evaluate/bench_run.py inventory
    .venv/bin/python -B scripts/decam_multi_season/evaluate/bench_run.py retire TILE_OR_FIELD... --reason TEXT
    V10_DEVICE=metal .venv/bin/python -B scripts/decam_multi_season/evaluate/bench_run.py dev --cand v27_three
    V10_DEVICE=metal .venv/bin/python -B scripts/decam_multi_season/evaluate/bench_run.py holdout PLAN.json
    .venv/bin/python -B scripts/decam_multi_season/evaluate/bench_run.py report FOLDER

Replaces per-version copied validate/evaluate/report scripts with one runner that records
Git provenance, caches the reference arm during dev loops, collapses check+freeze+run+report
into one command for holdouts, and emits a Markdown summary table.
"""

from __future__ import annotations

import argparse
from dataclasses import replace
from datetime import date
import hashlib
import importlib
import json
import os
from pathlib import Path
import shutil
import statistics
import subprocess
import sys
import time
from types import SimpleNamespace
from typing import Any

import numpy as np

HERE = Path(__file__).resolve().parent
REPO_ROOT = HERE.parents[2]
SCRIPTS = REPO_ROOT / "scripts"
BENCH = REPO_ROOT / "data" / "decam_multi_season" / "bench"
REF_CACHE = BENCH / "_ref_cache"

if str(SCRIPTS) not in sys.path:
    sys.path.insert(0, str(SCRIPTS))
import codepaths  # noqa: E402

codepaths.add()

import dev_tiles  # noqa: E402
import results  # noqa: E402

DEFAULT_DEV_TILES = ("e1_t-04+02", "s1_t+00+02", "x3_t-03-04")
DEFAULT_DIST_AU = {"main": [250.0, 2000.0], "near": [180.0, 250.0]}
DEFAULT_OP_FAR = 5.0
DEFAULT_MATCH_ARCSEC = 2.0
RESERVE_BYTES = 27_000_000_000
VALID_HOLDOUT_PREFIXES = ("holdout_", "evaluate_", "validate_")

CRITERION_KEYS = (
    "main_min_ratio",
    "main_p_worse_min",
    "near_min_ratio",
    "near_p_worse_min",
    "max_extra_clean_peaks",
    "min_speedup",
)

BUILTIN_ARMS = ("v23", "v27_three")


def atomic_write_json(path: Path, data: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".part")
    tmp.write_text(json.dumps(data, indent=2, allow_nan=False) + "\n")
    tmp.replace(path)


def sha256_file(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def git_provenance(repo_root: Path = REPO_ROOT) -> dict[str, Any]:
    def _git(*args: str) -> str:
        return subprocess.run(
            ["git", *args],
            cwd=repo_root,
            capture_output=True,
            text=True,
            check=True,
        ).stdout.strip()

    head = _git("rev-parse", "HEAD")
    branch = _git("rev-parse", "--abbrev-ref", "HEAD")
    status = _git("status", "--porcelain")
    return {
        "head": head,
        "branch": branch,
        "dirty": bool(status),
        "status": status.splitlines()[:50],
    }


def cache_key(shuffles: int, fakes_per_round: int, dist_au: dict[str, list[float]], op_far: float = DEFAULT_OP_FAR) -> str:
    payload = json.dumps(
        {"shuffles": shuffles, "fakes_per_round": fakes_per_round, "dist_au": dist_au, "op_far": op_far},
        sort_keys=True,
    )
    return hashlib.sha256(payload.encode()).hexdigest()[:12]


def _default_seeds_for_tile(tile_idx: int, rounds: int, band_offset: int = 0) -> list[int]:
    base = 20300000 + 100 * (tile_idx + 1) + 50 * band_offset
    return [base + i + 1 for i in range(rounds)]


def _is_e2_tile(key: str) -> bool:
    field = key.split("_", 1)[0].lower()
    return field == "e2"


def other_freeze_tiles(bench_dir: Path, exclude_folder: str) -> dict[str, set[str]]:
    seen: dict[str, set[str]] = {}
    if not bench_dir.is_dir():
        return seen
    for path in bench_dir.glob("*/freeze.json"):
        if path.parent.name == exclude_folder:
            continue
        try:
            doc = json.loads(path.read_text())
        except (OSError, ValueError):
            continue
        tiles = doc.get("tiles")
        names = list(tiles) if isinstance(tiles, dict) else []
        if doc.get("tile"):
            names.append(str(doc["tile"]).replace("/", "_"))
        for name in names:
            seen.setdefault(name, set()).add(path.parent.name)
    return seen


def validate_holdout_plan(
    plan: dict[str, Any],
    *,
    bench_dir: Path = BENCH,
    reg: dict | None = None,
    check_history: bool = True,
) -> dict[str, Any]:
    required = ("folder", "ref", "cand", "tiles", "criteria", "pick_rule")
    missing = [k for k in required if k not in plan]
    if missing:
        raise SystemExit(f"plan missing required keys: {missing}")

    folder = plan["folder"]
    if not isinstance(folder, str) or not folder.startswith(VALID_HOLDOUT_PREFIXES):
        raise SystemExit(f"plan folder {folder!r} must start with one of {VALID_HOLDOUT_PREFIXES}")

    pick_rule = plan["pick_rule"]
    if not isinstance(pick_rule, str) or not pick_rule.strip():
        raise SystemExit("plan pick_rule must be a nonempty string")

    criteria = plan["criteria"]
    if not isinstance(criteria, dict) or not criteria:
        raise SystemExit("plan criteria must be a nonempty object")
    bad_criteria = [k for k in criteria if k not in CRITERION_KEYS]
    if bad_criteria:
        raise SystemExit(f"unknown criteria keys: {bad_criteria} (supported: {list(CRITERION_KEYS)})")

    tiles = plan["tiles"]
    if not isinstance(tiles, dict) or not tiles:
        raise SystemExit("plan tiles must be a nonempty mapping")

    fakes_per_round = int(plan.get("fakes_per_round", 150))
    if fakes_per_round <= 0:
        raise SystemExit("fakes_per_round must be positive")
    shuffles = int(plan.get("shuffles", 30))
    if shuffles <= 0:
        raise SystemExit("shuffles must be positive")

    prior = other_freeze_tiles(bench_dir, folder) if check_history else {}
    for tile_key, spec in tiles.items():
        if _is_e2_tile(tile_key):
            raise SystemExit(f"sealed field E2 is forbidden: {tile_key}")
        if not isinstance(spec, dict) or not {"main", "near"} <= spec.keys():
            raise SystemExit(f"tile {tile_key} must specify 'main' and 'near' seed lists")
        seen_seeds: set[int] = set()
        for band in ("main", "near"):
            seeds = spec[band]
            if not isinstance(seeds, list) or not seeds:
                raise SystemExit(f"tile {tile_key} {band} seeds must be a nonempty list")
            for s in seeds:
                if type(s) is not int or s <= 0:
                    raise SystemExit(f"tile {tile_key} {band} seed must be a positive int: {s!r}")
                if s in seen_seeds:
                    raise SystemExit(f"tile {tile_key} has duplicate seed {s}")
                seen_seeds.add(s)
        if check_history:
            if dev_tiles.is_retired(tile_key, reg):
                raise SystemExit(f"tile {tile_key} is already retired in development.json")
            if tile_key in prior:
                raise SystemExit(f"tile {tile_key} was already used in {sorted(prior[tile_key])}")

    return {
        **plan,
        "fakes_per_round": fakes_per_round,
        "shuffles": shuffles,
        "dist_au": plan.get("dist_au", DEFAULT_DIST_AU),
        "op_far_per_deg2": float(plan.get("op_far_per_deg2", DEFAULT_OP_FAR)),
        "match_arcsec": float(plan.get("match_arcsec", DEFAULT_MATCH_ARCSEC)),
    }


def load_or_create_freeze(
    out_dir: Path,
    plan_path: Path,
    plan: dict[str, Any],
    *,
    allow_dirty: bool = False,
    repo_root: Path = REPO_ROOT,
) -> dict[str, Any]:
    report_path = out_dir / "report.json"
    if report_path.exists():
        raise SystemExit(f"finished run is locked: {report_path}")

    plan_sha = sha256_file(plan_path)
    prov = git_provenance(repo_root)
    freeze_path = out_dir / "freeze.json"

    if freeze_path.exists():
        saved = json.loads(freeze_path.read_text())
        if saved.get("plan_sha256") != plan_sha:
            raise SystemExit("plan changed since freeze.json was created")
        saved_head = (saved.get("git") or {}).get("head")
        if saved_head != prov["head"]:
            raise SystemExit(f"git HEAD changed since freeze ({saved_head} != {prov['head']})")
        return saved

    if prov["dirty"] and not allow_dirty:
        raise SystemExit("working tree is dirty; commit changes or pass --allow-dirty")

    freeze = {
        "created": time.strftime("%Y-%m-%dT%H:%M:%S%z"),
        "plan": str(plan_path),
        "plan_sha256": plan_sha,
        "git": prov,
        "ref": plan["ref"],
        "cand": plan["cand"],
        "tiles": plan["tiles"],
        "criteria": plan["criteria"],
        "shuffles": plan["shuffles"],
        "fakes_per_round": plan["fakes_per_round"],
        "dist_au": plan["dist_au"],
        "op_far_per_deg2": plan["op_far_per_deg2"],
        "match_arcsec": plan["match_arcsec"],
    }
    atomic_write_json(freeze_path, freeze)
    return freeze


def resolve_arm(name: str) -> Any:
    """The Detector an arm searches with. None is the plain v17 search with the v23 anchor scan."""
    from detector import THREE, Detector

    if name == "v23":
        return None
    if name == "v27_three":
        return THREE
    if ":" in name:
        module, attr = name.split(":", 1)
        arm = getattr(importlib.import_module(module), attr)
        if isinstance(arm, Detector):
            return arm
        raise SystemExit(f"custom arm {name!r} must resolve to a detector.Detector")
    raise SystemExit(f"unknown arm: {name!r} (available: {', '.join(BUILTIN_ARMS)}, module:attr)")


def evaluate_criteria(
    paired: dict[str, dict[str, Any]],
    tiles: dict[str, dict[str, Any]],
    median_speedup: float,
    criteria: dict[str, Any],
    *,
    ref_arm: str,
    cand_arm: str,
) -> dict[str, bool]:
    checks: dict[str, bool] = {}
    if "main_min_ratio" in criteria:
        base = paired["main"]["base"]
        checks["main_min_ratio"] = paired["main"]["new"] >= float(criteria["main_min_ratio"]) * base
    if "main_p_worse_min" in criteria:
        checks["main_p_worse_min"] = paired["main"]["p_worse"] >= float(criteria["main_p_worse_min"])
    if "near_min_ratio" in criteria:
        base = paired["near"]["base"]
        checks["near_min_ratio"] = paired["near"]["new"] >= float(criteria["near_min_ratio"]) * base
    if "near_p_worse_min" in criteria:
        checks["near_p_worse_min"] = paired["near"]["p_worse"] >= float(criteria["near_p_worse_min"])
    if "max_extra_clean_peaks" in criteria:
        allowed = int(criteria["max_extra_clean_peaks"])
        checks["max_extra_clean_peaks"] = all(
            t[cand_arm]["sky_above"] <= t[ref_arm]["sky_above"] + allowed for t in tiles.values()
        )
    if "min_speedup" in criteria:
        checks["min_speedup"] = median_speedup >= float(criteria["min_speedup"])
    return checks


def score_run(
    *,
    name: str,
    ref_arm: str,
    cand_arm: str,
    tiles_spec: dict[str, dict[str, list[int]]],
    tile_fakes: dict[str, dict[str, list[dict[str, Any]]]],
    load_round: Any,
    shuffles: int,
    op_far_per_deg2: float = DEFAULT_OP_FAR,
    match_arcsec: float = DEFAULT_MATCH_ARCSEC,
    criteria: dict[str, Any] | None = None,
    cached_ref_tiles: list[str] | None = None,
) -> dict[str, Any]:
    from metrics import BOX_AREA_DEG2, far_threshold
    from metrics import paired as paired_stats

    found = {a: {"main": [], "near": []} for a in (ref_arm, cand_arm)}
    mags: dict[str, list[float]] = {"main": [], "near": []}
    tiles_out: dict[str, dict[str, Any]] = {}
    expected_controls = shuffles + 1
    expected_parts = {"real", "anti", *(f"shuffle_{i}" for i in range(shuffles))}

    for tile, spec in tiles_spec.items():
        stats: dict[str, Any] = {}
        fakes = tile_fakes[tile]
        for band in ("main", "near"):
            mags[band].extend(f["mag_r"] for f in fakes[band])

        for arm in (ref_arm, cand_arm):
            clean = load_round(tile, arm, 0)
            parts = clean["parts"]
            if set(parts) != expected_parts:
                raise ValueError(f"{tile}/{arm}: incomplete controls ({len(parts)} parts, expected {expected_parts})")
            ctrl = [c["score"] for label, cs in parts.items() if label != "real" for c in cs]
            cut, achieved, n_above = far_threshold(
                ctrl, expected_controls * clean["covered"] * BOX_AREA_DEG2, op_far_per_deg2
            )
            stats[arm] = {
                "seconds": clean["seconds"],
                "covered": clean["covered"],
                "cutoff": round(float(cut), 3),
                "controls_above": n_above,
                "achieved_far": achieved,
                "sky_above": sum(c["score"] > cut for c in parts["real"]),
            }
            for band in ("main", "near"):
                by_seed = {seed: load_round(tile, arm, seed)["parts"]["real"] for seed in spec[band]}
                hits = [
                    any(
                        c["score"] > cut and float(np.hypot(c["e0"] - f["e0"], c["n0"] - f["n0"])) < match_arcsec
                        for c in by_seed[f["seed"]]
                    )
                    for f in fakes[band]
                ]
                found[arm][band].extend(hits)
                stats[arm][f"found_{band}"] = int(sum(hits))

        cand_sec = stats[cand_arm]["seconds"]
        stats["speedup"] = stats[ref_arm]["seconds"] / cand_sec if cand_sec > 0 else float("inf")
        tiles_out[tile] = stats

    pair = {
        band: paired_stats(np.array(found[ref_arm][band]), np.array(found[cand_arm][band]), np.array(mags[band]))
        for band in ("main", "near")
    }
    median_speedup = float(statistics.median(t["speedup"] for t in tiles_out.values()))
    result: dict[str, Any] = {
        "name": name,
        "ref": ref_arm,
        "cand": cand_arm,
        "paired": pair,
        "median_speedup": round(median_speedup, 3),
        "tiles": tiles_out,
    }
    if cached_ref_tiles is not None:
        result["cached_ref_tiles"] = sorted(cached_ref_tiles)
    if criteria:
        checks = evaluate_criteria(pair, tiles_out, median_speedup, criteria, ref_arm=ref_arm, cand_arm=cand_arm)
        result["criteria"] = checks
        result["passed"] = all(checks.values())
    return result


def format_markdown(report: dict[str, Any]) -> str:
    ref_arm = report["ref"]
    cand_arm = report["cand"]
    lines = [
        f"# {report['name']}: `{cand_arm}` vs `{ref_arm}`",
        "",
    ]
    if "passed" in report:
        lines.append(f"**Verdict:** {'PASS' if report['passed'] else 'FAIL'}")
        lines.append("")

    lines += [
        "| Band | Ref | Cand | Gain / Loss | p_worse |",
        "|---|---:|---:|---:|---:|",
    ]
    for band in ("main", "near"):
        p = report["paired"][band]
        lines.append(
            f"| {band} | {p['base']} / {p['fakes']} | {p['new']} / {p['fakes']} | +{p['gained']} / -{p['lost']} | {p['p_worse']:.4g} |"
        )

    lines += [
        "",
        f"**Median speedup:** {report['median_speedup']:.2f}x",
        "",
        "| Tile | Main (ref -> cand) | Near (ref -> cand) | Clean peaks (ref -> cand) | Speedup |",
        "|---|---:|---:|---:|---:|",
    ]
    for tile, s in report["tiles"].items():
        r, c = s[ref_arm], s[cand_arm]
        lines.append(
            f"| `{tile}` | {r['found_main']} -> {c['found_main']} | {r['found_near']} -> {c['found_near']} | {r['sky_above']} -> {c['sky_above']} | {s['speedup']:.2f}x |"
        )

    if report.get("criteria"):
        lines += ["", "## Criteria", ""]
        for key, ok in report["criteria"].items():
            lines.append(f"- `{key}`: {'PASS' if ok else 'FAIL'}")

    return "\n".join(lines) + "\n"


def result_rows(report: dict[str, Any], plan: dict[str, Any]) -> list[dict[str, Any]]:
    """Rows of a finished holdout for docs/results.csv: both arms, in both distance bands."""
    from metrics import BOX_AREA_DEG2

    tiles = list(report["tiles"].values())
    rows = []
    for band, suffix in (("main", ""), ("near", ", near")):
        pair = report["paired"][band]
        for arm, count, depth in ((report["ref"], "base", "m50_base"), (report["cand"], "new", "m50_new")):
            stats = [t[arm] for t in tiles]
            rows.append({
                "test": report["name"] + suffix,
                "method": arm,
                "date": date.today().isoformat(),
                "stage": "evaluation",
                "result": ("pass" if report["passed"] else "fail") if arm == report["cand"] else "",
                "field": " ".join(sorted({t.split("_")[0].upper() for t in report["tiles"]})),
                "tiles": len(tiles),
                "au": "{:g}-{:g}".format(*plan["dist_au"][band]),
                "mag": "23-26",
                "fakes": pair["fakes"],
                "found": pair[count],
                "depth50": pair[depth],
                "false_alarms": sum(s["controls_above"] for s in stats),
                "shuffled_deg2": round((plan["shuffles"] + 1) * BOX_AREA_DEG2 * sum(s["covered"] for s in stats), 2),
                "false_basis": "set",
                "seconds": round(statistics.median(s["seconds"] for s in stats), 2),
                "timed": "real search and all controls, maps ready",
                "commit": report["git"]["head"][:7],
            })
    return rows


def _run_tile_rounds(
    tile: str,
    seeds: list[int],
    near_seeds: set[int],
    arms: list[str],
    out_dir: Path,
    shuffles: int,
    fakes_per_round: int,
    dist_au: dict[str, list[float]],
    builder: Any,
    dev: Any,
    *,
    ref_arm: str,
    ref_cache_dir: Path | None = None,
    cached_ref_tiles: set[str] | None = None,
) -> None:
    rows = {f"{r['field']}_{r['tile']}": r for r in json.loads((dev.night.HOME / "tiles.json").read_text())}
    row = rows[tile]
    folder = out_dir / tile
    dev.night.use(row, folder=str(folder / "rounds"))
    draw = dev.night.draw_population

    def population(**kwargs):
        if kwargs["seed"] in near_seeds:
            if kwargs["n"] != fakes_per_round:
                raise ValueError(f"unexpected injection count {kwargs['n']} != {fakes_per_round}")
            return draw(**(kwargs | {"dist_range": tuple(dist_au["near"])}))
        return draw(**kwargs)

    all_cached = True
    for seed in seeds:
        todo: list[str] = []
        for arm in arms:
            dest = folder / arm / f"round_{seed}.json"
            if dest.is_file():
                continue
            if arm == ref_arm and ref_cache_dir is not None:
                cached = ref_cache_dir / tile / f"round_{seed}.json"
                if cached.is_file():
                    dest.parent.mkdir(parents=True, exist_ok=True)
                    shutil.copy2(cached, dest)
                    continue
            all_cached = False
            todo.append(arm)
        if not todo:
            continue

        prev_draw = dev.night.draw_population
        dev.night.draw_population = population
        try:
            paths = dev.night.build_maps(row, fixture_seed=seed, builder=builder)
            cfg0 = dev.night.CFG
            masked, _ = dev.night.mask_static_residuals(
                dev.night.load_fast(paths),
                z_thr=cfg0.static_z_thr,
                dilate_px=cfg0.static_dilate_px,
                var_slack=cfg0.static_var_slack,
                in_place=True,
            )
            covered = float(dev.night._covered_fraction(row, masked[0]))
            perms = dev.t5.layer_perms(masked)[:shuffles]
            for arm in todo:
                t0 = time.perf_counter()
                with dev.night.ControlBatch(masked, dev.arms[arm]) as batch:
                    parts = {"real": lead_rows(dev.night._run_v17(masked, dev.cfg, batch=batch))}
                    if seed == 0:
                        parts["anti"] = lead_rows(dev.night._run_v17(masked, dev.cfg, anti=True, batch=batch))
                        for i, order in enumerate(perms):
                            parts[f"shuffle_{i}"] = lead_rows(dev.night._run_v17(masked, dev.cfg, order=order, batch=batch))
                sec = time.perf_counter() - t0
                payload = {"seconds": round(sec, 2), "covered": covered, "parts": parts}
                atomic_write_json(folder / arm / f"round_{seed}.json", payload)
                if arm == ref_arm and ref_cache_dir is not None:
                    atomic_write_json(ref_cache_dir / tile / f"round_{seed}.json", payload)
                print(f"{tile} seed={seed} {arm} {sec:.1f}s ({len(parts['real'])} real)", flush=True)
            del masked
            dev.night.map_files.unlink_maps(paths)
        finally:
            dev.night.draw_population = prev_draw

    if all_cached and ref_cache_dir is not None and cached_ref_tiles is not None:
        cached_ref_tiles.add(tile)


def _prepare_runtime(ref_arm: str, cand_arm: str) -> SimpleNamespace:
    if os.environ.get("V10_DEVICE") != "metal":
        raise SystemExit("V10_DEVICE=metal is required")
    import search_tile as night
    import season_gpu
    import linker_gpu

    if linker_gpu._load_metal() is None:
        raise RuntimeError("Metal setup failed")

    def reject(*args, **kwargs):
        raise RuntimeError("unexpected fallback from the Metal anchor scan")

    season_gpu.scan_anchor_gpu = reject
    return SimpleNamespace(
        night=night,
        t5=night.t5,
        cfg=replace(night.CFG, static_mask=False),  # the maps are masked before the search
        arms={arm: resolve_arm(arm) for arm in (ref_arm, cand_arm)},
    )


def lead_rows(cands: list[dict]) -> list[dict[str, float]]:
    return [
        dict(score=round(float(c["score"]), 4), e0=round(float(c["e0"]), 3), n0=round(float(c["n0"]), 3)) for c in cands
    ]


def _collect_fakes(dev: Any, out_dir: Path, tiles_spec: dict[str, dict[str, list[int]]]) -> dict[str, dict[str, list[dict[str, Any]]]]:
    rows = {f"{r['field']}_{r['tile']}": r for r in json.loads((dev.night.HOME / "tiles.json").read_text())}
    out: dict[str, dict[str, list[dict[str, Any]]]] = {}
    for tile, spec in tiles_spec.items():
        dev.night.use(rows[tile], folder=str(out_dir / tile / "rounds"))
        out[tile] = {band: dev.t5.fake_rows(tuple(spec[band]), light_time=True) for band in ("main", "near")}
    return out


def cmd_arms(_args: argparse.Namespace) -> None:
    print("Built-in arms:")
    for name in BUILTIN_ARMS:
        print(f"  {name}")
    print("Also accepted: <module>:<attribute>, naming a detector.Detector")


def cmd_inventory(_args: argparse.Namespace) -> None:
    """Coverage metadata only. Verify independence before freezing."""
    import fake_tiles

    reg = dev_tiles.load()
    used = set(other_freeze_tiles(BENCH, "")) | {f"{t.field}_{t.name}" for t in fake_tiles.TILES.values()}
    print("Potential multi-season tiles at >=60% coverage (verify independence and local files)")
    for row in json.loads((BENCH.parent / "multiseason_v17" / "tiles.json").read_text()):
        key = f"{row['field']}_{row['tile']}"
        if _is_e2_tile(key) or key in used or dev_tiles.is_retired(key, reg):
            continue
        if row["seasons"] > 1 and row["coverage"] >= 0.6:
            print(f"{key}  {row['seasons']} seasons  {row['coverage']:.0%}")


def cmd_retire(args: argparse.Namespace) -> None:
    added = dev_tiles.retire(args.keys, args.reason)
    if added:
        print(f"Retired: {', '.join(added)}")
    else:
        print("All specified keys were already retired.")


def cmd_dev(args: argparse.Namespace) -> None:
    tiles = [t.strip() for t in args.tiles.split(",") if t.strip()]
    reg = dev_tiles.load()
    for t in tiles:
        if _is_e2_tile(t):
            raise SystemExit(f"sealed field E2 is forbidden: {t}")
        if not dev_tiles.is_retired(t, reg):
            raise SystemExit(f"{t} is not retired in development.json; use 'holdout' for fresh sky or retire it first")

    tiles_spec = {
        tile: {
            "main": _default_seeds_for_tile(i, args.rounds, band_offset=0),
            "near": _default_seeds_for_tile(i, args.rounds, band_offset=1),
        }
        for i, tile in enumerate(tiles)
    }
    name = args.out or f"dev_{args.cand}_vs_{args.ref}_{time.strftime('%Y%m%d_%H%M%S')}"
    out_dir = BENCH / name
    out_dir.mkdir(parents=True, exist_ok=True)
    dev = _prepare_runtime(args.ref, args.cand)
    dev.night.check_disk_reserve(RESERVE_BYTES)

    key = cache_key(args.shuffles, args.fakes, DEFAULT_DIST_AU, DEFAULT_OP_FAR)
    ref_cache_dir = None if args.no_cache else REF_CACHE / args.ref / key
    cached_ref_tiles: set[str] = set()

    with dev.night.Builder(keep=True) as builder:
        for i, tile in enumerate(tiles):
            spec = tiles_spec[tile]
            arms = [args.ref, args.cand]
            order = arms[i % 2 :] + arms[: i % 2]
            _run_tile_rounds(
                tile,
                [0, *spec["main"], *spec["near"]],
                set(spec["near"]),
                order,
                out_dir,
                args.shuffles,
                args.fakes,
                DEFAULT_DIST_AU,
                builder,
                dev,
                ref_arm=args.ref,
                ref_cache_dir=ref_cache_dir,
                cached_ref_tiles=cached_ref_tiles,
            )

    fakes = _collect_fakes(dev, out_dir, tiles_spec)
    meta = {
        "name": name,
        "mode": "dev",
        "git": git_provenance(),
        "ref": args.ref,
        "cand": args.cand,
        "tiles": tiles_spec,
        "shuffles": args.shuffles,
        "fakes_per_round": args.fakes,
        "dist_au": DEFAULT_DIST_AU,
        "op_far_per_deg2": DEFAULT_OP_FAR,
        "match_arcsec": DEFAULT_MATCH_ARCSEC,
    }
    atomic_write_json(out_dir / "meta.json", meta)
    result = score_run(
        name=name,
        ref_arm=args.ref,
        cand_arm=args.cand,
        tiles_spec=tiles_spec,
        tile_fakes=fakes,
        load_round=lambda t, a, s: json.loads((out_dir / t / a / f"round_{s}.json").read_text()),
        shuffles=args.shuffles,
        op_far_per_deg2=DEFAULT_OP_FAR,
        match_arcsec=DEFAULT_MATCH_ARCSEC,
        cached_ref_tiles=sorted(cached_ref_tiles),
    )
    atomic_write_json(out_dir / "report.json", result)
    md = format_markdown(result)
    (out_dir / "report.md").write_text(md)
    print(md)


def cmd_holdout(args: argparse.Namespace) -> None:
    plan_path = Path(args.plan).resolve()
    raw_plan = json.loads(plan_path.read_text())
    out_dir = BENCH / raw_plan.get("folder", "")
    is_resume = (out_dir / "freeze.json").exists()
    plan = validate_holdout_plan(raw_plan, check_history=not is_resume)
    freeze = load_or_create_freeze(out_dir, plan_path, plan, allow_dirty=args.allow_dirty)
    dev = _prepare_runtime(plan["ref"], plan["cand"])
    dev.night.check_disk_reserve(RESERVE_BYTES)

    tiles = list(plan["tiles"])
    with dev.night.Builder(keep=True) as builder:
        for i, tile in enumerate(tiles):
            spec = plan["tiles"][tile]
            arms = [plan["ref"], plan["cand"]]
            order = arms[i % 2 :] + arms[: i % 2]
            _run_tile_rounds(
                tile,
                [0, *spec["main"], *spec["near"]],
                set(spec["near"]),
                order,
                out_dir,
                plan["shuffles"],
                plan["fakes_per_round"],
                plan["dist_au"],
                builder,
                dev,
                ref_arm=plan["ref"],
            )

    fakes = _collect_fakes(dev, out_dir, plan["tiles"])
    result = score_run(
        name=plan["folder"],
        ref_arm=plan["ref"],
        cand_arm=plan["cand"],
        tiles_spec=plan["tiles"],
        tile_fakes=fakes,
        load_round=lambda t, a, s: json.loads((out_dir / t / a / f"round_{s}.json").read_text()),
        shuffles=plan["shuffles"],
        op_far_per_deg2=plan["op_far_per_deg2"],
        match_arcsec=plan["match_arcsec"],
        criteria=plan["criteria"],
    )
    result["git"] = freeze["git"]
    atomic_write_json(out_dir / "report.json", result)
    results.record(result_rows(result, plan))
    md = format_markdown(result)
    (out_dir / "report.md").write_text(md)
    print(md)


def cmd_report(args: argparse.Namespace) -> None:
    folder = Path(args.folder)
    if not folder.is_dir():
        folder = BENCH / args.folder
    meta_path = folder / "freeze.json" if (folder / "freeze.json").is_file() else folder / "meta.json"
    meta = json.loads(meta_path.read_text())
    import search_tile as night

    dev = SimpleNamespace(night=night, t5=night.t5)
    fakes = _collect_fakes(dev, folder, meta["tiles"])
    result = score_run(
        name=folder.name,
        ref_arm=meta["ref"],
        cand_arm=meta["cand"],
        tiles_spec=meta["tiles"],
        tile_fakes=fakes,
        load_round=lambda t, a, s: json.loads((folder / t / a / f"round_{s}.json").read_text()),
        shuffles=meta["shuffles"],
        op_far_per_deg2=meta.get("op_far_per_deg2", DEFAULT_OP_FAR),
        match_arcsec=meta.get("match_arcsec", DEFAULT_MATCH_ARCSEC),
        criteria=meta.get("criteria"),
    )
    print(format_markdown(result))


def cmd_kbo(args: argparse.Namespace) -> None:
    import kbo_sanity

    argv = ["--cuts-dir", str(args.cuts_dir), "--hdr-dir", str(args.hdr_dir), "--out-dir", str(args.out_dir),
            "--bands", args.bands, "--fakes", str(args.fakes), "--min-nights", str(args.min_nights)]
    if args.limit is not None:
        argv += ["--limit", str(args.limit)]
    kbo_sanity.main(argv)


def main(argv: list[str] | None = None) -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)

    sub.add_parser("arms", help="list registered arm names").set_defaults(func=cmd_arms)

    sub.add_parser("inventory", help="list unused multi-season tiles worth a holdout").set_defaults(func=cmd_inventory)

    p_ret = sub.add_parser("retire", help="add tiles or fields to development.json")
    p_ret.add_argument("keys", nargs="+")
    p_ret.add_argument("--reason", required=True)
    p_ret.set_defaults(func=cmd_retire)

    p_dev = sub.add_parser("dev", help="fast paired dev benchmark on retired tiles with ref caching")
    p_dev.add_argument("--cand", required=True)
    p_dev.add_argument("--ref", default="v23")
    p_dev.add_argument("--tiles", default=",".join(DEFAULT_DEV_TILES))
    p_dev.add_argument("--rounds", type=int, default=2)
    p_dev.add_argument("--shuffles", type=int, default=10)
    p_dev.add_argument("--fakes", type=int, default=150)
    p_dev.add_argument("--out", default=None)
    p_dev.add_argument("--no-cache", action="store_true")
    p_dev.set_defaults(func=cmd_dev)

    p_hold = sub.add_parser("holdout", help="check, freeze (git provenance), run, and report a single holdout")
    p_hold.add_argument("plan")
    p_hold.add_argument("--allow-dirty", action="store_true")
    p_hold.set_defaults(func=cmd_holdout)

    p_rep = sub.add_parser("report", help="re-score saved outputs read-only and print Markdown")
    p_rep.add_argument("folder")
    p_rep.set_defaults(func=cmd_report)

    p_kbo = sub.add_parser("kbo", help="run real faint-KBO sanity checks (Checks 1, 2, and 3)")
    p_kbo.add_argument("--cuts-dir", default="data/kbo68/cuts")
    p_kbo.add_argument("--hdr-dir", default="data/kbo68/hdr")
    p_kbo.add_argument("--out-dir", default="data/decam_multi_season/bench/kbo_sanity")
    p_kbo.add_argument("--bands", default="griz")
    p_kbo.add_argument("--fakes", type=int, default=8)
    p_kbo.add_argument("--min-nights", type=int, default=4)
    p_kbo.add_argument("--limit", type=int, default=None)
    p_kbo.set_defaults(func=cmd_kbo)

    args = ap.parse_args(argv)
    args.func(args)


if __name__ == "__main__":
    main()
