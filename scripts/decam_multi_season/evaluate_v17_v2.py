"""Fresh 8-tile Evaluation 3 of v17_tier1_v2_d12 against v10_baseline.

Usage:
  .venv/bin/python -B scripts/decam_multi_season/evaluate_v17_v2.py check
  .venv/bin/python -B scripts/decam_multi_season/evaluate_v17_v2.py freeze
  V10_DEVICE=metal .venv/bin/python -B scripts/decam_multi_season/evaluate_v17_v2.py run
  .venv/bin/python -B scripts/decam_multi_season/evaluate_v17_v2.py report
"""

from __future__ import annotations

import argparse
from collections import Counter
from dataclasses import asdict
import gc
import hashlib
import json
import os
from pathlib import Path
import sys
import time

import numpy as np
sys.path.insert(0, str(next(p for p in Path(__file__).resolve().parents if p.name == "scripts")))
import codepaths  # noqa: E402

REPO_ROOT = Path(__file__).resolve().parents[2]
codepaths.add()
codepaths.add()

os.environ["V10_DEVICE"] = "metal"

import decam_multi_season.prepare as bp  # noqa: E402
import decam_multi_season.tile5 as t5  # noqa: E402
from decam_multi_season.controls import run_detector_shuffles_batch  # noqa: E402
from decam_multi_season.tile5 import (  # noqa: E402
    _run_process,
    check_disk_reserve,
    draw_population,
    make_derangements,
    run_detector,
)
from decam_multi_season.validate_v17 import (  # noqa: E402
    _en_from_radec,
    _load_layers_from_paths,
    _make_wcs,
    _paired,
    _unlink_npz,
)
from decam_multi_season.v13_multiseason import SeasonLayer  # noqa: E402
from decam_multi_season.v17_bench import PRESETS  # noqa: E402
from decam_multi_season.v17_clean import mask_static_residuals  # noqa: E402
from decam_multi_season.v17_search import V17Config, search_v17  # noqa: E402

ROOT = REPO_ROOT / "data" / "decam_multi_season" / "bench" / "evaluate_v17_tier1_v2"
FREEZE_PATH = ROOT / "freeze.json"

N_FAKES = 150
D_MIN = 180.0
CFG = PRESETS["v17_tier1_v2_d12"]

X1_ADJ = ("15_17", "decam_single_season/overnight/seasons/wide_x1_t+02+01_0/t+02+01_0_adjacent.json", "decam_single_season/overnight/seasons/x1/raw")
X2_ADJ = ("15_17", "decam_single_season/overnight/seasons/wide_x2_t-03+02_1/t-03+02_1_adjacent.json", "decam_single_season/overnight/seasons/x2/raw")
C3_ADJ = ("15_17", "decam_single_season/overnight/seasons/wide_c3_t+03-04_1/t+03-04_1_adjacent.json", "decam_single_season/overnight/seasons/c3/raw")
E1_15_17 = ("15_17", "decam_single_season/cross_season/t-04+02_0_adjacent.json", "decam_single_season/cross_season/raw")
E1_14_18 = ("14_18", "decam_single_season/cross_season/t-04+02_0_reserve.json", "decam_single_season/cross_season/raw")

PICK_RULE = (
    "8 fresh, 100%-local, high-coverage (cov >= 0.87) tiles outside E2 and disjoint "
    "from all tuning, validation (X2 t-03+02, X2 t-02+02, X1 t+02+00), and Evaluation 1-2 tiles: "
    "2 in X1, 2 in X2, 1 in C3 (14-night 2016), 1 in S1 (1-season), "
    "and 2 five-season tiles in E1 (using real 2014+2018 reserve.json)."
)

# (field, name, ra, dec, others)
PICKED: list[tuple[str, str, float, float, tuple[tuple[str, str, str], ...]]] = [
    ("x1", "t+01+01", 34.642944172536204, -4.762833333333333, (X1_ADJ,)),
    ("x1", "t+01+02", 34.6429043554308, -4.596166666666667, (X1_ADJ,)),
    ("x2", "t-03+01", 35.161514788868914, -6.245433333333333, (X2_ADJ,)),
    ("x2", "t-02+01", 35.32917652591261, -6.245433333333333, (X2_ADJ,)),
    ("c3", "t+03-03", 53.21788712445851, -28.6, (C3_ADJ,)),
    ("s1", "t+01+02", 42.98666948723811, 0.3333333333333333, ()),
    ("e1", "t+01+02", 8.101097088960897, -42.67626666666666, (E1_15_17, E1_14_18)),
    ("e1", "t+04+00", 8.786094100628846, -43.0096, (E1_15_17, E1_14_18)),
]

CRITERIA = {
    "more_fakes": "all 8 tiles pooled (4800 fakes, 250-2000 AU): v17_tier1_v2 > v10_baseline at far_5, one-sided paired p < 0.05",
    "useful_depth": "all 8 tiles pooled: m50(v17_tier1_v2) - m50(v10_baseline) >= 0.10 mag at far_5",
    "holds_outside_e1": "6 non-E1 tiles pooled (3600 fakes): meets both more_fakes (p < 0.05) and useful_depth (>= 0.10 mag)",
    "steady": "v17_tier1_v2 finds more fakes on at least 6 of 8 tiles, and on no tile significantly fewer (one-sided paired p < 0.05)",
    "clean_sky": "v17_tier1_v2 has at most 3 clean-sky peaks above its far_5 cutoffs over all 8 tiles",
    "low_season_parity": "fakes seen in < 3 seasons: v17_tier1_v2 is not significantly worse than v10_baseline (one-sided paired p >= 0.05) and recovers >= 95% of v10_baseline's < 3-season count",
}

CODE_FILES = [
    "scripts/decam_multi_season/v17_search.py",
    "scripts/decam_multi_season/v17_gpu.py",
    "scripts/decam_multi_season/v17_clean.py",
    "scripts/decam_multi_season/v17_kernel.c",
    "scripts/decam_multi_season/v17_metal.metal",
    "scripts/decam_multi_season/v17_metal.m",
    "scripts/decam_multi_season/v17_bench.py",
    "scripts/common/v16_process.py",
    "scripts/common/psf_stamps.py",
    "scripts/decam_multi_season/prepare.py",
    "scripts/decam_multi_season/controls.py",
    "scripts/decam_multi_season/evaluate_v17_v2.py",
]


def _tiles() -> dict[str, t5.Tile]:
    out: dict[str, t5.Tile] = {}
    for i, (field, name, ra, dec, others) in enumerate(PICKED):
        base = 20284000 + 10 * i
        raw = f"common/field_runs/e1/tiles/{name}/raw" if field == "e1" else f"decam_single_season/overnight/{field}/field/tiles/{name}/raw"
        key = f"{field}_{name}"
        out[key] = t5.Tile(
            field=field,
            name=name,
            ra=ra,
            dec=dec,
            raw_2016=raw,
            others=others,
            seeds=tuple(base + k for k in (1, 2, 3, 4)),
            folder=f"{ROOT.name}/{key}",
            near_seeds=(base + 5,),
            new=["v17_tier1_v2"],
            d_min=D_MIN,
        )
    return out


def _use(key: str) -> t5.Tile:
    tile = _tiles()[key]
    t5.TILES[key] = tile
    t5.use(key)
    return tile


def _extents_for_tile(tile: t5.Tile) -> dict[str, tuple[int, int]]:
    ext = {"2016": (700, 560)}
    for L in tile.others:
        ext[L[0]] = t5.layer_extent(L[0], D_MIN)
    return ext


def _raw_for(tile: t5.Tile, layer: str) -> Path:
    exts = _extents_for_tile(tile)
    return t5.raw_dir(layer, None if layer == "2016" else exts[layer])


def _max_exps_per_band(plan_path: Path) -> int:
    plan = json.loads(plan_path.read_text())
    if not plan:
        return 0
    counts = Counter(p[1]["ifilter"][0] for p in plan)
    return max(counts.values())


def _sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        while True:
            b = f.read(1 << 20)
            if not b:
                break
            h.update(b)
    return h.hexdigest()


def _raw_signature(tile: t5.Tile) -> dict[str, str]:
    sig: dict[str, str] = {}
    for layer_name in ("2016", *(L[0] for L in tile.others)):
        rdir = _raw_for(tile, layer_name)
        fits = sorted(p.name for p in rdir.glob("*.fits*")) if rdir.exists() else []
        h = hashlib.sha256("\n".join(fits).encode()).hexdigest()
        sig[layer_name] = f"{len(fits)}:{h[:16]}"
    return sig


def _build_round(tile: t5.Tile, seed: int, truth: dict) -> tuple[dict[str, Path], float]:
    check_disk_reserve(20_000_000_000)
    exts = _extents_for_tile(tile)
    out_paths: dict[str, Path] = {}
    t_all = time.perf_counter()
    for layer in t5.LAYERS:
        folder = t5.ROOT / f"round_{seed}" / layer
        out = folder / f"seed_{seed}" / ("nightly.npz" if seed == 0 else f"nightly_fakes{N_FAKES}.npz")
        if not out.is_file():
            stage_dmin = 250.0 if layer == "2016" else D_MIN
            code = t5.stage(folder, layer, truth, d_min=stage_dmin, extent=exts[layer])
            if tile.field == "s1" and layer == "2016":
                with (code / "fields.py").open("a") as f:
                    f.write("MAP_ORIGIN = (0, 0)\nMAP_EXTENT = (800, 620)\n")
            plan_path = _raw_for(tile, layer) / "plan.json"
            max_band = _max_exps_per_band(plan_path) if plan_path.is_file() else 999
            orig_proc = bp.V10_PROCESS
            try:
                if max_band <= 32:
                    bp.V10_PROCESS = bp.REPO_ROOT / "scripts" / "common" / "v16_process.py"
                else:
                    bp.V10_PROCESS = bp.REPO_ROOT / "scripts" / "common" / "v10_process.py"
                args = ["--seed", str(seed)]
                args += ["--fakes-file", str(folder / "fakes_input.json")] if seed else ["--fakes", "0"]
                sec = _run_process(code, args, folder / "process.log", keep_dq7=False)
            finally:
                bp.V10_PROCESS = orig_proc
            if not out.is_file():
                raise RuntimeError(f"no maps written for {tile.field}/{tile.name}/{seed}/{layer}")
            print(f"  build {tile.field}_{tile.name} round_{seed} {layer} (max_band={max_band}): {sec:.1f}s", flush=True)
        out_paths[layer] = out
    return out_paths, time.perf_counter() - t_all


def _run_v10_part(tile: t5.Tile, part: str, maps_path: Path, anti: bool = False) -> float:
    work = t5.ROOT / "runs" / "v10_baseline" / "work"
    work.mkdir(parents=True, exist_ok=True)
    code = t5.ROOT / "round_0" / "2016" / "code"
    with np.load(maps_path) as z:
        nx, ny, pix = int(z["nx"]), int(z["ny"]), float(z["pix"])
    w = _make_wcs(tile.ra, tile.dec, nx, ny, pix)
    path, sec = run_detector("v10", code, maps_path, work / part, anti_parallax=anti, ref_mjd=t5.REF if anti else None)
    data = json.loads(path.read_text())
    metric = data.get("metric", "score")
    c = data.get("candidates", [])
    en = _en_from_radec(w, nx, ny, pix, np.array([x["ra"] for x in c]), np.array([x["dec"] for x in c])) if c else []
    rows = [
        dict(score=float(x[metric]), e0=float(e), n0=float(n), dist_au=x["dist_au"], ve=x["v_e"], vn=x["v_n"])
        for x, (e, n) in zip(c, en)
    ]
    if part == "clean":
        (t5.ROOT / "runs" / "v10_baseline" / "covered.json").write_text(json.dumps(float(data["boxes"][0]["covered"])))
    t5.save("v10_baseline", part, rows, sec)
    return float(sec)


def _run_v17_part(tile: t5.Tile, part: str, layers: list[SeasonLayer], cfg: V17Config, anti: bool = False) -> float:
    t0 = time.perf_counter()
    cands = search_v17(
        layers,
        cfg=cfg,
        anti_parallax=anti,
        tile_ra=tile.ra,
        tile_dec=tile.dec,
        ref_mjd=t5.REF,
        box_e=(-300.0, 300.0),
        box_n=(-300.0, 300.0),
        d_min=D_MIN,
        device="gpu",
    )
    sec = time.perf_counter() - t0
    t5.save("v17_tier1_v2", part, cands, sec)
    return float(sec)


def cmd_check(_args) -> None:
    tiles = _tiles()
    free_gb = check_disk_reserve(20_000_000_000) / (1024**3)
    print(f"Disk free: {free_gb:.1f} GiB (>= 20 GiB OK)")
    for key, tile in tiles.items():
        _use(key)
        sig = _raw_signature(tile)
        exts = _extents_for_tile(tile)
        max_bands = {
            L: _max_exps_per_band(_raw_for(tile, L) / "plan.json")
            for L in t5.LAYERS
        }
        print(f"  {key:12s} layers={list(t5.LAYERS)} max_band={max_bands} raw={sig} ext={exts}")
    print("All 8 tiles checked and local.")


def cmd_freeze(_args) -> None:
    ROOT.mkdir(parents=True, exist_ok=True)
    if FREEZE_PATH.exists():
        raise SystemExit(f"Refusing to overwrite existing {FREEZE_PATH}")
    tiles = _tiles()
    code_hashes = {rel: _sha256_file(REPO_ROOT / rel) for rel in CODE_FILES}
    tile_meta = {}
    for key, tile in tiles.items():
        _use(key)
        tile_meta[key] = {
            "field": tile.field,
            "name": tile.name,
            "ra": tile.ra,
            "dec": tile.dec,
            "layers": list(t5.LAYERS),
            "seeds": list(tile.seeds),
            "near_seeds": list(tile.near_seeds),
            "fakes_per_seed": N_FAKES,
            "mag_range": list(t5.MAG_RANGE),
            "color_mode": "kbo",
            "shuffles": t5.SHUFFLES,
            "shuffle_seed": t5.SHUFFLE_SEED,
            "match_arcsec": t5.MATCH_ARCSEC,
            "d_min": D_MIN,
            "raw_sig": _raw_signature(tile),
        }
    freeze_doc = {
        "created_at": time.strftime("%Y-%m-%dT%H:%M:%S%z"),
        "pick_rule": PICK_RULE,
        "criteria": CRITERIA,
        "v17_config": asdict(CFG),
        "code_hashes": code_hashes,
        "tiles": tile_meta,
    }
    FREEZE_PATH.write_text(json.dumps(freeze_doc, indent=2) + "\n")
    print(f"Froze Evaluation 3 to {FREEZE_PATH}")


def cmd_run(_args) -> None:
    if not FREEZE_PATH.exists():
        raise SystemExit(f"Missing {FREEZE_PATH}; run freeze first")
    frozen = json.loads(FREEZE_PATH.read_text())
    for rel, expected in frozen["code_hashes"].items():
        actual = _sha256_file(REPO_ROOT / rel)
        if actual != expected:
            raise SystemExit(f"Frozen code mismatch on {rel}: {actual[:12]} != {expected[:12]}")

    t_eval_start = time.perf_counter()
    tiles = _tiles()
    for key, tile in tiles.items():
        _use(key)
        if (t5.ROOT / "report.json").is_file():
            print(f"[{key}] already complete; skipping", flush=True)
            continue

        t_tile = time.perf_counter()
        print(f"\n=== [{key}] layers={list(t5.LAYERS)} ===", flush=True)
        plans = [p for L in t5.LAYERS for p in json.loads((_raw_for(tile, L) / "plan.json").read_text())]
        common = dict(
            field_ra=tile.ra,
            field_dec=tile.dec,
            mjd_ref=t5.REF,
            exp_keys=[p[0] for p in plans],
            mjds=np.array([p[1]["mjd_obs"] for p in plans], dtype=float),
            bands=[p[1]["ifilter"][0] for p in plans],
            mag_range=t5.MAG_RANGE,
            color_mode="kbo",
        )

        # 1. Round 0 (clean + anti + 30 shuffles)
        truth0 = draw_population(n=0, seed=0, dist_range=(250.0, 2000.0), **common)
        paths0, build0 = _build_round(tile, 0, truth0)
        clean_ls = _load_layers_from_paths(paths0)

        sec_v10: list[float] = []
        sec_v17: list[float] = []
        ctrl_v10: list[float] = []
        ctrl_v17: list[float] = []

        sec_v10.append(_run_v10_part(tile, "clean", paths0["2016"], anti=False))
        _run_v10_part(tile, "anti", paths0["2016"], anti=True)
        with np.load(paths0["2016"]) as z:
            mjd16 = z["mjd"].copy()
            nx16, ny16, pix16 = int(z["nx"]), int(z["ny"]), float(z["pix"])
        w16 = _make_wcs(tile.ra, tile.dec, nx16, ny16, pix16)
        perms16 = make_derangements(mjd16, t5.SHUFFLES, seed=t5.SHUFFLE_SEED)
        batch_dir = t5.ROOT / "runs" / "v10_baseline" / "work" / "shuffles_batch"
        code16 = t5.ROOT / "round_0" / "2016" / "code"
        for i, (cpath, sec_sh) in enumerate(run_detector_shuffles_batch("v10", code16, paths0["2016"], batch_dir, perms16)):
            data = json.loads(cpath.read_text())
            metric = data.get("metric", "score")
            c = data.get("candidates", [])
            en = _en_from_radec(w16, nx16, ny16, pix16, np.array([x["ra"] for x in c]), np.array([x["dec"] for x in c])) if c else []
            rows = [
                dict(score=float(x[metric]), e0=float(e), n0=float(n), dist_au=x["dist_au"], ve=x["v_e"], vn=x["v_n"])
                for x, (e, n) in zip(c, en)
            ]
            t5.save("v10_baseline", f"shuffle_{i}", rows, sec_sh)
            ctrl_v10.append(sec_sh)

        clean_v17, mask_stats = mask_static_residuals(
            clean_ls, z_thr=CFG.static_z_thr, dilate_px=CFG.static_dilate_px, var_slack=CFG.static_var_slack,
        )
        print(f"  [{key}] v17 clean mask stats: {mask_stats}", flush=True)
        run_cfg = V17Config(**(asdict(CFG) | {"static_mask": False}))
        sec_v17.append(_run_v17_part(tile, "clean", clean_v17, run_cfg, anti=False))
        _run_v17_part(tile, "anti", clean_v17, run_cfg, anti=True)
        perms_all = t5.layer_perms(clean_ls)
        for i, perms in enumerate(perms_all):
            shuf_ls = [
                SeasonLayer(
                    name=L.name, mjd=L.mjd, psi=L.psi[p], phi=L.phi[p],
                    origin_e=L.origin_e, origin_n=L.origin_n, pix=L.pix, season_ids=L.season_ids,
                )
                for L, p in zip(clean_v17, perms)
            ]
            ctrl_v17.append(_run_v17_part(tile, f"shuffle_{i}", shuf_ls, run_cfg, anti=False))

        _unlink_npz(paths0)
        del clean_ls, clean_v17
        print(
            f"  [{key}] clean: v10={sec_v10[0]:.2f}s (ctrl {sum(ctrl_v10):.1f}s), "
            f"v17={sec_v17[0]:.2f}s (ctrl {sum(ctrl_v17):.1f}s)",
            flush=True,
        )

        # 2. Fake rounds (250-2000 AU and 180-250 AU), streaming .npz cleanup
        build_secs = [build0]
        for seed in (*tile.seeds, *tile.near_seeds):
            is_near = seed in tile.near_seeds
            dist = (180.0, 250.0) if is_near else (250.0, 2000.0)
            truth = draw_population(n=t5.N_FAKES, seed=seed, dist_range=dist, **common)
            paths_s, bsec = _build_round(tile, seed, truth)
            build_secs.append(bsec)
            ls_s = _load_layers_from_paths(paths_s)
            s10 = _run_v10_part(tile, f"fakes_{seed}", paths_s["2016"], anti=False)
            s17 = _run_v17_part(tile, f"fakes_{seed}", ls_s, CFG, anti=False)
            sec_v10.append(s10)
            sec_v17.append(s17)
            _unlink_npz(paths_s)
            del ls_s
            print(
                f"  [{key}] seed={seed} ({'180-250' if is_near else '250-2000'}): "
                f"v10={s10:.2f}s, v17={s17:.2f}s",
                flush=True,
            )

        # 3. Canonical tile5 scoring + per-tile report.json
        base_rows, base_rep = t5.score("v10_baseline")
        v17_rows, v17_rep = t5.score("v17_tier1_v2")
        (t5.ROOT / "runs" / "v10_baseline" / "fakes.json").write_text(json.dumps(base_rows))
        (t5.ROOT / "runs" / "v17_tier1_v2" / "fakes.json").write_text(json.dumps(v17_rows))
        timings = {
            "build_secs": [round(x, 2) for x in build_secs],
            "v10_search_secs": [round(x, 3) for x in sec_v10],
            "v17_search_secs": [round(x, 3) for x in sec_v17],
            "v10_ctrl_total_sec": round(sum(ctrl_v10), 2),
            "v17_ctrl_total_sec": round(sum(ctrl_v17), 2),
            "total_tile_sec": round(time.perf_counter() - t_tile, 2),
        }
        (t5.ROOT / "timings.json").write_text(json.dumps(timings, indent=1))
        (t5.ROOT / "report.json").write_text(
            json.dumps(dict(tile=key, detectors={"v10_baseline": base_rep, "v17_tier1_v2": v17_rep}, timings=timings), indent=1)
        )
        print(f"=== [{key}] done in {timings['total_tile_sec']:.1f}s ===", flush=True)

    print(f"\nAll 8 tiles complete in {(time.perf_counter() - t_eval_start)/60:.1f} min", flush=True)


def cmd_report(_args) -> None:
    tiles = _tiles()
    rows = []
    all_v10, all_v17, all_mag, all_ns, all_is_e1 = [], [], [], [], []
    near10_tot, near17_tot, near_tot = 0, 0, 0
    clean_peaks_v10, clean_peaks_v17 = 0, 0
    tot_build = tot_v10_ctrl = tot_v17_ctrl = tot_wall = 0.0

    for key in tiles:
        _use(key)
        base_rows, base_rep = t5.score("v10_baseline")
        v17_rows, v17_rep = t5.score("v17_tier1_v2")
        timings_path = t5.ROOT / "timings.json"
        timings = json.loads(timings_path.read_text()) if timings_path.is_file() else {}
        tot_build += sum(timings.get("build_secs", []))
        tot_v10_ctrl += float(timings.get("v10_ctrl_total_sec", 0.0))
        tot_v17_ctrl += float(timings.get("v17_ctrl_total_sec", 0.0))
        tot_wall += float(timings.get("total_tile_sec", 0.0))

        o10 = base_rep["operating_points"]["far_5"]
        o17 = v17_rep["operating_points"]["far_5"]
        t10 = o10["threshold"]
        t17 = o17["threshold"]
        h10 = [f["best_score"] is not None and f["best_score"] > t10 for f in base_rows]
        h17 = [f["best_score"] is not None and f["best_score"] > t17 for f in v17_rows]
        mags = [float(f["mag_r"]) for f in base_rows]
        seas = [int(f["seasons"]) for f in base_rows]

        p_tile = _paired(h10, h17, mags)
        n10_near = v17_rep.get("near_180_250", {}).get("far_5", {}).get("overall", {}).get("hits", 0)
        n10_near_base = base_rep.get("near_180_250", {}).get("far_5", {}).get("overall", {}).get("hits", 0)
        n_near_tot = v17_rep.get("near_180_250", {}).get("far_5", {}).get("overall", {}).get("total", 0)
        near10_tot += int(n10_near_base)
        near17_tot += int(n10_near)
        near_tot += int(n_near_tot)

        clean_peaks_v10 += int(o10["clean_above"])
        clean_peaks_v17 += int(o17["clean_above"])

        med_s10 = float(np.median(timings["v10_search_secs"])) if timings.get("v10_search_secs") else 0.0
        med_s17 = float(np.median(timings["v17_search_secs"])) if timings.get("v17_search_secs") else 0.0

        rows.append({
            "key": key,
            "layers": list(t5.LAYERS),
            "thr10": round(t10, 3),
            "thr17": round(t17, 3),
            "n10": p_tile["base"],
            "n17": p_tile["new"],
            "gain": p_tile["gained"],
            "loss": p_tile["lost"],
            "p_gt": p_tile["p"],
            "p_lt": p_tile["p_worse"],
            "m50_10": o10["m50"],
            "m50_17": o17["m50"],
            "cp10": int(o10["clean_above"]),
            "cp17": int(o17["clean_above"]),
            "near10": int(n10_near_base),
            "near17": int(n10_near),
            "med_s10": round(med_s10, 2),
            "med_s17": round(med_s17, 2),
        })
        all_v10.extend(h10)
        all_v17.extend(h17)
        all_mag.extend(mags)
        all_ns.extend(seas)
        all_is_e1.extend([key.startswith("e1_")] * len(h10))

    p_all = _paired(all_v10, all_v17, all_mag)
    ext_idx = [i for i, e in enumerate(all_is_e1) if not e]
    p_ext = _paired([all_v10[i] for i in ext_idx], [all_v17[i] for i in ext_idx], [all_mag[i] for i in ext_idx])

    low_idx = [i for i, s in enumerate(all_ns) if s < 3]
    p_low = _paired([all_v10[i] for i in low_idx], [all_v17[i] for i in low_idx], [all_mag[i] for i in low_idx])
    low_ratio = (p_low["new"] / p_low["base"]) if p_low["base"] > 0 else 1.0

    hi_idx = [i for i, s in enumerate(all_ns) if s >= 3]
    p_hi = _paired([all_v10[i] for i in hi_idx], [all_v17[i] for i in hi_idx], [all_mag[i] for i in hi_idx])

    dm_all = round(p_all["m50_new"] - p_all["m50_base"], 3)
    dm_ext = round(p_ext["m50_new"] - p_ext["m50_base"], 3)
    n_better = sum(1 for r in rows if r["n17"] > r["n10"])
    n_sig_worse = sum(1 for r in rows if r["p_lt"] < 0.05)

    crit = {
        "more_fakes": p_all["p"] < 0.05 and p_all["new"] > p_all["base"],
        "useful_depth": dm_all >= 0.10,
        "holds_outside_e1": p_ext["p"] < 0.05 and p_ext["new"] > p_ext["base"] and dm_ext >= 0.10,
        "steady": n_better >= 6 and n_sig_worse == 0,
        "clean_sky": clean_peaks_v17 <= 3,
        "low_season_parity": p_low["p_worse"] >= 0.05 and low_ratio >= 0.95,
    }

    print(f"{'Tile':12s} {'v10':>5s} {'v17':>5s} {'+g/-l':>9s} {'m50_10':>7s} {'m50_17':>7s} {'dm50':>6s} {'cp17':>4s} {'near17':>6s} {'s10':>5s} {'s17':>5s}")
    for r in rows:
        dm = r["m50_17"] - r["m50_10"]
        print(
            f"{r['key']:12s} {r['n10']:5d} {r['n17']:5d} +{r['gain']:3d}/-{r['loss']:<3d} "
            f"{r['m50_10']:7.3f} {r['m50_17']:7.3f} {dm:+6.3f} {r['cp17']:4d} {r['near17']:6d} "
            f"{r['med_s10']:5.2f} {r['med_s17']:5.2f}"
        )
    print("-" * 88)
    print(f"ALL ({p_all['fakes']}):  v10={p_all['base']} v17={p_all['new']} (+{p_all['gained']}/-{p_all['lost']}, p={p_all['p']:.2e}) m50={p_all['m50_base']:.3f}->{p_all['m50_new']:.3f} ({dm_all:+.3f})")
    print(f"OUTSIDE E1:  v10={p_ext['base']} v17={p_ext['new']} (+{p_ext['gained']}/-{p_ext['lost']}, p={p_ext['p']:.2e}) m50={p_ext['m50_base']:.3f}->{p_ext['m50_new']:.3f} ({dm_ext:+.3f})")
    print(f"<3 seasons:  {p_low['base']} -> {p_low['new']} / {p_low['fakes']} (ratio={low_ratio:.3f}, +{p_low['gained']}/-{p_low['lost']}, p_worse={p_low['p_worse']:.3f})")
    print(f">=3 seasons: {p_hi['base']} -> {p_hi['new']} / {p_hi['fakes']} (+{p_hi['gained']}/-{p_hi['lost']}, p={p_hi['p']:.2e})")
    print(f"180-250 AU:  v10={near10_tot} v17={near17_tot} / {near_tot}")
    print(f"Clean peaks: v10={clean_peaks_v10}, v17={clean_peaks_v17}")
    print(f"Timings:     wall={tot_wall/60:.1f}m, build={tot_build/60:.1f}m, v10_ctrl={tot_v10_ctrl/60:.1f}m, v17_ctrl={tot_v17_ctrl/60:.1f}m")
    print(f"Criteria:    {crit} -> PASS={all(crit.values())}")

    summary = {
        "rows": rows,
        "pooled": p_all | {"dm50": dm_all},
        "outside_e1": p_ext | {"dm50": dm_ext},
        "low_seasons": p_low | {"ratio": round(low_ratio, 4)},
        "hi_seasons": p_hi,
        "near_180_250": {"v10": near10_tot, "v17": near17_tot, "total": near_tot},
        "clean_peaks": {"v10": clean_peaks_v10, "v17": clean_peaks_v17},
        "timings_min": {
            "wall": round(tot_wall / 60.0, 2),
            "build": round(tot_build / 60.0, 2),
            "v10_ctrl": round(tot_v10_ctrl / 60.0, 2),
            "v17_ctrl": round(tot_v17_ctrl / 60.0, 2),
        },
        "criteria": crit,
        "pass": all(crit.values()),
    }
    (ROOT / "report.json").write_text(json.dumps(summary, indent=2) + "\n")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=["check", "freeze", "run", "report"])
    args = ap.parse_args()
    {"check": cmd_check, "freeze": cmd_freeze, "run": cmd_run, "report": cmd_report}[args.cmd](args)


if __name__ == "__main__":
    main()
