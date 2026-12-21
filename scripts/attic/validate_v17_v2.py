"""Blind Validation 4 of v17_tier1_v2_d12 against v10_baseline on fresh tile X1 t+02+00.

Usage:
  .venv/bin/python -B scripts/decam_multi_season/validate_v17_v2.py freeze
  V10_DEVICE=metal .venv/bin/python -B scripts/decam_multi_season/validate_v17_v2.py run
  .venv/bin/python -B scripts/decam_multi_season/validate_v17_v2.py report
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
from decam_multi_season.fields import check_disk_reserve  # noqa: E402
from common.orbits import draw_population  # noqa: E402
from decam_multi_season.prepare import _run_process  # noqa: E402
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

TILE_KEY = "x1_t+02+00_v17_v2"
RA = 34.810270848894866
DEC = -4.9295
SEEDS = (20283001, 20283002, 20283003, 20283004)
NEAR_SEEDS = (20283005,)
D_MIN = 180.0
EXTENTS = {"2016": (700, 560), "15_17": (1250, 950)}
DETECTORS = ("v10_baseline", "v17_tier1_v2")
CFG = PRESETS["v17_tier1_v2_d12"]

CRITERIA = {
    "deeper_than_single": "v17_tier1_v2_d12 finds more fakes than v10_baseline at far_5, one-sided paired p < 0.05",
    "useful_depth": "v17_tier1_v2_d12 is at least 0.10 mag deeper (m50) than v10_baseline at far_5",
    "no_lt3_regression": "on fakes seen in <3 seasons (1 or 2), v17_tier1_v2_d12 is not significantly worse than v10_baseline at far_5 (p_worse >= 0.05)",
    "clean_sky": "v17_tier1_v2_d12 has at most 1 clean-sky peak above its far_5 cutoff",
    "note": "Judged on 250-2000 AU KBO-colour fakes. 180-250 AU round is reported and does not affect the verdict.",
}


def register_tile() -> None:
    t5.TILES[TILE_KEY] = t5.Tile(
        field="x1",
        name="t+02+00",
        ra=RA,
        dec=DEC,
        raw_2016="decam_single_season/overnight/x1/field/tiles/t+02+00/raw",
        others=(("15_17", "decam_single_season/overnight/seasons/wide_x1_t+02+01_0/t+02+01_0_adjacent.json", "decam_single_season/overnight/seasons/x1/raw"),),
        seeds=SEEDS,
        folder="validate_x1_t+02+00_v17_v2",
        frozen=False,
        near_seeds=NEAR_SEEDS,
        new="v17_tier1_v2",
        d_min=D_MIN,
        color_mode="kbo",
    )
    t5.use(TILE_KEY)


def _raw_for(layer: str) -> Path:
    return t5.raw_dir(layer, None if layer == "2016" else EXTENTS[layer])


def _max_exps_per_band(plan_path: Path) -> int:
    plan = json.loads(plan_path.read_text())
    if not plan:
        return 0
    return max(Counter(p[1]["ifilter"][0] for p in plan).values())


def protocol() -> dict:
    register_tile()
    files = [
        *sorted((t5.REPO_ROOT / "scripts" / "decam_multi_season").glob("*.py")),
        *sorted((t5.REPO_ROOT / "scripts" / "decam_multi_season").glob("*.c")),
        *sorted((t5.REPO_ROOT / "scripts" / "decam_multi_season").glob("*.m")),
        *sorted((t5.REPO_ROOT / "scripts" / "decam_multi_season").glob("*.metal")),
        *sorted((t5.REPO_ROOT / "scripts").glob("v16_*.py")),
    ]
    plans = {L: json.loads((_raw_for(L) / "plan.json").read_text()) for L in t5.LAYERS}
    return json.loads(json.dumps({
        "tile": "x1/t+02+00",
        "ra": RA,
        "dec": DEC,
        "d_min": D_MIN,
        "extents": EXTENTS,
        "seeds": list(SEEDS),
        "near_seeds": list(NEAR_SEEDS),
        "fakes_per_seed": t5.N_FAKES,
        "mag_range": list(t5.MAG_RANGE),
        "color_mode": "kbo",
        "shuffles": t5.SHUFFLES,
        "shuffle_seed": t5.SHUFFLE_SEED,
        "match_arcsec": t5.MATCH_ARCSEC,
        "cfg": asdict(CFG),
        "criteria": CRITERIA,
        "plan_counts": {L: len(p) for L, p in plans.items()},
        "sha256": {
            str(f.relative_to(t5.REPO_ROOT)): hashlib.sha256(f.read_bytes()).hexdigest()
            for f in files
        },
    }))


def freeze() -> None:
    register_tile()
    path = t5.ROOT / "freeze.json"
    if path.exists():
        raise SystemExit(f"already frozen: {path}")
    t5.ROOT.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(protocol(), indent=1) + "\n")
    print(f"froze {path}")


def _check_frozen() -> None:
    path = t5.ROOT / "freeze.json"
    if not path.is_file():
        raise SystemExit("not frozen yet; run freeze first")
    if json.loads(path.read_text()) != protocol():
        raise SystemExit("code, images, or protocol changed since freeze")


def _build_round(seed: int, truth: dict) -> dict[str, Path]:
    check_disk_reserve(20_000_000_000)
    out_paths: dict[str, Path] = {}
    for layer in t5.LAYERS:
        folder = t5.ROOT / f"round_{seed}" / layer
        out = folder / f"seed_{seed}" / ("nightly.npz" if seed == 0 else f"nightly_fakes{t5.N_FAKES}.npz")
        if not out.is_file():
            stage_dmin = 250.0 if layer == "2016" else D_MIN
            code = t5.stage(folder, layer, truth, d_min=stage_dmin, extent=EXTENTS[layer])
            max_band = _max_exps_per_band(_raw_for(layer) / "plan.json")
            orig_proc = bp.V10_PROCESS
            try:
                bp.V10_PROCESS = (
                    bp.REPO_ROOT / "scripts" / "common" / "v16_process.py"
                    if max_band <= 32
                    else bp.REPO_ROOT / "scripts" / "common" / "v10_process.py"
                )
                args = ["--seed", str(seed)]
                args += ["--fakes-file", str(folder / "fakes_input.json")] if seed else ["--fakes", "0"]
                sec = _run_process(code, args, folder / "process.log", keep_dq7=False)
            finally:
                bp.V10_PROCESS = orig_proc
            if not out.is_file():
                raise RuntimeError(f"no maps written for {seed}/{layer}")
            print(f"build round {seed} {layer} (max_band={max_band}): {sec:.1f}s", flush=True)
        out_paths[layer] = out
    return out_paths


def _run_v10_part(part: str, maps_path: Path, anti: bool = False) -> float:
    work = t5.ROOT / "runs" / "v10_baseline" / "work"
    work.mkdir(parents=True, exist_ok=True)
    code = t5.ROOT / "round_0" / "2016" / "code"
    with np.load(maps_path) as z:
        nx, ny, pix = int(z["nx"]), int(z["ny"]), float(z["pix"])
    w = _make_wcs(RA, DEC, nx, ny, pix)
    path, sec = t5.run_detector("v10", code, maps_path, work / part, anti_parallax=anti, ref_mjd=t5.REF if anti else None)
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


def _run_v17_part(part: str, layers: list[SeasonLayer], cfg: V17Config, anti: bool = False) -> float:
    t0 = time.perf_counter()
    cands = search_v17(
        layers,
        cfg=cfg,
        anti_parallax=anti,
        tile_ra=RA,
        tile_dec=DEC,
        ref_mjd=t5.REF,
        box_e=(-300.0, 300.0),
        box_n=(-300.0, 300.0),
        d_min=D_MIN,
        device="gpu",
    )
    sec = time.perf_counter() - t0
    t5.save("v17_tier1_v2", part, cands, sec)
    return float(sec)


def run() -> None:
    register_tile()
    _check_frozen()
    if (t5.ROOT / "runs").exists():
        raise SystemExit("this validation has already been run; it runs once")

    t_start = time.perf_counter()
    plans = [p for L in t5.LAYERS for p in json.loads((_raw_for(L) / "plan.json").read_text())]
    common = dict(
        field_ra=RA,
        field_dec=DEC,
        mjd_ref=t5.REF,
        exp_keys=[p[0] for p in plans],
        mjds=np.array([p[1]["mjd_obs"] for p in plans], dtype=float),
        bands=[p[1]["ifilter"][0] for p in plans],
        mag_range=t5.MAG_RANGE,
        color_mode="kbo",
    )

    # 1. Round 0 (clean + anti + 30 shuffles)
    truth0 = draw_population(n=0, seed=0, dist_range=(250.0, 2000.0), **common)
    paths0 = _build_round(0, truth0)
    clean_ls = _load_layers_from_paths(paths0)

    _run_v10_part("clean", paths0["2016"], anti=False)
    _run_v10_part("anti", paths0["2016"], anti=True)
    with np.load(paths0["2016"]) as z:
        mjd16 = z["mjd"].copy()
        nx16, ny16, pix16 = int(z["nx"]), int(z["ny"]), float(z["pix"])
    w16 = _make_wcs(RA, DEC, nx16, ny16, pix16)
    perms16 = t5.make_derangements(mjd16, t5.SHUFFLES, seed=t5.SHUFFLE_SEED)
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

    clean_v17, mask_stats = mask_static_residuals(
        clean_ls, z_thr=CFG.static_z_thr, dilate_px=CFG.static_dilate_px, var_slack=CFG.static_var_slack,
    )
    print(f"v17_tier1_v2 clean mask stats: {mask_stats}", flush=True)
    run_cfg = V17Config(**(asdict(CFG) | {"static_mask": False}))
    _run_v17_part("clean", clean_v17, run_cfg, anti=False)
    _run_v17_part("anti", clean_v17, run_cfg, anti=True)
    perms_all = t5.layer_perms(clean_ls)
    for i, perms in enumerate(perms_all):
        shuf_ls = [
            SeasonLayer(
                name=L.name, mjd=L.mjd, psi=L.psi[p], phi=L.phi[p],
                origin_e=L.origin_e, origin_n=L.origin_n, pix=L.pix, season_ids=L.season_ids,
            )
            for L, p in zip(clean_v17, perms)
        ]
        _run_v17_part(f"shuffle_{i}", shuf_ls, run_cfg, anti=False)

    _unlink_npz(paths0)
    del clean_ls, clean_v17
    gc.collect()

    # 2. Fake rounds (250-2000 AU and 180-250 AU)
    for seed in (*SEEDS, *NEAR_SEEDS):
        dist = (180.0, 250.0) if seed in NEAR_SEEDS else (250.0, 2000.0)
        truth = draw_population(n=t5.N_FAKES, seed=seed, dist_range=dist, **common)
        paths_s = _build_round(seed, truth)
        ls_s = _load_layers_from_paths(paths_s)
        _run_v10_part(f"fakes_{seed}", paths_s["2016"], anti=False)
        _run_v17_part(f"fakes_{seed}", ls_s, CFG, anti=False)
        _unlink_npz(paths_s)
        del ls_s
        gc.collect()

    print(f"Validation 4 run finished in {time.perf_counter() - t_start:.1f}s", flush=True)
    report()


def report() -> dict:
    register_tile()
    scored = {n: t5.score(n) for n in DETECTORS}
    base_rows, base_rep = scored["v10_baseline"]
    v17_rows, v17_rep = scored["v17_tier1_v2"]

    t10 = base_rep["operating_points"]["far_5"]["threshold"]
    t17 = v17_rep["operating_points"]["far_5"]["threshold"]
    h10 = [f["best_score"] is not None and f["best_score"] > t10 for f in base_rows]
    h17 = [f["best_score"] is not None and f["best_score"] > t17 for f in v17_rows]
    mags = [float(f["mag_r"]) for f in base_rows]
    seas = [int(f["seasons"]) for f in base_rows]

    vs_all = _paired(h10, h17, mags)
    lt3_idx = [i for i, s in enumerate(seas) if s < 3]
    lt3_vs_v10 = _paired([h10[i] for i in lt3_idx], [h17[i] for i in lt3_idx], [mags[i] for i in lt3_idx])
    ge3_idx = [i for i, s in enumerate(seas) if s >= 3]
    ge3_vs_v10 = _paired([h10[i] for i in ge3_idx], [h17[i] for i in ge3_idx], [mags[i] for i in ge3_idx])

    o10 = base_rep["operating_points"]["far_5"]
    o17 = v17_rep["operating_points"]["far_5"]
    checks = dict(
        deeper_than_single=o17["overall"]["hits"] > o10["overall"]["hits"] and vs_all["p"] < 0.05,
        useful_depth=(o17["m50"] - o10["m50"]) >= 0.10,
        no_lt3_regression=lt3_vs_v10["p_worse"] >= 0.05,
        clean_sky=o17["clean_above"] <= 1,
    )
    out = dict(
        tile="x1/t+02+00",
        fakes=len(base_rows),
        detectors={"v10_baseline": base_rep, "v17_tier1_v2": v17_rep},
        vs_v10_far_5=vs_all,
        lt3_seasons_vs_v10=lt3_vs_v10,
        ge3_seasons_vs_v10=ge3_vs_v10,
        verdict=dict(checks=checks, passed=all(checks.values())),
    )
    (t5.ROOT / "runs" / "v10_baseline" / "fakes.json").write_text(json.dumps(base_rows))
    (t5.ROOT / "runs" / "v17_tier1_v2" / "fakes.json").write_text(json.dumps(v17_rows))
    (t5.ROOT / "report.json").write_text(json.dumps(out, indent=1) + "\n")

    print(f"\n{out['tile']}: {out['fakes']} fakes, controls {base_rep['ctrl_area_deg2']} deg2")
    print(f"  v10_baseline : thr={t10:.3f} clean={o10['clean_above']} hits={o10['overall']['hits']} m50={o10['m50']}")
    print(f"  v17_tier1_v2 : thr={t17:.3f} clean={o17['clean_above']} hits={o17['overall']['hits']} m50={o17['m50']} (+{vs_all['gained']} -{vs_all['lost']} p={vs_all['p']:.2g})")
    n_near = v17_rep.get("near_180_250", {}).get("far_5", {}).get("overall", {})
    print(f"  180-250 AU   : {n_near.get('hits')}/{n_near.get('total')}")
    print(f"  <3 seasons   : {lt3_vs_v10}")
    print(f"  >=3 seasons  : {ge3_vs_v10}")
    print("  Verdict:", json.dumps(out["verdict"], indent=1))
    return out


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("action", choices=("freeze", "run", "report"))
    args = ap.parse_args()
    dict(freeze=freeze, run=run, report=report)[args.action]()


if __name__ == "__main__":
    main()
