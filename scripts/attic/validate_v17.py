"""Blind validation of v17_tier1_final (with wide 180 AU maps) on fresh tile X2 t-02+02.

    .venv/bin/python -B scripts/decam_multi_season/validate_v17.py freeze
    V10_DEVICE=metal .venv/bin/python -B scripts/decam_multi_season/validate_v17.py run
    .venv/bin/python -B scripts/decam_multi_season/validate_v17.py report
"""

from __future__ import annotations

import argparse
import gc
import hashlib
import json
import sys
import time
from dataclasses import asdict
from pathlib import Path

import numpy as np
from scipy.stats import binomtest
sys.path.insert(0, str(next(p for p in Path(__file__).resolve().parents if p.name == "scripts")))
import codepaths  # noqa: E402

codepaths.add()

from decam_multi_season import tile5 as t5
from decam_multi_season.controls import make_derangements, run_detector
from decam_multi_season.fields import check_disk_reserve
from decam_multi_season.metrics import BOX_AREA_DEG2, _en_from_radec, _make_wcs, _summarize_pooled_op, far_threshold, fit_m50
from common.orbits import draw_population
from decam_multi_season.prepare import _run_process
from decam_multi_season.v13_multiseason import SeasonLayer, _season_id_from_mjd, search_5season_v13
from decam_multi_season.v17_bench import PRESETS
from decam_multi_season.v17_clean import mask_static_residuals
from decam_multi_season.v17_search import V17Config, search_v17

TILE_KEY = "x2_t-02+02_v17"
RA = 35.32928182080232
DEC = -6.078766666666667
SEEDS = (20280401, 20280402, 20280403, 20280404)
NEAR_SEEDS = (20280405, 20280406)
D_MIN = 180.0
EXTENTS = {"2016": (700, 560), "15_17": (1250, 950)}
DETECTORS = ("v10_baseline", "v13_d180", "v17_tier1")
CFG = PRESETS["v17_tier1_final"]

CRITERIA = {
    "deeper_than_single": "v17_tier1 finds more fakes than v10_baseline at far_5, one-sided paired p < 0.05",
    "useful_depth": "v17_tier1 is at least 0.10 mag deeper (m50) than v10_baseline at far_5",
    "beats_or_matches_v13": "v17_tier1 finds at least as many fakes as v13_d180 at far_5",
    "no_lt3_regression": "on fakes seen in <3 seasons (1 or 2), v17_tier1 is not significantly worse than v10_baseline at far_5 (p_worse >= 0.05)",
    "clean_sky": "v17_tier1 has at most one clean-sky peak above its far_5 cutoff",
    "note": "Judged on 250-2000 AU KBO-colour fakes. 180-250 AU rounds are reported and do not affect the verdict.",
}


def register_tile() -> None:
    t5.TILES[TILE_KEY] = t5.Tile(
        field="x2",
        name="t-02+02",
        ra=RA,
        dec=DEC,
        raw_2016="decam_single_season/overnight/x2/field/tiles/t-02+02/raw",
        others=(("15_17", "decam_single_season/overnight/seasons/wide_x2_t-03+02_1/t-03+02_1_adjacent.json", "decam_single_season/overnight/seasons/x2/raw"),),
        seeds=SEEDS,
        folder="validate_x2_t-02+02_v17",
        frozen=False,
        near_seeds=NEAR_SEEDS,
        new="v17_tier1",
        d_min=D_MIN,
        color_mode="kbo",
    )
    t5.use(TILE_KEY)


def _raw_for(layer: str) -> Path:
    return t5.raw_dir(layer, None if layer == "2016" else EXTENTS[layer])


def protocol() -> dict:
    register_tile()
    files = [*sorted((t5.REPO_ROOT / "scripts" / "decam_multi_season").glob("*")),
             *(t5.REPO_ROOT / "scripts" / "common" / n for n in ("orbits.py", "psf_stamps.py", "kbo_colors.json")),
             *sorted((t5.REPO_ROOT / "scripts" / "common" / "v9" / "code").glob("*")),
             *sorted((t5.REPO_ROOT / "scripts" / "common").glob("v10_*")), *sorted((t5.REPO_ROOT / "scripts" / "common").glob("fast_stack.py"))]
    plans = {L: json.loads((_raw_for(L) / "plan.json").read_text()) for L in t5.LAYERS}
    return json.loads(
        json.dumps(
            dict(
                tile="x2/t-02+02",
                ra=RA,
                dec=DEC,
                d_min=D_MIN,
                extents=EXTENTS,
                seeds=list(SEEDS),
                near_seeds=list(NEAR_SEEDS),
                fakes_per_seed=t5.N_FAKES,
                mag_range=list(t5.MAG_RANGE),
                color_mode="kbo",
                shuffles=t5.SHUFFLES,
                shuffle_seed=t5.SHUFFLE_SEED,
                match_arcsec=t5.MATCH_ARCSEC,
                detectors=list(DETECTORS),
                v17_cfg=asdict(CFG),
                criteria=CRITERIA,
                images={
                    L: hashlib.sha256(json.dumps([[r[0], r[3]] for r in plan]).encode()).hexdigest()
                    for L, plan in plans.items()
                },
                sha256={
                    str(f.relative_to(t5.REPO_ROOT)): hashlib.sha256(f.read_bytes()).hexdigest()
                    for f in files
                    if f.suffix in (".py", ".c", ".m", ".metal")
                },
            )
        )
    )


def freeze() -> None:
    register_tile()
    path = t5.ROOT / "freeze.json"
    if path.exists():
        raise SystemExit(f"already frozen: {path}")
    t5.ROOT.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(protocol(), indent=1))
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
            args = ["--seed", str(seed)]
            args += ["--fakes-file", str(folder / "fakes_input.json")] if seed else ["--fakes", "0"]
            sec = _run_process(code, args, folder / "process.log", keep_dq7=False)
            if not out.is_file():
                raise RuntimeError(f"no maps written for {seed}/{layer}")
            print(f"build round {seed} {layer}: {sec:.0f} s", flush=True)
        out_paths[layer] = out
    return out_paths


def _load_layers_from_paths(paths: dict[str, Path]) -> list[SeasonLayer]:
    layers = []
    for layer in t5.LAYERS:
        with np.load(paths[layer]) as z:
            mjd = z["mjd"].copy()
            layers.append(
                SeasonLayer(
                    name=layer,
                    mjd=mjd,
                    psi=z["psi"].copy(),
                    phi=z["phi"].copy(),
                    origin_e=0.0,
                    origin_n=0.0,
                    pix=float(z["pix"]),
                    season_ids=_season_id_from_mjd(mjd),
                )
            )
    return layers


def _unlink_npz(paths: dict[str, Path]) -> None:
    for p in paths.values():
        if p.is_file():
            p.unlink()
    gc.collect()
    time.sleep(1.0)


def _run_v10_part(part: str, maps_path: Path, anti: bool = False) -> None:
    work = t5.ROOT / "runs" / "v10_baseline" / "work"
    work.mkdir(parents=True, exist_ok=True)
    code = t5.ROOT / "round_0" / "2016" / "code"
    with np.load(maps_path) as z:
        nx, ny, pix = int(z["nx"]), int(z["ny"]), float(z["pix"])
    w = _make_wcs(RA, DEC, nx, ny, pix)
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


def _run_v13_part(part: str, layers: list[SeasonLayer], anti: bool = False) -> None:
    t0 = time.perf_counter()
    cands = search_5season_v13(
        t5.three_layers(layers),
        anti_parallax=anti,
        tile_ra=RA,
        tile_dec=DEC,
        ref_mjd=t5.REF,
        box_e=(-300.0, 300.0),
        box_n=(-300.0, 300.0),
        max_seeds=t5.SEEDS_PER_ARCMIN2 * 100,
        d_min=D_MIN,
        device="gpu",
    )
    t5.save("v13_d180", part, cands, time.perf_counter() - t0)


def _run_v17_part(part: str, layers: list[SeasonLayer], cfg: V17Config, anti: bool = False) -> None:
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
    t5.save("v17_tier1", part, cands, time.perf_counter() - t0)


def run() -> None:
    register_tile()
    _check_frozen()
    if (t5.ROOT / "runs").exists():
        raise SystemExit("this validation has already been run; it runs once")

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

    # 1. Round 0 (clean + anti + 30 shuffles) for all 3 detectors
    truth0 = draw_population(n=0, seed=0, dist_range=(D_MIN, 2000.0), **common)
    paths0 = _build_round(0, truth0)
    clean_ls = _load_layers_from_paths(paths0)

    # v10_baseline controls
    _run_v10_part("clean", paths0["2016"], anti=False)
    _run_v10_part("anti", paths0["2016"], anti=True)
    with np.load(paths0["2016"]) as z:
        d16 = {k: z[k] for k in z.files}
    tmp_shuf = t5.ROOT / "runs" / "v10_baseline" / "work" / "shuffle.npz"
    for i, perm in enumerate(make_derangements(d16["mjd"], t5.SHUFFLES, seed=t5.SHUFFLE_SEED)):
        np.savez(tmp_shuf, **{**d16, "psi": d16["psi"][perm], "phi": d16["phi"][perm]})
        _run_v10_part(f"shuffle_{i}", tmp_shuf, anti=False)
        tmp_shuf.unlink()
    del d16

    # v13_d180 controls
    _run_v13_part("clean", clean_ls, anti=False)
    _run_v13_part("anti", clean_ls, anti=True)
    perms_all = t5.layer_perms(clean_ls)
    for i, perms in enumerate(perms_all):
        shuf_ls = [
            SeasonLayer(
                name=L.name, mjd=L.mjd, psi=L.psi[p], phi=L.phi[p],
                origin_e=L.origin_e, origin_n=L.origin_n, pix=L.pix, season_ids=L.season_ids,
            )
            for L, p in zip(clean_ls, perms)
        ]
        _run_v13_part(f"shuffle_{i}", shuf_ls, anti=False)

    # v17_tier1 controls (pre-apply permutation-invariant static mask once)
    clean_v17, mask_stats = mask_static_residuals(
        clean_ls, z_thr=CFG.static_z_thr, dilate_px=CFG.static_dilate_px, var_slack=CFG.static_var_slack,
    )
    print(f"v17_tier1 clean mask stats: {mask_stats}", flush=True)
    run_cfg = V17Config(**(asdict(CFG) | {"static_mask": False}))
    _run_v17_part("clean", clean_v17, run_cfg, anti=False)
    _run_v17_part("anti", clean_v17, run_cfg, anti=True)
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

    # 2. Fake rounds (250-2000 AU and 180-250 AU), streaming .npz cleanup
    for seed in (*SEEDS, *NEAR_SEEDS):
        dist = (180.0, 250.0) if seed in NEAR_SEEDS else (D_MIN, 2000.0)
        truth = draw_population(n=t5.N_FAKES, seed=seed, dist_range=dist, **common)
        paths_s = _build_round(seed, truth)
        ls_s = _load_layers_from_paths(paths_s)
        _run_v10_part(f"fakes_{seed}", paths_s["2016"], anti=False)
        _run_v13_part(f"fakes_{seed}", ls_s, anti=False)
        _run_v17_part(f"fakes_{seed}", ls_s, CFG, anti=False)
        _unlink_npz(paths_s)
        del ls_s

    report()


def _paired(a: list[bool], b: list[bool], mags: list[float]) -> dict:
    aa, bb = np.array(a, bool), np.array(b, bool)
    mag = np.array(mags, float)
    g, l = int((bb & ~aa).sum()), int((aa & ~bb).sum())
    test = lambda x, y: float(binomtest(x, x + y, 0.5, alternative="greater").pvalue) if x + y else 1.0  # noqa: E731
    m0 = fit_m50(mag, aa.astype(float))
    m1 = fit_m50(mag, bb.astype(float))
    return dict(
        fakes=len(a),
        base=int(aa.sum()),
        new=int(bb.sum()),
        gained=g,
        lost=l,
        p=test(g, l),
        p_worse=test(l, g),
        m50_base=None if m0 is None else round(float(m0), 3),
        m50_new=None if m1 is None else round(float(m1), 3),
    )


def report() -> dict:
    register_tile()
    scored = {n: t5.score(n) for n in DETECTORS}
    base_rows, base_rep = scored["v10_baseline"]
    v13_rows, v13_rep = scored["v13_d180"]
    v17_rows, v17_rep = scored["v17_tier1"]

    out = dict(tile="x2/t-02+02", fakes=len(base_rows), detectors={})
    for n, (rows, rep) in scored.items():
        for op, _ in t5.OPS:
            bthr = base_rep["operating_points"][op]["threshold"]
            thr = rep["operating_points"][op]["threshold"]
            a = [f["best_score"] is not None and f["best_score"] > bthr for f in base_rows]
            b = [f["best_score"] is not None and f["best_score"] > thr for f in rows]
            g, l = sum(y and not x for x, y in zip(a, b)), sum(x and not y for x, y in zip(a, b))
            p = float(binomtest(g, g + l, 0.5, alternative="greater").pvalue) if g + l else 1.0
            rep["operating_points"][op] |= dict(gained=g, lost=l, p=p)
        out["detectors"][n] = rep
        (t5.ROOT / "runs" / n / "fakes.json").write_text(json.dumps(rows))

    # Season breakdown and paired comparisons at far_5
    t10 = base_rep["operating_points"]["far_5"]["threshold"]
    t13 = v13_rep["operating_points"]["far_5"]["threshold"]
    t17 = v17_rep["operating_points"]["far_5"]["threshold"]
    h10 = [f["best_score"] is not None and f["best_score"] > t10 for f in base_rows]
    h13 = [f["best_score"] is not None and f["best_score"] > t13 for f in v13_rows]
    h17 = [f["best_score"] is not None and f["best_score"] > t17 for f in v17_rows]
    mags = [f["mag_r"] for f in base_rows]
    seas = [f["seasons"] for f in base_rows]

    by_seasons = {}
    for s in sorted(set(seas)):
        idx = [i for i, sv in enumerate(seas) if sv == s]
        by_seasons[str(s)] = {
            "fakes": len(idx),
            "v10_baseline": sum(h10[i] for i in idx),
            "v13_d180": sum(h13[i] for i in idx),
            "v17_tier1": sum(h17[i] for i in idx),
            "v17_vs_v10": _paired([h10[i] for i in idx], [h17[i] for i in idx], [mags[i] for i in idx]),
        }
    lt3_idx = [i for i, sv in enumerate(seas) if sv in (1, 2)]
    lt3_vs_v10 = _paired([h10[i] for i in lt3_idx], [h17[i] for i in lt3_idx], [mags[i] for i in lt3_idx])
    v17_vs_v13 = _paired(h13, h17, mags)

    o10 = base_rep["operating_points"]["far_5"]
    o13 = v13_rep["operating_points"]["far_5"]
    o17 = v17_rep["operating_points"]["far_5"]
    checks = dict(
        deeper_than_single=o17["overall"]["hits"] > o10["overall"]["hits"] and o17["p"] < 0.05,
        useful_depth=(o17["m50"] - o10["m50"]) >= 0.10,
        beats_or_matches_v13=o17["overall"]["hits"] >= o13["overall"]["hits"],
        no_lt3_regression=lt3_vs_v10["p_worse"] >= 0.05,
        clean_sky=o17["clean_above"] <= 1,
    )
    out["by_seasons_far_5"] = by_seasons
    out["lt3_seasons_vs_v10"] = lt3_vs_v10
    out["v17_vs_v13_far_5"] = v17_vs_v13
    out["verdict"] = dict(checks=checks, passed=all(checks.values()))
    (t5.ROOT / "report.json").write_text(json.dumps(out, indent=1))

    print(f"\n{out['tile']}: {out['fakes']} fakes, controls {base_rep['ctrl_area_deg2']} deg2")
    for op, _ in t5.OPS:
        for n, rep in out["detectors"].items():
            o = rep["operating_points"][op]
            print(
                f"{op:10s}{n:14s} thr {o['threshold']:6.3f}  ctrl {o['ctrl_fp']:2d}  clean {o['clean_above']:2d}  "
                f"hits {o['overall']['hits']:3d}  m50 {o['m50']}  +{o['gained']} -{o['lost']} p={o['p']:.2g}"
            )
    for n, rep in out["detectors"].items():
        for op, o in rep.get("near_180_250", {}).items():
            if op in ("zero_ctrl", "far_5"):
                print(f"180-250 AU {op:10s}{n:14s} hits {o['overall']['hits']:3d}/{o['overall']['total']}  m50 {o['m50']}")
    print("By seasons (far_5):", json.dumps(by_seasons, indent=1))
    print("v17 vs v13 (far_5):", json.dumps(v17_vs_v13))
    print("Verdict:", json.dumps(out["verdict"], indent=1))
    return out


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("action", choices=("freeze", "run", "report"))
    args = ap.parse_args()
    dict(freeze=freeze, run=run, report=report)[args.action]()


if __name__ == "__main__":
    main()
