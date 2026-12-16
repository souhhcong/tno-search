"""Streaming 180-250 AU wide-map vs narrow-map benchmark on e1_kbo (600 KBO fakes)."""

from __future__ import annotations

import gc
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
from decam_multi_season.fields import check_disk_reserve
from decam_multi_season.metrics import BOX_AREA_DEG2, _summarize_pooled_op, far_threshold
from common.orbits import draw_population
from decam_multi_season.prepare import _run_process
from decam_multi_season.v13_multiseason import SeasonLayer, _season_id_from_mjd, search_5season_v13
from decam_multi_season.v17_bench import PRESETS
from decam_multi_season.v17_clean import mask_static_residuals
from decam_multi_season.v17_search import V17Config, search_v17

SEEDS_180 = (20280901, 20280902, 20280903, 20280904)
N_FAKES = 150


def _build_round(work_root: Path, seed: int, truth: dict, d_min: float, extents: dict[str, tuple[int, int]]) -> list[SeasonLayer]:
    layers = []
    for layer in t5.LAYERS:
        check_disk_reserve(20_000_000_000)
        ext = extents[layer]
        folder = work_root / f"round_{seed}" / layer
        out = folder / f"seed_{seed}" / ("nightly.npz" if seed == 0 else f"nightly_fakes{N_FAKES}.npz")
        if not out.is_file():
            code = t5.stage(folder, layer, truth, d_min=d_min, extent=ext)
            args = ["--seed", str(seed)]
            args += ["--fakes-file", str(folder / "fakes_input.json")] if seed else ["--fakes", "0"]
            _run_process(code, args, folder / "process.log", keep_dq7=False)
            if not out.is_file():
                raise RuntimeError(f"failed to build {out}")
        with np.load(out) as z:
            mjd = z["mjd"].copy()
            layers.append(
                SeasonLayer(
                    name=layer, mjd=mjd, psi=z["psi"].copy(), phi=z["phi"].copy(),
                    origin_e=0.0, origin_n=0.0, pix=float(z["pix"]), season_ids=_season_id_from_mjd(mjd),
                )
            )
        out.unlink()
        gc.collect()
        time.sleep(2.0)
    return layers


def _delete_round_npz(work_root: Path, seed: int) -> None:
    for p in (work_root / f"round_{seed}").glob("*/seed_*/nightly*.npz"):
        p.unlink()


def _truth_rows(work_root: Path, seeds: tuple[int, ...]) -> list[dict]:
    rows = []
    for seed in seeds:
        base = work_root / f"round_{seed}"
        seen: dict[int, set[int]] = {}
        for layer in t5.LAYERS:
            for r in json.loads((base / layer / "dq_audit.json").read_text()):
                if int(r["dq"]) == 0:
                    seen.setdefault(int(r["fake_id"]), set()).add(int(np.floor(r["mjd"] - 0.625)))
        for f in json.loads((base / "2016" / "truth.json").read_text())["fakes"]:
            nights = np.array(sorted(seen.get(int(f["id"]), ())))
            in16 = int(((nights >= t5.LO - 1) & (nights <= t5.HI)).sum()) if len(nights) else 0
            seasons = len(set(np.floor((nights - 56800.0) / 365.25).astype(int))) if len(nights) else 0
            rows.append(
                dict(
                    seed=seed, id=int(f["id"]), e0=f["e0"], n0=f["n0"], mag_r=f["mag_r"],
                    dist_au=f["dist_au"], color_ri=f["color_ri"], rot_amp=f["rot_amp"],
                    nights_on_ccd=in16, nights_all=len(nights), seasons=seasons,
                )
            )
    return rows


def main() -> None:
    t5.use("e1_kbo")
    work_root = t5.BENCH / "tune_e1_t-04+02_kbo_wide180"
    work_root.mkdir(parents=True, exist_ok=True)
    cfg = PRESETS["v17_tier1_final"]
    run_cfg = V17Config(**(asdict(cfg) | {"static_mask": False}))

    narrow_ext = {"2016": (700, 560), "15_17": (900, 760), "14_18": (900, 760)}
    wide_ext = {L: t5.layer_extent(L, 180.0) for L in t5.LAYERS}

    plans_wide = [p for layer in t5.LAYERS for p in json.loads((t5.raw_dir(layer, wide_ext[layer] if layer != "2016" else None) / "plan.json").read_text())]
    common = dict(
        field_ra=t5.RA, field_dec=t5.DEC, mjd_ref=t5.REF,
        exp_keys=[p[0] for p in plans_wide],
        mjds=np.array([p[1]["mjd_obs"] for p in plans_wide], dtype=float),
        bands=[p[1]["ifilter"][0] for p in plans_wide],
        mag_range=t5.MAG_RANGE,
        color_mode="kbo",
    )

    # 1. Wide clean + controls (anti + 30 shuffles), cached on disk
    ctrl_cache = work_root / "wide_ctrl_cache.json"
    if ctrl_cache.is_file():
        cc = json.loads(ctrl_cache.read_text())
        wide_clean_scores = cc["clean_scores"]
        wide_ctrl = cc["ctrl_scores"]
        wide_sec = cc["seconds"]
    else:
        truth0 = draw_population(n=0, seed=0, dist_range=(180.0, 250.0), **common)
        clean_wide_raw = _build_round(work_root, 0, truth0, 180.0, wide_ext)
        clean_wide, stats0 = mask_static_residuals(
            clean_wide_raw, z_thr=cfg.static_z_thr, dilate_px=cfg.static_dilate_px, var_slack=cfg.static_var_slack,
        )
        print(f"Wide clean mask stats: {stats0}", flush=True)

        t0 = time.perf_counter()
        wide_clean_c = search_v17(
            clean_wide, cfg=run_cfg, tile_ra=t5.RA, tile_dec=t5.DEC, ref_mjd=t5.REF,
            box_e=(-300.0, 300.0), box_n=(-300.0, 300.0), d_min=180.0, device="gpu",
        )
        wide_sec = time.perf_counter() - t0
        wide_clean_scores = [c["score"] for c in wide_clean_c]
        wide_ctrl = [
            c["score"]
            for c in search_v17(
                clean_wide, cfg=run_cfg, anti_parallax=True, tile_ra=t5.RA, tile_dec=t5.DEC, ref_mjd=t5.REF,
                box_e=(-300.0, 300.0), box_n=(-300.0, 300.0), d_min=180.0, device="gpu",
            )
        ]
        for perms in t5.layer_perms(clean_wide):
            shuf_ls = [
                SeasonLayer(
                    name=L.name, mjd=L.mjd, psi=L.psi[p], phi=L.phi[p],
                    origin_e=L.origin_e, origin_n=L.origin_n, pix=L.pix, season_ids=L.season_ids,
                )
                for L, p in zip(clean_wide, perms)
            ]
            wide_ctrl.extend(
                c["score"]
                for c in search_v17(
                    shuf_ls, cfg=run_cfg, tile_ra=t5.RA, tile_dec=t5.DEC, ref_mjd=t5.REF,
                    box_e=(-300.0, 300.0), box_n=(-300.0, 300.0), d_min=180.0, device="gpu",
                )
            )
        ctrl_cache.write_text(json.dumps(dict(clean_scores=wide_clean_scores, ctrl_scores=wide_ctrl, seconds=wide_sec)))

    # Load narrow controls from existing e1_kbo runs
    e1_runs = t5.ROOT / "runs"
    narrow_ctrl_v13 = [
        c["score"]
        for p in ["anti"] + [f"shuffle_{i}" for i in range(t5.SHUFFLES)]
        for c in json.loads((e1_runs / "v13_d180" / f"{p}.json").read_text())["candidates"]
    ]
    narrow_ctrl_v17 = [
        c["score"]
        for p in ["anti"] + [f"shuffle_{i}" for i in range(t5.SHUFFLES)]
        for c in json.loads((e1_runs / "v17_tier1_final_5s" / f"{p}.json").read_text())["candidates"]
    ]
    narrow_clean_v17 = [c["score"] for c in json.loads((e1_runs / "v17_tier1_final_5s/clean.json").read_text())["candidates"]]
    narrow_clean_v13 = [c["score"] for c in json.loads((e1_runs / "v13_d180/clean.json").read_text())["candidates"]]

    # 2. Stream fake rounds: narrow (v13_d180, v17_tier1) and wide (v17_tier1)
    cands_v13_n, cands_v17_n, cands_v17_w = {}, {}, {}
    rows_n_dir = work_root / "narrow"
    rows_w_dir = work_root / "wide"
    for seed in SEEDS_180:
        truth = draw_population(n=N_FAKES, seed=seed, dist_range=(180.0, 250.0), **common)
        ncache = rows_n_dir / f"cands_{seed}.json"
        if ncache.is_file():
            nc = json.loads(ncache.read_text())
            cands_v13_n[seed], cands_v17_n[seed] = nc["v13"], nc["v17"]
        else:
            ls_n = _build_round(rows_n_dir, seed, truth, 180.0, narrow_ext)
            cands_v13_n[seed] = search_5season_v13(
                ls_n, tile_ra=t5.RA, tile_dec=t5.DEC, ref_mjd=t5.REF,
                box_e=(-300.0, 300.0), box_n=(-300.0, 300.0), max_seeds=t5.SEEDS_PER_ARCMIN2 * 100, d_min=180.0, device="gpu",
            )
            cands_v17_n[seed] = search_v17(
                ls_n, cfg=cfg, tile_ra=t5.RA, tile_dec=t5.DEC, ref_mjd=t5.REF,
                box_e=(-300.0, 300.0), box_n=(-300.0, 300.0), d_min=180.0, device="gpu",
            )
            ncache.write_text(json.dumps(dict(v13=cands_v13_n[seed], v17=cands_v17_n[seed])))

        wcache = rows_w_dir / f"cands_{seed}.json"
        if wcache.is_file():
            cands_v17_w[seed] = json.loads(wcache.read_text())["v17"]
        else:
            ls_w = _build_round(rows_w_dir, seed, truth, 180.0, wide_ext)
            cands_v17_w[seed] = search_v17(
                ls_w, cfg=cfg, tile_ra=t5.RA, tile_dec=t5.DEC, ref_mjd=t5.REF,
                box_e=(-300.0, 300.0), box_n=(-300.0, 300.0), d_min=180.0, device="gpu",
            )
            wcache.write_text(json.dumps(dict(v17=cands_v17_w[seed])))

    rows_n = _truth_rows(rows_n_dir, SEEDS_180)
    rows_w = _truth_rows(rows_w_dir, SEEDS_180)
    covered = json.loads((e1_runs / "v10_baseline" / "covered.json").read_text())
    area = (1 + t5.SHUFFLES) * covered * BOX_AREA_DEG2

    def score_det(label: str, rows_in: list[dict], cands_map: dict[int, list[dict]], ctrl_s: list[float], clean_s: list[float], sec: float) -> tuple[list[dict], dict]:
        rows_out = [dict(r) for r in rows_in]
        for f in rows_out:
            f["best_score"] = f["best_track_score"] = max(
                (c["score"] for c in cands_map[f["seed"]] if np.hypot(c["e0"] - f["e0"], c["n0"] - f["n0"]) < t5.MATCH_ARCSEC),
                default=None,
            )
        ops = {}
        for op, target in t5.OPS:
            thr, far, n_fp = far_threshold(ctrl_s, area, target)
            ops[op] = _summarize_pooled_op(rows_out, thr, far, n_fp, sum(s > thr for s in clean_s))
        return rows_out, dict(label=label, seconds_per_tile=round(sec, 2), operating_points=ops)

    r_v13_n, rep_v13_n = score_det("v13_d180_narrow", rows_n, cands_v13_n, narrow_ctrl_v13, narrow_clean_v13, 1.22)
    r_v17_n, rep_v17_n = score_det("v17_tier1_narrow", rows_n, cands_v17_n, narrow_ctrl_v17, narrow_clean_v17, 1.57)
    r_v17_w, rep_v17_w = score_det("v17_tier1_wide", rows_w, cands_v17_w, wide_ctrl, wide_clean_scores, wide_sec)

    for op, _ in t5.OPS:
        bthr = rep_v13_n["operating_points"][op]["threshold"]
        a = [f["best_score"] is not None and f["best_score"] > bthr for f in r_v13_n]
        for rows_x, rep_x in [(r_v17_n, rep_v17_n), (r_v17_w, rep_v17_w)]:
            thr = rep_x["operating_points"][op]["threshold"]
            b = [f["best_score"] is not None and f["best_score"] > thr for f in rows_x]
            g = sum(y and not x for x, y in zip(a, b))
            l = sum(x and not y for x, y in zip(a, b))
            p = binomtest(g, g + l, 0.5, alternative="greater").pvalue if g + l else 1.0
            rep_x["operating_points"][op] |= dict(gained=g, lost=l, p=float(p))

    out = dict(detectors={r["label"]: r for r in (rep_v13_n, rep_v17_n, rep_v17_w)})
    (work_root / "report.json").write_text(json.dumps(out, indent=1))
    print("\n=== 180-250 AU Narrow vs Wide Benchmark (600 KBO fakes) ===")
    for rep in (rep_v13_n, rep_v17_n, rep_v17_w):
        print(f"--- {rep['label']} ({rep['seconds_per_tile']}s/tile) ---")
        for op, _ in t5.OPS:
            o = rep["operating_points"][op]
            gl = f"+{o['gained']} -{o['lost']} p={o['p']:.2g}" if "gained" in o else ""
            print(f"  {op:10s} thr={o['threshold']:6.3f} clean={o['clean_above']} hits={o['overall']['hits']:3d}/600 m50={o['m50']} {gl}")


if __name__ == "__main__":
    main()
