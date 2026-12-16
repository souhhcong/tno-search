"""Paired ablation & coverage-regime benchmark harness for v17 on e1_kbo."""

from __future__ import annotations

import argparse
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
from decam_multi_season.controls import make_derangements
from decam_multi_season.metrics import BOX_AREA_DEG2, _summarize_pooled_op, far_threshold
from decam_multi_season.v13_multiseason import SeasonLayer
from decam_multi_season.v17_clean import mask_static_residuals
from decam_multi_season.v17_search import V17Config, search_v17


PRESETS: dict[str, V17Config] = {
    "parity": V17Config(
        static_mask=False, use_redesc=False,
        bg_slack_base=0.5, bg_slack_slope=0.0, mad_slack=1.5,
        dist_pen_k=0.0, min_seas=3, pen_2s=0.0, use_1s=False,
    ),
    "static_hard": V17Config(
        static_mask=True, static_var_slack=None, use_redesc=False,
        bg_slack_base=0.5, bg_slack_slope=0.0, mad_slack=1.5,
        dist_pen_k=0.0, min_seas=3, pen_2s=0.0, use_1s=False,
    ),
    "static_var": V17Config(
        static_mask=True, static_var_slack=1.8, use_redesc=False,
        bg_slack_base=0.5, bg_slack_slope=0.0, mad_slack=1.5,
        dist_pen_k=0.0, min_seas=3, pen_2s=0.0, use_1s=False,
    ),
    "redesc": V17Config(
        static_mask=False, use_redesc=True,
        bg_slack_base=0.5, bg_slack_slope=0.0, mad_slack=1.5,
        dist_pen_k=0.0, min_seas=3, pen_2s=0.0, use_1s=False,
    ),
    "vet_tight": V17Config(
        static_mask=False, use_redesc=False,
        bg_slack_base=0.25, bg_slack_slope=0.025, mad_slack=1.25,
        dist_pen_k=0.0, min_seas=3, pen_2s=0.0, use_1s=False,
    ),
    "dist_012": V17Config(
        static_mask=False, use_redesc=False,
        bg_slack_base=0.5, bg_slack_slope=0.0, mad_slack=1.5,
        dist_pen_k=0.12, min_seas=3, pen_2s=0.0, use_1s=False,
    ),
    "dist_018": V17Config(
        static_mask=False, use_redesc=False,
        bg_slack_base=0.5, bg_slack_slope=0.0, mad_slack=1.5,
        dist_pen_k=0.18, min_seas=3, pen_2s=0.0, use_1s=False,
    ),
    "dist_024": V17Config(
        static_mask=False, use_redesc=False,
        bg_slack_base=0.5, bg_slack_slope=0.0, mad_slack=1.5,
        dist_pen_k=0.24, min_seas=3, pen_2s=0.0, use_1s=False,
    ),
    "unified_p00": V17Config(
        static_mask=False, use_redesc=False,
        bg_slack_base=0.5, bg_slack_slope=0.0, mad_slack=1.5,
        dist_pen_k=0.0, min_seas=2, pen_2s=0.0, use_1s=True, delta_1s=0.75,
    ),
    "unified_p25": V17Config(
        static_mask=False, use_redesc=False,
        bg_slack_base=0.5, bg_slack_slope=0.0, mad_slack=1.5,
        dist_pen_k=0.0, min_seas=2, pen_2s=0.25, use_1s=True, delta_1s=0.75,
    ),
    "unified_p50": V17Config(
        static_mask=False, use_redesc=False,
        bg_slack_base=0.5, bg_slack_slope=0.0, mad_slack=1.5,
        dist_pen_k=0.0, min_seas=2, pen_2s=0.50, use_1s=True, delta_1s=0.75,
    ),
    "v17_tier1": V17Config(
        static_mask=True, static_var_slack=1.8, use_redesc=False,
        bg_slack_base=0.25, bg_slack_slope=0.025, mad_slack=1.25,
        dist_pen_k=0.12, min_seas=2, pen_2s=0.25, use_1s=True, delta_1s=0.75,
    ),
    "v17_tier1_nodist": V17Config(
        static_mask=True, static_var_slack=1.8, use_redesc=False,
        bg_slack_base=0.25, bg_slack_slope=0.025, mad_slack=1.25,
        dist_pen_k=0.0, min_seas=2, pen_2s=0.25, use_1s=True, delta_1s=0.75,
    ),
    "v17_tier1_dil1": V17Config(
        static_mask=True, static_var_slack=1.8, static_dilate_px=1, use_redesc=False,
        bg_slack_base=0.25, bg_slack_slope=0.025, mad_slack=1.25,
        dist_pen_k=0.12, min_seas=2, pen_2s=0.25, use_1s=True, delta_1s=0.75,
    ),
    "v17_tier1_final": V17Config(
        static_mask=True, static_var_slack=1.8, static_dilate_px=1, use_redesc=False,
        bg_slack_base=0.25, bg_slack_slope=0.025, mad_slack=1.25,
        dist_pen_k=0.12, min_seas=2, pen_2s=0.25, use_1s=True, delta_1s=0.35,
    ),
    "v17_tier1_v2_d00": V17Config(
        static_mask=True, static_var_slack=1.8, static_dilate_px=1, use_redesc=False,
        bg_slack_base=0.25, bg_slack_slope=0.025, mad_slack=1.25,
        dist_pen_k=0.12, min_seas=2, pen_2s=0.25, use_1s=True, delta_1s=0.35,
        use_1s_wide=True, dist_pen_1s_near=0.0, tol_1s_only=1.0,
    ),
    "v17_tier1_v2_d08": V17Config(
        static_mask=True, static_var_slack=1.8, static_dilate_px=1, use_redesc=False,
        bg_slack_base=0.25, bg_slack_slope=0.025, mad_slack=1.25,
        dist_pen_k=0.12, min_seas=2, pen_2s=0.25, use_1s=True, delta_1s=0.35,
        use_1s_wide=True, dist_pen_1s_near=0.8, tol_1s_only=1.0,
    ),
    "v17_tier1_v2_d12": V17Config(
        static_mask=True, static_var_slack=1.8, static_dilate_px=1, use_redesc=False,
        bg_slack_base=0.25, bg_slack_slope=0.025, mad_slack=1.25,
        dist_pen_k=0.12, min_seas=2, pen_2s=0.25, use_1s=True, delta_1s=0.35,
        use_1s_wide=True, dist_pen_1s_near=1.2, tol_1s_only=1.0,
    ),
    "v17_tier1_v2_d16": V17Config(
        static_mask=True, static_var_slack=1.8, static_dilate_px=1, use_redesc=False,
        bg_slack_base=0.25, bg_slack_slope=0.025, mad_slack=1.25,
        dist_pen_k=0.12, min_seas=2, pen_2s=0.25, use_1s=True, delta_1s=0.35,
        use_1s_wide=True, dist_pen_1s_near=1.6, tol_1s_only=1.0,
    ),
    "v17_tier1_v2_t075": V17Config(
        static_mask=True, static_var_slack=1.8, static_dilate_px=1, use_redesc=False,
        bg_slack_base=0.25, bg_slack_slope=0.025, mad_slack=1.25,
        dist_pen_k=0.12, min_seas=2, pen_2s=0.25, use_1s=True, delta_1s=0.35,
        use_1s_wide=True, dist_pen_1s_near=1.2, tol_1s_only=0.75,
    ),
}


def subset_layers(layers: list[SeasonLayer], mode: str) -> list[SeasonLayer]:
    """Slice 3-layer e1_kbo into 5s / 3s / 2s_15 / 2s_17 / 1s coverage regimes."""
    if mode == "5s":
        return layers
    if mode == "3s":
        return layers[:2]
    if mode == "1s":
        return layers[:1]
    if mode in ("2s_15", "2s_17"):
        target_sid = 1 if mode == "2s_15" else 3
        L_adj = layers[1]
        m = L_adj.season_ids == target_sid
        L_sub = SeasonLayer(
            name=f"{L_adj.name}_{target_sid}",
            mjd=L_adj.mjd[m],
            psi=L_adj.psi[m],
            phi=L_adj.phi[m],
            origin_e=L_adj.origin_e,
            origin_n=L_adj.origin_n,
            pix=L_adj.pix,
            season_ids=L_adj.season_ids[m],
        )
        return [layers[0], L_sub]
    raise ValueError(f"Unknown mode {mode!r}")


def _layer_perms_mode(clean: list[SeasonLayer]) -> list[list[list[int]]]:
    per_layer = []
    for i, L in enumerate(clean):
        n = len(L.mjd)
        if n >= 5:
            per_layer.append(make_derangements(L.mjd, t5.SHUFFLES, seed=t5.SHUFFLE_SEED + 97 * i))
        elif n == 3:
            der = make_derangements(L.mjd, 2, seed=t5.SHUFFLE_SEED + 97 * i)
            rng = np.random.default_rng(t5.SHUFFLE_SEED + 97 * i)
            per_layer.append([der[int(j)] for j in rng.integers(len(der), size=t5.SHUFFLES)])
        elif n == 4:
            per_layer.append(make_derangements(L.mjd, t5.SHUFFLES, seed=t5.SHUFFLE_SEED + 97 * i))
        else:
            per_layer.append([list(range(n)) for _ in range(t5.SHUFFLES)])
    return [list(p) for p in zip(*per_layer)]


def run_ablation(
    name: str,
    cfg: V17Config,
    mode: str = "5s",
    tile_key: str = "e1_kbo",
    d_min: float = 180.0,
    compare_to: str = "v13_d180",
) -> dict:
    t5.use(tile_key)
    out_dir = t5.ROOT / "runs" / f"{name}_{mode}"
    out_dir.mkdir(parents=True, exist_ok=True)

    # Pre-apply static mask once per round if enabled (permutation-invariant!)
    def prep_layers(seed: int) -> list[SeasonLayer]:
        ls = subset_layers(t5.load_layers(seed), mode)
        if cfg.static_mask:
            ls, _ = mask_static_residuals(
                ls, z_thr=cfg.static_z_thr, dilate_px=cfg.static_dilate_px, var_slack=cfg.static_var_slack,
            )
        return ls

    # Run search with static_mask=False inside search_v17 since we pre-applied it above
    run_cfg = V17Config(**(asdict(cfg) | {"static_mask": False}))

    def go(part: str, ls: list[SeasonLayer], anti: bool = False) -> list[dict]:
        t0 = time.perf_counter()
        cands = search_v17(
            ls, cfg=run_cfg, anti_parallax=anti,
            tile_ra=t5.RA, tile_dec=t5.DEC, ref_mjd=t5.REF,
            box_e=(-300.0, 300.0), box_n=(-300.0, 300.0),
            d_min=d_min, device="gpu",
        )
        sec = time.perf_counter() - t0
        (out_dir / f"{part}.json").write_text(json.dumps(dict(seconds=round(sec, 2), candidates=cands)))
        return cands

    fakes_cands = {seed: go(f"fakes_{seed}", prep_layers(seed)) for seed in t5.SEEDS}
    clean = prep_layers(0)
    t_c0 = time.perf_counter()
    clean_c = go("clean", clean)
    clean_sec = time.perf_counter() - t_c0
    anti_c = go("anti", clean, anti=True)
    shuf_c = []
    for i, perms in enumerate(_layer_perms_mode(clean)):
        shuf_ls = [
            SeasonLayer(
                name=L.name, mjd=L.mjd, psi=L.psi[p], phi=L.phi[p],
                origin_e=L.origin_e, origin_n=L.origin_n, pix=L.pix, season_ids=L.season_ids,
            )
            for L, p in zip(clean, perms)
        ]
        shuf_c.extend(go(f"shuffle_{i}", shuf_ls))

    rows = t5.fake_rows()
    for f in rows:
        best = max(
            (c["score"] for c in fakes_cands[f["seed"]] if np.hypot(c["e0"] - f["e0"], c["n0"] - f["n0"]) < t5.MATCH_ARCSEC),
            default=None,
        )
        f["best_score"] = f["best_track_score"] = best

    ctrl = [c["score"] for c in anti_c] + [c["score"] for c in shuf_c]
    covered = json.loads((t5.ROOT / "runs" / "v10_baseline" / "covered.json").read_text())
    area = (1 + t5.SHUFFLES) * covered * BOX_AREA_DEG2
    clean_scores = [c["score"] for c in clean_c]

    base_fakes_path = t5.ROOT / "runs" / compare_to / "fakes.json"
    base_rep_path = t5.ROOT / "report.json"
    base_rows = json.loads(base_fakes_path.read_text()) if base_fakes_path.is_file() else None
    base_rep = json.loads(base_rep_path.read_text())["detectors"].get(compare_to) if base_rep_path.is_file() else None

    ops = {}
    for op, target in t5.OPS:
        thr, far, n_fp = far_threshold(ctrl, area, target)
        above = sum(s > thr for s in clean_scores)
        summary = _summarize_pooled_op(rows, thr, far, n_fp, above)
        if base_rows is not None and base_rep is not None:
            bthr = base_rep["operating_points"][op]["threshold"]
            a = [f["best_score"] is not None and f["best_score"] > bthr for f in base_rows]
            b = [f["best_score"] is not None and f["best_score"] > thr for f in rows]
            gained = sum(y and not x for x, y in zip(a, b))
            lost = sum(x and not y for x, y in zip(a, b))
            p = binomtest(gained, gained + lost, 0.5, alternative="greater").pvalue if gained + lost else 1.0
            summary |= dict(gained=gained, lost=lost, p=float(p))
        ops[op] = summary

    rep = dict(
        name=f"{name}_{mode}",
        mode=mode,
        cfg=asdict(cfg),
        seconds_per_tile=round(clean_sec, 2),
        ctrl_area_deg2=round(area, 3),
        operating_points=ops,
    )
    (out_dir / "report.json").write_text(json.dumps(rep, indent=1))
    print(f"=== {name}_{mode} ({clean_sec:.2f}s/tile, vs {compare_to}) ===", flush=True)
    for op, _ in t5.OPS:
        o = ops[op]
        gl = f"+{o['gained']} -{o['lost']} p={o['p']:.2g}" if "gained" in o else ""
        print(
            f"  {op:10s} thr={o['threshold']:6.3f} ctrl={o['ctrl_fp']:2d} clean={o['clean_above']} "
            f"hits={o['overall']['hits']:3d}/600 m50={o['m50']} {gl}",
            flush=True,
        )
    return rep


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("preset", choices=sorted(PRESETS))
    ap.add_argument("--mode", default="5s", choices=("5s", "3s", "2s_15", "2s_17", "1s"))
    ap.add_argument("--compare", default="v13_d180")
    ap.add_argument("--name", default=None)
    args = ap.parse_args()
    run_ablation(args.name or args.preset, PRESETS[args.preset], mode=args.mode, compare_to=args.compare)


if __name__ == "__main__":
    main()
