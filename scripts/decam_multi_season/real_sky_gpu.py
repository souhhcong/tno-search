"""Real-sky Apple Silicon Metal GPU discovery sweeps on cached DES E1 tiles (100% offline, e2 untouched)."""

from __future__ import annotations

import json
import sys
import time
from pathlib import Path

import numpy as np
from scipy import ndimage
from scipy.stats import chi2
sys.path.insert(0, str(next(p for p in Path(__file__).resolve().parents if p.name == "scripts")))
import codepaths  # noqa: E402

REPO_ROOT = Path(__file__).resolve().parents[2]
_V9_CODE = str(REPO_ROOT / "scripts" / "common" / "v9" / "code")
codepaths.add()
sys.path.insert(0, _V9_CODE)

for _mod in ("s2_common", "refine", "fast_stack"):
    if _mod in sys.modules and "/v9/code/" not in str(getattr(sys.modules[_mod], "__file__", "")):
        del sys.modules[_mod]

import fast_stack
import refine as refine_mod
import s2_common
from decam_multi_season import v13_gpu
from decam_multi_season.v11_algos import _run_scan_dist, distance_bonus, morphology_check
from decam_multi_season.v13_multiseason import (
    CAP,
    SeasonLayer,
    _en_to_xy,
    _offsets_custom,
    _season_id_from_mjd,
    _shuffle_layers,
    search_5season_v13,
)

FIVE_SEASON_TILES = [
    ("t+03+01", "t+03+01_0"),
    ("t-04+02", "t-04+02_0"),
    ("t-04+04", "t-04+04_1"),
]


def _load_5season_tile(tile: str, stem: str) -> tuple[list[SeasonLayer], dict, tuple[float, float], tuple[float, float]]:
    done = json.loads((REPO_ROOT / "data" / "common" / "field_runs" / "e1" / "tiles" / tile / "done.json").read_text())
    p16 = REPO_ROOT / "data" / "common" / "field_runs" / "e1" / "tiles" / tile / "seed_0" / "nightly.npz"
    padj = REPO_ROOT / "data" / "decam_single_season" / "cross_season" / stem / "adjacent" / "nightly.npz"
    pres = REPO_ROOT / "data" / "decam_single_season" / "cross_season" / stem / "reserve" / "nightly.npz"
    madj = json.loads((REPO_ROOT / "data" / "decam_single_season" / "cross_season" / f"{stem}_adjacent.json").read_text())
    mres = json.loads((REPO_ROOT / "data" / "decam_single_season" / "cross_season" / f"{stem}_reserve.json").read_text())

    layers: list[SeasonLayer] = []
    boxes = []
    for name, path, origin in [
        ("2016", p16, [0.0, 0.0]),
        ("15_17", padj, madj["origin"]),
        ("14_18", pres, mres["origin"]),
    ]:
        with np.load(path) as z:
            mjd = z["mjd"].copy()
            psi = z["psi"].copy()
            phi = z["phi"].copy()
            pix = float(z["pix"])
            layers.append(
                SeasonLayer(
                    name=name,
                    mjd=mjd,
                    psi=psi,
                    phi=phi,
                    origin_e=float(origin[0]),
                    origin_n=float(origin[1]),
                    pix=pix,
                    season_ids=_season_id_from_mjd(mjd),
                )
            )
            cov = (phi > 0).sum(axis=0) >= 3
            h, w = cov.shape
            ys, xs = np.nonzero(cov)
            cx, cy = w / 2.0 - 0.5, h / 2.0 - 0.5
            e_lo = float(origin[0]) + (cx - float(xs.max())) * pix
            e_hi = float(origin[0]) + (cx - float(xs.min())) * pix
            n_lo = float(origin[1]) + (float(ys.min()) - cy) * pix
            n_hi = float(origin[1]) + (float(ys.max()) - cy) * pix
            boxes.append((e_lo, e_hi, n_lo, n_hi))

    margin = 10.0
    box_e = (max(b[0] for b in boxes) + margin, min(b[1] for b in boxes) - margin)
    box_n = (max(b[2] for b in boxes) + margin, min(b[3] for b in boxes) - margin)
    return layers, done, box_e, box_n


def _inspect_5season_candidate(
    cand: dict,
    layers: list[SeasonLayer],
    tile_ra: float,
    tile_dec: float,
    ref_mjd: float,
    anti_parallax: bool = False,
) -> dict:
    """Compute per-season SNRs, flux/mag estimate, and 2D stacked-PSF morphology veto."""
    all_mjd = np.concatenate([L.mjd for L in layers])
    par = _offsets_custom(
        all_mjd, ref_mjd, 1.0 / cand["dist_au"], (cand["ve"], cand["vn"]),
        anti_parallax=anti_parallax, tile_ra=tile_ra, tile_dec=tile_dec, ref_mjd=ref_mjd,
    )
    es = cand["e0"] + par[:, 0]
    ns = cand["n0"] + par[:, 1]

    seas_p = np.zeros(5, dtype=float)
    seas_f = np.zeros(5, dtype=float)
    seas_n = np.zeros(5, dtype=int)
    p_tot = 0.0
    f_tot = 0.0

    # Extract 21x21 (0.5" pix) shifted stamps for 2D morphology check
    rad = 10
    stamps_p, stamps_f = [], []
    col = 0
    for L in layers:
        nl = len(L.mjd)
        p_cap, f_cap = fast_stack.prepare(L.psi, L.phi, CAP)
        xs, ys = _en_to_xy(L, es[col : col + nl], ns[col : col + nl])
        h, w = p_cap.shape[1], p_cap.shape[2]
        for k in range(nl):
            ix, iy = int(round(float(xs[k]))), int(round(float(ys[k])))
            if 0 <= ix < w and 0 <= iy < h and f_cap[k, iy, ix] > 0:
                pk, fk = float(p_cap[k, iy, ix]), float(f_cap[k, iy, ix])
                p_tot += pk
                f_tot += fk
                sid = int(L.season_ids[k])
                if 0 <= sid < 5:
                    seas_p[sid] += pk
                    seas_f[sid] += fk
                    seas_n[sid] += 1
            if rad <= ix < w - rad and rad <= iy < h - rad and f_cap[k, iy, ix] > 0:
                stamps_p.append(p_cap[k, iy - rad : iy + rad + 1, ix - rad : ix + rad + 1])
                stamps_f.append(f_cap[k, iy - rad : iy + rad + 1, ix - rad : ix + rad + 1])
        col += nl

    flux = p_tot / max(f_tot, 1e-30)
    mag_est = float(25.0 - 2.5 * np.log10(flux)) if flux > 0 else 99.0
    seas_snr = {
        str(2014 + s): (round(float(seas_p[s] / np.sqrt(seas_f[s])), 2) if seas_f[s] > 0 else None)
        for s in range(5)
    }

    if len(stamps_p) >= 5:
        sp_arr = np.asarray(stamps_p, dtype=np.float32)
        sf_arr = np.asarray(stamps_f, dtype=np.float32)
        xy_c = np.vstack([np.full(len(sp_arr), rad), np.full(len(sp_arr), rad)])
        morph = morphology_check(sp_arr, sf_arr, xy_c, pix=0.5, fwhm=1.6, min_nights=5)
    else:
        morph = dict(morph_rejected=True, mean_extended=True, streak_ratio=None, dipole_ratio=None)

    out = dict(cand)
    out.update(
        flux=round(float(flux), 4),
        mag_est=round(mag_est, 2),
        season_snr=seas_snr,
        season_n={str(2014 + s): int(seas_n[s]) for s in range(5)},
        morph_rejected=bool(morph["morph_rejected"]),
        mean_extended=bool(morph.get("mean_extended", False)),
        streak_ratio=morph.get("streak_ratio"),
        dipole_ratio=morph.get("dipole_ratio"),
    )
    return out


def run_5season_sweep(device: str = "gpu") -> dict:
    """Sweep 1: Full 5-season overlap regions on all 3 cached 27-night E1 tiles."""
    t_all = time.perf_counter()
    tile_summaries = []
    all_ctrl_scores = []
    all_real_cands = []
    total_area = 0.0
    total_ctrl_area = 0.0

    for idx_t, (tile, stem) in enumerate(FIVE_SEASON_TILES):
        t0 = time.perf_counter()
        layers, done, box_e, box_n = _load_5season_tile(tile, stem)
        ra_c, dec_c = float(done["ra"]), float(done["dec"])
        with np.load(REPO_ROOT / "data" / "common" / "field_runs" / "e1" / "tiles" / tile / "seed_0" / "nightly.npz") as z16:
            ref_mjd = float(z16["ref"])

        area_deg2 = ((box_e[1] - box_e[0]) / 3600.0) * ((box_n[1] - box_n[0]) / 3600.0)
        area_ratio = area_deg2 / ((5.0 / 60.0) ** 2)
        max_seeds = min(24000, max(6500, int(round(6500 * area_ratio))))
        seed_thr = 4.3 if area_deg2 > 0.015 else 4.2

        real_c = search_5season_v13(
            layers, anti_parallax=False, seed_thr=seed_thr, max_seeds=max_seeds, device=device,
            tile_ra=ra_c, tile_dec=dec_c, ref_mjd=ref_mjd, box_e=box_e, box_n=box_n, apply_morph=True,
        )
        anti_c = search_5season_v13(
            layers, anti_parallax=True, seed_thr=seed_thr, max_seeds=max_seeds, device=device,
            tile_ra=ra_c, tile_dec=dec_c, ref_mjd=ref_mjd, box_e=box_e, box_n=box_n, apply_morph=True,
        )
        shuf_c = []
        for k in range(2):
            sl = _shuffle_layers(layers, seed=20270900 + idx_t * 100 + k)
            shuf_c.extend(
                search_5season_v13(
                    sl, anti_parallax=False, seed_thr=seed_thr, max_seeds=max_seeds, device=device,
                    tile_ra=ra_c, tile_dec=dec_c, ref_mjd=ref_mjd, box_e=box_e, box_n=box_n, apply_morph=True,
                )
            )
        ctrl_scores = [c["score"] for c in anti_c] + [c["score"] for c in shuf_c]
        tile_zero = max(ctrl_scores, default=0.0)
        all_ctrl_scores.extend(ctrl_scores)

        # Inspect real candidates near or above tile_zero (plus top 5)
        keep_thr = max(tile_zero - 0.5, 7.2)
        to_inspect = [c for c in real_c if c["score"] >= keep_thr]
        if len(to_inspect) < 5:
            to_inspect = real_c[:5]
        inspected = [_inspect_5season_candidate(c, layers, ra_c, dec_c, ref_mjd) for c in to_inspect]
        for c in inspected:
            c["tile"] = tile
        all_real_cands.extend(inspected)

        dt = time.perf_counter() - t0
        total_area += area_deg2
        total_ctrl_area += 3.0 * area_deg2
        n_above = sum(1 for c in inspected if c["score"] > tile_zero and not c["morph_rejected"])
        print(
            f"[5-season] {tile}: area={area_deg2:.4f} deg2, max_seeds={max_seeds}, "
            f"zero_ctrl={tile_zero:.3f}, real_max={real_c[0]['score'] if real_c else 0.0:.3f}, "
            f"clean_above={n_above} in {dt:.1f}s",
            flush=True,
        )
        tile_summaries.append(
            dict(
                tile=tile,
                ra=round(ra_c, 5),
                dec=round(dec_c, 5),
                area_deg2=round(area_deg2, 5),
                box_arcmin=[round((box_e[1] - box_e[0]) / 60.0, 1), round((box_n[1] - box_n[0]) / 60.0, 1)],
                max_seeds=max_seeds,
                anti_max=round(max((c["score"] for c in anti_c), default=0.0), 3),
                shuf_max=round(max((c["score"] for c in shuf_c), default=0.0), 3),
                tile_zero_ctrl=round(tile_zero, 3),
                real_max=round(real_c[0]["score"], 3) if real_c else 0.0,
                clean_above_tile_zero=n_above,
                runtime_sec=round(dt, 2),
            )
        )

    pooled_zero = max(all_ctrl_scores, default=0.0)
    all_real_cands.sort(key=lambda c: c["score"], reverse=True)
    surviving = [c for c in all_real_cands if c["score"] > pooled_zero and not c["morph_rejected"]]
    total_time = time.perf_counter() - t_all
    return dict(
        total_area_deg2=round(total_area, 5),
        total_ctrl_area_deg2=round(total_ctrl_area, 5),
        pooled_zero_ctrl=round(pooled_zero, 4),
        total_runtime_sec=round(total_time, 2),
        throughput_deg2_per_min=round(total_area / max(total_time / 60.0, 1e-6), 3),
        n_surviving_pooled_zero=len(surviving),
        tiles=tile_summaries,
        top_candidates=all_real_cands[:15],
        surviving_candidates=surviving,
    )


def _eval_single_season_peaks(
    psi_full: np.ndarray,
    phi_full: np.ndarray,
    mjd: np.ndarray,
    ref: float,
    pix: float,
    tile_ra: float,
    tile_dec: float,
    best_map: np.ndarray,
    arg_map: np.ndarray,
    params: np.ndarray,
    bon_arr: np.ndarray,
    x0: int,
    y0: int,
    step: int,
    anti_parallax: bool,
    thr: float = 6.5,
) -> list[dict]:
    """Evaluate local maxima >= thr on exact 0.5" maps with V10 chi2 + v11_morph."""
    mxf = ndimage.maximum_filter(best_map, size=9)
    yy, xx = np.nonzero((best_map == mxf) & (best_map >= thr))
    if len(yy) == 0:
        return []
    order = np.argsort(best_map[yy, xx])[::-1][:40]
    n_nights, h_full, w_full = psi_full.shape
    cx, cy = w_full / 2.0 - 0.5, h_full / 2.0 - 0.5
    p_cap, f_cap = fast_stack.prepare(psi_full, phi_full, CAP)
    chi2_limits = chi2.isf(0.001, np.arange(n_nights + 1))

    out = []
    for idx in order:
        py, px = int(yy[idx]), int(xx[idx])
        t = int(arg_map[py, px])
        inv_d, ve, vn = float(params[t, 0]), float(params[t, 1]), float(params[t, 2])
        bon = float(bon_arr[t])
        xf = (x0 + px) * step
        yf = (y0 + py) * step
        e0 = (cx - xf) * pix
        n0 = (yf - cy) * pix

        offs_arc = _offsets_custom(mjd, ref, inv_d, (ve, vn), anti_parallax=anti_parallax, tile_ra=tile_ra, tile_dec=tile_dec, ref_mjd=ref)
        xs = np.rint(cx - (e0 + offs_arc[:, 0]) / pix).astype(int)
        ys = np.rint(cy + (n0 + offs_arc[:, 1]) / pix).astype(int)
        in_b = (xs >= 0) & (xs < w_full) & (ys >= 0) & (ys < h_full)
        p_tr = np.where(in_b, p_cap[np.arange(n_nights), np.clip(ys, 0, h_full - 1), np.clip(xs, 0, w_full - 1)], 0.0)
        f_tr = np.where(in_b, f_cap[np.arange(n_nights), np.clip(ys, 0, h_full - 1), np.clip(xs, 0, w_full - 1)], 0.0)
        good = f_tr > 0
        n_val = int(good.sum())
        if n_val < 5:
            continue
        p_sum = float(p_tr[good].sum())
        f_sum = float(f_tr[good].sum())
        raw_snr = p_sum / np.sqrt(max(f_sum, 1e-30))
        flux = p_sum / max(f_sum, 1e-30)
        chi2_v = float(np.sum((p_tr[good] - flux * f_tr[good]) ** 2 / f_tr[good]))
        consistent = chi2_v < float(chi2_limits[n_val - 1])
        dist_score = raw_snr + bon
        morph = morphology_check(p_cap, f_cap, np.vstack([xs, ys]), pix=pix, fwhm=1.6, min_nights=5)
        passed = bool(consistent and not morph["morph_rejected"])
        ra_c, dec_c = s2_common.tangent_sky(tile_ra, tile_dec, e0, n0)
        out.append(
            dict(
                score=round(dist_score, 3),
                raw_snr=round(raw_snr, 3),
                bonus=round(bon, 3),
                ra=round(float(ra_c), 6),
                dec=round(float(dec_c), 6),
                dist_au=round(1.0 / inv_d, 1),
                ve=round(ve, 4),
                vn=round(vn, 4),
                mag_est=round(float(25.0 - 2.5 * np.log10(flux)), 2) if flux > 0 else 99.0,
                n_valid=n_val,
                consistent=consistent,
                morph_rejected=bool(morph["morph_rejected"]),
                passed=passed,
            )
        )
    return out


def run_23tile_e1_sweep(device: str = "gpu") -> dict:
    """Sweep 2: Single-season GPU v11_dist (pruned) + v11_morph across all 23 cached E1 tiles."""
    t_all = time.perf_counter()
    tile_paths = sorted((REPO_ROOT / "data" / "common" / "field_runs" / "e1" / "tiles").glob("*/seed_0/nightly.npz"))
    tile_rows = []
    ctrl_passed_scores = []
    real_passed_cands = []
    total_area = 0.0
    total_gpu_scan = 0.0

    for p_npz in tile_paths:
        tile = p_npz.parents[1].name
        done = json.loads((p_npz.parents[1] / "done.json").read_text())
        ra_c, dec_c = float(done["ra"]), float(done["dec"])

        with np.load(p_npz) as z:
            mjd = z["mjd"].copy()
            ref = float(z["ref"])
            pix = float(z["pix"])
            psi_full = z["psi"].copy()
            phi_full = z["phi"].copy()

        step = int(round(1.0 / pix))
        p_ds, f_ds = fast_stack.prepare(psi_full[:, ::step, ::step], phi_full[:, ::step, ::step], CAP)

        # Real sky + anti-parallax
        t_scan0 = time.perf_counter()
        res_pair = {}
        for anti in (False, True):
            orig = s2_common.earth_xyz
            if anti:
                e_ref = orig(ref)[0]
                s2_common.earth_xyz = lambda t, _orig=orig, _er=e_ref: 2.0 * _er - _orig(t)
            try:
                offs, params, _ = refine_mod.grid_tracks(
                    mjd, ref, 1.0, 1.25, lambda inv: s2_common.offsets(mjd, ref, inv, (0.0, 0.0), ra_c, dec_c)
                )
            finally:
                s2_common.earth_xyz = orig

            mx_x = int(np.abs(offs[:, 0]).max()) + 1
            mx_y = int(np.abs(offs[:, 1]).max()) + 1
            bw = p_ds.shape[2] - 2 * mx_x
            bh = p_ds.shape[1] - 2 * mx_y
            bon, _, _ = distance_bonus(params[:, 0], bw * bh)
            res = _run_scan_dist(p_ds, f_ds, offs, bon, mx_x, mx_y, bw, bh, threads=8, device=device, floor=4.95)
            res_pair[anti] = (res[1], params, bon, mx_x, mx_y, bw, bh)
        dt_scan = time.perf_counter() - t_scan0
        total_gpu_scan += dt_scan

        bw, bh = res_pair[False][5], res_pair[False][6]
        area_deg2 = (bw / 3600.0) * (bh / 3600.0)
        total_area += area_deg2

        real_pks = _eval_single_season_peaks(
            psi_full, phi_full, mjd, ref, pix, ra_c, dec_c,
            res_pair[False][0][0], res_pair[False][0][1], res_pair[False][1], res_pair[False][2],
            res_pair[False][3], res_pair[False][4], step, anti_parallax=False, thr=6.5,
        )
        anti_pks = _eval_single_season_peaks(
            psi_full, phi_full, mjd, ref, pix, ra_c, dec_c,
            res_pair[True][0][0], res_pair[True][0][1], res_pair[True][1], res_pair[True][2],
            res_pair[True][3], res_pair[True][4], step, anti_parallax=True, thr=6.5,
        )

        r_pass = [c for c in real_pks if c["passed"]]
        a_pass = [c for c in anti_pks if c["passed"]]
        for c in r_pass:
            c["tile"] = tile
            c["v10_above"] = int(done.get("above", 0))
        real_passed_cands.extend(r_pass)
        ctrl_passed_scores.extend(c["score"] for c in a_pass)

        tile_rows.append(
            dict(
                tile=tile,
                area_deg2=round(area_deg2, 5),
                v10_above=int(done.get("above", 0)),
                v10_best=round(float(done.get("best", 0.0)), 3),
                real_pass_max=round(max((c["score"] for c in r_pass), default=0.0), 3),
                anti_pass_max=round(max((c["score"] for c in a_pass), default=0.0), 3),
                scan_sec=round(dt_scan, 2),
            )
        )

    pooled_zero = max(ctrl_passed_scores, default=0.0)
    real_passed_cands.sort(key=lambda c: c["score"], reverse=True)
    surviving = [c for c in real_passed_cands if c["score"] > pooled_zero]
    total_time = time.perf_counter() - t_all
    print(
        f"[23-tile E1] area={total_area:.3f} deg2, pooled_anti_zero={pooled_zero:.3f}, "
        f"surviving={len(surviving)} in {total_time:.1f}s (GPU scan={total_gpu_scan:.1f}s)",
        flush=True,
    )
    return dict(
        n_tiles=len(tile_paths),
        total_area_deg2=round(total_area, 4),
        pooled_anti_zero_ctrl=round(pooled_zero, 3),
        total_runtime_sec=round(total_time, 2),
        gpu_scan_sec=round(total_gpu_scan, 2),
        throughput_deg2_per_min=round(total_area / max(total_time / 60.0, 1e-6), 3),
        n_surviving_zero_ctrl=len(surviving),
        tiles=tile_rows,
        surviving_candidates=surviving[:20],
        top_passed_candidates=real_passed_cands[:15],
    )


def format_real_sky_md(report: dict) -> str:
    s5 = report["sweep_5season"]
    s1 = report["sweep_23tile_e1"]
    lines = [
        f"# Real-Sky Metal GPU Discovery Report ({report['device']})",
        "",
        f"- **Scope:** 100% offline cached DES E1 tiles (`e2` strictly untouched)",
        f"- **Sweep 1 (5-season 27n `v13_multiseason` GPU v4.1 + `v11_morph`):** `3` full tiles · `{s5['total_area_deg2']:.4f} deg²` sky (`{s5['total_ctrl_area_deg2']:.4f} deg²` positive controls) · `{s5['total_runtime_sec']:.1f} s` (`{s5['throughput_deg2_per_min']:.2f} deg²/min` incl. 3× controls)",
        f"- **Sweep 2 (1-season `v11_dist` GPU v3 pruned + `v11_morph`):** `{s1['n_tiles']}` E1 tiles · `{s1['total_area_deg2']:.3f} deg²` sky (+ `{s1['total_area_deg2']:.3f} deg²` anti-parallax) · `{s1['total_runtime_sec']:.1f} s` (`{s1['gpu_scan_sec']:.1f} s` GPU scan, `{s1['throughput_deg2_per_min']:.2f} deg²/min`)",
        "",
        "## Sweep 1: 5-Season 27-Night Real-Sky Tiles (`t+03+01`, `t-04+02`, `t-04+04`)",
        "",
        f"- **Pooled `zero_ctrl` threshold (0 FP on all 9 positive-control runs):** `{s5['pooled_zero_ctrl']:.3f}`",
        f"- **Compact real-sky candidates above pooled `zero_ctrl`:** `{s5['n_surviving_pooled_zero']}`",
        "",
        "| Tile | Overlap | Area (deg²) | Anti max | Shuffle max | Tile `zero_ctrl` | Real max | Clean > `zero_ctrl` | Time |",
        "|---|---|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for t in s5["tiles"]:
        lines.append(
            f"| `{t['tile']}` | {t['box_arcmin'][0]}'×{t['box_arcmin'][1]}' | {t['area_deg2']:.4f} | "
            f"{t['anti_max']:.3f} | {t['shuf_max']:.3f} | {t['tile_zero_ctrl']:.3f} | "
            f"{t['real_max']:.3f} | {t['clean_above_tile_zero']} | {t['runtime_sec']:.1f} s |"
        )
    lines.extend([
        "",
        "### Top 5-Season Real-Sky Candidates (sorted by 27-night SNR)",
        "",
        "| Tile | Score | `rem_snr` | `mag_est` | Dist (AU) | RA (deg) | Dec (deg) | `n_n/n_s` | Per-season SNR (14/15/16/17/18) | Morph |",
        "|---|---:|---:|---:|---:|---:|---:|---|---|---|",
    ])
    for c in s5["top_candidates"][:10]:
        ss = "/".join(str(c["season_snr"].get(str(y), "—")) for y in range(2014, 2019))
        m_str = "REJECT" if c["morph_rejected"] else "PASS"
        lines.append(
            f"| `{c['tile']}` | {c['score']:.2f} | {c['rem_snr']:.2f} | {c['mag_est']:.2f} | "
            f"{c['dist_au']:.0f} | {c['ra']:.5f} | {c['dec']:.5f} | {c['n_nights']}/{c['n_seasons']} | {ss} | {m_str} |"
        )

    lines.extend([
        "",
        "## Sweep 2: 23-Tile Single-Season E1 GPU Sweep (`v11_dist` + `v11_morph`)",
        "",
        f"- **Pooled anti-parallax `zero_ctrl` (0 FP across all 23 tiles, `{s1['total_area_deg2']:.3f} deg²`):** `{s1['pooled_anti_zero_ctrl']:.3f}`",
        f"- **Compact real-sky candidates above pooled `zero_ctrl`:** `{s1['n_surviving_zero_ctrl']}`",
        "",
        "### Top Passing Single-Season Candidates (`chi2` + `v11_morph` PASS)",
        "",
        "| Tile | `dist_score` | `raw_snr` | Bonus | `mag_est` | Dist (AU) | RA (deg) | Dec (deg) | Nights | V10 `above` |",
        "|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|",
    ])
    for c in s1["top_passed_candidates"][:12]:
        lines.append(
            f"| `{c['tile']}` | {c['score']:.2f} | {c['raw_snr']:.2f} | +{c['bonus']:.2f} | "
            f"{c['mag_est']:.2f} | {c['dist_au']:.0f} | {c['ra']:.5f} | {c['dec']:.5f} | {c['n_valid']} | {c['v10_above']} |"
        )
    lines.append("")
    return "\n".join(lines)


def main():
    import argparse

    parser = argparse.ArgumentParser()
    parser.add_argument("--out", type=Path, default=REPO_ROOT / "data" / "decam_multi_season" / "bench" / "real_sky_gpu")
    parser.add_argument("--device", choices=["auto", "gpu", "cpu"], default="gpu")
    args = parser.parse_args()

    out_dir = args.out.resolve()
    out_dir.mkdir(parents=True, exist_ok=True)
    dev = v13_gpu.device_name() if v13_gpu.use_gpu(args.device) else "CPU"
    print(f"[real_sky_gpu] Running on {dev}", flush=True)

    s5 = run_5season_sweep(device=args.device)
    s1 = run_23tile_e1_sweep(device=args.device)

    report = dict(device=dev, sweep_5season=s5, sweep_23tile_e1=s1)
    (out_dir / "report.json").write_text(json.dumps(report, indent=2))
    md = format_real_sky_md(report)
    (out_dir / "REAL_SKY_REPORT.md").write_text(md)
    print(md)


if __name__ == "__main__":
    main()
