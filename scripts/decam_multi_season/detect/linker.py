"""v17 unified multi-season + 1/2/3+ season detector."""

from __future__ import annotations

import ctypes
import math
import os
import subprocess
import sys
import tempfile
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass, replace
from functools import lru_cache
from pathlib import Path

import numpy as np
from scipy import ndimage
from scipy.stats import chi2
sys.path.insert(0, str(next(p for p in Path(__file__).resolve().parents if p.name == "scripts")))
import codepaths  # noqa: E402

REPO_ROOT = Path(__file__).resolve().parents[3]
_V9_CODE = str(REPO_ROOT / "scripts" / "common" / "v9" / "code")
codepaths.add()
sys.path.insert(0, _V9_CODE)

import polish as polish_mod
import refine as refine_mod
import s2_common
import season_gpu
import linker_gpu
from metrics import far_threshold
from season_layers import (
    BOX_E,
    BOX_N,
    CAP,
    DEFAULT_D_MAX,
    DEFAULT_D_MIN,
    REF_MJD,
    TILE_DEC,
    TILE_RA,
    SeasonLayer,
    _cached_grid_tracks,
    _dedup_candidates_grid,
    _en_to_xy,
    _offsets_custom,
)
from star_mask import mask_static_residuals


@dataclass(frozen=True)
class V17Config:
    static_mask: bool = False
    static_z_thr: float = 3.5
    static_var_slack: float | None = None
    static_dilate_px: int = 0
    use_redesc: bool = False
    redesc_eps: float = 0.02
    redesc_sigma_out: float = 6.0
    redesc_sigma_rot: float = 0.30
    bg_slack_base: float | None = 0.5
    bg_slack_slope: float = 0.0
    mad_slack: float | None = 1.5
    dist_pen_k: float = 0.0
    min_seas: int = 2
    min_nights_2s: int = 8
    pen_2s: float = 0.0
    use_1s: bool = True
    delta_1s: float = 0.75
    use_1s_wide: bool = False
    dist_pen_1s_near: float = 0.0
    floor_1s: float = 5.5  # lowest score the single-season branch keeps, before and after the distance penalties
    flux_spread: float = 0.25  # night-to-night brightness change the single-season check allows, as a fraction
    tol_1s_only: float = 1.0
    seed_thr: float = 4.2
    max_seeds: int = 26000
    uncapped_refit: bool = True


@lru_cache(None)
def _load_v17_kernel():
    with tempfile.TemporaryDirectory() as tmp:
        lib_path = Path(tmp) / "v17_kernel.so"
        src = Path(__file__).with_name("linker.c")
        subprocess.run(
            [os.getenv("CC", "cc"), "-O3", "-ffast-math", "-shared", "-fPIC", str(src), "-o", str(lib_path), "-lm"],
            check=True,
        )
        lib = ctypes.CDLL(str(lib_path))

    f32p = np.ctypeslib.ndpointer(dtype=np.float32, flags="C_CONTIGUOUS")
    f64p = np.ctypeslib.ndpointer(dtype=np.float64, flags="C_CONTIGUOUS")
    i32p = np.ctypeslib.ndpointer(dtype=np.int32, flags="C_CONTIGUOUS")
    vp_p = ctypes.POINTER(ctypes.c_void_p)

    lib.refine_and_vet_v17.argtypes = [
        ctypes.c_int,
        f64p, f64p, f64p, f64p, f64p, f64p,
        i32p,
        ctypes.c_int, f32p, f32p, f32p, i32p, i32p, i32p,
        ctypes.c_int, vp_p, vp_p, i32p, i32p, f32p, f32p, f32p,
        ctypes.c_double, ctypes.c_double, ctypes.c_double, ctypes.c_double, ctypes.c_double,
        ctypes.c_int, ctypes.c_double, ctypes.c_double,
        ctypes.c_int, ctypes.c_double,
        ctypes.c_int, ctypes.c_double,
        ctypes.c_int, ctypes.c_double, ctypes.c_double, ctypes.c_double,
        ctypes.c_double, ctypes.c_double, ctypes.c_double,
        f64p, f64p, f64p, f64p, f64p, i32p,
    ]
    lib.refine_and_vet_v17.restype = None
    return lib


def refine_and_vet_v17(
    kept: list[dict],
    layers: list[SeasonLayer],
    dt_all: np.ndarray,
    par_e: np.ndarray,
    par_n: np.ndarray,
    box_e: tuple[float, float],
    box_n: tuple[float, float],
    cfg: V17Config,
    inv_min: float,
    min_score: float = 5.0,
    night_in_layer: np.ndarray | None = None,
) -> list[dict]:
    """Run C redescending re-scoring, signal-aware annulus vetting, and uncapped snap."""
    if not kept:
        return kept
    vet_idx = [i for i, c in enumerate(kept) if c["score"] >= min_score]
    if not vet_idx:
        return kept

    n_vet = len(vet_idx)
    cand_score = np.ascontiguousarray([kept[i]["score"] for i in vet_idx], dtype=np.float64)
    cand_e0 = np.ascontiguousarray([kept[i]["e0"] for i in vet_idx], dtype=np.float64)
    cand_n0 = np.ascontiguousarray([kept[i]["n0"] for i in vet_idx], dtype=np.float64)
    cand_dist = np.ascontiguousarray([kept[i]["dist_au"] for i in vet_idx], dtype=np.float64)
    cand_ve = np.ascontiguousarray([kept[i]["ve"] for i in vet_idx], dtype=np.float64)
    cand_vn = np.ascontiguousarray([kept[i]["vn"] for i in vet_idx], dtype=np.float64)
    cand_ns = np.ascontiguousarray([int(kept[i].get("n_seasons", 3)) for i in vet_idx], dtype=np.int32)

    psis = [np.ascontiguousarray(L.psi, dtype=np.float32) for L in layers]
    phis = [np.ascontiguousarray(L.phi, dtype=np.float32) for L in layers]
    n_layers = len(layers)
    psi_ptrs = (ctypes.c_void_p * n_layers)(*(a.ctypes.data for a in psis))
    phi_ptrs = (ctypes.c_void_p * n_layers)(*(a.ctypes.data for a in phis))
    hs = np.ascontiguousarray([a.shape[1] for a in psis], dtype=np.int32)
    ws = np.ascontiguousarray([a.shape[2] for a in psis], dtype=np.int32)
    orig_es = np.ascontiguousarray([L.origin_e for L in layers], dtype=np.float32)
    orig_ns = np.ascontiguousarray([L.origin_n for L in layers], dtype=np.float32)
    pixs = np.ascontiguousarray([L.pix for L in layers], dtype=np.float32)

    dt_f = np.ascontiguousarray(dt_all, dtype=np.float32)
    pe_f = np.ascontiguousarray(par_e, dtype=np.float32)
    pn_f = np.ascontiguousarray(par_n, dtype=np.float32)
    season_id = np.ascontiguousarray(np.concatenate([L.season_ids for L in layers]), dtype=np.int32)
    layer_id = np.ascontiguousarray(
        np.concatenate([np.full(len(L.mjd), li, dtype=np.int32) for li, L in enumerate(layers)]),
        dtype=np.int32,
    )
    if night_in_layer is None:
        night_in_layer = np.concatenate([np.arange(len(L.mjd), dtype=np.int32) for L in layers])
    night_in_layer = np.ascontiguousarray(night_in_layer, dtype=np.int32)

    out_score = np.empty(n_vet, dtype=np.float64)
    out_ring_med = np.empty(n_vet, dtype=np.float64)
    out_ring_mad = np.empty(n_vet, dtype=np.float64)
    out_e0 = np.empty(n_vet, dtype=np.float64)
    out_n0 = np.empty(n_vet, dtype=np.float64)
    out_vetted = np.empty(n_vet, dtype=np.int32)

    lib = _load_v17_kernel()
    use_bg = 1 if cfg.bg_slack_base is not None else 0
    bg_base = float(cfg.bg_slack_base or 0.0)
    use_mad = 1 if cfg.mad_slack is not None else 0
    mad_sl = float(cfg.mad_slack or 0.0)

    n_threads = min(8, n_vet // 64) if n_vet >= 128 else 1
    if n_threads <= 1:
        lib.refine_and_vet_v17(
            n_vet,
            cand_score, cand_e0, cand_n0, cand_dist, cand_ve, cand_vn, cand_ns,
            len(dt_f), dt_f, pe_f, pn_f, season_id, layer_id, night_in_layer,
            n_layers, psi_ptrs, phi_ptrs, hs, ws, orig_es, orig_ns, pixs,
            float(CAP), float(box_e[0]), float(box_e[1]), float(box_n[0]), float(box_n[1]),
            use_bg, bg_base, float(cfg.bg_slack_slope),
            use_mad, mad_sl,
            1 if cfg.uncapped_refit else 0, float(min_score),
            1 if cfg.use_redesc else 0, float(cfg.redesc_eps), float(cfg.redesc_sigma_out), float(cfg.redesc_sigma_rot),
            float(cfg.pen_2s), float(cfg.dist_pen_k), float(inv_min),
            out_score, out_ring_med, out_ring_mad, out_e0, out_n0, out_vetted,
        )
    else:
        edges = np.linspace(0, n_vet, n_threads + 1, dtype=int)

        def _vet_chunk(s0: int, s1: int) -> None:
            cs = np.ascontiguousarray(cand_score[s0:s1])
            ce = np.ascontiguousarray(cand_e0[s0:s1])
            cn = np.ascontiguousarray(cand_n0[s0:s1])
            cd = np.ascontiguousarray(cand_dist[s0:s1])
            cve = np.ascontiguousarray(cand_ve[s0:s1])
            cvn = np.ascontiguousarray(cand_vn[s0:s1])
            cns = np.ascontiguousarray(cand_ns[s0:s1])
            os_c = np.empty(s1 - s0, dtype=np.float64)
            orm_c = np.empty(s1 - s0, dtype=np.float64)
            orad_c = np.empty(s1 - s0, dtype=np.float64)
            oe_c = np.empty(s1 - s0, dtype=np.float64)
            on_c = np.empty(s1 - s0, dtype=np.float64)
            ov_c = np.empty(s1 - s0, dtype=np.int32)
            lib.refine_and_vet_v17(
                s1 - s0,
                cs, ce, cn, cd, cve, cvn, cns,
                len(dt_f), dt_f, pe_f, pn_f, season_id, layer_id, night_in_layer,
                n_layers, psi_ptrs, phi_ptrs, hs, ws, orig_es, orig_ns, pixs,
                float(CAP), float(box_e[0]), float(box_e[1]), float(box_n[0]), float(box_n[1]),
                use_bg, bg_base, float(cfg.bg_slack_slope),
                use_mad, mad_sl,
                1 if cfg.uncapped_refit else 0, float(min_score),
                1 if cfg.use_redesc else 0, float(cfg.redesc_eps), float(cfg.redesc_sigma_out), float(cfg.redesc_sigma_rot),
                float(cfg.pen_2s), float(cfg.dist_pen_k), float(inv_min),
                os_c, orm_c, orad_c, oe_c, on_c, ov_c,
            )
            out_score[s0:s1] = os_c
            out_ring_med[s0:s1] = orm_c
            out_ring_mad[s0:s1] = orad_c
            out_e0[s0:s1] = oe_c
            out_n0[s0:s1] = on_c
            out_vetted[s0:s1] = ov_c

        with ThreadPoolExecutor(max_workers=n_threads) as pool:
            futs = [pool.submit(_vet_chunk, int(edges[t]), int(edges[t + 1])) for t in range(n_threads)]
            for fut in futs:
                fut.result()

    for j, idx in enumerate(vet_idx):
        c = kept[idx]
        c["raw_score"] = float(cand_score[j])
        if out_vetted[j]:
            c["ring_med"] = round(float(out_ring_med[j]), 3)
            c["ring_mad"] = round(float(out_ring_mad[j]), 3)
        c["score"] = float(out_score[j])
        c["e0"] = float(out_e0[j])
        c["n0"] = float(out_n0[j])
    return kept


def _extract_anchor_and_map(
    L: SeasonLayer,
    seed_thr: float,
    max_seeds: int,
    anti_parallax: bool,
    ref_mjd: float,
    tile_ra: float,
    tile_dec: float,
    box_e: tuple[float, float],
    box_n: tuple[float, float],
    d_min: float,
    d_max: float,
    device: str = "gpu",
    step: int = 2,
    tol: float = 1.5,
    anchor_cache=None,
    map_token: int = 0,
    tracks=None,
    scan=None,
):
    """Starting points for the linker, and the best track of every anchor pixel.

    tracks and scan replace the track grid (_cached_grid_tracks) and its scan (linker_gpu.scan_anchor_gpu).
    """
    if scan is None or device not in ("gpu", "auto"):
        season_gpu.use_gpu(device)
    mjd_s = L.mjd
    h_full, w_full = L.psi.shape[1], L.psi.shape[2]
    h_s = (h_full + step - 1) // step
    w_s = (w_full + step - 1) // step

    x_e1, y_n0 = _en_to_xy(L, box_e[1], box_n[0])
    x_e0, y_n1 = _en_to_xy(L, box_e[0], box_n[1])
    x0 = max(0, int(np.floor(min(x_e0, x_e1) / step)))
    x1 = min(w_s, int(np.ceil(max(x_e0, x_e1) / step)))
    y0 = max(0, int(np.floor(min(y_n0, y_n1) / step)))
    y1 = min(h_s, int(np.ceil(max(y_n0, y_n1) / step)))
    bw, bh = x1 - x0, y1 - y0
    if bw <= 0 or bh <= 0:
        return [], None

    offs, params, models = (tracks or _cached_grid_tracks)(
        tuple(float(m) for m in mjd_s), float(ref_mjd), float(step * L.pix), float(tol), bool(anti_parallax),
        round(float(tile_ra), 6), round(float(tile_dec), 6), float(ref_mjd), float(d_min), float(d_max),
    )
    eff_thr = float(seed_thr)
    if len(offs) > 51000:
        eff_thr = math.sqrt(eff_thr * eff_thr + 2.0 * math.log(len(offs) / 51000.0))

    perm = None
    if isinstance(L.psi, NightIndexed):
        if not isinstance(L.phi, NightIndexed) or not np.array_equal(L.psi.order, L.phi.order):
            raise ValueError("psi and phi must be shuffled alike")
        psi_in, phi_in, perm = L.psi.source, L.phi.source, L.psi.order
    else:
        psi_in, phi_in = L.psi, L.phi
    best, arg = (scan or linker_gpu.scan_anchor_gpu)(
        psi_in, phi_in, offs, x0, y0, bw, bh, step=step, cap=CAP, floor=max(eff_thr - 0.1, 0.0),
        anchor_cache=anchor_cache, perm=perm, map_token=map_token,
    )

    if max_seeds == 0:
        return [], (best, arg, params, models, x0, y0, step, w_full / 2 - .5, h_full / 2 - .5)
    mxf = ndimage.maximum_filter(best, size=3)
    yy, xx = np.nonzero((best == mxf) & (best >= eff_thr))
    order = np.argsort(best[yy, xx])[::-1][:max_seeds]

    cx, cy = w_full / 2.0 - 0.5, h_full / 2.0 - 0.5
    seeds = []
    for i in order:
        py, px = int(yy[i]), int(xx[i])
        t = int(arg[py, px])
        xf = (x0 + px) * step
        yf = (y0 + py) * step
        seeds.append(
            dict(
                score=float(best[py, px]),
                e=float(L.origin_e + (cx - xf) * L.pix),
                n=float(L.origin_n + (yf - cy) * L.pix),
                inv_d=float(params[t, 0]),
                ve=float(params[t, 1]),
                vn=float(params[t, 2]),
            )
        )
    return seeds, (best, arg, params, models, x0, y0, step, cx, cy)


def _greedy_nms_peaks(best: np.ndarray, yy: np.ndarray, xx: np.ndarray, radius_px: int = 4, limit: int = 2000) -> tuple[np.ndarray, np.ndarray]:
    """Greedy spatial NMS matching s2_stack.py peaks()."""
    order = np.argsort(best[yy, xx])[::-1]
    h, w = best.shape
    excluded = np.zeros((h, w), dtype=bool)
    r2 = radius_px * radius_px
    dy, dx = np.ogrid[-radius_px : radius_px + 1, -radius_px : radius_px + 1]
    disc = (dx * dx + dy * dy) < r2
    kept_y, kept_x = [], []
    for idx in order:
        y, x = int(yy[idx]), int(xx[idx])
        if excluded[y, x]:
            continue
        kept_y.append(y)
        kept_x.append(x)
        if len(kept_y) >= limit:
            break
        y0, y1 = max(0, y - radius_px), min(h, y + radius_px + 1)
        x0, x1 = max(0, x - radius_px), min(w, x + radius_px + 1)
        excluded[y0:y1, x0:x1] |= disc[y0 - (y - radius_px) : y1 - (y - radius_px), x0 - (x - radius_px) : x1 - (x - radius_px)]
    return np.array(kept_y, dtype=np.intp), np.array(kept_x, dtype=np.intp)


def _extract_1season_candidates(
    L16: SeasonLayer,
    anchor_info: tuple,
    anti_parallax: bool,
    ref_mjd: float,
    tile_ra: float,
    tile_dec: float,
    box_e: tuple[float, float],
    box_n: tuple[float, float],
    d_min: float,
    cfg: V17Config,
    multi_layer: bool,
    min_score_1s: float = 5.0,
    max_peaks: int = 2000,
    standalone_limit: int | None = None,
) -> list[dict]:
    """Refine & vet single-season 2016 peaks without any extra GPU pass."""
    best, arg, params, models, x0, y0, step, cx, cy = anchor_info
    if len(L16.mjd) < 5:
        return []
    if isinstance(L16.psi, NightIndexed):
        # Shuffled in a batch: copy here, in the worker, so the refinement reads contiguous maps.
        L16 = replace(L16, psi=L16.psi.copy(), phi=L16.phi.copy())
    if not multi_layer:
        max_peaks = standalone_limit or max(max_peaks, 4000)
    mxf = ndimage.maximum_filter(best, size=5)
    yy, xx = np.nonzero((best == mxf) & (best >= min_score_1s))
    if len(yy) == 0:
        return []
    yy, xx = _greedy_nms_peaks(best, yy, xx, radius_px=4, limit=max_peaks)
    ts = arg[yy, xx]

    ref_xy = np.column_stack([(x0 + xx) * step, (y0 + yy) * step]).astype(np.float64)
    inv_ds = params[ts, 0]
    vel_xy = np.column_stack([-params[ts, 1], params[ts, 2]]).astype(np.float64)
    vmax = np.array([float(s2_common.escape_speed(id_)) for id_ in inv_ds], dtype=np.float64)
    mod_paths = models[ts]  # (m, 2, n_nights), already includes parallax + velocity*dt in arcsec!
    dt16 = L16.mjd - ref_mjd

    # Guard against edge tracks extending outside L16 map
    h, w = L16.psi.shape[1], L16.psi.shape[2]
    tau_abs = np.abs(dt16)[None, :] / max(float(np.abs(dt16).max()), 1e-6)
    x_proj = ref_xy[:, 0:1] + mod_paths[:, 0, :] / L16.pix
    y_proj = ref_xy[:, 1:2] + mod_paths[:, 1, :] / L16.pix
    if cfg.use_1s_wide:
        pad = 10.0 + 8.0 * tau_abs
    else:
        dv_margin = (2.0 * L16.pix / max(float(np.abs(dt16).max()), 1e-6)) * np.abs(dt16)[None, :] / L16.pix
        pad = 4.0 + 2.0 * dv_margin + 1.5
    in_b = (
        (np.min(x_proj - pad, axis=1) >= 0) & (np.max(x_proj + pad, axis=1) < w)
        & (np.min(y_proj - pad, axis=1) >= 0) & (np.max(y_proj + pad, axis=1) < h)
    )
    if not np.any(in_b):
        return []
    ref_xy, mod_paths, vel_xy, vmax, inv_ds = ref_xy[in_b], mod_paths[in_b], vel_xy[in_b], vmax[in_b], inv_ds[in_b]

    limits = chi2.isf(0.001, np.arange(len(L16.mjd) + 1))
    inv_min = 1.0 / DEFAULT_D_MAX
    cands: list[dict] = []
    for st in range(0, len(ref_xy), 512):
        ed = min(st + 512, len(ref_xy))
        scores, ref_r, vel_r, p_tr, f_tr, xy_tr = refine_mod.refine(
            L16.psi, L16.phi, dt16, L16.pix, ref_xy[st:ed], mod_paths[st:ed], vel_xy[st:ed], 1.0, vmax[st:ed],
        )
        inv_ds_b = inv_ds[st:ed]
        if cfg.use_1s_wide:
            path_b = mod_paths[st:ed] + (vel_r - vel_xy[st:ed])[..., None] * dt16
            x_sub = ref_r[:, 0:1] + path_b[:, 0, :] / L16.pix
            y_sub = ref_r[:, 1:2] + path_b[:, 1, :] / L16.pix
            pad_sub = 4.0 + 4.0 * tau_abs
            ok_sub = (
                (np.min(x_sub - pad_sub, axis=1) >= 1) & (np.max(x_sub + pad_sub, axis=1) < w - 1)
                & (np.min(y_sub - pad_sub, axis=1) >= 1) & (np.max(y_sub + pad_sub, axis=1) < h - 1)
            )
            if not np.any(ok_sub):
                continue
            ref_r = ref_r[ok_sub]
            path_b = path_b[ok_sub]
            vel_r = vel_r[ok_sub]
            vmax_b = vmax[st:ed][ok_sub]
            inv_ds_b = inv_ds_b[ok_sub]
            scores, ref_r, vel_r, p_tr, f_tr, xy_tr = refine_mod.subpixel(
                L16.psi, L16.phi, dt16, L16.pix, ref_r, path_b, vel_r, 1.0, vmax=vmax_b,
            )
            ext = refine_mod.extended(L16.psi, L16.phi, xy_tr, L16.pix, 1.0, 1.6, max_fraction=0.2)
            polish_mod.polish(
                L16.psi, L16.phi, dt16, L16.pix, scores, ref_r, vel_r, path_b, p_tr, f_tr,
                xy_tr, 1.0, limits, 1.6, vmax_b,
            )
        else:
            ext = refine_mod.extended(L16.psi, L16.phi, xy_tr, L16.pix, 1.0, 1.6, max_fraction=1.0 / 3.0)

        valid = (f_tr > 0) & np.isfinite(p_tr) & np.isfinite(f_tr)
        f_v = np.where(valid, f_tr, 0.0)
        lim = CAP * np.sqrt(f_v)
        p_cap = np.clip(np.where(valid, p_tr, 0.0), -lim, lim)
        snr_k = np.where(f_v > 0, p_cap / np.sqrt(np.maximum(f_v, 1e-30)), -1e9)
        best_k = np.argmax(snr_k, axis=1)
        rows_idx = np.arange(len(scores))
        rem_p = p_cap.sum(1) - p_cap[rows_idx, best_k]
        rem_f = f_v.sum(1) - f_v[rows_idx, best_k]
        rem_snr = np.where(rem_f > 0, rem_p / np.sqrt(np.maximum(rem_f, 1e-30)), -1e9)

        for i in range(len(scores)):
            if ext[i] or not np.isfinite(scores[i]) or scores[i] < cfg.floor_1s or rem_snr[i] < 2.5:
                continue
            g = valid[i]
            n_g = int(g.sum())
            if n_g < 5:
                continue
            # s2_stack.py per-night flux consistency check
            pg = p_tr[i, g].astype(float)
            fg = f_tr[i, g].astype(float)
            sn = pg / np.sqrt(fg)
            flux = float(pg.sum() / fg.sum())
            resid = sn - flux * np.sqrt(fg)
            chisq = float(np.sum(resid * resid / (1.0 + (cfg.flux_spread * flux)**2 * fg)))
            if chisq > limits[n_g - 1]:
                continue

            e0 = float(L16.origin_e + (cx - ref_r[i, 0]) * L16.pix)
            n0 = float(L16.origin_n + (ref_r[i, 1] - cy) * L16.pix)
            if not (box_e[0] - 5.0 <= e0 <= box_e[1] + 5.0 and box_n[0] - 5.0 <= n0 <= box_n[1] + 5.0):
                continue
            inv_d_i = float(inv_ds_b[i])
            dist_au = float(1.0 / inv_d_i)
            dpen = float(cfg.dist_pen_k) * math.log(max(inv_d_i / inv_min, 1.0)) if cfg.dist_pen_k else 0.0
            if cfg.dist_pen_1s_near and dist_au < 250.0:
                dpen += float(cfg.dist_pen_1s_near) * math.log(max(250.0 / max(dist_au, 1.0), 1.0))
            sc_cal = float(scores[i]) - dpen
            cands.append(
                dict(
                    score=sc_cal,
                    rem_snr=round(float(rem_snr[i]), 3),
                    e0=e0,
                    n0=n0,
                    dist_au=dist_au,
                    ve=float(-vel_r[i, 0]),
                    vn=float(vel_r[i, 1]),
                    n_nights=n_g,
                    n_seasons=1,
                    branch="1s",
                )
            )
    if not cands:
        return []

    cands = _dedup_candidates_grid(cands, radius=2.5)
    out: list[dict] = []
    shift = float(cfg.delta_1s) if multi_layer else 0.0
    for c in cands:
        if c["score"] >= cfg.floor_1s:
            c["score_1s"] = float(c["score"])
            c["score"] = float(c["score"]) + shift
            out.append(c)
    return out


class NightIndexed:
    """maps[order] without the copy, for the Metal anchor scan, which reads night order[k] as night k.

    np.asarray raises instead of silently copying; the CPU refinement asks for the copy with copy().
    """

    __slots__ = ("source", "order")

    def __init__(self, source: np.ndarray, order) -> None:
        self.source = source
        self.order = np.asarray(order, dtype=np.intp)

    @property
    def shape(self):
        return self.source.shape

    def copy(self) -> np.ndarray:
        return self.source[self.order]

    def __array__(self, *args, **kwargs):
        raise TypeError("NightIndexed would be copied; pass .source and .order, or call copy()")


def shuffle_nights(layers: list[SeasonLayer], order: list | None, batch: ControlBatch | None = None) -> tuple[SeasonLayer, np.ndarray]:
    """The 2016 layer, and which map of its layer each night uses, with the maps in the given order.

    order[l][i] is the map that night i of layer l gets. Without a batch only the small 2016 maps are copied; in a
    batch they are wrapped in NightIndexed, which the anchor scan reads through the order and the single-season
    refinement copies in the worker. The linkers read the others through the index, so a shuffled control gives
    the same result as with shuffled copies.
    """
    if order is None:
        return layers[0], np.concatenate([np.arange(len(L.mjd), dtype=np.int32) for L in layers])
    if len(order) != len(layers) or any(sorted(p) != list(range(len(L.mjd))) for p, L in zip(order, layers)):
        raise ValueError("order needs one permutation of the nights per layer")
    if batch is None:
        first = replace(layers[0], psi=layers[0].psi[order[0]], phi=layers[0].phi[order[0]])
    else:
        first = batch.shuffle_anchor(layers[0], order[0])
    return first, np.concatenate([np.asarray(p, dtype=np.int32) for p in order])


_BATCH_SERIAL = iter(range(1, 2**62))


class ControlBatch:
    """One search and its controls on the same immutable masked arrays.

    serial is a number never given to another batch in this process. Metal keeps the wrappers of the maps
    under it, and the linker its pyramid under token, only while the batch is open; __exit__ releases both.
    detector (detector.Detector) replaces the anchor, single-season and linking steps of every search in the batch.
    """

    def __init__(self, layers, detector=None):
        self.detector = detector
        self.maps = tuple((layer.psi, layer.phi) for layer in layers)
        self.token = object()
        self.serial = next(_BATCH_SERIAL)
        self.anchor_cache = {}
        self.worker = ThreadPoolExecutor(max_workers=1)

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        self.worker.shutdown(wait=True)
        self.maps = ()
        self.anchor_cache.clear()
        self.serial = 0
        linker_gpu.release_maps(self.detector.library() if self.detector else None)

    def shuffle_anchor(self, layer, order):
        # Validated by shuffle_nights. The anchor scan passes the order to Metal; the single-season refinement
        # copies the maps in the worker thread, off the path of the Metal calls.
        return replace(layer, psi=NightIndexed(layer.psi, order), phi=NightIndexed(layer.phi, order))

    def check(self, layers):
        if len(layers) != len(self.maps) or any(
            layer.psi is not psi or layer.phi is not phi
            for layer, (psi, phi) in zip(layers, self.maps)
        ):
            raise ValueError("Control batch requires the same masked maps")


def search_v17(
    layers: list[SeasonLayer],
    cfg: V17Config = V17Config(),
    anti_parallax: bool = False,
    device: str = "gpu",
    tile_ra: float = TILE_RA,
    tile_dec: float = TILE_DEC,
    ref_mjd: float = REF_MJD,
    box_e: tuple[float, float] = BOX_E,
    box_n: tuple[float, float] = BOX_N,
    d_min: float = DEFAULT_D_MIN,
    d_max: float = DEFAULT_D_MAX,
    order: list | None = None,
    batch: ControlBatch | None = None,
) -> list[dict]:
    """Unified 1/2/3+ season search with Tier-1 artifact & scoring upgrades. order shuffles the nights (shuffle_nights).

    batch: its detector, if any, replaces the v17 anchor, single-season and linking steps.
    """
    if not layers:
        return []
    if len(layers) >= 2:
        all_mjd_check = np.concatenate([L.mjd for L in layers])
        if len(np.unique(np.round(all_mjd_check, 4))) < len(all_mjd_check):
            raise ValueError("Duplicate MJD detected across SeasonLayers; check layer plan/adjacent JSON paths")
    work_layers = layers
    if cfg.static_mask:
        work_layers, _ = mask_static_residuals(
            layers, z_thr=cfg.static_z_thr, dilate_px=cfg.static_dilate_px, var_slack=cfg.static_var_slack,
        )

    if batch is not None:
        batch.check(work_layers)
    L16, night_in_layer = shuffle_nights(work_layers, order, batch)  # masking does not depend on the order
    anchor_tol = float(cfg.tol_1s_only) if len(work_layers) == 1 else 1.5
    detector = batch.detector if batch is not None else None
    if getattr(detector, "single_layer_only", False) and len(work_layers) != 1:
        raise ValueError("near DES search requires one layer")
    if detector is not None:
        anchor, single_season, link = detector.anchor, detector.single_season, detector.link
    else:
        anchor, single_season, link = _extract_anchor_and_map, _extract_1season_candidates, linker_gpu.link_seeds_gpu
    seeds, anchor_info = anchor(
        L16, cfg.seed_thr, cfg.max_seeds, anti_parallax, ref_mjd,
        tile_ra, tile_dec, box_e, box_n, d_min, d_max, device=device, tol=anchor_tol,
        anchor_cache=batch.anchor_cache if batch is not None else None,
        map_token=batch.serial if batch is not None else 0,
    )
    if not seeds and anchor_info is None:
        return []

    cands_1s: list[dict] = []
    pending = None
    if cfg.use_1s and anchor_info is not None:
        args = (
            L16, anchor_info, anti_parallax, ref_mjd, tile_ra, tile_dec,
            box_e, box_n, d_min, cfg, len(work_layers) > 1,
        )
        if batch is not None and len(work_layers) >= 2 and seeds:
            # Only CPU refinement goes to the worker. All Metal calls stay serial.
            pending = batch.worker.submit(single_season, *args)
        else:
            cands_1s = single_season(*args)

    cands_ms: list[dict] = []
    if len(work_layers) >= 2 and seeds:
        m16 = L16.mjd
        par16 = _offsets_custom(m16, ref_mjd, 1.0 / 500.0, (0.0, 0.0), anti_parallax, tile_ra=tile_ra, tile_dec=tile_dec, ref_mjd=ref_mjd) * 500.0
        dt16 = m16 - ref_mjd
        slope16 = (dt16[:, None] * par16).sum(0) / max(float((dt16 * dt16).sum()), 1e-9)
        slope_norm = float(np.linalg.norm(slope16))
        s_hat = slope16 / max(slope_norm, 1e-9)
        p_hat = np.array([-s_hat[1], s_hat[0]], dtype=np.float64)

        se = np.ascontiguousarray([s["e"] for s in seeds], dtype=np.float32)
        sn = np.ascontiguousarray([s["n"] for s in seeds], dtype=np.float32)
        u_e = np.array([s["ve"] + s["inv_d"] * slope16[0] for s in seeds], dtype=np.float64)
        u_n = np.array([s["vn"] + s["inv_d"] * slope16[1] for s in seeds], dtype=np.float64)
        su_par = np.ascontiguousarray(u_e * s_hat[0] + u_n * s_hat[1], dtype=np.float32)
        su_perp = np.ascontiguousarray(u_e * p_hat[0] + u_n * p_hat[1], dtype=np.float32)
        bright_idx = np.flatnonzero(np.array([s["score"] >= 6.5 for s in seeds], dtype=bool))
        if len(bright_idx):
            se = np.ascontiguousarray(np.concatenate([se, se[bright_idx], se[bright_idx]]), dtype=np.float32)
            sn = np.ascontiguousarray(np.concatenate([sn, sn[bright_idx], sn[bright_idx]]), dtype=np.float32)
            su_par = np.ascontiguousarray(np.concatenate([su_par, su_par[bright_idx], su_par[bright_idx]]), dtype=np.float32)
            su_perp = np.ascontiguousarray(
                np.concatenate([su_perp, su_perp[bright_idx] - 0.18, su_perp[bright_idx] + 0.18]),
                dtype=np.float32,
            )

        all_mjd = np.concatenate([L.mjd for L in work_layers])
        par_all = _offsets_custom(all_mjd, ref_mjd, 1.0 / 500.0, (0.0, 0.0), anti_parallax, tile_ra=tile_ra, tile_dec=tile_dec, ref_mjd=ref_mjd) * 500.0
        dt_all = np.ascontiguousarray(all_mjd - ref_mjd, dtype=np.float32)
        par_e = np.ascontiguousarray(par_all[:, 0], dtype=np.float32)
        par_n = np.ascontiguousarray(par_all[:, 1], dtype=np.float32)
        season_id = np.ascontiguousarray(np.concatenate([L.season_ids for L in work_layers]), dtype=np.int32)
        layer_id = np.ascontiguousarray(np.concatenate([np.full(len(L.mjd), li, dtype=np.int32) for li, L in enumerate(work_layers)]), dtype=np.int32)
        orig_e = np.ascontiguousarray([L.origin_e for L in work_layers], dtype=np.float32)
        orig_n = np.ascontiguousarray([L.origin_n for L in work_layers], dtype=np.float32)
        pix_hi = np.ascontiguousarray([L.pix for L in work_layers], dtype=np.float32)
        inv_min, inv_max = 1.0 / d_max, 1.0 / d_min

        out_score, out_rem_snr, out_e0, out_n0, out_inv_d, out_ve, out_vn, out_n_val, out_n_seas = link(
            se, sn, su_par, su_perp,
            s_hat, p_hat, slope_norm, float(s2_common.ESCAPE), inv_min, inv_max,
            dt_all, par_e, par_n, season_id, layer_id, night_in_layer,
            [L.psi for L in work_layers], [L.phi for L in work_layers],
            orig_e, orig_n, pix_hi, cap=CAP,
            min_seas=cfg.min_seas, min_nights_2s=cfg.min_nights_2s,
            pen_2s=cfg.pen_2s, dist_pen_k=cfg.dist_pen_k,
            pyramid_token=batch.token if batch is not None else None,
        )

        mask = (
            (out_score >= 6.0)
            & (out_e0 >= box_e[0] - 5.0) & (out_e0 <= box_e[1] + 5.0)
            & (out_n0 >= box_n[0] - 5.0) & (out_n0 <= box_n[1] + 5.0)
        )
        raw_ms = [
            dict(
                score=float(out_score[i]),
                rem_snr=round(float(out_rem_snr[i]), 3),
                e0=float(out_e0[i]),
                n0=float(out_n0[i]),
                dist_au=float(1.0 / out_inv_d[i]),
                ve=float(out_ve[i]),
                vn=float(out_vn[i]),
                n_nights=int(out_n_val[i]),
                n_seasons=int(out_n_seas[i]),
                branch="3s+" if int(out_n_seas[i]) >= 3 else "2s",
            )
            for i in np.flatnonzero(mask)
        ]
        cands_ms = _dedup_candidates_grid(raw_ms, radius=2.5)
        cands_ms = refine_and_vet_v17(
            cands_ms, work_layers, dt_all, par_e, par_n, box_e, box_n, cfg, inv_min=inv_min,
            min_score=6.0, night_in_layer=night_in_layer,
        )
        cands_ms = [c for c in cands_ms if c["score"] >= 6.0]

    if pending is not None:
        cands_1s = pending.result()
    kept = _dedup_candidates_grid(cands_ms + cands_1s, radius=2.5)
    if kept:
        ras, decs = s2_common.tangent_sky(
            tile_ra, tile_dec,
            np.array([c["e0"] for c in kept], dtype=np.float64),
            np.array([c["n0"] for c in kept], dtype=np.float64),
        )
        for c, ra_c, dec_c in zip(kept, ras, decs, strict=True):
            c["ra"] = float(ra_c)
            c["dec"] = float(dec_c)
    return kept


def calibrate_1s_branch_from_controls(
    ctrl_cands_list: list[list[dict]],
    ctrl_area_deg2: float,
    target_far: float = 5.0,
    far_1s_frac: float = 0.30,
) -> float:
    """Compute per-tile delta_1s from control runs only so 1s and 2s+ noise tails align."""
    s_1s: list[float] = []
    s_ms: list[float] = []
    for part in ctrl_cands_list:
        for c in part:
            if c.get("branch") == "1s":
                s_1s.append(float(c.get("score_1s", c["score"])))
            else:
                s_ms.append(float(c["score"]))
    if not s_ms or not s_1s:
        return 0.0
    thr_ms, _, _ = far_threshold(s_ms, ctrl_area_deg2, target_far * (1.0 - far_1s_frac))
    thr_1s, _, _ = far_threshold(s_1s, ctrl_area_deg2, target_far * far_1s_frac)
    return float(min(max(thr_ms - thr_1s, 0.0), 2.5))


def apply_1s_shift(cands: list[dict], delta_1s: float) -> list[dict]:
    """Return a copy of candidates with 1s branch shifted by delta_1s, sorted by score desc."""
    out: list[dict] = []
    for c in cands:
        nc = dict(c)
        if nc.get("branch") == "1s":
            base_s = float(nc.get("score_1s", nc["score"]))
            nc["score_1s"] = base_s
            nc["score"] = base_s + float(delta_1s)
        out.append(nc)
    out.sort(key=lambda c: float(c["score"]), reverse=True)
    return out
