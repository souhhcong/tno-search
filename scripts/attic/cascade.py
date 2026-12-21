"""Sequential multi-season cutout cascade for faint TNO candidate verification.

Runs a loose 3-season GPU discovery (Stage 1), then cascades candidates
season-by-season on small cutouts with orbit refitting and early stopping:

    python -B scripts/decam_multi_season/cascade.py verify-fresh
    python -B scripts/decam_multi_season/cascade.py plan --work data/decam_multi_season/multiseason/cascade
    python -B scripts/decam_multi_season/cascade.py step --work data/decam_multi_season/multiseason/cascade [--fetch]
    python -B scripts/decam_multi_season/cascade.py report --work data/decam_multi_season/multiseason/cascade
    python -B scripts/decam_multi_season/cascade.py bench --tile e1_kbo
"""

from __future__ import annotations

import argparse
import concurrent.futures as cf
import json
import math
import os
import sys
import time
from collections import defaultdict
from dataclasses import asdict, dataclass
from pathlib import Path

import numpy as np
from scipy.ndimage import map_coordinates
from scipy.stats import chi2
sys.path.insert(0, str(next(p for p in Path(__file__).resolve().parents if p.name == "scripts")))
import codepaths; codepaths.add()  # noqa: E401,E402

REPO_ROOT = Path(__file__).resolve().parents[2]
_SCRIPTS = REPO_ROOT / "scripts"
_V9_CODE = _SCRIPTS / "common" / "v9" / "code"
for _p in (str(_SCRIPTS), str(_V9_CODE)):
    if _p not in sys.path:
        sys.path.insert(0, _p)

import s2_common  # noqa: E402
from decam_multi_season import tile5 as t5# noqa: E402
from decam_multi_season.controls import make_derangements  # noqa: E402
from decam_multi_season.metrics import BOX_AREA_DEG2, _summarize_pooled_op, far_threshold, fit_m50  # noqa: E402
from decam_multi_season.v13_multiseason import (  # noqa: E402
    SeasonLayer,
    _en_to_xy,
    _offsets_custom,
    _season_id_from_mjd,
    search_5season_v13,
)

E2_RA = 9.5
E2_DEC = -43.998
DATA_DIR = REPO_ROOT / "data"
MULTISEASON_DIR = DATA_DIR / "decam_multi_season" / "multiseason"
ARCHIVE_DIR = MULTISEASON_DIR / "archive"
DEFAULT_WORK = MULTISEASON_DIR / "cascade"


@dataclass(frozen=True)
class CascadeConfig:
    stage1_far: float = 30.0
    min_stage_nights: int = 3
    min_expected_snr: float = 3.0
    stage_pass_score: float = 3.5
    stage_pass_wo_best: float = 2.5
    max_stage_p: float = 0.02
    max_ring_med: float = 0.6
    min_flux_ratio: float = 0.25
    max_flux_ratio: float = 4.0
    confirm_stages: int = 2
    confirm_single_score: float = 5.5
    cap: float = 4.0
    n_empty_paths: int = 200
    same_season_radius: float = 1.5
    same_season_step: float = 0.75
    same_season_drift: float = 3.0
    same_season_drift_step: float = 1.5
    outer_stage1_radius: float = 3.0
    outer_stage1_step: float = 0.75
    outer_refined_radius: float = 2.0
    outer_refined_step: float = 0.5


def _guard_not_e2(field: str, ra: float | None = None, dec: float | None = None) -> None:
    """Unconditionally block any access to sealed field E2."""
    if str(field).strip().lower() == "e2":
        raise SystemExit("field E2 is sealed")
    if ra is not None and dec is not None:
        if np.hypot((float(ra) - E2_RA) * 0.72, float(dec) - E2_DEC) < 0.5:
            raise SystemExit("field E2 is sealed")


def track_offsets(
    cand: dict,
    mjd: np.ndarray,
    tile_ra: float,
    tile_dec: float,
    ref_mjd: float,
    anti_parallax: bool = False,
) -> np.ndarray:
    """Sky offsets (east, north, arcsec) of one candidate at each MJD."""
    move = _offsets_custom(
        np.asarray(mjd, dtype=float),
        float(ref_mjd),
        1.0 / float(cand["dist_au"]),
        (float(cand["ve"]), float(cand["vn"])),
        bool(anti_parallax),
        tile_ra=float(tile_ra),
        tile_dec=float(tile_dec),
        ref_mjd=float(ref_mjd),
    )
    return move + np.array([float(cand["e0"]), float(cand["n0"])], dtype=float)


def merge_candidates(
    cands: list[dict],
    mjd: np.ndarray,
    tile_ra: float,
    tile_dec: float,
    ref_mjd: float,
    radius_arcsec: float = 3.0,
    min_shared_nights: int = 3,
    anti_parallax: bool = False,
) -> list[dict]:
    """Keep highest-score copy of detections within radius_arcsec on >= min_shared_nights."""
    kept: list[tuple[dict, np.ndarray]] = []
    mjd_arr = np.asarray(mjd, dtype=float)
    for c in sorted(cands, key=lambda x: -float(x["score"])):
        xy = track_offsets(c, mjd_arr, tile_ra, tile_dec, ref_mjd, anti_parallax=anti_parallax)
        twin = next(
            (k for k, other in kept if (np.hypot(*(xy - other).T) < radius_arcsec).sum() >= min_shared_nights),
            None,
        )
        if twin is not None:
            twin["copies"].append(
                {k: round(float(c[k]), 5) for k in ("score", "e0", "n0", "dist_au", "ve", "vn") if k in c}
            )
        else:
            kept.append(({**c, "copies": list(c.get("copies", []))}, xy))
    return [k for k, _ in kept]


def make_offset_grid(
    radius: float,
    step: float,
    drift_max: float = 0.0,
    drift_step: float = 0.0,
) -> np.ndarray:
    """Build deterministic (M, 4) grid [de, dn, dve_60d, dvn_60d] with [0,0,0,0] at index 0."""
    n_pos = int(round(radius / step))
    pos_vals = [round(i * step, 6) for i in range(-n_pos, n_pos + 1)]
    shifts = [
        (de, dn)
        for de in pos_vals
        for dn in pos_vals
        if math.hypot(de, dn) <= radius + 1e-6
    ]
    if drift_max > 0.0 and drift_step > 0.0:
        n_dr = int(round(drift_max / drift_step))
        dr_vals = [round(i * drift_step, 6) for i in range(-n_dr, n_dr + 1)]
        drifts = [
            (dve, dvn)
            for dve in dr_vals
            for dvn in dr_vals
            if math.hypot(dve, dvn) <= drift_max + 1e-6
        ]
    else:
        drifts = [(0.0, 0.0)]

    rows = [[de, dn, dve, dvn] for de, dn in shifts for dve, dvn in drifts]
    rows.sort(key=lambda r: (r[0] != 0.0 or r[1] != 0.0 or r[2] != 0.0 or r[3] != 0.0, math.hypot(r[0], r[1]), math.hypot(r[2], r[3]), r[0], r[1], r[2], r[3]))
    return np.asarray(rows, dtype=np.float64)


def estimate_stage1_flux(
    cand: dict,
    layers: list[SeasonLayer],
    tile_ra: float,
    tile_dec: float,
    ref_mjd: float,
    cap: float = 4.0,
    anti_parallax: bool = False,
) -> float:
    """Estimate capped flux F = sum(psi_clip)/sum(phi) along candidate track on Stage-1 layers."""
    p_sum = 0.0
    f_sum = 0.0
    for L in layers:
        if len(L.mjd) == 0:
            continue
        en = track_offsets(cand, L.mjd, tile_ra, tile_dec, ref_mjd, anti_parallax=anti_parallax)
        xs, ys = _en_to_xy(L, en[:, 0], en[:, 1])
        h, w = L.psi.shape[1], L.psi.shape[2]
        for k in range(len(L.mjd)):
            if not (0.0 <= xs[k] <= w - 1 and 0.0 <= ys[k] <= h - 1):
                continue
            pv = float(map_coordinates(L.psi[k], [[ys[k]], [xs[k]]], order=1, cval=0.0)[0])
            fv = float(map_coordinates(L.phi[k], [[ys[k]], [xs[k]]], order=1, cval=0.0)[0])
            if np.isfinite(pv) and np.isfinite(fv) and fv > 0.0:
                lim = cap * math.sqrt(fv)
                p_sum += max(-lim, min(lim, pv))
                f_sum += fv
    return p_sum / max(f_sum, 1e-30)


def _compute_layer_ring_stats(
    layer: SeasonLayer,
    es: np.ndarray,
    ns: np.ndarray,
    cap: float = 4.0,
) -> tuple[float, float]:
    """Compute (ring_med, ring_mad) on 3.5\"-6.5\" annulus around stacked path."""
    rad = int(round(7.0 / layer.pix))
    size = 2 * rad + 1
    yy, xx = np.mgrid[-rad : rad + 1, -rad : rad + 1]
    rr = np.hypot(xx, yy) * layer.pix
    ring_mask = (rr >= 3.5) & (rr <= 6.5)

    sp_c = np.zeros((size, size), dtype=np.float64)
    sf = np.zeros((size, size), dtype=np.float64)
    xs, ys = _en_to_xy(layer, es, ns)
    h, w = layer.psi.shape[1], layer.psi.shape[2]
    for k in range(len(layer.mjd)):
        ix, iy = int(round(float(xs[k]))), int(round(float(ys[k])))
        if ix < rad or ix >= w - rad or iy < rad or iy >= h - rad:
            continue
        p_sub = layer.psi[k, iy - rad : iy + rad + 1, ix - rad : ix + rad + 1]
        f_sub = layer.phi[k, iy - rad : iy + rad + 1, ix - rad : ix + rad + 1]
        ok = np.isfinite(p_sub) & np.isfinite(f_sub) & (f_sub > 0.0)
        ff = np.where(ok, f_sub, 0.0)
        lim = cap * np.sqrt(ff)
        pc = np.clip(np.where(ok, p_sub, 0.0), -lim, lim)
        sp_c += pc
        sf += ff

    valid_ring = ring_mask & (sf > 0.0)
    if int(valid_ring.sum()) < 20:
        return 0.0, 1.0
    vals = sp_c[valid_ring] / np.sqrt(sf[valid_ring])
    med = float(np.median(vals))
    mad = float(1.4826 * np.median(np.abs(vals - med)))
    return med, mad


def measure_season_layer(
    layer: SeasonLayer,
    cand: dict,
    tile_ra: float,
    tile_dec: float,
    ref_mjd: float,
    family: np.ndarray,
    offsets_en: np.ndarray,
    cap: float = 4.0,
    anti_parallax: bool = False,
    compute_ring: bool = False,
) -> list[dict]:
    """Measure best capped score over `family` at each offset in `offsets_en` on `layer`."""
    offsets_en = np.atleast_2d(np.asarray(offsets_en, dtype=np.float64))
    family = np.atleast_2d(np.asarray(family, dtype=np.float64))
    n_nights = len(layer.mjd)
    n_off = len(offsets_en)
    n_fam = len(family)
    if n_nights == 0:
        return [
            dict(
                score=-1e9,
                without_best=-1e9,
                plain=-1e9,
                n_nights=0,
                phi_sum=0.0,
                flux=0.0,
                shift=family[0].tolist(),
                nightly=[],
                ring_med=0.0,
                ring_mad=1.0,
            )
            for _ in range(n_off)
        ]

    base = track_offsets(cand, layer.mjd, tile_ra, tile_dec, ref_mjd, anti_parallax=anti_parallax)
    mean_mjd = float(np.mean(layer.mjd))
    h, w = layer.psi.shape[1], layer.psi.shape[2]

    p_raw_arr = np.zeros((n_nights, n_off, n_fam), dtype=np.float64)
    p_clip_arr = np.zeros((n_nights, n_off, n_fam), dtype=np.float64)
    phi_arr = np.zeros((n_nights, n_off, n_fam), dtype=np.float64)

    for k, mjd_k in enumerate(layer.mjd):
        dt_60 = (float(mjd_k) - mean_mjd) / 60.0
        e = base[k, 0] + offsets_en[:, None, 0] + family[None, :, 0] + family[None, :, 2] * dt_60
        n = base[k, 1] + offsets_en[:, None, 1] + family[None, :, 1] + family[None, :, 3] * dt_60
        xs, ys = _en_to_xy(layer, e, n)
        coords = np.array([ys, xs], dtype=np.float64)
        psi_k = map_coordinates(layer.psi[k], coords, order=1, mode="constant", cval=0.0)
        phi_k = map_coordinates(layer.phi[k], coords, order=1, mode="constant", cval=0.0)
        ok = np.isfinite(psi_k) & np.isfinite(phi_k) & (phi_k > 0.0)
        f_ok = np.where(ok, phi_k, 0.0)
        p_ok = np.where(ok, psi_k, 0.0)
        lim = cap * np.sqrt(f_ok)
        p_raw_arr[k] = p_ok
        p_clip_arr[k] = np.clip(p_ok, -lim, lim)
        phi_arr[k] = f_ok

    p_sum = p_clip_arr.sum(axis=0)
    f_sum = phi_arr.sum(axis=0)
    score_mat = np.where(f_sum > 0.0, p_sum / np.sqrt(np.maximum(f_sum, 1e-30)), -1e9)
    best_idx = score_mat.argmax(axis=1)

    rows: list[dict] = []
    for j in range(n_off):
        b = int(best_idx[j])
        pc = p_clip_arr[:, j, b]
        pr = p_raw_arr[:, j, b]
        fc = phi_arr[:, j, b]
        good = fc > 0.0
        n_val = int(good.sum())
        if n_val == 0:
            rows.append(
                dict(
                    score=-1e9,
                    without_best=-1e9,
                    plain=float(score_mat[j, 0]),
                    n_nights=0,
                    phi_sum=0.0,
                    flux=0.0,
                    shift=family[b].tolist(),
                    nightly=[[round(float(t), 3), None] for t in layer.mjd],
                    ring_med=0.0,
                    ring_mad=1.0,
                )
            )
            continue

        raw_snr = np.where(good, pr / np.sqrt(np.maximum(fc, 1e-30)), -1e9)
        best_night = int(np.argmax(raw_snr))
        drop = np.arange(n_nights) != best_night
        rem_f = float(fc[drop].sum())
        wo_best = float(pc[drop].sum() / math.sqrt(rem_f)) if rem_f > 0.0 else -1e9

        ring_med, ring_mad = 0.0, 1.0
        if compute_ring:
            dt_60 = (layer.mjd - mean_mjd) / 60.0
            es = base[:, 0] + offsets_en[j, 0] + family[b, 0] + family[b, 2] * dt_60
            ns = base[:, 1] + offsets_en[j, 1] + family[b, 1] + family[b, 3] * dt_60
            ring_med, ring_mad = _compute_layer_ring_stats(layer, es, ns, cap=cap)

        f_tot = float(f_sum[j, b])
        rows.append(
            dict(
                score=float(score_mat[j, b]),
                without_best=wo_best,
                plain=float(score_mat[j, 0]),
                n_nights=n_val,
                phi_sum=f_tot,
                flux=float(p_sum[j, b] / max(f_tot, 1e-30)),
                shift=[round(float(v), 4) for v in family[b]],
                nightly=[
                    [round(float(t), 3), round(float(s), 2) if g else None]
                    for t, s, g in zip(layer.mjd, raw_snr, good)
                ],
                ring_med=round(ring_med, 3),
                ring_mad=round(ring_mad, 3),
            )
        )
    return rows


def _score_orbit_on_layers(
    e0: float,
    n0: float,
    inv_d: float,
    ve: float,
    vn: float,
    layers: list[SeasonLayer],
    pars: list[np.ndarray],
    dts: list[np.ndarray],
    cap: float = 4.0,
) -> tuple[float, float]:
    """Evaluate joint capped SNR and flux across layers using precomputed parallax."""
    p_sum = 0.0
    f_sum = 0.0
    for L, par, dt in zip(layers, pars, dts):
        if len(L.mjd) == 0:
            continue
        es = e0 + inv_d * par[:, 0] + ve * dt
        ns = n0 + inv_d * par[:, 1] + vn * dt
        xs, ys = _en_to_xy(L, es, ns)
        h, w = L.psi.shape[1], L.psi.shape[2]
        for k in range(len(L.mjd)):
            if not (0.0 <= xs[k] <= w - 1 and 0.0 <= ys[k] <= h - 1):
                continue
            pv = float(map_coordinates(L.psi[k], [[ys[k]], [xs[k]]], order=1, cval=0.0)[0])
            fv = float(map_coordinates(L.phi[k], [[ys[k]], [xs[k]]], order=1, cval=0.0)[0])
            if np.isfinite(pv) and np.isfinite(fv) and fv > 0.0:
                lim = cap * math.sqrt(fv)
                p_sum += max(-lim, min(lim, pv))
                f_sum += fv
    if f_sum <= 0.0:
        return -1e9, 0.0
    return p_sum / math.sqrt(f_sum), p_sum / f_sum


def refit_orbit_linear(
    cand: dict,
    confirmed_layers: list[SeasonLayer],
    tile_ra: float,
    tile_dec: float,
    ref_mjd: float,
    shift_hint: tuple[float, float, float] | None = None,
    cap: float = 4.0,
    anti_parallax: bool = False,
    d_min: float = 180.0,
    d_max: float = 2000.0,
) -> dict:
    """Two-pass local coordinate polish across confirmed_layers (orbit refit after stage pass)."""
    pars = [
        _offsets_custom(L.mjd, ref_mjd, 1.0 / 500.0, (0.0, 0.0), anti_parallax, tile_ra=tile_ra, tile_dec=tile_dec, ref_mjd=ref_mjd) * 500.0
        for L in confirmed_layers
    ]
    dts = [L.mjd - float(ref_mjd) for L in confirmed_layers]
    inv_min, inv_max = 1.0 / d_max, 1.0 / d_min

    e0 = float(cand["e0"])
    n0 = float(cand["n0"])
    inv_d = float(np.clip(1.0 / float(cand["dist_au"]), inv_min, inv_max))
    ve = float(cand["ve"])
    vn = float(cand["vn"])

    best_sc, best_flux = _score_orbit_on_layers(e0, n0, inv_d, ve, vn, confirmed_layers, pars, dts, cap=cap)

    # Check velocity update suggested by the newly passed outer season's shift
    if shift_hint is not None:
        de_s, dn_s, dt_s = shift_hint
        if abs(dt_s) > 120.0 and (abs(de_s) > 0.0 or abs(dn_s) > 0.0):
            ve_h = ve + de_s / dt_s
            vn_h = vn + dn_s / dt_s
            v_esc = 1.03 * float(s2_common.escape_speed(inv_d))
            if math.hypot(ve_h, vn_h) <= v_esc:
                sc_h, fl_h = _score_orbit_on_layers(e0, n0, inv_d, ve_h, vn_h, confirmed_layers, pars, dts, cap=cap)
                if sc_h > best_sc:
                    best_sc, best_flux, ve, vn = sc_h, fl_h, ve_h, vn_h

    for pos_step, inv_step, vel_step in [(0.5, 0.00012, 0.0012), (0.25, 0.00004, 0.0004)]:
        for _ in range(2):
            improved = False
            for de in (-pos_step, 0.0, pos_step):
                for dn in (-pos_step, 0.0, pos_step):
                    if de == 0.0 and dn == 0.0:
                        continue
                    sc, fl = _score_orbit_on_layers(e0 + de, n0 + dn, inv_d, ve, vn, confirmed_layers, pars, dts, cap=cap)
                    if sc > best_sc:
                        best_sc, best_flux, e0, n0 = sc, fl, e0 + de, n0 + dn
                        improved = True
            for dinv in (-2 * inv_step, -inv_step, inv_step, 2 * inv_step):
                ni = inv_d + dinv
                if not (inv_min <= ni <= inv_max):
                    continue
                v_esc = 1.03 * float(s2_common.escape_speed(ni))
                if math.hypot(ve, vn) > v_esc:
                    continue
                sc, fl = _score_orbit_on_layers(e0, n0, ni, ve, vn, confirmed_layers, pars, dts, cap=cap)
                if sc > best_sc:
                    best_sc, best_flux, inv_d = sc, fl, ni
                    improved = True
            v_esc = 1.03 * float(s2_common.escape_speed(inv_d))
            for dve in (-2 * vel_step, -vel_step, 0.0, vel_step, 2 * vel_step):
                for dvn in (-2 * vel_step, -vel_step, 0.0, vel_step, 2 * vel_step):
                    if dve == 0.0 and dvn == 0.0:
                        continue
                    nv_e, nv_n = ve + dve, vn + dvn
                    if math.hypot(nv_e, nv_n) > v_esc:
                        continue
                    sc, fl = _score_orbit_on_layers(e0, n0, inv_d, nv_e, nv_n, confirmed_layers, pars, dts, cap=cap)
                    if sc > best_sc:
                        best_sc, best_flux, ve, vn = sc, fl, nv_e, nv_n
                        improved = True
            if not improved:
                break

    out = dict(cand)
    out["e0"] = float(e0)
    out["n0"] = float(n0)
    out["dist_au"] = float(1.0 / inv_d)
    out["ve"] = float(ve)
    out["vn"] = float(vn)
    out["joint_score"] = round(float(best_sc), 4)
    out["flux"] = float(best_flux)
    return out


def _build_empty_offsets(
    layer: SeasonLayer,
    cand: dict,
    tile_ra: float,
    tile_dec: float,
    ref_mjd: float,
    n_empty_paths: int,
    anti_parallax: bool = False,
) -> np.ndarray:
    """Build deterministic empty-sky parallel offsets inside the layer footprint."""
    base = track_offsets(cand, layer.mjd, tile_ra, tile_dec, ref_mjd, anti_parallax=anti_parallax)
    mean_e, mean_n = float(np.mean(base[:, 0])), float(np.mean(base[:, 1]))
    h, w = layer.psi.shape[1], layer.psi.shape[2]
    margin_arcsec = 10.0

    grid_vals = list(range(-150, 151, 15))
    candidates = []
    for de in grid_vals:
        for dn in grid_vals:
            if math.hypot(de, dn) < 15.0:
                continue
            xs, ys = _en_to_xy(layer, np.array([mean_e + de]), np.array([mean_n + dn]))
            x0, y0 = float(xs[0]), float(ys[0])
            m_px = margin_arcsec / layer.pix
            if m_px <= x0 < w - m_px and m_px <= y0 < h - m_px:
                candidates.append((de, dn))
    if not candidates:
        candidates = [(de, dn) for de in (-40, 0, 40) for dn in (-40, 0, 40) if de or dn]
    if len(candidates) > n_empty_paths:
        idx = np.linspace(0, len(candidates) - 1, n_empty_paths, dtype=int)
        candidates = [candidates[i] for i in idx]
    return np.asarray(candidates, dtype=np.float64)


def evaluate_stage(
    cand: dict,
    layer: SeasonLayer,
    tile_ra: float,
    tile_dec: float,
    ref_mjd: float,
    cfg: CascadeConfig,
    passed_outer_stages: int = 0,
    anti_parallax: bool = False,
) -> dict:
    """Evaluate one candidate on one independent SeasonLayer and return stage verdict."""
    is_same_season = abs(float(np.mean(layer.mjd)) - float(ref_mjd)) < 120.0
    if is_same_season:
        family = make_offset_grid(
            cfg.same_season_radius, cfg.same_season_step, cfg.same_season_drift, cfg.same_season_drift_step
        )
    elif passed_outer_stages == 0:
        family = make_offset_grid(cfg.outer_stage1_radius, cfg.outer_stage1_step)
    else:
        family = make_offset_grid(cfg.outer_refined_radius, cfg.outer_refined_step)

    det = measure_season_layer(
        layer,
        cand,
        tile_ra,
        tile_dec,
        ref_mjd,
        family,
        np.array([[0.0, 0.0]]),
        cap=cfg.cap,
        anti_parallax=anti_parallax,
        compute_ring=True,
    )[0]

    empty_offs = _build_empty_offsets(
        layer, cand, tile_ra, tile_dec, ref_mjd, cfg.n_empty_paths, anti_parallax=anti_parallax
    )
    empty_res = measure_season_layer(
        layer,
        cand,
        tile_ra,
        tile_dec,
        ref_mjd,
        family,
        empty_offs,
        cap=cfg.cap,
        anti_parallax=anti_parallax,
        compute_ring=False,
    )
    empty_valid = [r for r in empty_res if r["n_nights"] >= cfg.min_stage_nights]
    if empty_valid:
        n_ge = sum(1 for r in empty_valid if r["score"] >= det["score"])
        p_value = (1.0 + n_ge) / (1.0 + len(empty_valid))
        empty_med = float(np.median([r["score"] for r in empty_valid]))
    else:
        n_ge = 0
        p_value = 1.0
        empty_med = 0.0

    ref_flux = float(cand.get("flux", 0.0))
    expected_snr = ref_flux * math.sqrt(max(det["phi_sum"], 0.0)) if ref_flux > 0.0 else 0.0
    flux_ratio = (det["flux"] / ref_flux) if ref_flux > 0.0 else 1.0

    ring_pen = max(det["ring_med"] - 0.35, 0.0)
    adj_score = det["score"] - ring_pen
    adj_wo_best = det["without_best"] - ring_pen
    is_glow = (det["ring_med"] > cfg.max_ring_med) and (det["ring_med"] > 0.22 * max(det["score"], 1.0))
    flux_ok = ref_flux <= 0.0 or (cfg.min_flux_ratio <= flux_ratio <= cfg.max_flux_ratio)

    if det["n_nights"] < 2:
        verdict = "inconclusive"
        reason = "insufficient_coverage_or_depth"
    elif det["n_nights"] == 2:
        if adj_score >= 4.0 and adj_wo_best >= 1.8 and p_value <= 0.015 and not is_glow and flux_ok:
            verdict = "pass"
            reason = "passed"
        else:
            verdict = "inconclusive"
            reason = "insufficient_coverage_or_depth"
    else:
        wo_thr = 2.0 if det["n_nights"] == 3 else cfg.stage_pass_wo_best
        if adj_score >= cfg.stage_pass_score and adj_wo_best >= wo_thr and p_value <= cfg.max_stage_p and not is_glow and flux_ok:
            verdict = "pass"
            reason = "passed"
        elif ref_flux > 0.0 and expected_snr < cfg.min_expected_snr:
            verdict = "inconclusive"
            reason = "insufficient_coverage_or_depth"
        elif adj_score < cfg.stage_pass_score:
            verdict = "reject"
            reason = "low_score"
        elif adj_wo_best < wo_thr:
            verdict = "reject"
            reason = "single_night_outlier"
        elif p_value > cfg.max_stage_p:
            verdict = "reject"
            reason = "high_empty_p"
        elif is_glow:
            verdict = "reject"
            reason = "ring_glow"
        else:
            verdict = "reject"
            reason = "flux_mismatch"

    return dict(
        layer=layer.name,
        verdict=verdict,
        reason=reason,
        score=round(det["score"], 4),
        without_best=round(det["without_best"], 4),
        adj_score=round(adj_score, 4),
        adj_without_best=round(adj_wo_best, 4),
        plain=round(det["plain"], 4),
        n_nights=det["n_nights"],
        phi_sum=round(det["phi_sum"], 4),
        expected_snr=round(expected_snr, 3),
        flux=round(det["flux"], 4),
        flux_ratio=round(flux_ratio, 3),
        p_value=round(p_value, 5),
        empty_ge=n_ge,
        empty_paths=len(empty_valid),
        empty_median=round(empty_med, 3),
        ring_med=det["ring_med"],
        ring_mad=det["ring_mad"],
        shift=det["shift"],
        nightly=det["nightly"],
        mean_mjd=round(float(np.mean(layer.mjd)), 3) if len(layer.mjd) else None,
    )


def run_cascade_on_layers(
    candidates: list[dict],
    stage1_layers: list[SeasonLayer],
    extra_layers: list[SeasonLayer],
    tile_ra: float,
    tile_dec: float,
    ref_mjd: float,
    cfg: CascadeConfig = CascadeConfig(),
    anti_parallax: bool = False,
) -> list[dict]:
    """Run sequential cascade over extra_layers with orbit refit and early stopping."""
    out: list[dict] = []
    for raw_c in candidates:
        c = dict(raw_c)
        if not c.get("flux"):
            c["flux"] = estimate_stage1_flux(
                c, stage1_layers, tile_ra, tile_dec, ref_mjd, cap=cfg.cap, anti_parallax=anti_parallax
            )
        confirmed_layers = list(stage1_layers)
        stages: list[dict] = []
        passed_count = 0
        passed_outer = 0
        stopped_at = None
        rejected = False
        confirmed = False

        for L in extra_layers:
            st = evaluate_stage(
                c, L, tile_ra, tile_dec, ref_mjd, cfg, passed_outer_stages=passed_outer, anti_parallax=anti_parallax
            )
            stages.append(st)
            if st["verdict"] == "reject":
                if not confirmed:
                    rejected = True
                    stopped_at = L.name
                    break
                continue
            if st["verdict"] == "pass":
                passed_count += 1
                is_same = abs(float(np.mean(L.mjd)) - float(ref_mjd)) < 120.0
                if not is_same:
                    passed_outer += 1
                confirmed_layers.append(L)
                dt_s = float(np.mean(L.mjd)) - float(ref_mjd)
                c = refit_orbit_linear(
                    c,
                    confirmed_layers,
                    tile_ra,
                    tile_dec,
                    ref_mjd,
                    shift_hint=(st["shift"][0], st["shift"][1], dt_s),
                    cap=cfg.cap,
                    anti_parallax=anti_parallax,
                )
                slam_dunk = (
                    st["adj_score"] >= cfg.confirm_single_score
                    and st["adj_without_best"] >= 4.0
                    and (st["p_value"] <= 0.01 or (st["empty_ge"] == 0 and st["empty_paths"] >= 80))
                )
                if passed_count >= cfg.confirm_stages or slam_dunk:
                    confirmed = True

        passed_stages_list = [s for s in stages if s["verdict"] == "pass"]
        eval_non_inc = [s for s in stages if s["verdict"] != "inconclusive"]
        if eval_non_inc:
            stat = -2.0 * sum(math.log(max(s["p_value"], 1e-12)) for s in eval_non_inc)
            fisher_p = float(chi2.sf(stat, 2 * len(eval_non_inc)))
        else:
            fisher_p = 1.0

        # Independent combined score across passed cascade layers
        passed_layer_names = {s["layer"] for s in passed_stages_list}
        indep_layers = [L for L in extra_layers if L.name in passed_layer_names]
        if indep_layers:
            pars = [
                _offsets_custom(L.mjd, ref_mjd, 1.0 / 500.0, (0.0, 0.0), anti_parallax, tile_ra=tile_ra, tile_dec=tile_dec, ref_mjd=ref_mjd) * 500.0
                for L in indep_layers
            ]
            dts = [L.mjd - float(ref_mjd) for L in indep_layers]
            indep_score, _ = _score_orbit_on_layers(
                c["e0"], c["n0"], 1.0 / c["dist_au"], c["ve"], c["vn"], indep_layers, pars, dts, cap=cfg.cap
            )
        else:
            indep_score = 0.0

        if confirmed:
            final_status = "confirmed"
        elif rejected:
            final_status = "rejected"
        elif passed_count >= 1:
            final_status = "probable"
        else:
            final_status = "open"

        c["cascade_stages"] = stages
        c["stages_evaluated"] = len(stages)
        c["passed_stages"] = passed_count
        c["stopped_at"] = stopped_at
        c["indep_score"] = round(float(indep_score), 3)
        c["fisher_p"] = round(float(fisher_p), 6)
        c["final_status"] = final_status
        out.append(c)
    return out


# ---------------------------------------------------------------------------
# Offline verification on existing 9 fresh-image maps
# ---------------------------------------------------------------------------

def verify_fresh() -> dict:
    """Run cascade stage evaluation offline on the 9 existing fresh-image maps."""
    report_path = MULTISEASON_DIR / "report.json"
    tiles_path = MULTISEASON_DIR / "tiles.json"
    fresh_res_path = MULTISEASON_DIR / "fresh" / "result.json"
    found = json.loads(report_path.read_text())
    tiles = {(r["field"], r["tile"]): r for r in json.loads(tiles_path.read_text())}
    fresh_res = json.loads(fresh_res_path.read_text()) if fresh_res_path.is_file() else {}

    cfg = CascadeConfig()
    results = {}
    print("=== VERIFY-FRESH (offline on existing 2016 unused-night maps) ===")
    for n_str in sorted(fresh_res.keys(), key=int):
        n = int(n_str)
        c = dict(found[n - 1])
        row = tiles[(c["field"], c["tile"])]
        _guard_not_e2(row["field"], row["ra"], row["dec"])
        m_dir = MULTISEASON_DIR / "fresh" / f"maps_{n}" / "clean"
        npz_path = m_dir / f"seed_{n}" / "nightly.npz"
        fields_py = m_dir / "code" / "fields.py"
        ns: dict = {}
        exec(fields_py.read_text(), ns)
        origin = ns["MAP_ORIGIN"]
        with np.load(npz_path) as z:
            mjd_all = z["mjd"].copy()
            psi_all = z["psi"].copy()
            phi_all = z["phi"].copy()
            pix = float(z["pix"])

        # Filter to the exact unused 2016 nights from fresh/freeze.json
        freeze = json.loads((MULTISEASON_DIR / "fresh" / "freeze.json").read_text())
        new_nights = {int(r[1]["mjd_obs"] - 0.625) for r in freeze["exposures"][n_str]}
        keep = [i for i, t in enumerate(mjd_all) if int(t - 0.625) in new_nights]
        layer = SeasonLayer(
            name="2016_unused",
            mjd=mjd_all[keep],
            psi=psi_all[keep],
            phi=phi_all[keep],
            origin_e=float(origin[0]),
            origin_n=float(origin[1]),
            pix=pix,
            season_ids=_season_id_from_mjd(mjd_all[keep]),
        )
        st = evaluate_stage(c, layer, row["ra"], row["dec"], t5.REF, cfg, passed_outer_stages=0)
        old_v = fresh_res[n_str].get("verdict")
        old_sc = fresh_res[n_str].get("score")
        print(
            f"  #{n:2d} {c['field']} {c['tile']:7s} | cascade: {st['verdict']:8s} ({st['reason']}) "
            f"sc={st['score']:.2f} wo={st['without_best']:.2f} p={st['p_value']:.4f} ring={st['ring_med']:.2f} "
            f"| fresh_images: {old_v} (sc={old_sc:.2f})"
        )
        results[n_str] = dict(cascade=st, fresh_verdict=old_v, fresh_score=old_sc)

    out_path = MULTISEASON_DIR / "fresh" / "cascade_verify.json"
    out_path.write_text(json.dumps(results, indent=1))
    return results


# ---------------------------------------------------------------------------
# Offline 3 -> 5 season cascade benchmark on e1_kbo
# ---------------------------------------------------------------------------

def _split_e1_seasons(layers: list[SeasonLayer]) -> tuple[list[SeasonLayer], list[SeasonLayer]]:
    """Split 5-season E1 layers into 3-season Stage 1 (2016, 2015, 2017) + extra (2014, 2018)."""
    L16, L1517, L1418 = layers
    m15 = L1517.season_ids == 1
    m17 = L1517.season_ids == 3
    m14 = L1418.season_ids == 0
    m18 = L1418.season_ids == 4
    stage1 = [
        L16,
        SeasonLayer("2015", L1517.mjd[m15], L1517.psi[m15], L1517.phi[m15], L1517.origin_e, L1517.origin_n, L1517.pix, L1517.season_ids[m15]),
        SeasonLayer("2017", L1517.mjd[m17], L1517.psi[m17], L1517.phi[m17], L1517.origin_e, L1517.origin_n, L1517.pix, L1517.season_ids[m17]),
    ]
    extra = [
        SeasonLayer("2014", L1418.mjd[m14], L1418.psi[m14], L1418.phi[m14], L1418.origin_e, L1418.origin_n, L1418.pix, L1418.season_ids[m14]),
        SeasonLayer("2018", L1418.mjd[m18], L1418.psi[m18], L1418.phi[m18], L1418.origin_e, L1418.origin_n, L1418.pix, L1418.season_ids[m18]),
    ]
    return stage1, extra


def _shuffle_single_layer(layer: SeasonLayer, perm: list[int]) -> SeasonLayer:
    return SeasonLayer(
        name=layer.name,
        mjd=layer.mjd,
        psi=layer.psi[perm],
        phi=layer.phi[perm],
        origin_e=layer.origin_e,
        origin_n=layer.origin_n,
        pix=layer.pix,
        season_ids=layer.season_ids,
    )


def run_bench(tile_key: str = "e1_kbo", force: bool = False) -> dict:
    """Benchmark 3-season Stage 1 -> 2014 -> 2018 cascade on e1_kbo."""
    t5.use(tile_key)
    _guard_not_e2(t5.T.field, t5.RA, t5.DEC)
    if len(t5.LAYERS) != 3:
        raise SystemExit(f"bench requires a 5-season tile with 3 map layers; got {t5.LAYERS}")

    bench_dir = t5.ROOT / "runs" / "cascade_3_to_5"
    s1_dir = bench_dir / "stage1"
    s1_dir.mkdir(parents=True, exist_ok=True)

    clean5 = t5.load_layers(0)
    clean_s1, clean_extra = _split_e1_seasons(clean5)
    shuf_perms = t5.layer_perms(clean5)

    def run_or_load_s1(part: str, layers3: list[SeasonLayer], anti: bool = False) -> tuple[list[dict], float]:
        p = s1_dir / f"{part}.json"
        if p.is_file() and not force:
            d = json.loads(p.read_text())
            return d["candidates"], float(d["seconds"])
        t0 = time.perf_counter()
        cands = search_5season_v13(
            layers3,
            anti_parallax=anti,
            tile_ra=t5.RA,
            tile_dec=t5.DEC,
            ref_mjd=t5.REF,
            box_e=(-300.0, 300.0),
            box_n=(-300.0, 300.0),
            max_seeds=t5.SEEDS_PER_ARCMIN2 * 100,
            d_min=180.0,
            device="gpu",
        )
        sec = time.perf_counter() - t0
        p.write_text(json.dumps(dict(seconds=round(sec, 2), candidates=cands)))
        print(f"stage1 {part}: {len(cands)} peaks, best {max((c['score'] for c in cands), default=0):.2f}, {sec:.1f} s", flush=True)
        return cands, sec

    t_s1_start = time.perf_counter()
    s1_clean, sec_clean = run_or_load_s1("clean", clean_s1)
    s1_anti, _ = run_or_load_s1("anti", clean_s1, anti=True)
    s1_shuf = []
    for i, perms in enumerate(shuf_perms):
        p = s1_dir / f"shuffle_{i}.json"
        if p.is_file() and not force:
            sc = json.loads(p.read_text())["candidates"]
        else:
            shuf5 = [_shuffle_single_layer(L, perm) for L, perm in zip(clean5, perms)]
            ls, _ = _split_e1_seasons(shuf5)
            sc, _ = run_or_load_s1(f"shuffle_{i}", ls)
            del shuf5, ls
        s1_shuf.append(sc)
    s1_fakes = {}
    for seed in t5.SEEDS:
        p = s1_dir / f"fakes_{seed}.json"
        if p.is_file() and not force:
            fc = json.loads(p.read_text())["candidates"]
        else:
            f5 = t5.load_layers(seed)
            fs1, _ = _split_e1_seasons(f5)
            fc, _ = run_or_load_s1(f"fakes_{seed}", fs1)
            del f5, fs1
        s1_fakes[seed] = fc
    s1_wall = time.perf_counter() - t_s1_start

    covered = json.loads((t5.ROOT / "runs" / "v10_baseline" / "covered.json").read_text())
    ctrl_area = (1 + t5.SHUFFLES) * covered * BOX_AREA_DEG2
    s1_ctrl_scores = [c["score"] for c in s1_anti] + [c["score"] for sc in s1_shuf for c in sc]
    mjd_s1 = np.concatenate([L.mjd for L in clean_s1])
    rows = t5.fake_rows()
    cfg = CascadeConfig()

    # Baseline 3-season operating points
    thr3_5, far3_5, n3_5 = far_threshold(s1_ctrl_scores, ctrl_area, 5.0)
    thr3_0, far3_0, n3_0 = far_threshold(s1_ctrl_scores, ctrl_area, 0.0)
    for f in rows:
        f["best_score"] = max(
            (c["score"] for c in s1_fakes[f["seed"]] if np.hypot(c["e0"] - f["e0"], c["n0"] - f["n0"]) < t5.MATCH_ARCSEC),
            default=None,
        )
    s1_op5 = _summarize_pooled_op(rows, thr3_5, far3_5, n3_5, sum(c["score"] > thr3_5 for c in s1_clean))
    s1_op0 = _summarize_pooled_op(rows, thr3_0, far3_0, n3_0, sum(c["score"] > thr3_0 for c in s1_clean))

    # Cascade at Stage-1 FAR = 10, 30, 100, 300 FP/deg^2
    cascade_ops = {}
    for s1_far in (10.0, 30.0, 100.0, 300.0):
        thr_s1, _, _ = far_threshold(s1_ctrl_scores, ctrl_area, s1_far)
        t_cas_start = time.perf_counter()

        def run_part(cands_raw: list[dict], s1_ls: list[SeasonLayer], ex_ls: list[SeasonLayer], anti: bool = False) -> list[dict]:
            sub = [c for c in cands_raw if c["score"] > thr_s1]
            merged = merge_candidates(sub, mjd_s1, t5.RA, t5.DEC, t5.REF, anti_parallax=anti)
            return run_cascade_on_layers(merged, s1_ls, ex_ls, t5.RA, t5.DEC, t5.REF, cfg=cfg, anti_parallax=anti)

        c_clean = run_part(s1_clean, clean_s1, clean_extra)
        c_anti = run_part(s1_anti, clean_s1, clean_extra, anti=True)
        c_shuf = []
        for i, perms in enumerate(shuf_perms):
            shuf5 = [_shuffle_single_layer(L, p) for L, p in zip(clean5, perms)]
            ls, ex = _split_e1_seasons(shuf5)
            c_shuf.extend(run_part(s1_shuf[i], ls, ex))
            del shuf5, ls, ex

        c_fakes = {}
        for seed in t5.SEEDS:
            f5 = t5.load_layers(seed)
            fs1, fex = _split_e1_seasons(f5)
            c_fakes[seed] = run_part(s1_fakes[seed], fs1, fex)
            del f5, fs1, fex
        cas_wall = time.perf_counter() - t_cas_start

        all_ctrl = c_anti + c_shuf
        n_s1_ctrl = len(all_ctrl)
        killed_s2 = sum(1 for c in all_ctrl if c["stopped_at"] == "2014")
        killed_s3 = sum(1 for c in all_ctrl if c["stopped_at"] == "2018")
        surv_conf = [c for c in all_ctrl if c["final_status"] == "confirmed"]
        surv_prob = [c for c in all_ctrl if c["final_status"] in ("confirmed", "probable")]

        # Evaluate fake recovery for confirmed and probable+confirmed
        def eval_status(allowed: tuple[str, ...]) -> dict:
            hits = []
            for f in rows:
                ok = any(
                    c["final_status"] in allowed and np.hypot(c["e0"] - f["e0"], c["n0"] - f["n0"]) < t5.MATCH_ARCSEC
                    for c in c_fakes[f["seed"]]
                )
                hits.append(1.0 if ok else 0.0)
            mags = np.array([f["mag_r"] for f in rows])
            hits_arr = np.array(hits)
            m50 = fit_m50(mags, hits_arr)
            by_mag = {}
            for lo, hi in [(23.0, 23.5), (23.5, 24.0), (24.0, 24.5), (24.5, 25.0), (25.0, 25.5), (25.5, 26.01)]:
                m = (mags >= lo) & (mags < hi)
                if np.any(m):
                    by_mag[f"{lo:.1f}-{min(hi, 26.0):.1f}"] = dict(hits=int(hits_arr[m].sum()), total=int(m.sum()))
            return dict(
                hits=int(hits_arr.sum()),
                total=len(rows),
                m50=None if m50 is None else round(float(m50), 3),
                by_mag=by_mag,
            )

        cascade_ops[f"far_{int(s1_far)}"] = dict(
            stage1_threshold=round(thr_s1, 4),
            cascade_wall_sec=round(cas_wall, 2),
            ctrl_funnel=dict(
                stage1_merged=n_s1_ctrl,
                killed_stage2_2014=killed_s2,
                killed_stage2_pct=round(100.0 * killed_s2 / max(n_s1_ctrl, 1), 1),
                killed_stage3_2018=killed_s3,
                confirmed=len(surv_conf),
                confirmed_far_deg2=round(len(surv_conf) / ctrl_area, 3),
                probable_or_confirmed=len(surv_prob),
                probable_far_deg2=round(len(surv_prob) / ctrl_area, 3),
            ),
            clean=dict(
                stage1_merged=len(c_clean),
                confirmed=sum(1 for c in c_clean if c["final_status"] == "confirmed"),
                probable_or_confirmed=sum(1 for c in c_clean if c["final_status"] in ("confirmed", "probable")),
            ),
            fakes_confirmed=eval_status(("confirmed",)),
            fakes_probable_or_confirmed=eval_status(("confirmed", "probable")),
        )

    rep = dict(
        tile=f"{t5.T.field}/{t5.TILE}",
        ctrl_area_deg2=round(ctrl_area, 3),
        stage1_clean_sec=round(sec_clean, 2),
        stage1_wall_sec=round(s1_wall, 2),
        stage1_3season_zero_ctrl=dict(threshold=s1_op0["threshold"], hits=s1_op0["overall"]["hits"], m50=s1_op0["m50"], clean=s1_op0["clean_above"]),
        stage1_3season_far5=dict(threshold=s1_op5["threshold"], hits=s1_op5["overall"]["hits"], m50=s1_op5["m50"], clean=s1_op5["clean_above"]),
        cascade=cascade_ops,
    )
    (bench_dir / "report.json").write_text(json.dumps(rep, indent=1))

    print(f"\n=== CASCADE BENCHMARK ({rep['tile']}, ctrl_area={rep['ctrl_area_deg2']} deg2) ===")
    print(f"3-season Stage 1 (zero_ctrl): thr={s1_op0['threshold']:.3f} hits={s1_op0['overall']['hits']}/600 m50={s1_op0['m50']} clean={s1_op0['clean_above']}")
    print(f"3-season Stage 1 (far_5):     thr={s1_op5['threshold']:.3f} hits={s1_op5['overall']['hits']}/600 m50={s1_op5['m50']} clean={s1_op5['clean_above']}")
    for k, v in cascade_ops.items():
        cf_d = v["ctrl_funnel"]
        fc_d = v["fakes_confirmed"]
        fp_d = v["fakes_probable_or_confirmed"]
        print(
            f"Cascade {k:7s} (thr={v['stage1_threshold']:.2f}, {v['cascade_wall_sec']:.1f}s): "
            f"ctrl {cf_d['stage1_merged']} -> killed@S2 {cf_d['killed_stage2_2014']} ({cf_d['killed_stage2_pct']}%) "
            f"-> conf={cf_d['confirmed']} ({cf_d['confirmed_far_deg2']} FP/deg2), prob+conf={cf_d['probable_or_confirmed']} "
            f"| clean={v['clean']['confirmed']}/{v['clean']['probable_or_confirmed']} "
            f"| fakes conf={fc_d['hits']}/600 (m50={fc_d['m50']}), prob+conf={fp_d['hits']}/600 (m50={fp_d['m50']})"
        )
    return rep


# ---------------------------------------------------------------------------
# Real-sky archive cutout cascade: plan / step / report
# ---------------------------------------------------------------------------

def _archive_table(field: str) -> list[dict]:
    from astropy.time import Time

    _guard_not_e2(field)
    path = ARCHIVE_DIR / f"{field}_images.json"
    if not path.is_file():
        raise FileNotFoundError(f"missing archive index {path}")
    best: dict[str, dict] = {}
    for r in json.loads(path.read_text()):
        if r.get("ra_center") is None or not r.get("dateobs_center") or not r.get("ifilter"):
            continue
        if field == "e1" and np.hypot((r["ra_center"] - E2_RA) * 0.72, r["dec_center"] - E2_DEC) < 0.4:
            continue
        key = "_".join(Path(r["archive_filename"]).name.split("_")[:3])
        if key not in best or r["archive_filename"] > best[key]["archive_filename"]:
            best[key] = r
    rows = list(best.values())
    mjds = Time([r["dateobs_center"].rstrip("Z") for r in rows]).mjd
    return [dict(r, key="_".join(Path(r["archive_filename"]).name.split("_")[:3]), mjd=float(m)) for r, m in zip(rows, mjds)]


def _season_from_dateobs(dateobs: str) -> int:
    year = int(dateobs[:4])
    month = int(dateobs[5:7])
    return year - (1 if month < 6 else 0)


def _season_priority(season: int) -> tuple[int, int]:
    """Order seasons: 2016 (unused) -> 2015/2017 -> 2014/2018 -> 2013/2019 -> ..."""
    return (abs(season - 2016), -season)


def plan_cascade(
    candidates_path: Path = MULTISEASON_DIR / "report.json",
    work_dir: Path = DEFAULT_WORK,
) -> dict:
    """Plan next unused season per candidate from local archive indices (zero network calls)."""
    from decam_multi_season.unused_images import layout

    cands_in = json.loads(candidates_path.read_text())
    tiles = {(r["field"], r["tile"]): r for r in json.loads((MULTISEASON_DIR / "tiles.json").read_text())}
    work_dir.mkdir(parents=True, exist_ok=True)
    state_path = work_dir / "cascade_state.json"
    existing = json.loads(state_path.read_text()) if state_path.is_file() else {}
    prev_by_id = {r["id"]: r for r in existing.get("candidates", [])}

    ccd_layout = layout()
    fields_needed = sorted({c["field"] for c in cands_in})
    for f in fields_needed:
        _guard_not_e2(f)
    tab = {}
    for f in fields_needed:
        try:
            tab[f] = _archive_table(f)
        except FileNotFoundError:
            tab[f] = None

    # Collect already-searched exposure keys per (field, tile)
    used_cache: dict[tuple[str, str], set[str]] = {}
    for c in cands_in:
        ft = (c["field"], c["tile"])
        if ft not in used_cache:
            t5.BENCH = MULTISEASON_DIR
            row = tiles[ft]
            others = ((t5.TILES["x2_d180"].others[0],) if c["field"] == "x2" else ())
            # Read used exposure keys from tile raw plans if present
            used: set[str] = set()
            p2016 = DATA_DIR / ("common/field_runs/e1/tiles" if c["field"] == "e1" else f"decam_single_season/overnight/{c['field']}/field/tiles") / c["tile"] / "raw" / "plan.json"
            if p2016.is_file():
                used |= {p[0] for p in json.loads(p2016.read_text())}
            used_cache[ft] = used

    planned_rows = []
    total_chips = 0
    total_bytes = 0
    for idx, raw_c in enumerate(cands_in, 1):
        cid = f"{raw_c['field']}_{raw_c['tile']}_{idx}"
        row = tiles[(raw_c["field"], raw_c["tile"])]
        _guard_not_e2(row["field"], row["ra"], row["dec"])

        if cid in prev_by_id:
            entry = prev_by_id[cid]
        else:
            entry = dict(raw_c, id=cid, tile_ra=row["ra"], tile_dec=row["dec"], final_status="pending", cascade_stages=[])

        if entry["final_status"] in ("rejected", "confirmed") or tab.get(raw_c["field"]) is None:
            entry["next_season"] = None
            if tab.get(raw_c["field"]) is None and entry["final_status"] == "pending":
                entry["final_status"] = "open"
            planned_rows.append(entry)
            continue

        done_seasons = {st["season"] for st in entry.get("cascade_stages", []) if "season" in st}
        used = used_cache[(raw_c["field"], raw_c["tile"])]
        rows_f = [r for r in tab[raw_c["field"]] if r["ifilter"][0] in "riz"]
        pos = track_offsets(entry, np.array([r["mjd"] for r in rows_f]), row["ra"], row["dec"], t5.REF)
        ras = row["ra"] + pos[:, 0] / 3600.0 / math.cos(math.radians(row["dec"]))
        decs = row["dec"] + pos[:, 1] / 3600.0

        by_season: dict[int, list[dict]] = defaultdict(list)
        for r, a, d in zip(rows_f, ras, decs):
            if r["key"] in used:
                continue
            de = (a - r["ra_center"]) * math.cos(math.radians(d)) * 3600.0
            dn = (d - r["dec_center"]) * 3600.0
            if any(abs(de - x) < 520.0 and abs(dn - y) < 250.0 for x, y in ccd_layout.values()):
                by_season[_season_from_dateobs(r["dateobs_center"])].append(r)

        eligible = [
            (s, lst)
            for s, lst in by_season.items()
            if s not in done_seasons and len({int(r["mjd"] - 0.625) for r in lst}) >= 5
        ]
        if eligible:
            next_s, next_lst = min(eligible, key=lambda kv: _season_priority(kv[0]))
            n_nights = len({int(r["mjd"] - 0.625) for r in next_lst})
            est_chips = min(len(next_lst), 48)
            est_bytes = est_chips * 5_500_000
            total_chips += est_chips
            total_bytes += est_bytes
            entry["next_season"] = dict(season=next_s, exposures=len(next_lst), nights=n_nights, est_chips=est_chips)
        else:
            entry["next_season"] = None
            if entry["final_status"] == "pending":
                entry["final_status"] = "open"
        planned_rows.append(entry)

    state = dict(
        config=asdict(CascadeConfig()),
        candidates_source=str(candidates_path),
        candidates=planned_rows,
    )
    tmp = state_path.with_suffix(".part")
    tmp.write_text(json.dumps(state, indent=1))
    tmp.replace(state_path)

    active = [r for r in planned_rows if r.get("next_season")]
    print(f"=== CASCADE PLAN ({len(planned_rows)} total, {len(active)} active for next step) ===")
    for r in active[:20]:
        ns = r["next_season"]
        print(f"  {r['id']:18s} status={r['final_status']:8s} -> next={ns['season']} ({ns['exposures']} exps, {ns['nights']} nights, ~{ns['est_chips']} chips)")
    if len(active) > 20:
        print(f"  ... ({len(active) - 20} more)")
    print(f"Estimated next step: ~{total_chips} chips (~{total_bytes / 1e9:.2f} GB) across {len(active)} active candidates")
    return state


def _season_date_bounds(season: int) -> tuple[str, str]:
    return f"{season}-08-01", f"{season + 1}-02-28"


def _fetch_masks(field: str, season: int, work_dir: Path, allow_network: bool) -> dict[str, dict]:
    """Load or fetch DES dqmask catalog for `field` and `season`."""
    _guard_not_e2(field)
    for cand_path in (ARCHIVE_DIR / f"{field}_masks_{season}.json", work_dir / "archive" / f"{field}_masks_{season}.json"):
        if cand_path.is_file():
            rows = json.loads(cand_path.read_text())
            return {Path(r["archive_filename"]).name.replace("_ood_", "_ooi_"): r for r in rows}

    if not allow_network:
        raise SystemExit(f"missing {field}_masks_{season}.json locally and --fetch was not passed")

    import requests
    import validation_data as vd

    tab = _archive_table(field)
    ra = float(np.median([r["ra_center"] for r in tab]))
    dec = float(np.median([r["dec_center"] for r in tab]))
    _guard_not_e2(field, ra, dec)
    cal_lo, cal_hi = _season_date_bounds(season)
    body = dict(
        outfields=["md5sum", "archive_filename", "ifilter", "exposure", "dateobs_center", "ra_center", "dec_center", "filesize"],
        search=[
            ["instrument", "decam"],
            ["proc_type", "instcal"],
            ["prod_type", "dqmask"],
            ["ra_center", ra - 0.08, ra + 0.08],
            ["dec_center", dec - 0.06, dec + 0.06],
            ["caldat", cal_lo, cal_hi],
            ["exposure", 89, 1000],
        ],
    )
    rows = None
    for attempt in range(6):
        try:
            resp = requests.post(f"{vd.API}/adv_search/find/?limit=4000", json=body, timeout=120)
            resp.raise_for_status()
            rows = resp.json()[1:]
            break
        except requests.RequestException as exc:
            print(f"[fetch_masks] retry {attempt + 1}: {exc!r}", flush=True)
            time.sleep(10)
    if rows is None:
        raise RuntimeError(f"failed to fetch mask list for {field} {season}")
    out_p = work_dir / "archive" / f"{field}_masks_{season}.json"
    out_p.parent.mkdir(parents=True, exist_ok=True)
    out_p.write_text(json.dumps(rows))
    return {Path(r["archive_filename"]).name.replace("_ood_", "_ooi_"): r for r in rows}


def _ensure_season_exposures(
    field: str,
    season: int,
    raw_root: Path,
    work_dir: Path,
    used_keys: set[str],
    allow_network: bool,
    max_fwhm: float = 1.6,
) -> list[list]:
    """Load or fetch exposure metadata + seeing headers for `field` and `season`."""
    _guard_not_e2(field)
    candidates = []
    if season == 2016:
        candidates.append(MULTISEASON_DIR / "fresh" / f"{field}_exposures.json")
    candidates.append(work_dir / "archive" / f"{field}_{season}_exposures.json")

    got = None
    for p in candidates:
        if p.is_file():
            got = json.loads(p.read_text())
            break

    if got is None:
        if not allow_network:
            raise SystemExit(f"missing exposure headers for {field} {season} and --fetch was not passed")
        import validation_data as vd
        from archive_pool import ArchivePool

        raw_root.mkdir(parents=True, exist_ok=True)
        vd.RAW = raw_root
        vd.TARGET_FWHM = 99.0
        mk = _fetch_masks(field, season, work_dir, allow_network=True)
        tab = _archive_table(field)
        ra = float(np.median([r["ra_center"] for r in tab]))
        dec = float(np.median([r["dec_center"] for r in tab]))
        rows = [
            (
                r["key"],
                {k: r[k] for k in ("md5sum", "archive_filename", "ifilter", "exposure", "dateobs_center", "ra_center", "dec_center", "filesize")},
                mk[Path(r["archive_filename"]).name],
            )
            for r in tab
            if _season_from_dateobs(r["dateobs_center"]) == season
            and r.get("proposal") == "2012B-0001"
            and r["ifilter"][0] in "riz"
            and Path(r["archive_filename"]).name in mk
            and np.hypot((r["ra_center"] - ra) * math.cos(math.radians(dec)), r["dec_center"] - dec) < 0.1
        ]
        with ArchivePool(per_host=2) as pool:
            def get_hdr(entry):
                ip, session = pool.acquire()
                ok = False
                try:
                    res = vd.header(entry, session=session)
                    ok = True
                    return res
                except Exception as exc:
                    print(f"[headers] {entry[0]}: {exc!r}", flush=True)
                finally:
                    pool.release(ip, ok=ok)

            with cf.ThreadPoolExecutor(min(6, max(1, pool.capacity))) as ex:
                got = [list(r) for r in ex.map(get_hdr, rows) if r]
        for r in got:
            h = json.loads((raw_root / f"{r[0]}_hdr.json").read_text())
            r[1]["seeing"] = float(np.median([x["FWHM"] for x in h[1:] if x.get("FWHM")]) * 0.263)
        out_p = work_dir / "archive" / f"{field}_{season}_exposures.json"
        out_p.parent.mkdir(parents=True, exist_ok=True)
        out_p.write_text(json.dumps(got))

    out = []
    for r in got:
        im = r[1]
        if r[0] in used_keys or im.get("seeing", 99.0) > max_fwhm:
            continue
        if field == "e1" and np.hypot((im["ra_center"] - E2_RA) * 0.72, im["dec_center"] - E2_DEC) < 0.4:
            continue
        out.append(r)
    return out


def _select_candidate_exposures(
    cand: dict,
    rows: list[list],
    raw_dirs: list[Path],
    ref_mjd: float,
    per_band: int = 24,
    max_exps: int = 48,
) -> list[list]:
    """Select sharp unused exposures covering `cand`'s track + surrounding empty sky."""
    from known_query import ccd_wcs

    if not rows:
        return []
    mjds = np.array([r[1]["mjd_obs"] for r in rows], dtype=float)
    pos = track_offsets(cand, mjds, cand["tile_ra"], cand["tile_dec"], ref_mjd)
    ras, decs = s2_common.tangent_sky(cand["tile_ra"], cand["tile_dec"], pos[:, 0], pos[:, 1])

    selected = []
    for r, ra, dec in zip(rows, ras, decs):
        key = r[0]
        hp = next((d / f"{key}_hdr.json" for d in raw_dirs if (d / f"{key}_hdr.json").is_file()), None)
        if hp is None:
            continue
        hdrs = json.loads(hp.read_text())[1:]
        want = []
        on = False
        for i, h in enumerate(hdrs, 1):
            ext = h.get("EXTNAME")
            if not ext or ext in ("N30", "S30", "S7") or not h.get("NAXIS1"):
                continue
            w, nx, ny = ccd_wcs(h)
            x, y = (float(v[0]) for v in w.all_world2pix([float(ra)], [float(dec)], 0, quiet=True))
            if -230 < x < nx + 230 and -230 < y < ny + 230:
                want.append([i, ext])
                on |= 20 < x < nx - 20 and 20 < y < ny - 20
        if on:
            same_season = abs(r[1]["mjd_obs"] - ref_mjd) < 120.0
            sort_key = (abs(r[1]["mjd_obs"] - ref_mjd) > 75.0, r[1]["seeing"]) if same_season else (False, r[1]["seeing"])
            selected.append((sort_key, [key, r[1], r[2], want]))

    picked, per = [], {}
    for _, entry in sorted(selected, key=lambda x: x[0]):
        b = entry[1]["ifilter"][0]
        per[b] = per.get(b, 0) + 1
        if per[b] <= per_band:
            picked.append(entry)
        if len(picked) >= max_exps:
            break
    return picked


def _link_or_fetch_chips(
    plans_by_cand: dict[str, list],
    raw_root: Path,
    work_dir: Path,
    max_chips: int,
    reuse_dirs: list[Path],
    allow_network: bool,
) -> tuple[dict[str, list], int]:
    """Reuse local chips via symlinks, enforce `max_chips`, and optionally download missing chips."""
    raw_root.mkdir(parents=True, exist_ok=True)
    for exps in plans_by_cand.values():
        for key, _, _, want in exps:
            for _, ext in want:
                for kind in ("img", "dqm"):
                    dst = raw_root / f"{key}_{ext}_{kind}.fits"
                    if dst.exists():
                        continue
                    for rdir in reuse_dirs:
                        src = rdir / dst.name
                        if src.exists():
                            dst.symlink_to(src.resolve())
                            break

    def missing_for(plans: dict[str, list]) -> list[tuple[str, str]]:
        need = set()
        for exps in plans.values():
            for key, _, _, want in exps:
                for _, ext in want:
                    if not (raw_root / f"{key}_{ext}_img.fits").exists() or not (raw_root / f"{key}_{ext}_dqm.fits").exists():
                        need.add((key, ext))
        return sorted(need)

    trimmed = dict(plans_by_cand)
    missing = missing_for(trimmed)
    if len(missing) > max_chips:
        max_len = max((len(v) for v in trimmed.values()), default=0)
        for k in range(max_len, 4, -1):
            cand_trimmed = {cid: v[:k] for cid, v in plans_by_cand.items()}
            if len(missing_for(cand_trimmed)) <= max_chips:
                trimmed = cand_trimmed
                break
        missing = missing_for(trimmed)

    if missing:
        if not allow_network:
            raise SystemExit(
                f"{len(missing)} cutout chips are missing locally and --fetch was not passed "
                f"(cap={max_chips}). Re-run with --fetch to download them."
            )
        from decam_multi_season.fields import check_disk_reserve
        import cross_archive as ca

        check_disk_reserve(24_000_000_000)
        union = {}
        for exps in trimmed.values():
            for key, im, mk, want in exps:
                union.setdefault(key, [key, im, mk, set()])[3].update(map(tuple, want))
        fetch_plan = [[k, im, mk, sorted(map(list, w))] for k, im, mk, w in union.values()]
        ca.RAW = raw_root
        ca.ROOT = work_dir
        ca.WORKERS = 8
        ca.PER_HOST = 3
        for attempt in range(6):
            try:
                ca.fetch(fetch_plan)
                break
            except Exception as exc:
                print(f"[fetch] attempt {attempt + 1}: {exc!r}", flush=True)
                time.sleep(30)
    return trimmed, len(missing)


def _build_cutout_map(
    cand: dict,
    season: int,
    rows: list[list],
    raw_root: Path,
    work_dir: Path,
    ref_mjd: float,
) -> SeasonLayer:
    """Build (or load cached) nightly cutout map for one candidate/season via v16_process.py."""
    from decam_multi_season import prepare
    from decam_multi_season.fields import FieldConfig, check_disk_reserve

    _guard_not_e2(cand["field"], cand["tile_ra"], cand["tile_dec"])
    folder = work_dir / f"maps_{cand['id']}_{season}" / "clean"
    raw = folder / "raw"
    raw.mkdir(parents=True, exist_ok=True)

    # Strictly cap each band at <= 32 exposures (v16_process DEPTH = 32)
    per: dict[str, int] = {}
    capped_rows = []
    for r in rows:
        b = r[1]["ifilter"][0]
        per[b] = per.get(b, 0) + 1
        if per[b] <= 32:
            capped_rows.append(r)

    mjds = np.array([r[1]["mjd_obs"] for r in capped_rows], dtype=float)
    at = track_offsets(cand, mjds, cand["tile_ra"], cand["tile_dec"], ref_mjd)
    lo, hi = at.min(0) - 200.0, at.max(0) + 200.0
    origin = tuple(int(v) for v in np.round((lo + hi) / 2.0))
    extent = tuple(int(v) for v in np.ceil((hi - lo) / 2.0) + 1)

    plan_out = []
    for key, im, mk, want in capped_rows:
        keep = []
        for idx, ext in want:
            files = [raw_root / f"{key}_{ext}_{kind}.fits" for kind in ("img", "dqm")]
            if all(f.exists() for f in files):
                for f in files:
                    dst = raw / f.name
                    if not dst.exists():
                        dst.symlink_to(f.resolve())
                keep.append([idx, ext])
        if keep:
            plan_out.append([key, im, mk, keep])
    (raw / "plan.json").write_text(json.dumps(sorted(plan_out, key=lambda r: r[0])))

    npz_path = folder / "seed_0" / "nightly.npz"
    if not npz_path.is_file():
        check_disk_reserve(24_000_000_000)
        folder.mkdir(parents=True, exist_ok=True)
        (folder / "truth.json").write_text(json.dumps(dict(meta=dict(seed=0), fakes=[])))
        cfg_f = FieldConfig(cand["field"], cand["tile_ra"], cand["tile_dec"], float(mjds.min()) - 1.0, float(mjds.max()) + 1.0, raw)
        code = prepare._stage_code(folder, cfg_f, folder / "truth.json", keep_dq7=False, d_min=180.0)
        with (code / "fields.py").open("a") as fh:
            fh.write(f"MAP_ORIGIN = {origin!r}\nMAP_EXTENT = {extent!r}\n")
        prepare.V10_PROCESS = REPO_ROOT / "scripts" / "common" / "v16_process.py"
        os.environ["V10_DEVICE"] = "metal"
        prepare._run_process(code, ["--seed", "0", "--fakes", "0"], folder / "process.log", keep_dq7=False)
        if not npz_path.is_file():
            raise RuntimeError(f"cutout map build failed; see {folder / 'process.log'}")

    with np.load(npz_path) as z:
        mjd_z = z["mjd"].copy()
        psi_z = z["psi"].copy()
        phi_z = z["phi"].copy()
        pix = float(z["pix"])
    return SeasonLayer(
        name=f"season_{season}",
        mjd=mjd_z,
        psi=psi_z,
        phi=phi_z,
        origin_e=float(origin[0]),
        origin_n=float(origin[1]),
        pix=pix,
        season_ids=_season_id_from_mjd(mjd_z),
    )


def _save_stage_cutout_png(cand: dict, layer: SeasonLayer, st: dict, png_path: Path, ref_mjd: float) -> None:
    """Save a compact stacked + per-night diagnostic cutout PNG for surviving candidates."""
    from PIL import Image, ImageDraw

    base = track_offsets(cand, layer.mjd, cand["tile_ra"], cand["tile_dec"], ref_mjd)
    mean_mjd = float(np.mean(layer.mjd))
    dt_60 = (layer.mjd - mean_mjd) / 60.0
    sh = st["shift"]
    es = base[:, 0] + sh[0] + sh[2] * dt_60
    ns = base[:, 1] + sh[1] + sh[3] * dt_60
    xs, ys = _en_to_xy(layer, es, ns)

    rad = int(round(12.0 / layer.pix))
    dy, dx = np.mgrid[-rad : rad + 1, -rad : rad + 1]
    sp = np.zeros_like(dy, dtype=np.float64)
    sf = np.zeros_like(dy, dtype=np.float64)
    tiles_rgb = []
    for k in range(len(layer.mjd)):
        at = [ys[k] + dy, xs[k] + dx]
        a = map_coordinates(layer.psi[k], at, order=1, cval=0.0)
        b = map_coordinates(layer.phi[k], at, order=1, cval=0.0)
        ok = np.isfinite(a) & np.isfinite(b) & (b > 0.0)
        sp += np.where(ok, a, 0.0)
        sf += np.where(ok, b, 0.0)
        snr = np.where(ok, a / np.sqrt(np.maximum(b, 1e-30)), 0.0)
        rgb = np.repeat(np.clip(110 + 30 * snr, 0, 255).astype("uint8")[:, :, None], 3, axis=2)
        rgb[~ok] = [29, 62, 97]
        tiles_rgb.append((f"{st['layer']} n{k + 1}", rgb))
    stack_snr = np.where(sf > 0, sp / np.sqrt(np.maximum(sf, 1e-30)), 0.0)
    stack_rgb = np.repeat(np.clip(110 + 30 * stack_snr, 0, 255).astype("uint8")[:, :, None], 3, axis=2)
    tiles_rgb.insert(0, (f"STACK {st['score']:.2f}", stack_rgb))

    w = 120
    cols = min(6, len(tiles_rgb))
    rows_n = (len(tiles_rgb) + cols - 1) // cols
    canvas = Image.new("RGB", (cols * w, rows_n * (w + 16)), "#102139")
    draw = ImageDraw.Draw(canvas)
    for i, (label, rgb) in enumerate(tiles_rgb):
        left, top = (i % cols) * w, (i // cols) * (w + 16)
        canvas.paste(Image.fromarray(rgb).resize((w - 6, w - 6)), (left + 3, top + 2))
        draw.ellipse((left + w / 2 - 10, top + w / 2 - 10, left + w / 2 + 10, top + w / 2 + 10), outline="#ffb450")
        draw.text((left + 6, top + w), label, fill="white")
    png_path.parent.mkdir(parents=True, exist_ok=True)
    canvas.save(png_path)


def step_cascade(
    work_dir: Path = DEFAULT_WORK,
    max_chips: int = 300,
    fetch: bool = False,
    raw_dir: Path | None = None,
    only_ids: set[str] | None = None,
) -> dict:
    """Advance active candidates by one cascade season (requires --fetch for network downloads)."""
    from decam_multi_season.fields import check_disk_reserve

    state_path = work_dir / "cascade_state.json"
    if not state_path.is_file():
        raise SystemExit(f"missing {state_path}; run `plan` first")
    state = json.loads(state_path.read_text())
    cfg = CascadeConfig(**state.get("config", {}))
    active = [
        c for c in state["candidates"]
        if c.get("next_season") and c["final_status"] in ("pending", "probable")
        and (only_ids is None or c["id"] in only_ids)
    ]
    if not active:
        print("No active candidates remaining.")
        return state

    check_disk_reserve(24_000_000_000)
    raw_root = raw_dir or (work_dir / "raw")
    raw_root.mkdir(parents=True, exist_ok=True)
    reuse_dirs = [d for d in (raw_root, MULTISEASON_DIR / "fresh" / "raw") if d.is_dir()]

    # Collect exposure plans per active candidate
    used_cache: dict[tuple[str, str], set[str]] = {}
    season_exps: dict[tuple[str, int], list[list]] = {}
    plans_by_cand: dict[str, list] = {}

    for c in active:
        _guard_not_e2(c["field"], c["tile_ra"], c["tile_dec"])
        ft = (c["field"], c["tile"])
        if ft not in used_cache:
            used: set[str] = set()
            p2016 = DATA_DIR / ("common/field_runs/e1/tiles" if c["field"] == "e1" else f"decam_single_season/overnight/{c['field']}/field/tiles") / c["tile"] / "raw" / "plan.json"
            if p2016.is_file():
                used |= {p[0] for p in json.loads(p2016.read_text())}
            used_cache[ft] = used

        season = int(c["next_season"]["season"])
        fs_key = (c["field"], season)
        if fs_key not in season_exps:
            season_exps[fs_key] = _ensure_season_exposures(
                c["field"], season, raw_root, work_dir, used_cache[ft], allow_network=fetch
            )
        rows_s = [r for r in season_exps[fs_key] if r[0] not in used_cache[ft]]
        sel = _select_candidate_exposures(c, rows_s, reuse_dirs, t5.REF)
        if sel:
            plans_by_cand[c["id"]] = sel

    if plans_by_cand:
        plans_by_cand, n_dl = _link_or_fetch_chips(
            plans_by_cand, raw_root, work_dir, max_chips=max_chips, reuse_dirs=reuse_dirs, allow_network=fetch
        )
        print(f"[step] {len(plans_by_cand)} active candidates prepared ({n_dl} chips downloaded)", flush=True)

    for c in active:
        season = int(c["next_season"]["season"])
        rows_c = plans_by_cand.get(c["id"], [])
        if not rows_c:
            c["final_status"] = "open"
            c["next_season"] = None
            continue
        layer = _build_cutout_map(c, season, rows_c, raw_root, work_dir, t5.REF)
        passed_outer = sum(
            1 for st in c.get("cascade_stages", [])
            if st["verdict"] == "pass" and abs((st.get("mean_mjd") or t5.REF) - t5.REF) >= 120.0
        )
        st = evaluate_stage(c, layer, c["tile_ra"], c["tile_dec"], t5.REF, cfg, passed_outer_stages=passed_outer)
        st["season"] = season
        c.setdefault("cascade_stages", []).append(st)
        c["stages_evaluated"] = len(c["cascade_stages"])
        c["passed_stages"] = sum(1 for s in c["cascade_stages"] if s["verdict"] == "pass")

        already_confirmed = c["final_status"] == "confirmed"
        if st["verdict"] == "reject" and not already_confirmed:
            c["final_status"] = "rejected"
            c["stopped_at"] = st["layer"]
            c["next_season"] = None
        elif st["verdict"] == "pass":
            slam_dunk = (
                st["adj_score"] >= cfg.confirm_single_score
                and st["adj_without_best"] >= 4.0
                and (st["p_value"] <= 0.01 or (st["empty_ge"] == 0 and st["empty_paths"] >= 80))
            )
            if c["passed_stages"] >= cfg.confirm_stages or slam_dunk:
                c["final_status"] = "confirmed"
            elif not already_confirmed:
                c["final_status"] = "probable"
            dt_s = float(np.mean(layer.mjd)) - float(t5.REF)
            if abs(dt_s) > 120.0 and (abs(st["shift"][0]) > 0.0 or abs(st["shift"][1]) > 0.0):
                c["ve"] = float(c["ve"]) + st["shift"][0] / dt_s
                c["vn"] = float(c["vn"]) + st["shift"][1] / dt_s
            _save_stage_cutout_png(c, layer, st, work_dir / "cutouts" / f"{c['id']}_s{season}.png", t5.REF)
        print(
            f"  {c['id']:18s} s={season} -> {st['verdict']:12s} ({st['reason']}) "
            f"sc={st['score']:.2f} wo={st['without_best']:.2f} p={st['p_value']:.4f} | status={c['final_status']}",
            flush=True,
        )

        tmp = state_path.with_suffix(".part")
        tmp.write_text(json.dumps(state, indent=1))
        tmp.replace(state_path)

    # Refresh next_season for any remaining probable/pending candidates
    plan_cascade(Path(state["candidates_source"]), work_dir)
    return report_cascade(work_dir)


# ---------------------------------------------------------------------------
# Full 5-season Stage 1 + unused 2016 archive season benchmark (`bench5`)
# ---------------------------------------------------------------------------

def propagate_truth_to_plan(truth_path: Path, plan: list, ref_mjd: float) -> dict:
    """Propagate exact Keplerian orbits and KBO magnitudes from `truth_path` to `plan` exposures."""
    from common.orbits import (
        KBO_BRIGHTER,
        band_mean_mag,
        integrate_keplerian,
        observer_ephemeris,
        sun_posvel,
    )

    truth = json.loads(truth_path.read_text())
    meta = truth["meta"]
    seed = int(meta["seed"])
    color_mode = meta.get("color_mode", "realistic")
    jitter_arcsec = float(meta.get("astrom_jitter_arcsec", 0.04))

    exp_keys = [p[0] for p in plan]
    mjds = np.array([float(p[1]["mjd_obs"]) for p in plan], dtype=float)
    bands = [p[1]["ifilter"][0] for p in plan]
    obs_xyz, sun_xyz = observer_ephemeris(mjds)
    sun_ref, sun_vref = sun_posvel(float(ref_mjd))

    out_fakes = []
    for f in truth["fakes"]:
        r0 = np.asarray(f["r0_au"], dtype=float)
        v0 = np.asarray(f["v0_au_d"], dtype=float)
        ra_tr, dec_tr = integrate_keplerian(r0, v0, float(ref_mjd), mjds, obs_xyz, sun_xyz, sun_ref, sun_vref)
        if jitter_arcsec > 0.0:
            rng = np.random.default_rng(seed + 100000 + int(f["id"]))
            je = rng.normal(0.0, jitter_arcsec, size=len(mjds))
            jn = rng.normal(0.0, jitter_arcsec, size=len(mjds))
            cos_d = np.maximum(np.cos(np.radians(dec_tr)), 1e-6)
            ra_obs = (ra_tr + (je / 3600.0) / cos_d) % 360.0
            dec_obs = np.clip(dec_tr + jn / 3600.0, -90.0, 90.0)
        else:
            ra_obs, dec_obs = ra_tr, dec_tr

        mag_r = float(f["mag_r"])
        c_ri = float(f["color_ri"])
        c_iz = float(f["color_iz"])
        rot_amp = float(f.get("rot_amp", 0.0))
        rot_per = float(f.get("rot_period_hr", 12.0))
        rot_ph = float(f.get("rot_phase", 0.0))

        exps = {}
        for k, t_mjd, band, ra_e, dec_e in zip(exp_keys, mjds, bands, ra_obs, dec_obs):
            m_mean = band_mean_mag(mag_r, c_ri, c_iz, band)
            if color_mode == "kbo":
                m_mean -= KBO_BRIGHTER
            if rot_amp > 0.0:
                phase = 2.0 * math.pi * (float(t_mjd) - float(ref_mjd)) * 24.0 / rot_per + rot_ph
                m_inst = m_mean + 0.5 * rot_amp * math.sin(phase)
            else:
                m_inst = m_mean
            exps[k] = [float(ra_e), float(dec_e), float(m_inst)]

        out_f = dict(f)
        out_f["exposures"] = exps
        out_fakes.append(out_f)

    return dict(meta=meta, fakes=out_fakes)


def run_bench5(tile_key: str = "e1_kbo", n_nights: int = 12, fetch: bool = False, force: bool = False) -> dict:
    """Benchmark full 5-season Stage 1 (`v13_d180`) + unused 2016 archive season cascade."""
    from decam_multi_season import prepare
    from decam_multi_season.fields import FieldConfig, check_disk_reserve

    t5.use(tile_key)
    _guard_not_e2(t5.T.field, t5.RA, t5.DEC)
    s1_dir = t5.ROOT / "runs" / "v13_d180"
    if not (s1_dir / "clean.json").is_file():
        raise SystemExit(f"missing 5-season Stage-1 outputs in {s1_dir}")

    exp_file = MULTISEASON_DIR / "fresh" / f"{t5.T.field}_exposures.json"
    if not exp_file.is_file():
        raise SystemExit(f"missing {exp_file}")
    used_2016 = {p[0] for p in json.loads((t5.raw_dir("2016") / "plan.json").read_text())}
    all_exps = [
        r for r in json.loads(exp_file.read_text())
        if r[0] not in used_2016 and r[1].get("seeing", 99.0) <= 1.6
    ]

    fresh_raw = MULTISEASON_DIR / "fresh" / "raw"
    raw_unused = t5.ROOT / "raw" / "2016_unused"
    raw_unused.mkdir(parents=True, exist_ok=True)

    by_night: dict[int, list[tuple[list, list]]] = defaultdict(list)
    for r in all_exps:
        key = r[0]
        hp = fresh_raw / f"{key}_hdr.json"
        if not hp.is_file():
            continue
        hdrs = json.loads(hp.read_text())[1:]
        want = []
        for i, h in enumerate(hdrs, 1):
            ext = h.get("EXTNAME")
            if not ext or ext in ("N30", "S30", "S7") or not h.get("NAXIS1"):
                continue
            cen_ra, cen_dec = h.get("CENRA1"), h.get("CENDEC1")
            if cen_ra is None or cen_dec is None:
                continue
            e = (cen_ra - t5.RA) * math.cos(math.radians(t5.DEC)) * 3600.0
            n = (cen_dec - t5.DEC) * 3600.0
            if abs(e) < 360.0 + 537.0 and abs(n) < 360.0 + 269.0:
                want.append([i, ext])
        if want:
            nb = int(r[1]["mjd_obs"] - 0.625)
            by_night[nb].append((r, want))

    ranked_nights = sorted(
        by_night.items(),
        key=lambda kv: (-len({x[0][1]["ifilter"][0] for x in kv[1]}), float(np.median([x[0][1]["seeing"] for x in kv[1]]))),
    )
    picked_nights = ranked_nights[:n_nights]

    per_band: dict[str, int] = {}
    plan = []
    for _, items in picked_nights:
        for r, want in sorted(items, key=lambda x: x[0][1]["seeing"]):
            b = r[1]["ifilter"][0]
            if per_band.get(b, 0) >= 32:
                continue
            per_band[b] = per_band.get(b, 0) + 1
            plan.append([r[0], r[1], r[2], want])
    plan.sort(key=lambda p: p[0])
    (raw_unused / "plan.json").write_text(json.dumps(plan))

    missing_union: dict[str, list] = {}
    n_missing_chips = 0
    for key, im, mk, want in plan:
        need = []
        for idx, ext in want:
            ok = True
            for kind in ("img", "dqm"):
                dst = raw_unused / f"{key}_{ext}_{kind}.fits"
                if dst.exists():
                    continue
                src = fresh_raw / dst.name
                if src.exists():
                    dst.symlink_to(src.resolve())
                else:
                    ok = False
            if not ok:
                need.append([idx, ext])
                n_missing_chips += 1
        if need:
            missing_union[key] = [key, im, mk, need]

    print(f"[bench5] {len(picked_nights)} unused 2016 nights, {len(plan)} exps {per_band}, {n_missing_chips} chips to fetch", flush=True)
    if missing_union:
        if not fetch:
            raise SystemExit(f"missing {n_missing_chips} chips for bench5; re-run with --fetch")
        import cross_archive as ca

        check_disk_reserve(24_000_000_000)
        ca.RAW = raw_unused
        ca.ROOT = t5.ROOT
        ca.WORKERS = 8
        ca.PER_HOST = 3
        fetch_plan = list(missing_union.values())
        for attempt in range(6):
            try:
                ca.fetch(fetch_plan)
                break
            except Exception as exc:
                print(f"[bench5 fetch] attempt {attempt + 1}: {exc!r}", flush=True)
                time.sleep(30)

    mjds_u = np.array([float(p[1]["mjd_obs"]) for p in plan], dtype=float)
    lo_u, hi_u = float(mjds_u.min()) - 1.0, float(mjds_u.max()) + 1.0

    def load_or_build_unused(seed: int) -> SeasonLayer:
        folder = t5.ROOT / f"round_{seed}" / "2016_unused"
        name = "nightly.npz" if seed == 0 else f"nightly_fakes{t5.N_FAKES}.npz"
        out = folder / f"seed_{seed}" / name
        if not out.is_file() or force:
            check_disk_reserve(24_000_000_000)
            folder.mkdir(parents=True, exist_ok=True)
            if seed == 0:
                truth = dict(meta=dict(seed=0), fakes=[])
                compat = []
            else:
                truth = propagate_truth_to_plan(t5.ROOT / f"round_{seed}" / "2016" / "truth.json", plan, t5.REF)
                compat = [
                    {k: f[k] for k in ("e0", "n0", "ra0", "dec0", "inv_d", "ve", "vn", "mag")} | {"ra": f["ra0"], "dec": f["dec0"]}
                    for f in truth["fakes"]
                ]
            (folder / "truth.json").write_text(json.dumps(truth))
            (folder / "fakes_input.json").write_text(json.dumps(compat))
            cfg_f = FieldConfig(t5.T.field, t5.RA, t5.DEC, lo_u, hi_u, raw_unused)
            code = prepare._stage_code(folder, cfg_f, folder / "truth.json", keep_dq7=False, d_min=180.0)
            with (code / "fields.py").open("a") as fh:
                fh.write("MAP_ORIGIN = (0, 0)\nMAP_EXTENT = (700, 560)\n")
            prepare.V10_PROCESS = REPO_ROOT / "scripts" / "common" / "v16_process.py"
            os.environ["V10_DEVICE"] = "metal"
            args = ["--seed", str(seed)] + (["--fakes-file", str(folder / "fakes_input.json")] if seed else ["--fakes", "0"])
            sec = prepare._run_process(code, args, folder / "process.log", keep_dq7=False)
            print(f"[bench5] round {seed} 2016_unused: {sec:.1f} s", flush=True)
        with np.load(out) as z:
            mjd_z = z["mjd"].copy()
            return SeasonLayer(
                name="2016_unused",
                mjd=mjd_z,
                psi=z["psi"].copy(),
                phi=z["phi"].copy(),
                origin_e=0.0,
                origin_n=0.0,
                pix=float(z["pix"]),
                season_ids=_season_id_from_mjd(mjd_z),
            )

    unused_clean = load_or_build_unused(0)
    unused_fakes = {seed: load_or_build_unused(seed) for seed in t5.SEEDS}
    unused_perms = make_derangements(unused_clean.mjd, t5.SHUFFLES, seed=t5.SHUFFLE_SEED + 485)

    clean5 = t5.load_layers(0)
    mjd5 = np.concatenate([L.mjd for L in clean5])
    s1_clean = json.loads((s1_dir / "clean.json").read_text())["candidates"]
    s1_anti = json.loads((s1_dir / "anti.json").read_text())["candidates"]
    s1_shuf = [json.loads((s1_dir / f"shuffle_{i}.json").read_text())["candidates"] for i in range(t5.SHUFFLES)]
    s1_fakes = {seed: json.loads((s1_dir / f"fakes_{seed}.json").read_text())["candidates"] for seed in t5.SEEDS}

    covered = json.loads((t5.ROOT / "runs" / "v10_baseline" / "covered.json").read_text())
    ctrl_area = (1 + t5.SHUFFLES) * covered * BOX_AREA_DEG2
    s1_ctrl_scores = [c["score"] for c in s1_anti] + [c["score"] for sc in s1_shuf for c in sc]
    rows = t5.fake_rows()
    cfg = CascadeConfig()

    base_rep = json.loads((t5.ROOT / "report.json").read_text())["detectors"]["v13_d180"]["operating_points"]

    cascade_ops = {}
    for s1_far in (5.0, 10.0, 30.0, 100.0, 300.0):
        thr_s1, _, _ = far_threshold(s1_ctrl_scores, ctrl_area, s1_far)
        t0 = time.perf_counter()

        def run_part(cands_raw: list[dict], s1_ls: list[SeasonLayer], ex_layer: SeasonLayer, anti: bool = False) -> list[dict]:
            sub = [c for c in cands_raw if c["score"] > thr_s1]
            merged = merge_candidates(sub, mjd5, t5.RA, t5.DEC, t5.REF, anti_parallax=anti)
            return run_cascade_on_layers(merged, s1_ls, [ex_layer], t5.RA, t5.DEC, t5.REF, cfg=cfg, anti_parallax=anti)

        c_clean = run_part(s1_clean, clean5, unused_clean)
        c_anti = run_part(s1_anti, clean5, unused_clean, anti=True)
        c_shuf = []
        shuf_perms5 = t5.layer_perms(clean5)
        for i, perms5 in enumerate(shuf_perms5):
            sh5 = [_shuffle_single_layer(L, p) for L, p in zip(clean5, perms5)]
            ex_u = _shuffle_single_layer(unused_clean, unused_perms[i])
            c_shuf.extend(run_part(s1_shuf[i], sh5, ex_u))
            del sh5, ex_u

        c_fakes = {}
        for seed in t5.SEEDS:
            f5 = t5.load_layers(seed)
            c_fakes[seed] = run_part(s1_fakes[seed], f5, unused_fakes[seed])
            del f5
        cas_wall = time.perf_counter() - t0

        all_ctrl = c_anti + c_shuf
        surv_conf = [c for c in all_ctrl if c["final_status"] == "confirmed"]
        surv_prob = [c for c in all_ctrl if c["final_status"] in ("confirmed", "probable")]

        def eval_status(allowed: tuple[str, ...]) -> dict:
            hits = []
            for f in rows:
                ok = any(
                    c["final_status"] in allowed and np.hypot(c["e0"] - f["e0"], c["n0"] - f["n0"]) < t5.MATCH_ARCSEC
                    for c in c_fakes[f["seed"]]
                )
                hits.append(1.0 if ok else 0.0)
            mags = np.array([f["mag_r"] for f in rows])
            hits_arr = np.array(hits)
            m50 = fit_m50(mags, hits_arr)
            by_mag = {}
            for lo, hi in [(23.0, 23.5), (23.5, 24.0), (24.0, 24.5), (24.5, 25.0), (25.0, 25.5), (25.5, 26.01)]:
                m = (mags >= lo) & (mags < hi)
                if np.any(m):
                    by_mag[f"{lo:.1f}-{min(hi, 26.0):.1f}"] = dict(hits=int(hits_arr[m].sum()), total=int(m.sum()))
            return dict(hits=int(hits_arr.sum()), total=len(rows), m50=None if m50 is None else round(float(m50), 3), by_mag=by_mag)

        cascade_ops[f"far_{int(s1_far)}"] = dict(
            stage1_threshold=round(thr_s1, 4),
            cascade_wall_sec=round(cas_wall, 2),
            ctrl_funnel=dict(
                stage1_merged=len(all_ctrl),
                confirmed=len(surv_conf),
                confirmed_far_deg2=round(len(surv_conf) / ctrl_area, 3),
                probable_or_confirmed=len(surv_prob),
                probable_far_deg2=round(len(surv_prob) / ctrl_area, 3),
            ),
            clean=dict(
                stage1_merged=len(c_clean),
                confirmed=sum(1 for c in c_clean if c["final_status"] == "confirmed"),
                probable_or_confirmed=sum(1 for c in c_clean if c["final_status"] in ("confirmed", "probable")),
            ),
            fakes_confirmed=eval_status(("confirmed",)),
            fakes_probable_or_confirmed=eval_status(("confirmed", "probable")),
        )

    out_dir = t5.ROOT / "runs" / "cascade_5_plus_unused"
    out_dir.mkdir(parents=True, exist_ok=True)
    rep = dict(
        tile=f"{t5.T.field}/{t5.TILE}",
        unused_nights=len(unused_clean.mjd),
        unused_exposures=len(plan),
        unused_bands=per_band,
        ctrl_area_deg2=round(ctrl_area, 3),
        v13_d180_zero_ctrl=dict(threshold=base_rep["zero_ctrl"]["threshold"], hits=base_rep["zero_ctrl"]["overall"]["hits"], m50=base_rep["zero_ctrl"]["m50"]),
        v13_d180_far5=dict(threshold=base_rep["far_5"]["threshold"], hits=base_rep["far_5"]["overall"]["hits"], m50=base_rep["far_5"]["m50"]),
        cascade=cascade_ops,
    )
    (out_dir / "report.json").write_text(json.dumps(rep, indent=1))

    print(f"\n=== CASCADE 5-SEASON + UNUSED 2016 ({rep['tile']}, {rep['unused_nights']} unused nights, ctrl={rep['ctrl_area_deg2']} deg2) ===")
    print(f"5-season v13_d180 (zero_ctrl): thr={base_rep['zero_ctrl']['threshold']:.3f} hits={base_rep['zero_ctrl']['overall']['hits']}/600 m50={base_rep['zero_ctrl']['m50']}")
    print(f"5-season v13_d180 (far_5):     thr={base_rep['far_5']['threshold']:.3f} hits={base_rep['far_5']['overall']['hits']}/600 m50={base_rep['far_5']['m50']}")
    for k, v in cascade_ops.items():
        cf_d = v["ctrl_funnel"]
        fc_d = v["fakes_confirmed"]
        fp_d = v["fakes_probable_or_confirmed"]
        print(
            f"Cascade {k:7s} (thr={v['stage1_threshold']:.2f}, {v['cascade_wall_sec']:.1f}s): "
            f"ctrl {cf_d['stage1_merged']:3d} -> conf={cf_d['confirmed']} ({cf_d['confirmed_far_deg2']} FP/deg2), "
            f"prob+conf={cf_d['probable_or_confirmed']} ({cf_d['probable_far_deg2']} FP/deg2) "
            f"| clean={v['clean']['confirmed']}/{v['clean']['probable_or_confirmed']} "
            f"| fakes conf={fc_d['hits']}/600 (m50={fc_d['m50']}), prob+conf={fp_d['hits']}/600 (m50={fp_d['m50']})"
        )
    return rep


def report_cascade(work_dir: Path = DEFAULT_WORK) -> dict:
    """Print summary funnel from cascade_state.json."""
    state_path = work_dir / "cascade_state.json"
    if not state_path.is_file():
        raise SystemExit(f"missing {state_path}; run `plan` first")
    state = json.loads(state_path.read_text())
    cands = state["candidates"]
    counts = defaultdict(int)
    stopped = defaultdict(int)
    for c in cands:
        counts[c["final_status"]] += 1
        if c.get("stopped_at"):
            stopped[c["stopped_at"]] += 1
    print(f"=== CASCADE REPORT ({len(cands)} candidates) ===")
    for k in ("pending", "probable", "confirmed", "rejected", "open"):
        if counts[k]:
            print(f"  {k:10s}: {counts[k]}")
    if stopped:
        print("  rejected by stage:", dict(stopped))
    return dict(total=len(cands), counts=dict(counts), stopped=dict(stopped))


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)

    sub.add_parser("verify-fresh", help="verify cascade stage rule offline on existing 9 fresh-image maps")

    p_plan = sub.add_parser("plan", help="plan next unused season per candidate (offline)")
    p_plan.add_argument("--candidates", type=Path, default=MULTISEASON_DIR / "report.json")
    p_plan.add_argument("--work", type=Path, default=DEFAULT_WORK)

    p_step = sub.add_parser("step", help="advance active candidates by one cascade season")
    p_step.add_argument("--work", type=Path, default=DEFAULT_WORK)
    p_step.add_argument("--max-chips", type=int, default=300)
    p_step.add_argument("--fetch", action="store_true", help="allow downloading cutout chips from NOIRLab archive")
    p_step.add_argument("--raw-dir", type=Path, default=None)
    p_step.add_argument("--only", nargs="*", default=None, help="optional candidate IDs to process")

    p_rep = sub.add_parser("report", help="print cascade funnel summary")
    p_rep.add_argument("--work", type=Path, default=DEFAULT_WORK)

    p_bench = sub.add_parser("bench", help="run 3->5 season cascade benchmark on e1_kbo")
    p_bench.add_argument("--tile", default="e1_kbo")
    p_bench.add_argument("--force", action="store_true")

    p_bench5 = sub.add_parser("bench5", help="run 5-season Stage 1 + unused 2016 archive season benchmark")
    p_bench5.add_argument("--tile", default="e1_kbo")
    p_bench5.add_argument("--n-nights", type=int, default=12)
    p_bench5.add_argument("--fetch", action="store_true")
    p_bench5.add_argument("--force", action="store_true")

    args = ap.parse_args()
    if args.cmd == "verify-fresh":
        verify_fresh()
    elif args.cmd == "plan":
        plan_cascade(args.candidates, args.work)
    elif args.cmd == "step":
        step_cascade(
            args.work,
            max_chips=args.max_chips,
            fetch=args.fetch,
            raw_dir=args.raw_dir,
            only_ids=set(args.only) if args.only else None,
        )
    elif args.cmd == "report":
        report_cascade(args.work)
    elif args.cmd == "bench":
        run_bench(args.tile, force=args.force)
    elif args.cmd == "bench5":
        run_bench5(args.tile, n_nights=args.n_nights, fetch=args.fetch, force=args.force)


if __name__ == "__main__":
    main()
