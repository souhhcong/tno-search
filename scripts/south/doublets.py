"""Cross-season pairs of short within-season doublets (doublets.c) for slow distant bodies.

Complements triples.c (200-day three-night starts) by catching bodies that have two detections within
dt_max days in each of two separate observing seasons, even when no three nights fall inside 200 days.
Surviving 4-night quads go straight into season_gpu.settle and season_gpu.follow.
"""
from __future__ import annotations

import ctypes as ct
import math
import subprocess
import tempfile
from collections.abc import Callable
from concurrent.futures import ThreadPoolExecutor
from functools import lru_cache
from pathlib import Path

import numpy as np
from scipy.stats import chi2

from scripts.common.rubin_orbit import AS, MASSES
from scripts.rubin import season_gpu as O

MU_TOT = float(MASSES.sum())
SEASON_GAP = 100.0          # days between consecutive nights to start a new observing season
STEP_G = 1.6e-4             # inverse-distance slice width (1/AU)
LIN_RMS = 2.5               # arcsec, 5-parameter linear fit cutoff before Metal settle
SETTLE_BATCH = 500_000      # max 4-night tracks sent to O.settle at once
MAX_OUT_PER_G = 1_000_000   # max quads returned per g group
WORKERS = 8

_HLDET_DTYPE = np.dtype([
    ("x", "f8"), ("y", "f8"), ("t", "f8"), ("t2", "f8"), ("t3", "f8"),
    ("px", "f8"), ("py", "f8"), ("mag", "f8"), ("var", "f8"),
    ("night", "i4"), ("season", "i4"), ("first", "u1"),
], align=True)
_HLQUAD_DTYPE = np.dtype([("rows", "i4", 4), ("state", "f8", 6)], align=True)


class _HLDet(ct.Structure):
    _fields_ = [
        ("x", ct.c_double), ("y", ct.c_double), ("t", ct.c_double),
        ("t2", ct.c_double), ("t3", ct.c_double),
        ("px", ct.c_double), ("py", ct.c_double),
        ("mag", ct.c_double), ("var", ct.c_double),
        ("night", ct.c_int), ("season", ct.c_int), ("first", ct.c_uint8),
    ]


class _HLQuad(ct.Structure):
    _fields_ = [("rows", ct.c_int * 4), ("state", ct.c_double * 6)]


class _HLStats(ct.Structure):
    _fields_ = [
        ("doublets", ct.c_long), ("kd_pairs", ct.c_long),
        ("lin_ok", ct.c_long), ("overflow", ct.c_int),
    ]


@lru_cache(None)
def _library():
    with tempfile.TemporaryDirectory() as tmp:
        so = f"{tmp}/d.dylib"
        subprocess.run(
            ["cc", "-O3", "-ffast-math", "-dynamiclib", str(Path(__file__).with_name("doublets.c")), "-o", so],
            check=True,
        )
        lib = ct.CDLL(so)
    lib.hl_run_g_group.argtypes = [
        ct.POINTER(_HLDet), ct.c_int,
        ct.POINTER(ct.c_int), ct.c_int,
        ct.POINTER(ct.c_double), ct.POINTER(ct.c_int), ct.c_int,
        ct.c_double, ct.c_double, ct.POINTER(ct.c_double), ct.c_int,
        ct.c_double, ct.c_double, ct.c_double, ct.c_double,
        ct.c_double, ct.c_double, ct.c_double, ct.c_double,
        ct.POINTER(_HLQuad), ct.c_long, ct.POINTER(_HLStats),
    ]
    lib.hl_run_g_group.restype = None
    return lib


def dt_max_for(distance_au: float) -> float:
    """Maximum separation (days) of a within-season doublet at this heliocentric distance."""
    if distance_au < 50.0:
        return 20.0
    if distance_au < 75.0:
        return 35.0
    return 50.0


def has_cross_season_doublets(nights: np.ndarray, distance_au: float) -> bool:
    """Whether `nights` holds at least one doublet (<= dt_max days) in each of two separate seasons."""
    u = np.sort(np.unique(nights))
    if len(u) < 4:
        return False
    dt_max = dt_max_for(distance_au)
    season = 0
    by_s: dict[int, list[float]] = {0: [float(u[0])]}
    for k in range(1, len(u)):
        if u[k] - u[k - 1] > SEASON_GAP:
            season += 1
            by_s[season] = []
        by_s[season].append(float(u[k]))
    doub_seasons = sum(
        any(1.0 <= vals[j] - vals[i] <= dt_max for i in range(len(vals)) for j in range(i + 1, len(vals)))
        for vals in by_s.values()
    )
    return doub_seasons >= 2


def _g_groups(gmin: float, gmax: float, half_span: float, step_g: float) -> list[dict]:
    ng = max(1, int(math.ceil((gmax - gmin) / step_g)))
    gs = np.linspace(gmin, gmax, ng + 1)
    g_mids = 0.5 * (gs[:-1] + gs[1:])
    groups: list[dict] = []
    for g in g_mids:
        r_au = 1.0 / g
        vmax = math.sqrt(2.0 * MU_TOT) * (g ** 1.5)
        w_lim = 0.85 * vmax
        # Bound-orbit inequality: v_t * |w| <= 0.5 * v_esc^2; bound both position and velocity error at t_mid
        max_w_pos = 0.5 * w_lim * vmax * (half_span ** 2) * AS
        r_pos, r_vel = (450.0 / AS, 0.65 / AS) if r_au < 70.0 else (350.0 / AS, 0.55 / AS)
        max_w_vel = w_lim * vmax * (2.0 * half_span)
        nw = max(1, int(math.ceil(max_w_pos / 280.0)), int(math.ceil(max_w_vel / (0.5 * r_vel))))
        if nw % 2 == 0:
            nw += 1
        ws = np.linspace(-w_lim, w_lim, nw + 1)
        w_mids = 0.5 * (ws[:-1] + ws[1:])
        groups.append(dict(
            g=float(g), w_mids=w_mids.tolist(), dt_max=dt_max_for(r_au),
            r_pos=r_pos, r_vel=r_vel, r_mag=0.90,
        ))
    return groups


def _dedup_rows(rows: np.ndarray) -> np.ndarray:
    weights = np.random.default_rng(0).integers(1, 2 ** 63, rows.shape[1], dtype="u8") | np.uint64(1)
    mixed = rows.astype("u8") * weights
    mixed ^= mixed >> np.uint64(29)
    return np.sort(np.unique((mixed * weights[::-1]).sum(1), return_index=True)[1])


def quads(
    sky,
    near: float = 35.0,
    far: float = 150.0,
    chance_p: float = 1e-3,
    mag_fn: Callable | None = None,
    step_g: float = STEP_G,
    lin_rms: float = LIN_RMS,
    workers: int = WORKERS,
) -> tuple[np.ndarray, np.ndarray, float, dict]:
    """Find cross-season 4-night candidate quads: (rows (N,4), states (N,6), t_mid, stats)."""
    x = sky.pts["x"].astype(np.float64)
    y = sky.pts["y"].astype(np.float64)
    t_raw = sky.pts["t"].astype(np.float64)
    empty_r, empty_s = np.empty((0, 4), np.int64), np.empty((0, 6), np.float64)
    if len(t_raw) < 4:
        return empty_r, empty_s, 0.0, dict(g_steps=0, slices=0, doublets=0, kd_pairs=0, lin_ok=0, unique_lin=0, overflow=0)

    t_mid = 0.5 * (float(t_raw.min()) + float(t_raw.max()))
    t = t_raw - t_mid
    half_span = max(1.0, float(np.max(np.abs(t))))
    ex, ey, ez = (sky.pts[k].astype(np.float64) for k in ("ex", "ey", "ez"))
    if mag_fn is not None:
        mag, var = mag_fn(sky.d)
    else:
        mag, var = sky.d.mag_auto.values.astype(np.float64), sky.d.magerr_auto.values.astype(np.float64) ** 2 + 0.04
    mag_chi = float(chi2.isf(chance_p, 1))
    nights = sky.night
    if np.any(np.diff(nights) < 0):
        raise ValueError("sky must be sorted by night")

    unights, n_start, n_idx = np.unique(nights, return_index=True, return_inverse=True)
    n_nights = len(unights)
    season_of_u = np.zeros(n_nights, dtype=np.int32)
    for k in range(1, n_nights):
        season_of_u[k] = season_of_u[k - 1] + (1 if unights[k] - unights[k - 1] > SEASON_GAP else 0)
    n_seasons = int(season_of_u[-1]) + 1
    if n_seasons < 2:
        return empty_r, empty_s, t_mid, dict(g_steps=0, slices=0, doublets=0, kd_pairs=0, lin_ok=0, unique_lin=0, overflow=0)

    night_start = np.ascontiguousarray(np.r_[n_start, len(nights)], dtype=np.int32)
    night_day = np.ascontiguousarray(unights.astype(np.float64))
    night_season = np.ascontiguousarray(season_of_u, dtype=np.int32)

    dets = np.empty(len(t), dtype=_HLDET_DTYPE)
    dets["x"], dets["y"], dets["t"] = x, y, t
    dets["t2"] = t * t
    dets["t3"] = dets["t2"] * t
    dets["px"] = ex - x * ez
    dets["py"] = ey - y * ez
    dets["mag"], dets["var"] = mag, var
    dets["night"] = n_idx.astype(np.int32)
    dets["season"] = season_of_u[n_idx]
    dets["first"] = sky.first.astype(np.uint8)

    lib = _library()
    dets_ptr = dets.ctypes.data_as(ct.POINTER(_HLDet))
    ns_ptr = night_start.ctypes.data_as(ct.POINTER(ct.c_int))
    nd_ptr = night_day.ctypes.data_as(ct.POINTER(ct.c_double))
    nse_ptr = night_season.ctypes.data_as(ct.POINTER(ct.c_int))
    gmin, gmax = 1.0 / far, 1.0 / near
    max_rms_rad = lin_rms / AS
    groups = _g_groups(gmin, gmax, half_span, step_g)

    def one(gr: dict):
        w_arr = np.ascontiguousarray(gr["w_mids"], dtype=np.float64)
        out_arr = np.empty(MAX_OUT_PER_G, dtype=_HLQUAD_DTYPE)
        st = _HLStats()
        lib.hl_run_g_group(
            dets_ptr, len(dets), ns_ptr, n_nights, nd_ptr, nse_ptr, n_seasons,
            gr["g"], step_g, w_arr.ctypes.data_as(ct.POINTER(ct.c_double)), len(w_arr),
            gr["dt_max"], gr["r_pos"], gr["r_vel"], gr["r_mag"],
            mag_chi, max_rms_rad, gmin, gmax,
            out_arr.ctypes.data_as(ct.POINTER(_HLQuad)), MAX_OUT_PER_G, ct.byref(st),
        )
        n_ok = int(st.lin_ok)
        got = (out_arr["rows"][:n_ok].copy(), out_arr["state"][:n_ok].copy()) if n_ok else None
        return got, (int(st.doublets) * len(w_arr), int(st.kd_pairs), n_ok, int(st.overflow))

    all_r, all_s = [], []
    tot_d = tot_k = tot_l = tot_ovf = 0
    with ThreadPoolExecutor(max_workers=workers) as pool:
        for got, (nd, nk, nl, ovf) in pool.map(one, groups):
            tot_d += nd
            tot_k += nk
            tot_l += nl
            tot_ovf += ovf
            if got is not None:
                all_r.append(got[0])
                all_s.append(got[1])

    if not all_r:
        rows_u, states_u = empty_r, empty_s
    else:
        rows_cat, states_cat = np.concatenate(all_r), np.concatenate(all_s)
        first = _dedup_rows(rows_cat)
        rows_u, states_u = rows_cat[first].astype(np.int64), states_cat[first].astype(np.float64)

    stats = dict(
        g_steps=len(groups), slices=sum(len(gr["w_mids"]) for gr in groups),
        doublets=tot_d, kd_pairs=tot_k, lin_ok=tot_l, unique_lin=len(rows_u), overflow=tot_ovf,
    )
    return rows_u, states_u, t_mid, stats


def links_of(
    sky,
    settled_fn: Callable,
    first_of_each_fn: Callable,
    rule: O.Rule,
    further: int = 0,
    near: float = 35.0,
    far: float = 150.0,
    chance_p: float = 1e-3,
    mag_fn: Callable | None = None,
    o_hits: int = 8,
    none_val: int = np.iinfo(np.int64).max,
    workers: int = WORKERS,
) -> tuple[int, dict]:
    """Find cross-season doublet quads and follow them across all nights on the Metal GPU."""
    rows, states, t_mid, stats = quads(sky, near=near, far=far, chance_p=chance_p, mag_fn=mag_fn, workers=workers)
    if stats["overflow"]:
        raise MemoryError(f"doublets.c overflowed ({stats['overflow']} g groups)")
    if not len(rows):
        return 0, {}

    found: dict = {}
    night = sky.night - sky.night.min()
    chi_cut = rule.per_dof * 4.5
    for lo in range(0, len(rows), SETTLE_BATCH):
        hi = min(lo + SETTLE_BATCH, len(rows))
        r_b, s_b = rows[lo:hi], states[lo:hi]
        four = sky.pts[r_b]
        track = np.zeros(len(r_b), O.TRACK)
        track["first"] = np.arange(len(r_b), dtype="u4") * 4
        track["count"] = 4
        track["epoch"] = np.float32(t_mid)
        track["state"] = s_b.astype("f4")

        fit = O.settle(track, four.ravel(), rule)
        ok = (fit["state"][:, 4] > 0) & (fit["chi"] < chi_cut)
        if not ok.any():
            continue

        r_ok, four_ok, track_ok = r_b[ok], four[ok], track[ok]
        track_ok["state"] = fit["state"][ok]
        track_ok["first"] = np.arange(len(track_ok), dtype="u4") * 4

        k, j, fits = O.follow(track_ok, four_ok.ravel(), sky.pts, night, further, rule, own=night[r_ok], index=sky.index)
        if not len(k):
            continue
        hits = np.where(np.arange(o_hits) < fits["nights"][:, None], fits["hits"].astype("i8"), none_val)
        sets = np.sort(np.column_stack([r_ok[k], j.astype("i8"), hits]), axis=1)
        first = first_of_each_fn(np.column_stack([sets, sky.night[r_ok[k]]]))
        found.update(settled_fn(sky, sets[first], fits["state"][first], track_ok["epoch"][k[first]]))
    return len(rows), found
