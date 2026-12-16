"""Wave 1 ablation algorithms: v11_dist, v11_llr, and v11_morph."""

from __future__ import annotations

import ctypes
import json
import os
import subprocess
import sys
import tempfile
import time
from concurrent.futures import ThreadPoolExecutor
from functools import lru_cache
from pathlib import Path

import numpy as np
from astropy.wcs import WCS
from scipy import ndimage
from scipy.stats import chi2
sys.path.insert(0, str(next(p for p in Path(__file__).resolve().parents if p.name == "scripts")))
import codepaths; codepaths.add()  # noqa: E401,E402

EPS = 0.03
SIGMA_OUT = 5.0
SIGMA_ROT = 0.30
TARGET_FWHM = 1.6
SPIX = 1.0


@lru_cache(None)
def _load_kernels():
    with tempfile.TemporaryDirectory() as tmp:
        lib_path = Path(tmp) / "v11_kernel.so"
        src = Path(__file__).with_name("v11_kernel.c")
        subprocess.run(
            [os.getenv("CC", "cc"), "-O3", "-ffast-math", "-shared", "-fPIC", str(src), "-o", str(lib_path), "-lm"],
            check=True,
        )
        lib = ctypes.CDLL(str(lib_path))

    f32p = np.ctypeslib.ndpointer(dtype=np.float32, flags="C_CONTIGUOUS")
    i64p = np.ctypeslib.ndpointer(dtype=np.int64, flags="C_CONTIGUOUS")
    i32p = np.ctypeslib.ndpointer(dtype=np.int32, flags="C_CONTIGUOUS")

    lib.scan_dist.argtypes = [
        f32p, f32p, i64p, f32p,
        ctypes.c_int, ctypes.c_int, ctypes.c_int, ctypes.c_int, ctypes.c_int, ctypes.c_int,
        f32p, f32p, i32p, i32p,
    ]
    lib.scan_dist.restype = None

    lib.scan_llr.argtypes = [
        f32p, f32p, f32p, f32p, f32p, i64p,
        ctypes.c_int, ctypes.c_int, ctypes.c_int, ctypes.c_int, ctypes.c_int, ctypes.c_int,
        ctypes.c_int,
        f32p, f32p, i32p, i32p,
    ]
    lib.scan_llr.restype = None
    return lib


# ---- Idea #5: Analytical Distance-Stratified Trials Calibration ----

def distance_bonus(inv_ds: np.ndarray, n_pix: int, n_bins: int = 8) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Compute analytical extreme-value trials bonus per trajectory from exact trajectory counts."""
    inv_ds = np.asarray(inv_ds, dtype=float)
    edges = np.geomspace(1.0 / 2000.0, 1.0 / 250.0, n_bins + 1)
    idx = np.clip(np.searchsorted(edges, inv_ds, side="right") - 1, 0, n_bins - 1)
    counts = np.maximum(np.bincount(idx, minlength=n_bins), 1)
    ev = np.sqrt(2.0 * np.log(counts.astype(float) * float(n_pix)))
    bin_bonuses = (float(ev.max()) - ev).astype(np.float32)
    return bin_bonuses[idx].astype(np.float32), edges, bin_bonuses


def scalar_distance_bonus(dist_au: float, edges: np.ndarray, bin_bonuses: np.ndarray) -> float:
    inv_d = 1.0 / max(float(dist_au), 1e-6)
    b = int(np.clip(np.searchsorted(edges, inv_d, side="right") - 1, 0, len(bin_bonuses) - 1))
    return float(bin_bonuses[b])


# ---- Idea #2A: Redescending Outlier-Mixture LLR ----

def per_night_llr(
    d: np.ndarray,
    mu: np.ndarray | float,
    eps: float = EPS,
    sigma_out: float = SIGMA_OUT,
    sigma_rot: float = SIGMA_ROT,
) -> tuple[np.ndarray, np.ndarray]:
    """Return (llr, w_inlier) for standardized per-night SNR d and expected signal mu."""
    d = np.asarray(d, dtype=np.float64)
    mu = np.asarray(mu, dtype=np.float64)
    var1 = 1.0 + (sigma_rot * mu) ** 2
    var_out = sigma_out * sigma_out

    log_1me = np.log(1.0 - eps)
    log_e = np.log(eps)

    log_in1 = log_1me - 0.5 * (np.log(var1) + (d - mu) ** 2 / var1)
    log_out = log_e - 0.5 * (np.log(var_out) + (d * d) / var_out)
    log_num = np.logaddexp(log_in1, log_out)

    log_in0 = log_1me - 0.5 * (d * d)
    log_den = np.logaddexp(log_in0, log_out)

    llr = log_num - log_den
    w_inlier = np.exp(np.clip(log_in1 - log_num, -40.0, 0.0))
    return llr, w_inlier


def profiled_mixture_llr(
    ps: np.ndarray,
    fs: np.ndarray,
    min_nights: int = 5,
    eps: float = EPS,
    sigma_out: float = SIGMA_OUT,
    sigma_rot: float = SIGMA_ROT,
) -> dict:
    """Exact profiled redescending mixture LLR over flux F > 0."""
    ps = np.asarray(ps, dtype=np.float64)
    fs = np.asarray(fs, dtype=np.float64)
    good = (fs > 0) & np.isfinite(ps) & np.isfinite(fs)
    n_valid = int(good.sum())
    if n_valid < min_nights:
        return dict(score=None, raw_snr=None, flux=None, n_valid=n_valid, n_inliers=0, weights=np.zeros_like(ps))

    p = ps[good]
    f = fs[good]
    sf = np.sqrt(f)
    d = p / sf
    f_med = float(np.median(f))
    f_grid = np.geomspace(0.5 / np.sqrt(f_med), 25.0 / np.sqrt(f_med), 25)
    f_mle = float(p.sum() / f.sum())
    if f_mle > 0:
        f_grid = np.append(f_grid, f_mle)

    # Evaluate (G, N_valid)
    mu = f_grid[:, None] * sf[None, :]
    llr_mat, w_mat = per_night_llr(d[None, :], mu, eps=eps, sigma_out=sigma_out, sigma_rot=sigma_rot)
    totals = llr_mat.sum(axis=1)
    best_i = int(np.argmax(totals))
    best_llr = float(totals[best_i])
    z_llr = float(np.sqrt(2.0 * max(best_llr, 0.0)))

    weights_full = np.zeros_like(ps, dtype=np.float64)
    weights_full[good] = w_mat[best_i]
    return dict(
        score=z_llr,
        raw_snr=float(p.sum() / np.sqrt(f.sum())),
        flux=float(f_grid[best_i]),
        n_valid=n_valid,
        n_inliers=int(np.sum(w_mat[best_i] > 0.5)),
        weights=weights_full,
    )


def prepare_llr_maps(
    psi: np.ndarray,
    phi: np.ndarray,
    mu_lo: float = 2.2,
    mu_hi: float = 6.0,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Precompute 2-channel redescending LLR maps (pos & neg) and valid mask for scan_llr."""
    valid = np.isfinite(psi) & np.isfinite(phi) & (phi > 0)
    f_med = float(np.median(phi[valid])) if np.any(valid) else 1.0
    f_lo = mu_lo / np.sqrt(f_med)
    f_hi = mu_hi / np.sqrt(f_med)

    sf = np.where(valid, np.sqrt(np.maximum(phi, 0.0)), 1.0)
    d = np.where(valid, psi / sf, 0.0)
    m_lo = np.where(valid, f_lo * sf, 0.0)
    m_hi = np.where(valid, f_hi * sf, 0.0)

    lp, _ = per_night_llr(d, m_lo)
    hp, _ = per_night_llr(d, m_hi)
    ln, _ = per_night_llr(-d, m_lo)
    hn, _ = per_night_llr(-d, m_hi)

    z = np.zeros_like(psi, dtype=np.float32)
    return (
        np.ascontiguousarray(np.where(valid, lp, z), dtype=np.float32),
        np.ascontiguousarray(np.where(valid, hp, z), dtype=np.float32),
        np.ascontiguousarray(np.where(valid, ln, z), dtype=np.float32),
        np.ascontiguousarray(np.where(valid, hn, z), dtype=np.float32),
        np.ascontiguousarray(valid.astype(np.float32)),
    )


# ---- Idea #2B: 2D Stacked-PSF Morphology & Opposing-Sector Streak/Dipole Filter ----

def morphology_check(
    psi: np.ndarray,
    phi: np.ndarray,
    xy: np.ndarray,
    pix: float,
    fwhm: float = TARGET_FWHM,
    weights: np.ndarray | None = None,
    min_nights: int = 5,
) -> dict:
    """Mean-ring extendedness + opposing-sector 1D streak check + inner dipole check."""
    n, h, w = psi.shape
    x = np.clip(np.asarray(xy[0], dtype=int), 0, w - 1)
    y = np.clip(np.asarray(xy[1], dtype=int), 0, h - 1)
    k = np.arange(n)

    w_n = np.ones(n, dtype=np.float64) if weights is None else np.asarray(weights, dtype=np.float64)
    core_p = psi[k, y, x].astype(np.float64)
    core_f = phi[k, y, x].astype(np.float64)
    core_ok = (core_f > 0) & np.isfinite(core_p) & np.isfinite(core_f)

    # 16-point ring at 2 * FWHM
    angle = np.arange(16) * np.pi / 8.0
    dx = np.rint(2.0 * fwhm / pix * np.cos(angle)).astype(int)
    dy = np.rint(2.0 * fwhm / pix * np.sin(angle)).astype(int)
    rx = x[:, None] + dx[None, :]
    ry = y[:, None] + dy[None, :]
    inside = (rx >= 0) & (rx < w) & (ry >= 0) & (ry < h)
    rp = psi[k[:, None], np.clip(ry, 0, h - 1), np.clip(rx, 0, w - 1)].astype(np.float64)
    rf = phi[k[:, None], np.clip(ry, 0, h - 1), np.clip(rx, 0, w - 1)].astype(np.float64)
    r_ok = inside & (rf > 0) & np.isfinite(rp) & np.isfinite(rf)

    # 1. Standard mean-ring extended check (identical to V10)
    use = (r_ok.sum(axis=-1) >= 12) & core_ok
    mean_ext = False
    if int(use.sum()) >= min_nights:
        ring_flux = np.where(r_ok, rp, 0.0).sum(axis=-1) / np.maximum(np.where(r_ok, rf, 0.0).sum(axis=-1), 1e-30)
        core_sum = float(np.where(use, core_p, 0.0).sum())
        wings_sum = float(np.where(use, ring_flux * core_f, 0.0).sum())
        mean_ext = bool(core_sum > 0 and wings_sum > 0.2 * core_sum)

    # 2. Opposing-sector 1D streak / edge-band check (8 opposing pairs)
    w_core = np.where(core_ok, w_n, 0.0)
    c_num = float((w_core * core_p).sum())
    c_den = float((w_core * core_f).sum())
    core_flux = c_num / max(c_den, 1e-30)
    core_snr = c_num / np.sqrt(max(float((w_core * w_core * core_f).sum()), 1e-30))

    max_pair_ratio = 0.0
    max_pair_snr = 0.0
    streak_ext = False
    if core_flux > 0:
        for m in range(8):
            p_ok = r_ok[:, m] & r_ok[:, m + 8] & core_ok
            if int(p_ok.sum()) < min_nights:
                continue
            wm = np.where(p_ok, w_n, 0.0)
            p_num = float((wm * (rp[:, m] + rp[:, m + 8])).sum())
            p_den = float((wm * (rf[:, m] + rf[:, m + 8])).sum())
            p_var = float((wm * wm * (rf[:, m] + rf[:, m + 8])).sum())
            if p_den <= 0 or p_var <= 0:
                continue
            p_flux = p_num / p_den
            p_snr = p_num / np.sqrt(p_var)
            ratio = p_flux / core_flux
            if ratio > max_pair_ratio:
                max_pair_ratio = ratio
                max_pair_snr = p_snr
            if ratio > 0.45 and p_snr > 2.2:
                streak_ext = True

    # 3. Inner negative-lobe dipole check on r in [0.8*fwhm, 1.8*fwhm]
    rad = 6  # +-3.0" at 0.5"/px
    oy, ox = np.mgrid[-rad : rad + 1, -rad : rad + 1]
    rr = np.hypot(ox, oy) * pix
    inner_mask = (rr >= 0.8 * fwhm) & (rr <= 1.8 * fwhm)
    iy_idx, ix_idx = np.nonzero(inner_mask)
    min_inner_snr = 0.0
    dipole_flag = False
    if len(iy_idx) > 0 and core_snr > 0:
        px = x[:, None] + (ix_idx - rad)[None, :]
        py = y[:, None] + (iy_idx - rad)[None, :]
        in_b = (px >= 0) & (px < w) & (py >= 0) & (py < h)
        sp = psi[k[:, None], np.clip(py, 0, h - 1), np.clip(px, 0, w - 1)].astype(np.float64)
        sf = phi[k[:, None], np.clip(py, 0, h - 1), np.clip(px, 0, w - 1)].astype(np.float64)
        ok_p = in_b & (sf > 0) & np.isfinite(sp) & np.isfinite(sf)
        wp = np.where(ok_p, w_n[:, None], 0.0)
        num = (wp * np.where(ok_p, sp, 0.0)).sum(axis=0)
        var = (wp * wp * np.where(ok_p, sf, 0.0)).sum(axis=0)
        cnt = ok_p.sum(axis=0)
        snrs = np.where((cnt >= min_nights) & (var > 0), num / np.sqrt(np.maximum(var, 1e-30)), 0.0)
        min_inner_snr = float(snrs.min())
        dipole_flag = bool(min_inner_snr < -3.0 and abs(min_inner_snr) > 0.45 * core_snr)

    return dict(
        mean_extended=mean_ext,
        streak_extended=streak_ext,
        dipole_flag=dipole_flag,
        max_pair_ratio=round(max_pair_ratio, 4),
        max_pair_snr=round(max_pair_snr, 3),
        min_inner_snr=round(min_inner_snr, 3),
        morph_rejected=bool(mean_ext or streak_ext or dipole_flag),
    )


# ---- Pluggable Tier 3 Scorers ----

def score_v11_llr(
    psi: np.ndarray,
    phi: np.ndarray,
    xy: np.ndarray,
    pix: float,
    fwhm: float = TARGET_FWHM,
    min_nights: int = 5,
) -> dict:
    """Tier 3 scorer: Profiled Mixture LLR + V10 mean-ring extended check (no binary chi2)."""
    n, h, w = psi.shape
    x = np.asarray(xy[0], dtype=int)
    y = np.asarray(xy[1], dtype=int)
    in_b = (x >= 0) & (x < w) & (y >= 0) & (y < h)
    p_all = np.where(in_b, psi[np.arange(n), np.clip(y, 0, h - 1), np.clip(x, 0, w - 1)], np.nan)
    f_all = np.where(in_b, phi[np.arange(n), np.clip(y, 0, h - 1), np.clip(x, 0, w - 1)], 0.0)

    res = profiled_mixture_llr(p_all, f_all, min_nights=min_nights)
    if res["score"] is None:
        return dict(
            score=None, effective_score=float("-inf"), raw_snr=None, n_valid=res["n_valid"],
            flux=None, chisq=None, consistent=False, extended=False, passed=False, per_night_snr=[],
        )
    morph = morphology_check(psi, phi, xy, pix, fwhm=fwhm, weights=res["weights"], min_nights=min_nights)
    ext = morph["mean_extended"]
    passed = not ext
    good = (f_all > 0) & np.isfinite(p_all) & np.isfinite(f_all)
    sn = (p_all[good] / np.sqrt(f_all[good])).tolist()
    return dict(
        score=round(res["score"], 4),
        effective_score=round(res["score"], 4) if passed else float("-inf"),
        raw_snr=round(res["raw_snr"], 4),
        n_valid=res["n_valid"],
        flux=round(res["flux"], 4),
        chisq=None,
        consistent=True,
        extended=ext,
        passed=passed,
        per_night_snr=[round(float(v), 2) for v in sn],
    )


def score_v11_morph(
    psi: np.ndarray,
    phi: np.ndarray,
    xy: np.ndarray,
    pix: float,
    fwhm: float = TARGET_FWHM,
    min_nights: int = 5,
) -> dict:
    """Tier 3 scorer: Profiled Mixture LLR + 2D morphology (mean-ring + streak + dipole)."""
    n, h, w = psi.shape
    x = np.asarray(xy[0], dtype=int)
    y = np.asarray(xy[1], dtype=int)
    in_b = (x >= 0) & (x < w) & (y >= 0) & (y < h)
    p_all = np.where(in_b, psi[np.arange(n), np.clip(y, 0, h - 1), np.clip(x, 0, w - 1)], np.nan)
    f_all = np.where(in_b, phi[np.arange(n), np.clip(y, 0, h - 1), np.clip(x, 0, w - 1)], 0.0)

    res = profiled_mixture_llr(p_all, f_all, min_nights=min_nights)
    if res["score"] is None:
        return dict(
            score=None, effective_score=float("-inf"), raw_snr=None, n_valid=res["n_valid"],
            flux=None, chisq=None, consistent=False, extended=False, passed=False, per_night_snr=[],
        )
    morph = morphology_check(psi, phi, xy, pix, fwhm=fwhm, weights=res["weights"], min_nights=min_nights)
    passed = not morph["morph_rejected"]
    good = (f_all > 0) & np.isfinite(p_all) & np.isfinite(f_all)
    sn = (p_all[good] / np.sqrt(f_all[good])).tolist()
    return dict(
        score=round(res["score"], 4),
        effective_score=round(res["score"], 4) if passed else float("-inf"),
        raw_snr=round(res["raw_snr"], 4),
        n_valid=res["n_valid"],
        flux=round(res["flux"], 4),
        chisq=None,
        consistent=True,
        extended=morph["morph_rejected"],
        passed=passed,
        per_night_snr=[round(float(v), 2) for v in sn],
    )


# ---- Parallel C Grid Runners ----

def _run_scan_dist(p, f, offs, bonus, x0, y0, width, height, threads=8, device="auto", floor=None):
    from decam_multi_season import v13_gpu

    if v13_gpu.use_gpu(device):
        return v13_gpu.scan_dist_gpu(p, f, offs, bonus, x0, y0, width, height, floor=floor)
    n, h, w = p.shape
    d = np.asarray(offs, dtype=np.int64)
    x, y = d[:, 0] + x0, d[:, 1] + y0
    if x.min() < 0 or y.min() < 0 or x.max() + width > w or y.max() + height > h:
        raise ValueError("track outside maps")
    shifts = np.ascontiguousarray((np.arange(n) * h + y) * w + x)
    scores = np.full((2, height, width), -np.inf, np.float32)
    indices = np.zeros(scores.shape, np.int32)
    lib = _load_kernels()
    bon = np.ascontiguousarray(bonus, dtype=np.float32)

    def rows(bounds):
        lib.scan_dist(p, f, shifts, bon, len(d), n, w, width, *bounds, scores[0], scores[1], indices[0], indices[1])

    edges = np.linspace(0, height, min(height, threads * 4) + 1, dtype=int)
    with ThreadPoolExecutor(threads) as pool:
        list(pool.map(rows, zip(edges, edges[1:])))
    return {1: (scores[0], indices[0]), -1: (scores[1], indices[1])}


def _run_scan_llr(lo_p, hi_p, lo_n, hi_n, valid, offs, x0, y0, width, height, min_nights=5, threads=8):
    n, h, w = lo_p.shape
    d = np.asarray(offs, dtype=np.int64)
    x, y = d[:, 0] + x0, d[:, 1] + y0
    if x.min() < 0 or y.min() < 0 or x.max() + width > w or y.max() + height > h:
        raise ValueError("track outside maps")
    shifts = np.ascontiguousarray((np.arange(n) * h + y) * w + x)
    scores = np.full((2, height, width), -np.inf, np.float32)
    indices = np.zeros(scores.shape, np.int32)
    lib = _load_kernels()

    def rows(bounds):
        lib.scan_llr(
            lo_p, hi_p, lo_n, hi_n, valid, shifts,
            len(d), n, w, width, *bounds, min_nights,
            scores[0], scores[1], indices[0], indices[1],
        )

    edges = np.linspace(0, height, min(height, threads * 4) + 1, dtype=int)
    with ThreadPoolExecutor(threads) as pool:
        list(pool.map(rows, zip(edges, edges[1:])))
    return {1: (scores[0], indices[0]), -1: (scores[1], indices[1])}


# ---- Full Search-Box Driver (same candidates_wide_<stem>.json contract as s2_stack.py) ----

def run_v11_stack(
    mode: str,
    code_dir: Path,
    maps_path: Path,
    anti_parallax: bool = False,
    ref_mjd: float | None = None,
) -> Path:
    """Run v11_dist, v11_llr, or v11_morph on maps_path and write candidates_wide_<stem>.json."""
    if mode not in ("v11_dist", "v11_llr", "v11_morph"):
        raise ValueError(f"unknown v11 mode {mode!r}")

    sys.path.insert(0, str(code_dir))
    import fast_stack
    import polish as polish_mod
    import refine as refine_mod
    import s2_common

    z = np.load(maps_path)
    mjd, ref, pix = z["mjd"], float(z["ref"]), float(z["pix"])
    if anti_parallax:
        orig_earth_xyz = s2_common.earth_xyz
        e_ref = orig_earth_xyz(ref if ref_mjd is None else ref_mjd)[0]
        s2_common.earth_xyz = lambda t: 2.0 * e_ref - orig_earth_xyz(t)

    step = int(round(SPIX / pix))
    full_p, full_f = z["psi"], z["phi"]
    psi, phi = full_p[:, ::step, ::step], full_f[:, ::step, ::step]
    n_nights, h_s, w_s = psi.shape
    half = int(s2_common.BOX_ARCMIN * 30 / SPIX)
    c_full = (int(z["nx"]) / 2 - 0.5, int(z["ny"]) / 2 - 0.5)
    cx, cy = c_full[0] / step, c_full[1] / step

    grid = WCS(naxis=2)
    grid.wcs.ctype = ["RA---TAN", "DEC--TAN"]
    grid.wcs.crval = [s2_common.FIELD_RA, s2_common.FIELD_DEC]
    grid.wcs.crpix = [int(z["nx"]) / 2 + 0.5, int(z["ny"]) / 2 + 0.5]
    grid.wcs.cdelt = [-pix / 3600.0, pix / 3600.0]

    x0 = int(round(cx)) - half
    y0 = int(round(cy)) - half
    width = 2 * half
    covered = float(((phi[:, y0 : y0 + width, x0 : x0 + width] > 0).sum(0) >= 5).mean())
    centre = (x0 + half) * step, (y0 + half) * step
    box_ra, box_dec = (float(a) for a in grid.all_pix2world(*centre, 0))

    dt = mjd - ref
    offs, params, models = refine_mod.grid_tracks(
        mjd, ref, SPIX, 1.25 * SPIX, lambda inv: s2_common.offsets(mjd, ref, inv)
    )
    threads = int(os.environ.get("S2_THREADS", "8"))

    t0 = time.perf_counter()
    if mode == "v11_dist":
        p_prep, f_prep = fast_stack.prepare(psi, phi, fast_stack.CAP)
        bon_arr, bon_edges, bon_bins = distance_bonus(params[:, 0], width * width)
        res = _run_scan_dist(p_prep, f_prep, offs, bon_arr, x0, y0, width, width, threads=threads, floor=4.95)
        seed_floor = 5.0
    else:
        llr_maps = prepare_llr_maps(psi, phi)
        res = _run_scan_llr(*llr_maps, offs, x0, y0, width, width, min_nights=5, threads=threads)
        bon_edges, bon_bins = None, None
        seed_floor = 4.8
    print(f"{mode}: {len(offs)} paths scanned in {time.perf_counter() - t0:.2f}s", flush=True)

    limits = chi2.isf(0.001, np.arange(n_nights + 1))

    def peaks(best, thr, r=4):
        mxf = ndimage.maximum_filter(best, size=2 * r + 1)
        yy, xx = np.nonzero((best == mxf) & (best >= thr))
        return sorted(zip(best[yy, xx], yy, xx), reverse=True)

    def extract_candidates(sign):
        best, arg = res[sign]
        found = peaks(best, seed_floor)
        out_cands = []
        for start in range(0, len(found), 512):
            _, ys, xs = zip(*found[start : start + 512])
            t_idx = arg[ys, xs]
            xy = np.column_stack((np.array(xs) + x0, np.array(ys) + y0)) * step
            velocity = params[t_idx, 1:] * [-1, 1]
            vmax = s2_common.escape_speed(params[t_idx, 0])
            scores, positions, vel, ps, fs, tracks = refine_mod.refine(
                full_p, full_f, dt, pix, xy, models[t_idx], velocity, sign, vmax
            )
            path = models[t_idx] + (vel - velocity)[..., None] * dt
            scores, positions, vel, ps, fs, tracks = refine_mod.subpixel(
                full_p, full_f, dt, pix, positions, path, vel, sign, vmax=vmax
            )

            if mode == "v11_dist":
                scores[refine_mod.extended(full_p, full_f, tracks, pix, sign, TARGET_FWHM, 0.2)] = -np.inf
                polished_paths = models[t_idx] + (vel - velocity)[..., None] * dt
                polish_mod.polish(
                    full_p, full_f, dt, pix, scores, positions, vel, polished_paths,
                    ps, fs, tracks, sign, limits, TARGET_FWHM, vmax,
                )

            signed_psi = full_p if sign == 1 else -full_p
            for score, pos, v, param, p_row, f_row, tr in zip(
                scores, positions, vel, params[t_idx], ps, fs, tracks
            ):
                xx, yy = np.rint(pos / step).astype(int) - [x0, y0]
                if not (0 <= xx < width and 0 <= yy < width):
                    continue
                good = (f_row > 0) & np.isfinite(p_row) & np.isfinite(f_row)
                p_g, f_g = p_row[good].astype(float), f_row[good].astype(float)
                if len(p_g) < 5:
                    continue
                inv_d = float(param[0])
                dist_au = 1.0 / inv_d
                sn = p_g / np.sqrt(f_g)

                if mode == "v11_dist":
                    if not np.isfinite(score) or score < 5.0:
                        continue
                    flux = float(p_g.sum() / f_g.sum())
                    resid = sn - flux * np.sqrt(f_g)
                    chisq = float(np.sum(resid**2 / (1.0 + 0.25**2 * flux**2 * f_g)))
                    if chisq > limits[len(p_g) - 1]:
                        continue
                    final_score = float(score) + scalar_distance_bonus(dist_au, bon_edges, bon_bins)
                else:
                    llr_res = profiled_mixture_llr(p_row, f_row, min_nights=5)
                    if llr_res["score"] is None or llr_res["score"] < 4.8:
                        continue
                    morph = morphology_check(
                        signed_psi, full_f, tr, pix, fwhm=TARGET_FWHM, weights=llr_res["weights"], min_nights=5
                    )
                    if mode == "v11_llr" and morph["mean_extended"]:
                        continue
                    if mode == "v11_morph" and morph["morph_rejected"]:
                        continue
                    final_score = float(llr_res["score"])
                    flux = float(llr_res["flux"])
                    chisq = 0.0

                ra, dec = grid.all_pix2world([pos[0]], [pos[1]], 0)
                pn = np.full(n_nights, np.nan)
                pn[good] = sn
                out_cands.append(
                    dict(
                        score=final_score,
                        snr=float(p_g.sum() / np.sqrt(f_g.sum())),
                        ra=float(ra[0]),
                        dec=float(dec[0]),
                        mjd_ref=ref,
                        dist_au=dist_au,
                        v_e=float(-v[0]),
                        v_n=float(v[1]),
                        n_nights=len(p_g),
                        per_night=[None if not np.isfinite(val) else round(float(val), 2) for val in pn],
                        flux=flux,
                        chisq=chisq,
                        box=[0, 0],
                    )
                )
        return out_cands

    null = extract_candidates(-1)
    cands = extract_candidates(1)
    null_max = max((c["score"] for c in null), default=5.0)
    threshold = max(7.1, null_max)
    for c in cands:
        c["threshold"] = threshold

    out = dict(
        mode=mode,
        metric="score",
        boxes=[dict(box=[0, 0], ra=box_ra, dec=box_dec, trajectories=len(offs), null_count=len(null), null_max=null_max, threshold=threshold, covered=covered)],
        candidates=cands,
        controls=null,
        null=sorted((c["score"] for c in null), reverse=True)[:50],
        threshold=threshold,
        null_max=null_max,
    )
    out_path = maps_path.parent / f"candidates_wide_{maps_path.stem}.json"
    out_path.write_text(json.dumps(out, indent=1))
    print(f"wrote {out_path} ({len(cands)} pos, {len(null)} null, null_max={null_max:.3f})", flush=True)
    return out_path
