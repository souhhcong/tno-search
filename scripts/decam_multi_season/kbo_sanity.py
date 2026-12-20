"""Real faint-KBO sanity checks (Checks 1, 2, and 3) on DECam 129x129 cutouts.

    .venv/bin/python -B scripts/decam_multi_season/kbo_sanity.py
    .venv/bin/python -B scripts/decam_multi_season/kbo_sanity.py --limit 10
    .venv/bin/python -B scripts/decam_multi_season/bench_run.py kbo

Runs three checks directly against the production searcher scoring/ring-vetting config
(PRESETS["v17_tier1_v2_d12"], CAP=4.0, min_score=6.0) and production verifier
(multiseason_search_v17.stamp_physics + verify_leads.triage_leads):

  1. Core scoring & ring vetting (griz vs riz): raw peak SNR, ring_med, ring_mad,
     and whether any real faint KBO is vetoed below 6.0 by ring vetting.
  2. Real-vs-synthetic calibration: injects subpixel Gaussian fakes at the expected
     flux into quiet blank spots of each cutout and measures real / fake_median
     (overall, MAGZERO-only subset, by m_r bin, and by lightcurve amplitude).
  3. Verifier sanity check: runs stamp_physics() + triage_leads(use_physics=True/False)
     on detected real KBOs and synthetic fake stacks, reporting kept rates and flags.

All reads and outputs stay local; E2 paths/objects are strictly rejected.
"""

from __future__ import annotations

import argparse
from collections import Counter, defaultdict
import hashlib
import json
import math
from pathlib import Path
import re
import sys
import time
from typing import Any
import warnings

import numpy as np
from scipy import ndimage as ndi

REPO_ROOT = Path(__file__).resolve().parents[2]
SCRIPTS = REPO_ROOT / "scripts"
if str(SCRIPTS) not in sys.path:
    sys.path.insert(0, str(SCRIPTS))
import codepaths  # noqa: E402

codepaths.add()

from decam_multi_season import multiseason_search_v17 as ms17  # noqa: E402
from decam_multi_season import verify_leads as vl  # noqa: E402
from decam_multi_season.v13_multiseason import CAP, PIX  # noqa: E402
from decam_multi_season.v17_bench import PRESETS  # noqa: E402

DEFAULT_CUTS_DIR = REPO_ROOT / "data" / "kbo68" / "cuts"
DEFAULT_HDR_DIR = REPO_ROOT / "data" / "kbo68" / "hdr"
DEFAULT_OUT_DIR = REPO_ROOT / "data" / "decam_multi_season" / "bench" / "kbo_sanity"
DEFAULT_ORBITS = REPO_ROOT / "data" / "decam_single_season" / "validation_s1" / "des_orbits.fits"
DEFAULT_DES_Y6 = REPO_ROOT / "data" / "decam_single_season" / "validation_s1" / "des_y6"

PROD_PRESET_NAME = "v17_tier1_v2_d12"
PROD_CFG = PRESETS[PROD_PRESET_NAME]
MIN_SCORE = 6.0
DEFAULT_COLORS = {"r": 0.0, "g": 0.65, "i": -0.5, "z": -0.75}
FLAG_NAMES = (
    "single_season",
    "unsteady",
    "high_ring_med",
    "noisy_ring",
    "single_night_spike",
    "low_margin",
    "edge_masked",
    "dipole",
    "bad_psf",
)


def _check_not_e2(text: str) -> None:
    if re.search(r"(?i)(?:^|[/_])e2(?:$|[/_])", str(text)):
        raise SystemExit(f"sealed field E2 is forbidden: {text}")


def _clean_obj_name(name: str) -> str:
    return name.replace(" ", "").replace("/", "")


def _gaussian_1d(sigma: float) -> np.ndarray:
    rad = max(4, int(math.ceil(4.0 * sigma)))
    ax = np.arange(-rad, rad + 1, dtype=np.float64)
    g = np.exp(-0.5 * (ax / sigma) ** 2)
    g /= g.sum()
    return g


def _robust_sky_mad(image: np.ndarray, valid: np.ndarray, x: float, y: float, core_r: float = 6.0) -> tuple[float, float]:
    """3-iteration 3-sigma clipped sky median and MAD outside r <= core_r."""
    h, w = image.shape
    yy, xx = np.ogrid[:h, :w]
    bg = valid & (((xx - x) ** 2 + (yy - y) ** 2) > core_r * core_r)
    vals = image[bg].astype(np.float64)
    if vals.size < 32:
        vals = image[valid].astype(np.float64)
    if vals.size == 0:
        return 0.0, 0.0
    med = float(np.median(vals))
    mad = float(1.4826 * np.median(np.abs(vals - med)))
    for _ in range(3):
        if mad <= 0.0 or vals.size < 32:
            break
        keep = np.abs(vals - med) <= 3.0 * mad
        if int(keep.sum()) < 32:
            break
        vals = vals[keep]
        med = float(np.median(vals))
        mad = float(1.4826 * np.median(np.abs(vals - med)))
    return med, mad


def load_orbits(orbits_path: Path = DEFAULT_ORBITS) -> dict[str, dict[str, Any]]:
    """Load DES Y6 orbit/photometry table keyed by MPC designation."""
    from astropy.io import fits

    if not orbits_path.is_file():
        return {}
    out: dict[str, dict[str, Any]] = {}
    with fits.open(orbits_path) as hdul:
        data = hdul[1].data
        names = set(data.columns.names)
        for row in data:
            mpc = str(row["MPC"]).strip()
            rec: dict[str, Any] = {"mpc": mpc}
            for col in ("m_r", "sigma_m_r", "g-r", "r-i", "r-z", "H_r", "d", "amp"):
                if col in names:
                    raw = row[col]
                    if np.ndim(raw) > 0:
                        raw = raw[0] if len(raw) else np.nan
                    try:
                        val = float(raw)
                    except (TypeError, ValueError):
                        val = float("nan")
                    rec[col] = val if math.isfinite(val) else None
                else:
                    rec[col] = None
            rec["class"] = str(row["Class"]).strip() if "Class" in names else ""
            out[mpc] = rec
    return out


def load_hdr_zeropoints(hdr_dir: Path) -> tuple[dict[str, float], dict[str, float]]:
    """Return (expnum -> MAGZERO, band -> median MAGZERO) from cached header JSONs."""
    by_exp: dict[str, float] = {}
    by_band: dict[str, list[float]] = defaultdict(list)
    if not hdr_dir.is_dir():
        return by_exp, {}
    for p in hdr_dir.glob("*.json"):
        if not p.stem.isdigit():
            continue
        try:
            h0 = json.loads(p.read_text())[0]
        except (OSError, ValueError, IndexError, TypeError):
            continue
        zp = h0.get("MAGZERO")
        filt = str(h0.get("FILTER", ""))[:1].lower()
        if zp is not None and math.isfinite(float(zp)):
            zpf = float(zp)
            by_exp[p.stem] = zpf
            if filt in ("g", "r", "i", "z"):
                by_band[filt].append(zpf)
    med_by_band = {b: float(np.median(vs)) for b, vs in by_band.items() if vs}
    return by_exp, med_by_band


def load_des_y6_snr_map(obj: str, des_y6_dir: Path = DEFAULT_DES_Y6) -> dict[int, float]:
    """Map EXPNUM -> expected single-exposure SNR from DES Y6 forced-photometry HDF5."""
    fn = des_y6_dir / f"{_clean_obj_name(obj)}.hdf5"
    if not fn.is_file():
        return {}
    try:
        import h5py
    except ImportError:
        return {}
    out: dict[int, float] = {}
    with h5py.File(fn, "r") as f:
        if "data" not in f or "samples" not in f:
            return {}
        data = f["data"][:]
        samples = f["samples"][:]
        snames = set(samples.dtype.names or ())
        band_med: dict[str, float] = {}
        for b in ("g", "r", "i", "z"):
            col = f"flux_{b}"
            if col in snames and len(samples) > 0:
                val = float(np.nanmedian(samples[col]))
                if math.isfinite(val) and val > 0.0:
                    band_med[b] = val
        for row in data:
            band = row["BAND"].decode("ascii", errors="ignore").strip().lower()
            ferr = float(row["FLUXERR_30AU"])
            fmed = band_med.get(band, 0.0)
            if math.isfinite(ferr) and ferr > 0.0 and fmed > 0.0:
                out[int(row["EXPNUM"])] = fmed / ferr
    return out


def _object_color(orb: dict[str, Any] | None, band: str) -> float:
    if band == "r":
        return 0.0
    if orb is not None:
        if band == "g" and orb.get("g-r") is not None:
            return float(orb["g-r"])
        if band == "i" and orb.get("r-i") is not None:
            return -float(orb["r-i"])
        if band == "z" and orb.get("r-z") is not None:
            return -float(orb["r-z"])
    return DEFAULT_COLORS.get(band, 0.0)


def expected_flux_adu(
    expnum: int,
    band: str,
    fwhm: float,
    mad: float,
    orb: dict[str, Any] | None,
    zp_by_exp: dict[str, float],
    zp_by_band: dict[str, float],
    des_snr_by_exp: dict[int, float],
) -> tuple[float, str]:
    """Return (expected_flux_adu, cal_source) with preference: magzero > des_y6 > band_med_zp."""
    b = band.lower()
    exp_s = str(expnum)
    mr = orb.get("m_r") if orb is not None else None
    if exp_s in zp_by_exp and mr is not None and math.isfinite(float(mr)):
        mag_b = float(mr) + _object_color(orb, b)
        return float(10.0 ** (-0.4 * (mag_b - zp_by_exp[exp_s]))), "magzero"
    snr_exp = des_snr_by_exp.get(int(expnum))
    if snr_exp is not None and snr_exp > 0.0 and mad > 0.0:
        sig_nat = max(0.85, float(fwhm) / 2.35482)
        g1d = _gaussian_1d(sig_nat)
        g2_sum = float((g1d * g1d).sum())
        sqrt_gg = math.sqrt(g2_sum * g2_sum)
        return float(snr_exp * mad / max(sqrt_gg, 1e-12)), "des_y6"
    if b in zp_by_band and mr is not None and math.isfinite(float(mr)):
        mag_b = float(mr) + _object_color(orb, b)
        return float(10.0 ** (-0.4 * (mag_b - zp_by_band[b]))), "band_med_zp"
    # Last resort: assume ~2.0 sigma expected single-exposure SNR
    sig_nat = max(0.85, float(fwhm) / 2.35482)
    g1d = _gaussian_1d(sig_nat)
    sqrt_gg = float((g1d * g1d).sum())
    return float(2.0 * max(mad, 1e-6) / max(sqrt_gg, 1e-12)), "fallback"


def load_kbo_dataset(cuts_dir: Path = DEFAULT_CUTS_DIR, *, limit: int | None = None) -> dict[str, list[Path]]:
    """Group cutout .npz paths by object name, rejecting any sealed E2 path."""
    _check_not_e2(str(cuts_dir))
    if not cuts_dir.is_dir():
        raise FileNotFoundError(f"cuts directory not found: {cuts_dir}")
    by_obj: dict[str, list[Path]] = defaultdict(list)
    for p in sorted(cuts_dir.glob("*.npz")):
        _check_not_e2(p.name)
        with np.load(p, allow_pickle=False) as z:
            meta = json.loads(str(z["metadata"]))
        obj = str(meta["obj"]).strip()
        _check_not_e2(obj)
        by_obj[obj].append(p)
    keys = sorted(by_obj)
    if limit is not None and limit > 0:
        keys = keys[:limit]
    return {k: by_obj[k] for k in keys}


def cutout_to_psi_phi(
    image: np.ndarray,
    mask: np.ndarray,
    fwhm: float,
    flux_adu: float,
    x: float,
    y: float,
    *,
    sky: float | None = None,
    mad: float | None = None,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, float, float]:
    """Compute matched-filter (psi_nat, phi_nat, valid_nat, sky, mad) on a native cutout."""
    img = np.asarray(image, dtype=np.float64)
    valid = (np.asarray(mask) == 0) & np.isfinite(img)
    if sky is None or mad is None:
        sky_v, mad_v = _robust_sky_mad(img, valid, x, y)
    else:
        sky_v, mad_v = float(sky), float(mad)
    if mad_v <= 0.0 or flux_adu <= 0.0:
        zeros = np.zeros_like(img, dtype=np.float32)
        return zeros, zeros, np.zeros_like(img, dtype=bool), sky_v, mad_v

    sig_nat = max(0.85, float(fwhm) / 2.35482)
    g1d = _gaussian_1d(sig_nat)
    g2_1d = g1d * g1d

    data = np.where(valid, img - sky_v, 0.0)
    m_f = valid.astype(np.float64)

    c_num = ndi.convolve1d(ndi.convolve1d(data, g1d, axis=1, mode="constant", cval=0.0), g1d, axis=0, mode="constant", cval=0.0)
    c_wt = ndi.convolve1d(ndi.convolve1d(m_f, g1d, axis=1, mode="constant", cval=0.0), g1d, axis=0, mode="constant", cval=0.0)
    c_den = ndi.convolve1d(ndi.convolve1d(m_f, g2_1d, axis=1, mode="constant", cval=0.0), g2_1d, axis=0, mode="constant", cval=0.0)

    ok = (c_wt >= 0.70) & (c_den > 0.0)
    inv_var = 1.0 / (mad_v * mad_v)
    psi_nat = np.where(ok, (c_num * flux_adu) * inv_var, 0.0).astype(np.float32)
    phi_nat = np.where(ok, (c_den * flux_adu * flux_adu) * inv_var, 0.0).astype(np.float32)
    return psi_nat, phi_nat, ok, sky_v, mad_v


def wcs_jacobian_0p5(header_str: str, ra: float, dec: float, x: float, y: float) -> np.ndarray:
    """2x2 Jacobian mapping 0.5-arcsec sky steps (dE_left, dN_up) -> native pixel (dx, dy)."""
    from astropy.io import fits
    from astropy.utils.exceptions import AstropyWarning
    from astropy.wcs import WCS

    fallback = np.array([[-PIX / 0.263, 0.0], [0.0, PIX / 0.263]], dtype=np.float64)
    try:
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", AstropyWarning)
            hdr = fits.Header.fromstring(header_str)
            w = WCS(hdr)
            cos_d = max(math.cos(math.radians(dec)), 1e-6)
            p0 = w.all_world2pix([[ra, dec]], 0)[0]
            # +1 step in dx on the North-up East-left stamp = +0.5 arcsec West = -0.5 arcsec East
            pe = w.all_world2pix([[ra - PIX / 3600.0 / cos_d, dec]], 0)[0]
            # +1 step in dy = +0.5 arcsec North
            pn = w.all_world2pix([[ra, dec + PIX / 3600.0]], 0)[0]
        jac = np.array([[pe[0] - p0[0], pe[1] - p0[1]], [pn[0] - p0[0], pn[1] - p0[1]]], dtype=np.float64)
        det = abs(float(np.linalg.det(jac)))
        if not np.all(np.isfinite(jac)) or det < 0.2 or det > 40.0:
            return fallback
        return jac
    except Exception:
        return fallback


def resample_stamp_0p5(
    psi_nat: np.ndarray,
    phi_nat: np.ndarray,
    valid_nat: np.ndarray,
    x: float,
    y: float,
    jac: np.ndarray,
    half: int = 24,
) -> tuple[np.ndarray, np.ndarray]:
    """Resample native (psi, phi) onto a (2*half+1)^2 stamp at 0.5''/px, zeroing masked pixels."""
    dy, dx = np.mgrid[-half : half + 1, -half : half + 1]
    px = x + dx * jac[0, 0] + dy * jac[1, 0]
    py = y + dx * jac[0, 1] + dy * jac[1, 1]
    coords = [py, px]
    v_res = ndi.map_coordinates(valid_nat.astype(np.float32), coords, order=1, mode="constant", cval=0.0)
    ok = v_res >= 0.99
    psi_res = ndi.map_coordinates(psi_nat, coords, order=1, mode="constant", cval=0.0)
    phi_res = ndi.map_coordinates(phi_nat, coords, order=1, mode="constant", cval=0.0)
    return (
        np.where(ok, psi_res, 0.0).astype(np.float32),
        np.where(ok, np.maximum(phi_res, 0.0), 0.0).astype(np.float32),
    )


def score_and_vet_stamps(
    stamps_psi: list[np.ndarray],
    stamps_phi: list[np.ndarray],
    seasons: list[int],
    cfg=PROD_CFG,
    *,
    cap: float = CAP,
    min_score: float = MIN_SCORE,
) -> dict[str, Any]:
    """Check 1: score per-night 49x49 stamps and apply exact v17_kernel.c ring vetting."""
    half = stamps_psi[0].shape[0] // 2
    yy, xx = np.mgrid[-half : half + 1, -half : half + 1]
    r_arcsec = np.hypot(xx, yy) * PIX
    search_mask = r_arcsec <= 1.5
    ring_mask = (r_arcsec >= 3.5) & (r_arcsec <= 6.5)

    sum_psi_c = np.zeros((2 * half + 1, 2 * half + 1), dtype=np.float64)
    sum_phi = np.zeros_like(sum_psi_c)
    night_rows: list[dict[str, Any]] = []

    for a, b, s in zip(stamps_psi, stamps_phi, seasons):
        a64 = np.asarray(a, dtype=np.float64)
        b64 = np.asarray(b, dtype=np.float64)
        v = (b64 > 0.0) & np.isfinite(a64) & np.isfinite(b64)
        lim = cap * np.sqrt(np.maximum(b64, 0.0))
        ac = np.where(v, np.clip(a64, -lim, lim), 0.0)
        sum_psi_c += ac
        sum_phi += np.where(v, b64, 0.0)
        bc = float(b64[half, half])
        ac_c = float(a64[half, half])
        night_rows.append(
            {
                "season": int(s),
                "psi": ac_c if bc > 0.0 else 0.0,
                "phi": bc if bc > 0.0 else 0.0,
                "snr": (ac_c / math.sqrt(bc)) if bc > 0.0 else None,
            }
        )

    valid_s = sum_phi > 0.0
    z_cap = np.where(valid_s, sum_psi_c / np.sqrt(np.maximum(sum_phi, 1e-30)), -1e9)
    score_center = float(z_cap[half, half]) if valid_s[half, half] else -1e9

    sm = search_mask & valid_s
    if np.any(sm):
        z_masked = np.where(sm, z_cap, -1e9)
        py, px = np.unravel_index(int(np.argmax(z_masked)), z_masked.shape)
        raw_score = float(z_cap[py, px])
        offset_arcsec = float(r_arcsec[py, px])
    else:
        raw_score = -1e9
        offset_arcsec = 0.0

    # Exact v17_kernel.c ring vetting when raw_score >= min_score
    ring_med = 0.0
    ring_mad = 1.0
    vetted_flag = False
    vetted_score = raw_score
    if raw_score >= min_score and (cfg.bg_slack_base is not None or cfg.mad_slack is not None):
        rm = ring_mask & valid_s
        vals = z_cap[rm]
        if vals.size >= 20:
            ring_med = float(np.median(vals))
            ring_mad = float(1.4826 * np.median(np.abs(vals - ring_med)))
        adj = raw_score
        eff_bg = float(cfg.bg_slack_base or 0.0) + float(cfg.bg_slack_slope) * max(0.0, raw_score - 8.0)
        if cfg.bg_slack_base is not None and ring_med > eff_bg:
            adj -= (ring_med - eff_bg)
        if cfg.mad_slack is not None and ring_mad > cfg.mad_slack:
            adj /= (ring_mad / cfg.mad_slack)
        vetted_score = float(adj)
        vetted_flag = True

    seen = [r for r in night_rows if r["phi"] > 0.0]

    def _tot(rs: list[dict[str, Any]]) -> float:
        den = sum(r["phi"] for r in rs)
        return sum(r["psi"] for r in rs) / math.sqrt(den) if den > 0.0 else 0.0

    best = max(seen, key=lambda r: r["snr"], default=None)
    by_s: dict[int, list[dict[str, Any]]] = defaultdict(list)
    for r in seen:
        by_s[r["season"]].append(r)
    path_score = _tot(seen)
    wo_best = _tot([r for r in seen if r is not best])
    season_scores = {s: round(_tot(rs), 2) for s, rs in sorted(by_s.items())}
    steady = bool(
        wo_best >= 0.8 * path_score
        and all(season_scores[s] >= 1.5 for s in by_s if len(by_s[s]) >= 3)
    )

    n_seasons = len(by_s)
    return {
        "n_nights_seen": len(seen),
        "n_seasons": n_seasons,
        "branch": "3s+" if n_seasons >= 3 else ("2s" if n_seasons == 2 else "1s"),
        "score_center": round(score_center, 3) if score_center > -1e8 else None,
        "raw_score": round(raw_score, 3) if raw_score > -1e8 else None,
        "vetted_score": round(vetted_score, 3) if vetted_score > -1e8 else None,
        "ring_delta": round(raw_score - vetted_score, 3) if raw_score > -1e8 else 0.0,
        "ring_med": round(ring_med, 3),
        "ring_mad": round(ring_mad, 3),
        "ring_vetted": vetted_flag,
        "ring_vetoed": bool(raw_score >= min_score and vetted_score < min_score),
        "offset_arcsec": round(offset_arcsec, 3),
        "path_score": round(path_score, 2),
        "without_best_night": round(wo_best, 2),
        "season_scores": season_scores,
        "steady": steady,
        "night_snrs": [r["snr"] for r in night_rows],
    }


def _pick_blank_spots(
    valid: np.ndarray,
    img_z: np.ndarray,
    x: float,
    y: float,
    n_spots: int,
    rng: np.random.Generator,
) -> list[tuple[int, int]]:
    """Pick n_spots quiet, unmasked (bx, by) centers at 18 <= r <= 44 px from (x, y)."""
    h, w = valid.shape
    cands: list[tuple[float, int, int]] = []
    # Stride by 8 px so 11x11 boxes are mostly disjoint
    for by in range(18, h - 18, 8):
        for bx in range(18, w - 18, 8):
            r = math.hypot(bx - x, by - y)
            if r < 18.0 or r > 44.0:
                continue
            box_v = valid[by - 5 : by + 6, bx - 5 : bx + 6]
            if not bool(box_v.all()):
                continue
            box_z = img_z[by - 5 : by + 6, bx - 5 : bx + 6]
            if float(np.max(np.abs(box_z))) >= 3.5:
                continue
            cands.append((float(rng.random()), bx, by))
    cands.sort(key=lambda t: t[0])
    chosen: list[tuple[int, int]] = []
    for _, bx, by in cands:
        if all(math.hypot(bx - cx, by - cy) >= 12.0 for cx, cy in chosen):
            chosen.append((bx, by))
            if len(chosen) >= n_spots:
                break
    return chosen


def _inject_gaussian(
    image: np.ndarray,
    bx: float,
    by: float,
    fwhm: float,
    flux_adu: float,
    gain: float,
    rng: np.random.Generator,
) -> None:
    """In-place subpixel-centered Gaussian PSF injection with optional Poisson shot noise."""
    h, w = image.shape
    sig = max(0.85, float(fwhm) / 2.35482)
    rad = max(5, int(math.ceil(4.0 * sig)))
    x0, x1 = max(0, int(math.floor(bx)) - rad), min(w, int(math.floor(bx)) + rad + 1)
    y0, y1 = max(0, int(math.floor(by)) - rad), min(h, int(math.floor(by)) + rad + 1)
    yy, xx = np.mgrid[y0:y1, x0:x1]
    g = np.exp(-0.5 * (((xx - bx) ** 2 + (yy - by) ** 2) / (sig * sig)))
    g_sum = float(g.sum())
    if g_sum <= 0.0:
        return
    model = g * (flux_adu / g_sum)
    if gain > 0.0 and math.isfinite(gain):
        model = rng.poisson(np.maximum(model * gain, 0.0)).astype(np.float64) / gain
    image[y0:y1, x0:x1] += model.astype(image.dtype, copy=False)


def _stack_point_scores(
    exp_points: list[tuple[int, float, float]],
    *,
    cap: float = CAP,
) -> float | None:
    """Coadd per-exposure (night, psi, phi) into nights, cap at +/-CAP, stack across nights."""
    by_night: dict[int, list[float]] = defaultdict(lambda: [0.0, 0.0])
    for night, p, f in exp_points:
        if f > 0.0 and math.isfinite(p) and math.isfinite(f):
            by_night[int(night)][0] += float(p)
            by_night[int(night)][1] += float(f)
    sp = 0.0
    sf = 0.0
    for p_n, f_n in by_night.values():
        if f_n > 0.0:
            lim = cap * math.sqrt(f_n)
            sp += max(-lim, min(lim, p_n))
            sf += f_n
    return (sp / math.sqrt(sf)) if sf > 0.0 else None


def _summarize_ratio(vals: list[float]) -> dict[str, Any]:
    arr = np.array([v for v in vals if math.isfinite(v)], dtype=np.float64)
    if arr.size == 0:
        return {"n": 0}
    return {
        "n": int(arr.size),
        "p25": round(float(np.percentile(arr, 25)), 3),
        "median": round(float(np.percentile(arr, 50)), 3),
        "p75": round(float(np.percentile(arr, 75)), 3),
    }


def _cap_stamps(stamps_psi: list[np.ndarray], stamps_phi: list[np.ndarray], cap: float = CAP) -> list[np.ndarray]:
    """Clip each night's psi map to +/-cap*sqrt(phi), matching the searcher's stack."""
    out: list[np.ndarray] = []
    for a, b in zip(stamps_psi, stamps_phi):
        lim = cap * np.sqrt(np.maximum(b, 0.0))
        out.append(np.where(b > 0.0, np.clip(a, -lim, lim), 0.0).astype(np.float32))
    return out


def _make_lead(
    lead_id: str,
    ra: float,
    dec: float,
    c1: dict[str, Any],
    phys: dict[str, float],
) -> dict[str, Any]:
    score = float(c1["vetted_score"] if c1["vetted_score"] is not None else -1e9)
    return {
        "id": lead_id,
        "ra": float(ra),
        "dec": float(dec),
        "score": score,
        "raw_score": float(c1["raw_score"] if c1["raw_score"] is not None else -1e9),
        "ring_med": c1["ring_med"],
        "ring_mad": c1["ring_mad"],
        "n_seasons": c1["n_seasons"],
        "branch": c1["branch"],
        "steady": c1["steady"],
        "without_best_night": c1["without_best_night"],
        "cutoff": MIN_SCORE,
        "margin": round(score - MIN_SCORE, 4),
        **phys,
    }


def _summarize_triage(leads: list[dict[str, Any]]) -> dict[str, Any]:
    if not leads:
        return {"n": 0}
    out: dict[str, Any] = {"n": len(leads)}
    for key, use_phys in (("old", False), ("new", True)):
        rows = vl.triage_leads(leads, use_physics=use_phys)
        c = Counter(r["tier"] for r in rows)
        kept = c.get("priority", 0) + c.get("secondary", 0)
        out[key] = {
            "priority": c.get("priority", 0),
            "secondary": c.get("secondary", 0),
            "likely_noise": c.get("likely_noise", 0),
            "kept_ps": kept,
            "kept_pct": round(100.0 * kept / len(leads), 1),
            "flags": {f: sum(f in r["flags"] for r in rows) for f in FLAG_NAMES},
        }
    return out


def analyze_object(
    obj: str,
    paths: list[Path],
    orb: dict[str, Any] | None,
    zp_by_exp: dict[str, float],
    zp_by_band: dict[str, float],
    des_y6_dir: Path,
    *,
    allowed_bands: str = "griz",
    n_fakes: int = 8,
    min_nights: int = 4,
    n_fake_stamps: int = 2,
) -> dict[str, Any] | None:
    """Run Checks 1, 2, and 3 data extraction for one real KBO."""
    from astropy.io import fits

    des_snr_by_exp = load_des_y6_snr_map(obj, des_y6_dir)
    allowed = set(allowed_bands.lower())
    exps: list[dict[str, Any]] = []
    cal_counts: Counter[str] = Counter()

    for p in paths:
        with np.load(p, allow_pickle=False) as z:
            meta = json.loads(str(z["metadata"]))
            band = str(meta.get("band", "")).lower()
            if band not in allowed:
                continue
            image = np.asarray(z["image"], dtype=np.float32)
            mask = np.asarray(z["mask"])
            x = float(z["x"])
            y = float(z["y"])
            hdr_str = str(z["header"])
        hdr = fits.Header.fromstring(hdr_str)
        fwhm = float(hdr.get("FWHM", 0.0) or 0.0)
        if fwhm <= 0.0:
            continue
        valid = (mask == 0) & np.isfinite(image)
        sky, mad = _robust_sky_mad(image, valid, x, y)
        if mad <= 0.0:
            continue
        expnum = int(meta["exp"])
        flux_adu, cal_src = expected_flux_adu(
            expnum, band, fwhm, mad, orb, zp_by_exp, zp_by_band, des_snr_by_exp
        )
        cal_counts[cal_src] += 1
        psi_nat, phi_nat, ok_nat, sky, mad = cutout_to_psi_phi(
            image, mask, fwhm, flux_adu, x, y, sky=sky, mad=mad
        )
        jac = wcs_jacobian_0p5(hdr_str, float(meta["ra"]), float(meta["dec"]), x, y)
        psi_49, phi_49 = resample_stamp_0p5(psi_nat, phi_nat, ok_nat, x, y, jac)
        gain = float(hdr.get("GAINA") or hdr.get("GAINB") or 4.0)
        exps.append(
            {
                "exp": expnum,
                "night": int(meta["night"]),
                "season": int(meta["season"]),
                "band": band,
                "ra": float(meta["ra"]),
                "dec": float(meta["dec"]),
                "fwhm": fwhm,
                "flux_adu": flux_adu,
                "cal_src": cal_src,
                "sky": sky,
                "mad": mad,
                "gain": gain,
                "x": x,
                "y": y,
                "jac": jac,
                "image": image,
                "mask": mask,
                "valid": valid,
                "psi_nat": psi_nat,
                "phi_nat": phi_nat,
                "ok_nat": ok_nat,
                "psi_49": psi_49,
                "phi_49": phi_49,
            }
        )

    if not exps:
        return None

    # Group into nights
    by_night: dict[int, list[dict[str, Any]]] = defaultdict(list)
    for e in exps:
        by_night[e["night"]].append(e)
    nights_sorted = sorted(by_night)
    if len(nights_sorted) < min_nights:
        return None

    def _build_night_stamps(subset: dict[int, list[dict[str, Any]]]):
        ns_psi, ns_phi, ns_seas = [], [], []
        for nt in sorted(subset):
            es = subset[nt]
            ns_psi.append(np.sum([e["psi_49"] for e in es], axis=0, dtype=np.float32))
            ns_phi.append(np.sum([e["phi_49"] for e in es], axis=0, dtype=np.float32))
            ns_seas.append(int(es[0]["season"]))
        return ns_psi, ns_phi, ns_seas

    # Check 1 (griz / allowed_bands)
    stamps_psi, stamps_phi, night_seasons = _build_night_stamps(by_night)
    c1 = score_and_vet_stamps(stamps_psi, stamps_phi, night_seasons, PROD_CFG)

    # Check 1 (riz only, when allowed includes g)
    c1_riz = None
    if "g" in allowed:
        by_night_riz: dict[int, list[dict[str, Any]]] = defaultdict(list)
        for e in exps:
            if e["band"] in ("r", "i", "z"):
                by_night_riz[e["night"]].append(e)
        if len(by_night_riz) >= min_nights:
            rp, rf, rs = _build_night_stamps(by_night_riz)
            c1_riz = score_and_vet_stamps(rp, rf, rs, PROD_CFG)

    # Check 2: real-vs-synthetic calibration on quiet blank spots
    blank_pts: list[list[tuple[int, float, float]]] = [[] for _ in range(n_fakes)]
    fake_pts: list[list[tuple[int, float, float]]] = [[] for _ in range(n_fakes)]
    fake_pts_zp: list[list[tuple[int, float, float]]] = [[] for _ in range(n_fakes)]
    real_pts_zp: list[tuple[int, float, float]] = []
    fake_stamps_psi: list[dict[int, np.ndarray]] = [defaultdict(lambda: np.zeros((49, 49), dtype=np.float32)) for _ in range(min(n_fake_stamps, n_fakes))]
    fake_stamps_phi: list[dict[int, np.ndarray]] = [defaultdict(lambda: np.zeros((49, 49), dtype=np.float32)) for _ in range(min(n_fake_stamps, n_fakes))]
    fake_seasons: dict[int, int] = {nt: int(by_night[nt][0]["season"]) for nt in nights_sorted}

    for e in exps:
        seed = int.from_bytes(hashlib.sha256(f"kbo-sanity-{obj}-{e['exp']}".encode()).digest()[:8], "little")
        rng = np.random.default_rng(seed)
        img_z = np.where(e["valid"], (e["image"] - e["sky"]) / e["mad"], 0.0)
        spots = _pick_blank_spots(e["valid"], img_z, e["x"], e["y"], n_fakes, rng)
        if not spots:
            continue
        is_zp = e["cal_src"] == "magzero"
        if is_zp:
            real_pts_zp.append((e["night"], float(e["psi_49"][24, 24]), float(e["phi_49"][24, 24])))

        for j, (bx, by) in enumerate(spots):
            blank_pts[j].append((e["night"], float(e["psi_nat"][by, bx]), float(e["phi_nat"][by, bx])))
            img_copy = e["image"].copy()
            _inject_gaussian(img_copy, float(bx), float(by), e["fwhm"], e["flux_adu"], e["gain"], rng)
            f_psi, f_phi, f_ok, _, _ = cutout_to_psi_phi(
                img_copy, e["mask"], e["fwhm"], e["flux_adu"], float(bx), float(by), sky=e["sky"], mad=e["mad"]
            )
            fake_pts[j].append((e["night"], float(f_psi[by, bx]), float(f_phi[by, bx])))
            if is_zp:
                fake_pts_zp[j].append((e["night"], float(f_psi[by, bx]), float(f_phi[by, bx])))
            if j < len(fake_stamps_psi):
                fp49, ff49 = resample_stamp_0p5(f_psi, f_phi, f_ok, float(bx), float(by), e["jac"])
                fake_stamps_psi[j][e["night"]] += fp49
                fake_stamps_phi[j][e["night"]] += ff49

    blank_scores = [v for pts in blank_pts if (v := _stack_point_scores(pts)) is not None]
    fake_scores = [v for pts in fake_pts if (v := _stack_point_scores(pts)) is not None]
    fake_median = float(np.median(fake_scores)) if fake_scores else None
    real_center = c1["score_center"]
    real_to_fake = (
        round(real_center / fake_median, 3)
        if real_center is not None and fake_median is not None and fake_median > 0.5
        else None
    )

    zp_nights = len({nt for nt, _, _ in real_pts_zp})
    zp_real_score = _stack_point_scores(real_pts_zp) if zp_nights >= min_nights else None
    zp_fake_scores = [v for pts in fake_pts_zp if (v := _stack_point_scores(pts)) is not None] if zp_nights >= min_nights else []
    zp_fake_med = float(np.median(zp_fake_scores)) if zp_fake_scores else None
    zp_ratio = (
        round(zp_real_score / zp_fake_med, 3)
        if zp_real_score is not None and zp_fake_med is not None and zp_fake_med > 0.5
        else None
    )

    # Check 3: verifier lead dicts (capped primary for unsubtracted cutouts + unclipped diagnostic)
    stamps_psi_cap = _cap_stamps(stamps_psi, stamps_phi)
    phys_cap = ms17.stamp_physics(stamps_psi_cap, stamps_phi, c1["night_snrs"])
    phys_raw = ms17.stamp_physics(stamps_psi, stamps_phi, c1["night_snrs"])
    real_lead = _make_lead(obj, exps[0]["ra"], exps[0]["dec"], c1, phys_cap)
    real_lead_raw = _make_lead(obj, exps[0]["ra"], exps[0]["dec"], c1, phys_raw)

    fake_leads: list[dict[str, Any]] = []
    fake_leads_raw: list[dict[str, Any]] = []
    for j in range(len(fake_stamps_psi)):
        nts = sorted(fake_stamps_psi[j])
        if len(nts) < min_nights:
            continue
        f_sp = [fake_stamps_psi[j][nt] for nt in nts]
        f_sf = [fake_stamps_phi[j][nt] for nt in nts]
        f_ss = [fake_seasons[nt] for nt in nts]
        fc1 = score_and_vet_stamps(f_sp, f_sf, f_ss, PROD_CFG)
        fphys_cap = ms17.stamp_physics(_cap_stamps(f_sp, f_sf), f_sf, fc1["night_snrs"])
        fphys_raw = ms17.stamp_physics(f_sp, f_sf, fc1["night_snrs"])
        fake_leads.append(_make_lead(f"{obj}_fake{j}", exps[0]["ra"], exps[0]["dec"], fc1, fphys_cap))
        fake_leads_raw.append(_make_lead(f"{obj}_fake{j}", exps[0]["ra"], exps[0]["dec"], fc1, fphys_raw))

    return {
        "obj": obj,
        "m_r": orb.get("m_r") if orb else None,
        "amp": orb.get("amp") if orb else None,
        "d_au": orb.get("d") if orb else None,
        "class": orb.get("class", "") if orb else "",
        "n_exps": len(exps),
        "n_nights": len(nights_sorted),
        "n_seasons": c1["n_seasons"],
        "cal_counts": dict(cal_counts),
        "c1_griz": {k: v for k, v in c1.items() if k != "night_snrs"},
        "c1_riz": ({k: v for k, v in c1_riz.items() if k != "night_snrs"} if c1_riz else None),
        "c2": {
            "real_center": real_center,
            "fake_median": round(fake_median, 3) if fake_median is not None else None,
            "fake_scores": [round(v, 3) for v in fake_scores],
            "blank_std": round(float(np.std(blank_scores)), 3) if len(blank_scores) >= 2 else None,
            "blank_median": round(float(np.median(blank_scores)), 3) if blank_scores else None,
            "real_to_fake": real_to_fake,
            "zp_nights": zp_nights,
            "zp_real_score": round(zp_real_score, 3) if zp_real_score is not None else None,
            "zp_fake_median": round(zp_fake_med, 3) if zp_fake_med is not None else None,
            "zp_real_to_fake": zp_ratio,
        },
        "real_lead": real_lead,
        "real_lead_raw": real_lead_raw,
        "fake_leads": fake_leads,
        "fake_leads_raw": fake_leads_raw,
    }


def _format_report(summary: dict[str, Any]) -> str:
    c1 = summary["check1"]
    c2 = summary["check2"]
    c3 = summary["check3"]
    lines = [
        "# Real Faint-KBO Sanity Check (`kbo_sanity.py`)",
        "",
        f"- **Preset:** `{summary['preset']}` (`CAP={CAP}`, `min_score={MIN_SCORE}`)",
        f"- **Objects analyzed:** {summary['n_objects']} ({summary['total_exps']} exposures, {summary['runtime_s']:.1f} s)",
        f"- **Calibration sources:** `{summary['cal_sources']}`",
        "",
        "## Check 1 — Core Scoring & Ring Vetting",
        "",
        "| Bands | N | Raw ≥ 6.0 | Vetted ≥ 6.0 | Ring vetoed | Raw med | Vetted med | `ring_med` p50 | `ring_mad` p50 |",
        "|---|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for tag in ("griz", "riz"):
        if tag not in c1 or c1[tag]["n"] == 0:
            continue
        r = c1[tag]
        lines.append(
            f"| `{tag}` | {r['n']} | {r['raw_ge_6']} | {r['vet_ge_6']} | {r['ring_vetoed']} "
            f"| {r['raw_med']:.2f} | {r['vet_med']:.2f} | {r['ring_med_p50']:.3f} | {r['ring_mad_p50']:.3f} |"
        )
    if c1["griz"].get("vetoed_objects"):
        lines.append("")
        lines.append("**Ring-vetoed KBOs (`griz`):** " + ", ".join(c1["griz"]["vetoed_objects"]))

    lines += [
        "",
        "## Check 2 — Real-vs-Synthetic Calibration",
        "",
        f"- **Overall `real / fake_median`:** n={c2['overall']['n']}, "
        f"p25={c2['overall'].get('p25')}, **median={c2['overall'].get('median')}**, p75={c2['overall'].get('p75')}",
        f"- **`MAGZERO`-only `real / fake_median`:** n={c2['magzero_only']['n']}, "
        f"p25={c2['magzero_only'].get('p25')}, **median={c2['magzero_only'].get('median')}**, p75={c2['magzero_only'].get('p75')}",
        f"- **Blank controls:** median={c2.get('blank_med')}, std={c2.get('blank_std')}",
        "",
        "| `m_r` bin | N | p25 | median | p75 |",
        "|---|---:|---:|---:|---:|",
    ]
    for label, st in c2["by_mag"].items():
        if st["n"]:
            lines.append(f"| `{label}` | {st['n']} | {st['p25']:.3f} | {st['median']:.3f} | {st['p75']:.3f} |")

    lines += [
        "",
        "| Lightcurve `amp` bin | N | p25 | median | p75 |",
        "|---|---:|---:|---:|---:|",
    ]
    for label, st in c2["by_amp"].items():
        if st["n"]:
            lines.append(f"| `{label}` | {st['n']} | {st['p25']:.3f} | {st['median']:.3f} | {st['p75']:.3f} |")

    lines += [
        "",
        "## Check 3 — Production Verifier (`stamp_physics` + `verify_leads.triage_leads`)",
        "",
        "Raw cutouts are not template-subtracted, so primary rows cap each night's stamp at `±CAP` (`±4.0σ`) matching the searcher's stack; unclipped rows are shown as a diagnostic.",
        "",
        "| Group | N | New kept (`pri+sec`) | `priority` | `secondary` | `likely_noise` | Old kept |",
        "|---|---:|---:|---:|---:|---:|---:|",
    ]
    for label, pretty in (
        ("real_ge_6", "real_ge_6 (capped)"),
        ("real_ge_7", "real_ge_7 (capped)"),
        ("fakes_ge_6", "fakes_ge_6 (capped)"),
        ("real_ge_6_raw", "real_ge_6 (unclipped)"),
        ("fakes_ge_6_raw", "fakes_ge_6 (unclipped)"),
    ):
        st = c3.get(label, {"n": 0})
        if st["n"] == 0:
            continue
        nw, od = st["new"], st["old"]
        lines.append(
            f"| `{pretty}` | {st['n']} | **{nw['kept_ps']}/{st['n']} ({nw['kept_pct']:.1f}%)** "
            f"| {nw['priority']} | {nw['secondary']} | {nw['likely_noise']} "
            f"| {od['kept_ps']}/{st['n']} ({od['kept_pct']:.1f}%) |"
        )
    if c3["real_ge_6"]["n"]:
        lines.append("")
        lines.append(f"**Real KBO flags (`>=6.0`, capped):** `{c3['real_ge_6']['new']['flags']}`")
    if c3["real_rejected"]:
        lines += [
            "",
            "### Real KBOs marked `likely_noise` (`score >= 6.0`, capped)",
            "",
            "| Object | `m_r` | Score | Flags | `edge_mask` | `dipole` | `min_z` | `psf_sigma` | `psf_bg_med` | `psf_rchi2` |",
            "|---|---:|---:|---|---:|---:|---:|---:|---:|---:|",
        ]
        for r in c3["real_rejected"]:
            lines.append(
                f"| {r['id']} | {r.get('m_r')} | {r['score']:.2f} | `{r['flags']}` "
                f"| {r['edge_mask_frac']:.3f} | {r['dipole_ratio']:.3f} | {r['stamp_min_z']:.2f} "
                f"| {r['psf_sigma']:.2f} | {r['psf_bg_med']:.3f} | {r['psf_rchi2']:.2f} |"
            )
    return "\n".join(lines) + "\n"


def run_sanity(
    cuts_dir: Path = DEFAULT_CUTS_DIR,
    hdr_dir: Path = DEFAULT_HDR_DIR,
    out_dir: Path = DEFAULT_OUT_DIR,
    orbits_path: Path = DEFAULT_ORBITS,
    des_y6_dir: Path = DEFAULT_DES_Y6,
    *,
    bands: str = "griz",
    n_fakes: int = 8,
    min_nights: int = 4,
    limit: int | None = None,
) -> dict[str, Any]:
    t0 = time.monotonic()
    _check_not_e2(str(cuts_dir))
    _check_not_e2(str(out_dir))
    out_dir.mkdir(parents=True, exist_ok=True)

    by_obj = load_kbo_dataset(cuts_dir, limit=limit)
    orbits = load_orbits(orbits_path)
    zp_by_exp, zp_by_band = load_hdr_zeropoints(hdr_dir)

    results: list[dict[str, Any]] = []
    cal_sources: Counter[str] = Counter()
    for obj, paths in by_obj.items():
        res = analyze_object(
            obj,
            paths,
            orbits.get(obj),
            zp_by_exp,
            zp_by_band,
            des_y6_dir,
            allowed_bands=bands,
            n_fakes=n_fakes,
            min_nights=min_nights,
        )
        if res is None:
            continue
        results.append(res)
        cal_sources.update(res["cal_counts"])

    def _agg_c1(key: str) -> dict[str, Any]:
        sub = [r[key] for r in results if r.get(key) is not None]
        if not sub:
            return {"n": 0}
        raws = [x["raw_score"] for x in sub if x["raw_score"] is not None]
        vets = [x["vetted_score"] for x in sub if x["vetted_score"] is not None]
        vetoed = [r["obj"] for r in results if r.get(key) is not None and r[key]["ring_vetoed"]]
        return {
            "n": len(sub),
            "raw_ge_6": sum(1 for v in raws if v >= MIN_SCORE),
            "vet_ge_6": sum(1 for v in vets if v >= MIN_SCORE),
            "ring_vetoed": len(vetoed),
            "vetoed_objects": vetoed,
            "raw_med": round(float(np.median(raws)), 3) if raws else 0.0,
            "vet_med": round(float(np.median(vets)), 3) if vets else 0.0,
            "ring_med_p50": round(float(np.median([x["ring_med"] for x in sub])), 3),
            "ring_mad_p50": round(float(np.median([x["ring_mad"] for x in sub])), 3),
        }

    # Check 2 aggregations
    all_ratios = [r["c2"]["real_to_fake"] for r in results if r["c2"]["real_to_fake"] is not None]
    zp_ratios = [r["c2"]["zp_real_to_fake"] for r in results if r["c2"]["zp_real_to_fake"] is not None]
    blank_all = [r["c2"]["blank_median"] for r in results if r["c2"]["blank_median"] is not None]
    blank_stds = [r["c2"]["blank_std"] for r in results if r["c2"]["blank_std"] is not None]

    by_mag: dict[str, dict[str, Any]] = {}
    for label, lo, hi in (("24.0-24.1", 24.0, 24.1), ("24.1-24.2", 24.1, 24.2), ("24.2-24.4", 24.2, 24.4), ("24.4+", 24.4, 30.0)):
        vals = [
            r["c2"]["real_to_fake"]
            for r in results
            if r["c2"]["real_to_fake"] is not None and r["m_r"] is not None and lo <= r["m_r"] < hi
        ]
        by_mag[label] = _summarize_ratio(vals)

    by_amp: dict[str, dict[str, Any]] = {}
    for label, lo, hi in (("amp<0.2", 0.0, 0.2), ("0.2-0.4", 0.2, 0.4), ("amp>=0.4", 0.4, 9.9)):
        vals = [
            r["c2"]["real_to_fake"]
            for r in results
            if r["c2"]["real_to_fake"] is not None and r["amp"] is not None and lo <= r["amp"] < hi
        ]
        by_amp[label] = _summarize_ratio(vals)

    # Check 3 aggregations
    real_ge_6 = [r["real_lead"] for r in results if r["real_lead"]["score"] >= MIN_SCORE]
    real_ge_7 = [r["real_lead"] for r in results if r["real_lead"]["score"] >= 7.0]
    fakes_ge_6 = [fl for r in results for fl in r["fake_leads"] if fl["score"] >= MIN_SCORE]
    real_ge_6_raw = [r["real_lead_raw"] for r in results if r["real_lead_raw"]["score"] >= MIN_SCORE]
    fakes_ge_6_raw = [fl for r in results for fl in r["fake_leads_raw"] if fl["score"] >= MIN_SCORE]
    real_triage_new = vl.triage_leads(real_ge_6, use_physics=True)
    mr_map = {r["obj"]: r["m_r"] for r in results}
    real_rejected = [
        {**row, "m_r": round(mr_map[row["id"]], 2) if mr_map.get(row["id"]) is not None else None}
        for row in real_triage_new
        if row["tier"] == "likely_noise"
    ]

    summary: dict[str, Any] = {
        "preset": PROD_PRESET_NAME,
        "cuts_dir": str(cuts_dir),
        "n_objects": len(results),
        "total_exps": sum(r["n_exps"] for r in results),
        "cal_sources": dict(cal_sources),
        "runtime_s": round(time.monotonic() - t0, 2),
        "check1": {"griz": _agg_c1("c1_griz"), "riz": _agg_c1("c1_riz")},
        "check2": {
            "overall": _summarize_ratio(all_ratios),
            "magzero_only": _summarize_ratio(zp_ratios),
            "blank_med": round(float(np.median(blank_all)), 3) if blank_all else None,
            "blank_std": round(float(np.median(blank_stds)), 3) if blank_stds else None,
            "by_mag": by_mag,
            "by_amp": by_amp,
        },
        "check3": {
            "real_ge_6": _summarize_triage(real_ge_6),
            "real_ge_7": _summarize_triage(real_ge_7),
            "fakes_ge_6": _summarize_triage(fakes_ge_6),
            "real_ge_6_raw": _summarize_triage(real_ge_6_raw),
            "fakes_ge_6_raw": _summarize_triage(fakes_ge_6_raw),
            "real_rejected": real_rejected,
        },
        "objects": [
            {k: v for k, v in r.items() if k not in ("real_lead", "real_lead_raw", "fake_leads", "fake_leads_raw")}
            for r in results
        ],
    }

    report_md = _format_report(summary)
    (out_dir / "summary.json").write_text(json.dumps(summary, indent=2) + "\n")
    (out_dir / "report.md").write_text(report_md)
    print(report_md)
    return summary


def main(argv: list[str] | None = None) -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--cuts-dir", type=Path, default=DEFAULT_CUTS_DIR)
    ap.add_argument("--hdr-dir", type=Path, default=DEFAULT_HDR_DIR)
    ap.add_argument("--out-dir", type=Path, default=DEFAULT_OUT_DIR)
    ap.add_argument("--orbits", type=Path, default=DEFAULT_ORBITS)
    ap.add_argument("--des-y6-dir", type=Path, default=DEFAULT_DES_Y6)
    ap.add_argument("--bands", default="griz")
    ap.add_argument("--fakes", type=int, default=8)
    ap.add_argument("--min-nights", type=int, default=4)
    ap.add_argument("--limit", type=int, default=None)
    args = ap.parse_args(argv)
    run_sanity(
        cuts_dir=args.cuts_dir,
        hdr_dir=args.hdr_dir,
        out_dir=args.out_dir,
        orbits_path=args.orbits,
        des_y6_dir=args.des_y6_dir,
        bands=args.bands,
        n_fakes=args.fakes,
        min_nights=args.min_nights,
        limit=args.limit,
    )


if __name__ == "__main__":
    main()
