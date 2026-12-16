"""Empirical real-star PSF stamp extraction and realistic source injection."""

from __future__ import annotations

from dataclasses import dataclass
import os
from pathlib import Path
import threading

import numpy as np
from astropy.io import fits
from scipy import ndimage

SIG2FWHM = 2.354820045
MOFFAT_BETA = 3.5


@dataclass
class StarStamp:
    x_ccd: float
    y_ccd: float
    cx_offset: float
    cy_offset: float
    fwhm_meas: float
    ellipticity: float
    stamp: np.ndarray  # shape (2*R+1, 2*R+1), normalized sum == 1.0


@dataclass
class StarLibrary:
    stars: list[StarStamp]
    fwhm_px: float
    radius: int
    sigma_sky: float
    used_fallback: bool = False

    def summary(self) -> dict:
        if not self.stars:
            return dict(
                n_stars=0,
                fwhm_header_px=float(self.fwhm_px),
                fwhm_med_px=None,
                ell_med=None,
                sigma_sky=float(self.sigma_sky),
                used_fallback=True,
            )
        return dict(
            n_stars=len(self.stars),
            fwhm_header_px=float(self.fwhm_px),
            fwhm_med_px=float(np.median([s.fwhm_meas for s in self.stars])),
            ell_med=float(np.median([s.ellipticity for s in self.stars])),
            sigma_sky=float(self.sigma_sky),
            used_fallback=False,
        )


def _measure_moments(patch: np.ndarray, fwhm_px: float, radius: int) -> tuple[float, float, float, float] | None:
    """Iterative centroid and Gaussian-weighted second moments (deconvolved for window)."""
    h, w = patch.shape
    yy, xx = np.mgrid[0:h, 0:w]
    cx, cy = float(radius), float(radius)
    ap_r = max(2.0 * fwhm_px, 4.0)
    for _ in range(2):
        r2 = (xx - cx) ** 2 + (yy - cy) ** 2
        m = (r2 <= ap_r * ap_r) & (patch > 0)
        if m.sum() < 5:
            return None
        wt = patch[m]
        s = float(wt.sum())
        if s <= 0:
            return None
        cx = float((xx[m] * wt).sum() / s)
        cy = float((yy[m] * wt).sum() / s)
        if abs(cx - radius) > 2.5 or abs(cy - radius) > 2.5:
            return None

    sig_w = max(1.5 * fwhm_px / SIG2FWHM, 2.5)
    r2 = (xx - cx) ** 2 + (yy - cy) ** 2
    g = np.exp(-0.5 * r2 / (sig_w * sig_w))
    wt = np.maximum(patch, 0.0) * g
    s = float(wt.sum())
    if s <= 0:
        return None
    dx = xx - cx
    dy = yy - cy
    ixx = float((wt * dx * dx).sum() / s)
    iyy = float((wt * dy * dy).sum() / s)
    ixy = float((wt * dx * dy).sum() / s)
    trace = ixx + iyy
    if trace <= 0:
        return None
    ell = float(np.hypot(ixx - iyy, 2.0 * ixy) / trace)
    sig_meas2 = 0.5 * trace
    inv_sig2 = (1.0 / max(sig_meas2, 1e-6)) - (1.0 / (sig_w * sig_w))
    if inv_sig2 <= 0:
        sig_psf = np.sqrt(sig_meas2)
    else:
        sig_psf = np.sqrt(1.0 / inv_sig2)
    fwhm_meas = float(sig_psf * SIG2FWHM)
    return cx - radius, cy - radius, fwhm_meas, ell


def extract_star_library(
    img_sub: np.ndarray,
    fwhm_px: float,
    saturate_sub: float,
    radius: int = 15,
    max_stars: int = 30,
) -> StarLibrary:
    """Extract clean, isolated, unsaturated real-star stamps from a background-subtracted CCD."""
    valid = np.isfinite(img_sub)
    if valid.sum() < 1000:
        return StarLibrary([], float(fwhm_px), radius, float("nan"), used_fallback=True)

    vals = img_sub[valid]
    med = float(np.median(vals))
    sigma_sky = float(1.4826 * np.median(np.abs(vals - med)))
    if not np.isfinite(sigma_sky) or sigma_sky <= 0:
        return StarLibrary([], float(fwhm_px), radius, float(sigma_sky), used_fallback=True)

    filled = np.where(valid, img_sub, -np.inf)
    mxf = ndimage.maximum_filter(filled, size=21)
    margin = radius + 8
    ny, nx = img_sub.shape
    hi_cut = 0.45 * float(saturate_sub)

    yy_grid, xx_grid = np.mgrid[0 : 2 * radius + 1, 0 : 2 * radius + 1]
    rr_grid = np.hypot(xx_grid - radius, yy_grid - radius)
    r_ann_in = max(3.5 * fwhm_px, radius - 4.0)
    ann_mask = (rr_grid >= r_ann_in) & (rr_grid <= radius)
    if ann_mask.sum() < 16:
        ann_mask = (rr_grid >= radius - 3.0) & (rr_grid <= radius)

    # Smooth cosine apodization over outermost 2.5 px
    taper = np.ones_like(rr_grid, dtype=np.float64)
    t_lo = radius - 2.5
    in_taper = (rr_grid > t_lo) & (rr_grid <= radius)
    taper[in_taper] = 0.5 * (1.0 + np.cos(np.pi * (rr_grid[in_taper] - t_lo) / 2.5))
    taper[rr_grid > radius] = 0.0

    def collect(snr_floor: float) -> list[StarStamp]:
        lo_cut = snr_floor * sigma_sky
        if hi_cut <= lo_cut:
            return []
        is_peak = (filled == mxf) & (filled >= lo_cut) & (filled <= hi_cut)
        is_peak[:margin, :] = False
        is_peak[-margin:, :] = False
        is_peak[:, :margin] = False
        is_peak[:, -margin:] = False
        ys, xs = np.nonzero(is_peak)
        # Sort brightest-first (within unsaturated range) and cap candidate inspection
        order = np.argsort(filled[ys, xs])[::-1][:400]
        found: list[StarStamp] = []
        for idx in order:
            y0, x0 = int(ys[idx]), int(xs[idx])
            patch = img_sub[y0 - radius : y0 + radius + 1, x0 - radius : x0 + radius + 1]
            if not np.all(np.isfinite(patch)):
                continue
            ann = patch[ann_mask]
            ann_med = float(np.median(ann))
            if abs(ann_med) > 2.0 * sigma_sky:
                continue
            if float(np.max(ann) - ann_med) > 5.0 * sigma_sky:
                continue
            sub = patch.astype(np.float64) - ann_med
            mom = _measure_moments(sub, fwhm_px, radius)
            if mom is None:
                continue
            cx_off, cy_off, fwhm_meas, ell = mom
            if ell >= 0.25:
                continue
            if not (0.65 * fwhm_px <= fwhm_meas <= 1.45 * fwhm_px):
                continue
            stamp = sub * taper
            total = float(stamp.sum())
            if total <= 0:
                continue
            stamp /= total
            found.append(
                StarStamp(
                    x_ccd=float(x0),
                    y_ccd=float(y0),
                    cx_offset=cx_off,
                    cy_offset=cy_off,
                    fwhm_meas=fwhm_meas,
                    ellipticity=ell,
                    stamp=stamp.astype(np.float32),
                )
            )
        return found

    candidates = collect(40.0)
    if len(candidates) < 6:
        candidates = collect(20.0)
    if not candidates:
        return StarLibrary([], float(fwhm_px), radius, sigma_sky, used_fallback=True)

    fwhm_med = float(np.median([c.fwhm_meas for c in candidates]))
    clean = [c for c in candidates if 0.82 * fwhm_med <= c.fwhm_meas <= 1.18 * fwhm_med]
    if not clean:
        clean = candidates
    clean.sort(key=lambda c: abs(c.fwhm_meas - fwhm_med))
    clean = clean[:max_stars]
    return StarLibrary(clean, float(fwhm_px), radius, sigma_sky, used_fallback=False)


def _moffat_stamp(radius: int, fwhm_px: float, dx: float, dy: float) -> np.ndarray:
    """Fallback unit-flux Moffat stamp centered at (radius + dx, radius + dy)."""
    yy, xx = np.mgrid[0 : 2 * radius + 1, 0 : 2 * radius + 1]
    a2 = (fwhm_px / 2.0) ** 2 / (2.0 ** (1.0 / MOFFAT_BETA) - 1.0)
    out = np.zeros((2 * radius + 1, 2 * radius + 1), dtype=np.float64)
    for oy in (-0.25, 0.25):
        for ox in (-0.25, 0.25):
            r2 = (xx + ox - (radius + dx)) ** 2 + (yy + oy - (radius + dy)) ** 2
            out += (MOFFAT_BETA - 1.0) / (4.0 * np.pi * a2) * (1.0 + r2 / a2) ** (-MOFFAT_BETA)
    s = float(out.sum())
    return (out / s) if s > 0 else out


def render_star_stamp(
    img: np.ndarray,
    x: float,
    y: float,
    flux: float,
    library: StarLibrary,
    rng: np.random.Generator | None = None,
    gain_e_per_adu: float | None = None,
    flux_scale_to_adu: float = 1.0,
) -> bool:
    """Inject one source at fractional (x, y) using the nearest real star stamp + Poisson noise.

    Returns True if the source overlapped the image, False otherwise.
    """
    radius = library.radius
    ny, nx = img.shape
    if x < -radius or x >= nx + radius or y < -radius or y >= ny + radius:
        return False

    ix, iy = int(round(x)), int(round(y))
    frac_x, frac_y = float(x - ix), float(y - iy)

    if library.stars:
        star = min(library.stars, key=lambda s: (s.x_ccd - x) ** 2 + (s.y_ccd - y) ** 2)
        dx = frac_x - star.cx_offset
        dy = frac_y - star.cy_offset
        shifted = ndimage.shift(star.stamp.astype(np.float64), (dy, dx), order=3, mode="constant", cval=0.0)
        # Suppress tiny cubic ringing in far outer wing and renormalize
        yy, xx = np.mgrid[0 : 2 * radius + 1, 0 : 2 * radius + 1]
        far = np.hypot(xx - (radius + frac_x), yy - (radius + frac_y)) > 3.0 * library.fwhm_px
        shifted[far & (shifted < 0)] = 0.0
        total = float(shifted.sum())
        if total <= 0:
            shifted = _moffat_stamp(radius, library.fwhm_px, frac_x, frac_y)
        else:
            shifted /= total
    else:
        shifted = _moffat_stamp(radius, library.fwhm_px, frac_x, frac_y)

    sig = float(flux) * shifted
    if rng is not None and gain_e_per_adu is not None and gain_e_per_adu > 0 and flux_scale_to_adu > 0:
        e_factor = float(gain_e_per_adu) * float(flux_scale_to_adu)
        pos = sig > 0
        if np.any(pos):
            lam = sig[pos] * e_factor
            noisy_e = rng.poisson(lam)
            sig = sig.copy()
            sig[pos] = noisy_e / e_factor

    # Overlap slice between stamp and image
    l_img, r_img = max(0, ix - radius), min(nx, ix + radius + 1)
    b_img, t_img = max(0, iy - radius), min(ny, iy + radius + 1)
    if l_img >= r_img or b_img >= t_img:
        return False
    l_st = l_img - (ix - radius)
    r_st = l_st + (r_img - l_img)
    b_st = b_img - (iy - radius)
    t_st = b_st + (t_img - b_img)

    patch = img[b_img:t_img, l_img:r_img]
    add = sig[b_st:t_st, l_st:r_st].astype(img.dtype, copy=False)
    finite = np.isfinite(patch)
    patch[finite] += add[finite]
    return True


def extract_dq_flags(fm_path: str | Path, xs: np.ndarray, ys: np.ndarray, masked: np.ndarray | None = None) -> dict[int, int]:
    """Read integer DQ mask codes at (round(y), round(x)) for in-bounds fake indices.

    masked is the image with every pixel of nonzero DQ set to NaN. A pixel that is still finite has code 0, so
    the mask file is opened only for the others.
    """
    fm_path = Path(fm_path)
    if not fm_path.is_file():
        return {}
    if masked is not None:
        ny, nx = masked.shape
        at = {i: (int(round(float(y))), int(round(float(x)))) for i, (x, y) in enumerate(zip(xs, ys)) if np.isfinite(x) and np.isfinite(y)}
        at = {i: (y, x) for i, (y, x) in at.items() if 0 <= y < ny and 0 <= x < nx}
        unsure = [i for i, p in at.items() if not np.isfinite(masked[p])]
        out = dict.fromkeys(at, 0)
        if unsure:
            with fits.open(fm_path) as g:
                dq = g[1].section  # decompresses only the rows asked for
                out |= {i: int(dq[at[i]]) for i in unsure}
        return out
    with fits.open(fm_path) as g:
        dq = g[1].section
        ny, nx = g[1].shape
        out: dict[int, int] = {}
        for idx, (x, y) in enumerate(zip(xs, ys)):
            if not (np.isfinite(x) and np.isfinite(y)):
                continue
            ix, iy = int(round(float(x))), int(round(float(y)))
            if 0 <= ix < nx and 0 <= iy < ny:
                out[idx] = int(dq[iy, ix])
        return out


def save_star_library(path: str | Path, lib: StarLibrary) -> None:
    """Atomically serialize a StarLibrary to an .npz file."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(f".{path.name}.{os.getpid()}.{threading.get_ident()}.tmp.npz")
    n = len(lib.stars)
    if n > 0:
        x_ccd = np.array([s.x_ccd for s in lib.stars], dtype=np.float64)
        y_ccd = np.array([s.y_ccd for s in lib.stars], dtype=np.float64)
        cx_off = np.array([s.cx_offset for s in lib.stars], dtype=np.float64)
        cy_off = np.array([s.cy_offset for s in lib.stars], dtype=np.float64)
        fwhm_m = np.array([s.fwhm_meas for s in lib.stars], dtype=np.float64)
        ell = np.array([s.ellipticity for s in lib.stars], dtype=np.float64)
        stamps = np.stack([s.stamp for s in lib.stars], axis=0)
    else:
        x_ccd = np.zeros(0, dtype=np.float64)
        y_ccd = np.zeros(0, dtype=np.float64)
        cx_off = np.zeros(0, dtype=np.float64)
        cy_off = np.zeros(0, dtype=np.float64)
        fwhm_m = np.zeros(0, dtype=np.float64)
        ell = np.zeros(0, dtype=np.float64)
        stamps = np.zeros((0, 0, 0), dtype=np.float64)
    np.savez(
        tmp,
        fwhm_px=np.array(lib.fwhm_px, dtype=np.float64),
        radius=np.array(lib.radius, dtype=np.int64),
        sigma_sky=np.array(lib.sigma_sky, dtype=np.float64),
        used_fallback=np.array(lib.used_fallback, dtype=bool),
        x_ccd=x_ccd,
        y_ccd=y_ccd,
        cx_offset=cx_off,
        cy_offset=cy_off,
        fwhm_meas=fwhm_m,
        ellipticity=ell,
        stamps=stamps,
    )
    os.replace(tmp, path)


def load_star_library(path: str | Path) -> StarLibrary:
    """Load a StarLibrary saved by save_star_library."""
    with np.load(path) as f:
        z = {k: f[k] for k in f.files}  # every f[k] reads the file again
        stars = [
            StarStamp(
                x_ccd=float(z["x_ccd"][i]),
                y_ccd=float(z["y_ccd"][i]),
                cx_offset=float(z["cx_offset"][i]),
                cy_offset=float(z["cy_offset"][i]),
                fwhm_meas=float(z["fwhm_meas"][i]),
                ellipticity=float(z["ellipticity"][i]),
                stamp=z["stamps"][i],
            )
            for i in range(len(z["x_ccd"]))
        ]
        return StarLibrary(
            stars=stars,
            fwhm_px=float(z["fwhm_px"]),
            radius=int(z["radius"]),
            sigma_sky=float(z["sigma_sky"]),
            used_fallback=bool(z["used_fallback"]),
        )
