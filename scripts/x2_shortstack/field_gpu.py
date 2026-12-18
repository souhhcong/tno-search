"""Metal map-building primitives for field.py. Explicit device choice: field functions take gpu=None (CPU) or a Gpu.

Exact against the CPU code: max_filter, max_filter_bool, median (np.median / np.nanmedian of float32, and the
median absolute deviation from it), stack_median (field.stack_median).
Also exact: bilinear (map_coordinates, order 1), computed in float-float (about 48 bits); the few samples that
lie within 2^-38 of a float32 rounding boundary, where double might round the other way, are recomputed with
SciPy. Close but not exact: gaussian (scipy.ndimage.gaussian_filter, reflect), off by one unit in the last
place at a few pixels in a million, so field.py keeps the Gaussian filter on the CPU.
Any nonzero status from the GPU raises: there is no CPU fallback.
"""
import ctypes
from pathlib import Path
import subprocess
import sys

import numpy as np
from scipy.ndimage import map_coordinates
from scipy.ndimage._filters import _gaussian_kernel1d

HERE = Path(__file__).resolve().parent
sys.path.insert(1, str(HERE.parent))
import codepaths; codepaths.add(len(sys.path))  # noqa: E401,E402
import psf_stamps as P  # noqa: E402
PTR, INT, LONG = ctypes.c_void_p, ctypes.c_int, ctypes.c_long
SAMPLE = np.dtype([("base", "<u4"), ("pad", "<u4"), ("w", "<f4", 8)])


def _f32(a, ndim):
    a = np.ascontiguousarray(a)
    if a.dtype != np.float32 or a.ndim != ndim:
        raise ValueError(f"Expected float32 with {ndim} dimensions, got {a.dtype} {a.ndim}")
    return a


def _split(x):
    """float64 -> (hi, lo) float32 pairs, hi + lo == x to about 48 bits."""
    hi = np.asarray(x, np.float64).astype(np.float32)
    return hi, (np.asarray(x, np.float64) - hi).astype(np.float32)


class Gpu:
    def __init__(self, run):
        run = Path(run)
        run.mkdir(parents=True, exist_ok=True)
        out = run/"field_gpu.dylib"
        subprocess.run(["clang", "-O3", "-fobjc-arc", "-shared", "-fPIC", "-framework", "Foundation",
                        "-framework", "Metal", str(HERE/"field_gpu.m"), "-o", str(out)], check=True)
        lib = ctypes.CDLL(str(out.resolve()))
        lib.setup.argtypes = [ctypes.c_char_p]
        status = lib.setup((HERE/"field_gpu.metal").read_bytes())
        if status:
            raise RuntimeError(f"Metal map setup failed ({status})")
        lib.max_filter.argtypes = [INT, INT, INT, PTR, PTR]
        lib.gaussian.argtypes = [INT, INT, INT, PTR, PTR, PTR]
        lib.bilinear.argtypes = [INT, INT, INT, LONG, PTR, PTR, PTR, PTR]
        lib.stack_median.argtypes = [INT, LONG, PTR, PTR, PTR]
        lib.median.argtypes = [LONG, PTR, PTR, INT, PTR, PTR, PTR]
        self.lib = lib

    @staticmethod
    def _ok(status, what):
        if status:
            raise RuntimeError(f"Metal {what} failed ({status})")

    def max_filter(self, a, size):
        """scipy.ndimage.maximum_filter(a, size) for float32 2-D a without NaN, odd size."""
        a = _f32(a, 2)
        if size % 2 != 1 or np.isnan(a).any():
            raise ValueError("max_filter needs an odd size and no NaN")
        out = np.empty_like(a)
        self._ok(self.lib.max_filter(*a.shape, size//2, a.ctypes.data, out.ctypes.data), "max filter")
        return out

    def max_filter_bool(self, mask, size):
        return self.max_filter(np.asarray(mask, np.float32), size) > 0

    def gaussian(self, a, sigma, truncate=4.0):
        """scipy.ndimage.gaussian_filter(a, sigma) for float32 2-D a: axis 0 then axis 1, float32 between."""
        a = _f32(a, 2)
        r = int(truncate*float(sigma) + 0.5)
        w = _gaussian_kernel1d(sigma, 0, r)[::-1][r:]
        hi, lo = _split(w)
        weights = np.ascontiguousarray(np.stack([hi, lo], axis=1), np.float32)
        out = np.empty_like(a)
        self._ok(self.lib.gaussian(*a.shape, r, weights.ctypes.data, a.ctypes.data, out.ctypes.data), "gaussian")
        return out

    @staticmethod
    def samples(loc, shape):
        """Sample records for map_coordinates(order=1) at loc (2, n) float64 inside [0, shape-1)."""
        cy, cx = np.asarray(loc, np.float64)
        iy, ix = np.floor(cy), np.floor(cx)
        if len(cy) and (iy.min() < 0 or ix.min() < 0 or iy.max() > shape[0]-2 or ix.max() > shape[1]-2):
            raise ValueError("bilinear points must lie inside the image")
        wy0 = 1.0 - (cy - iy)
        wx0 = 1.0 - (cx - ix)
        rec = np.zeros(len(cy), SAMPLE)
        rec["base"] = (iy*shape[1] + ix).astype(np.uint32)
        for k, v in enumerate((wy0, 1.0 - wy0, wx0, 1.0 - wx0)):
            rec["w"][:, 2*k], rec["w"][:, 2*k+1] = _split(v)
        return rec

    def bilinear(self, data, loc):
        """map_coordinates(d, loc, order=1) for each d in data [count, h, w] float32; returns [count, n]."""
        data = _f32(data, 3)
        loc = np.asarray(loc, np.float64)
        rec = self.samples(loc, data.shape[1:])
        if not len(rec):
            raise ValueError("bilinear needs points")
        out = np.empty((len(data), len(rec)), np.float32)
        near = np.empty(out.shape, np.uint8)
        self._ok(self.lib.bilinear(*data.shape[1:], len(data), len(rec), data.ctypes.data, rec.ctypes.data,
                                   out.ctypes.data, near.ctypes.data), "bilinear")
        for k, d in enumerate(data):
            redo = np.flatnonzero(near[k])
            if len(redo):
                out[k, redo] = map_coordinates(d, loc[:, redo], order=1)
        self.redone = getattr(self, "redone", 0) + int(near.sum())
        return out

    def stack_median(self, stack):
        """field.stack_median for float32 [n <= 128, ...] stacks."""
        stack = np.ascontiguousarray(stack)
        if stack.dtype != np.float32 or stack.ndim < 2:
            raise ValueError("stack_median needs a float32 stack")
        P = int(np.prod(stack.shape[1:]))
        ref, count = np.empty(P, np.float32), np.empty(P, np.int32)
        self._ok(self.lib.stack_median(len(stack), P, stack.ctypes.data, ref.ctypes.data, count.ctypes.data),
                 "stack median")
        return ref.reshape(stack.shape[1:]), count.reshape(stack.shape[1:]).astype(np.intp)

    def median(self, x, mask=None, mad=False):
        """np.nanmedian(x[mask]) as float32 (np.median when no NaN is selected); with mad=True also
        np.median(abs(v - med)) over the same values. NaN when nothing is selected."""
        x = np.ascontiguousarray(x, np.float32).ravel() if np.asarray(x).dtype == np.float32 else None
        if x is None:
            raise ValueError("median needs float32 input")
        m = None
        if mask is not None:
            m = np.ascontiguousarray(mask, np.uint8).ravel()
            if m.shape != x.shape:
                raise ValueError("mask shape")
        med, dev, count = ctypes.c_float(), ctypes.c_float(), ctypes.c_long()
        self._ok(self.lib.median(len(x), x.ctypes.data, None if m is None else m.ctypes.data, int(mad),
                                 ctypes.byref(med), ctypes.byref(dev), ctypes.byref(count)), "median")
        return (np.float32(med.value), np.float32(dev.value)) if mad else np.float32(med.value)


# star library ------------------------------------------------------------------------------------

def star_library(
    gpu: "Gpu",
    img_sub: np.ndarray,
    fwhm_px: float,
    saturate_sub: float,
    radius: int = 15,
    max_stars: int = 30,
) -> "P.StarLibrary":
    """psf_stamps.extract_star_library with its two CCD-wide medians and its max filter on the GPU.
    The rest is a verbatim copy (psf_stamps.py is frozen with v17); test_field_gpu.py checks the result is identical."""
    valid = np.isfinite(img_sub)
    if valid.sum() < 1000:
        return P.StarLibrary([], float(fwhm_px), radius, float("nan"), used_fallback=True)

    med32, mad32 = gpu.median(img_sub, valid, mad=True)
    med = float(med32)
    sigma_sky = float(1.4826 * mad32)
    if not np.isfinite(sigma_sky) or sigma_sky <= 0:
        return P.StarLibrary([], float(fwhm_px), radius, float(sigma_sky), used_fallback=True)

    filled = np.where(valid, img_sub, -np.inf)
    mxf = gpu.max_filter(filled, 21)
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

    def collect(snr_floor: float) -> list:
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
        found: list = []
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
            mom = P._measure_moments(sub, fwhm_px, radius)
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
                P.StarStamp(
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
        return P.StarLibrary([], float(fwhm_px), radius, sigma_sky, used_fallback=True)

    fwhm_med = float(np.median([c.fwhm_meas for c in candidates]))
    clean = [c for c in candidates if 0.82 * fwhm_med <= c.fwhm_meas <= 1.18 * fwhm_med]
    if not clean:
        clean = candidates
    clean.sort(key=lambda c: abs(c.fwhm_meas - fwhm_med))
    clean = clean[:max_stars]
    return P.StarLibrary(clean, float(fwhm_px), radius, sigma_sky, used_fallback=False)

