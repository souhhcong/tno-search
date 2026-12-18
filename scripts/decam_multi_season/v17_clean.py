"""Cross-season static-residual masking and temporal variance downweighting for v17.

All operations are invariant to night permutations within each SeasonLayer, so
they can be applied once to clean maps before night-shuffle controls.
"""

from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor
import ctypes as ct
import os
from pathlib import Path
import subprocess

import numpy as np
from scipy import ndimage
import sys
sys.path.insert(0, str(next(p for p in Path(__file__).resolve().parents if p.name == "scripts")))
import codepaths; codepaths.add()  # noqa: E401,E402

from decam_multi_season.v13_multiseason import SeasonLayer

_CLEAN_LIB: ct.CDLL | None = None


def _load_v17_clean_kernel() -> ct.CDLL:
    global _CLEAN_LIB
    if _CLEAN_LIB is not None:
        return _CLEAN_LIB
    here = Path(__file__).resolve().parent
    src = here / "v17_kernel.c"
    repo_root = here.parent.parent
    so_dir = repo_root / "data" / "decam_multi_season" / "bench"
    so_dir.mkdir(parents=True, exist_ok=True)
    so = so_dir / ".v17_clean_kernel.so"
    if not so.exists() or so.stat().st_mtime < src.stat().st_mtime:
        subprocess.run(
            ["cc", "-O3", "-shared", "-fPIC", str(src), "-lm", "-o", str(so)],
            check=True,
        )
    lib = ct.CDLL(str(so))
    f32p = np.ctypeslib.ndpointer(dtype=np.float32, flags="C_CONTIGUOUS")
    i16p = np.ctypeslib.ndpointer(dtype=np.int16, flags="C_CONTIGUOUS")
    u8p = np.ctypeslib.ndpointer(dtype=np.uint8, flags="C_CONTIGUOUS")
    lib.mask_static_accum_layer.argtypes = [
        ct.c_int, ct.c_int, ct.c_int, ct.c_int, ct.c_int,
        f32p, f32p,
        ct.c_int, ct.c_int, ct.c_int, ct.c_int, ct.c_int,
        ct.c_float, ct.c_float, ct.c_int,
        i16p, i16p, i16p, i16p, f32p, f32p,
    ]
    lib.mask_static_accum_layer.restype = None
    lib.mask_static_apply_layer.argtypes = [
        ct.c_int, ct.c_int, ct.c_int, ct.c_int, ct.c_int,
        f32p, f32p,
        ct.c_int, ct.c_int, ct.c_int, ct.c_int, ct.c_int,
        u8p, ct.c_void_p,
    ]
    lib.mask_static_apply_layer.restype = None
    _CLEAN_LIB = lib
    return lib


def mask_static_residuals(
    layers: list[SeasonLayer],
    z_thr: float = 3.5,
    min_nights: int = 2,
    z_thr_3: float = 3.0,
    dilate_px: int = 0,
    var_slack: float | None = None,
    in_place: bool = False,
) -> tuple[list[SeasonLayer], dict]:
    """Zero out sky pixels with repeating static artifacts and optionally downweight noisy pixels.

    A sky pixel is hard-masked if:
      - |Z| > z_thr_3 on >= 3 distinct nights across the dataset, OR
      - |Z| > z_thr on >= min_nights nights spanning >= 2 distinct layers.

    If var_slack is not None (e.g. 1.8), pixels with >= 6 valid nights also have their
    drop-max-1 temporal variance var_drop1 = (sum(Z^2) - max(Z^2)) / (n_valid - 1)
    compared against var_slack; where var_drop1 > var_slack, psi and phi are divided
    by (var_drop1 / var_slack). Dropping the single brightest night ensures a moving
    fake never inflates its own pixel variance.

    in_place masks the given maps instead of copies (same values, no second copy); they must be writable
    C-contiguous float32.
    """
    if not layers:
        return [], {"masked_frac": 0.0, "var_down_frac": 0.0}
    if in_place and not all(
        m.dtype == np.float32 and m.flags.c_contiguous and m.flags.writeable for L in layers for m in (L.psi, L.phi)
    ):
        raise ValueError("in_place masking needs writable C-contiguous float32 maps")

    pix = float(layers[0].pix)
    for L in layers[1:]:
        if abs(float(L.pix) - pix) > 1e-6:
            raise ValueError(f"mask_static_residuals requires uniform pix; got {pix} and {L.pix}")

    # Common union sky grid in integer pixel coordinates relative to (e=0, n=0)
    # Using x_sky = -e / pix, y_sky = n / pix
    bounds = []
    for L in layers:
        h, w = L.psi.shape[1], L.psi.shape[2]
        cx, cy = 0.5 * w - 0.5, 0.5 * h - 0.5
        x0 = int(round(-L.origin_e / pix - cx))
        y0 = int(round(L.origin_n / pix - cy))
        bounds.append((x0, y0, w, h))

    gx0 = min(b[0] for b in bounds)
    gy0 = min(b[1] for b in bounds)
    gx1 = max(b[0] + b[2] for b in bounds)
    gy1 = max(b[1] + b[3] for b in bounds)
    gw, gh = gx1 - gx0, gy1 - gy0

    n_hi = np.zeros((gh, gw), dtype=np.int16)
    n_3 = np.zeros((gh, gw), dtype=np.int16)
    n_layers_hi = np.zeros((gh, gw), dtype=np.int16)
    n_valid = np.zeros((gh, gw), dtype=np.int16)
    sum_z2 = np.zeros((gh, gw), dtype=np.float32)
    max_z2 = np.zeros((gh, gw), dtype=np.float32)

    lib = _load_v17_clean_kernel()
    n_workers = min(8, os.cpu_count() or 1)
    track_var = 1 if var_slack is not None else 0

    def _run_chunks(fn, y_start: int, y_end: int, *args) -> None:
        if y_end <= y_start:
            return
        if n_workers <= 1 or (y_end - y_start) < 64:
            fn(y_start, y_end, *args)
            return
        step = max(1, (y_end - y_start + n_workers - 1) // n_workers)
        ranges = [(y, min(y + step, y_end)) for y in range(y_start, y_end, step)]
        with ThreadPoolExecutor(max_workers=len(ranges)) as ex:
            futs = [ex.submit(fn, a, b, *args) for a, b in ranges]
            for fut in futs:
                fut.result()

    for L, (x0, y0, w, h) in zip(layers, bounds, strict=True):
        psi32 = np.ascontiguousarray(L.psi, dtype=np.float32)
        phi32 = np.ascontiguousarray(L.phi, dtype=np.float32)
        oy0 = max(0, y0 - gy0)
        oy1 = min(gh, y0 + h - gy0)
        _run_chunks(
            lib.mask_static_accum_layer, oy0, oy1,
            int(len(L.mjd)), int(h), int(w), psi32, phi32,
            int(gx0), int(gy0), int(gw), int(x0), int(y0),
            float(z_thr), float(z_thr_3), int(track_var),
            n_hi, n_3, n_layers_hi, n_valid, sum_z2, max_z2,
        )

    hard_mask = (n_3 >= 3) | ((n_hi >= min_nights) & (n_layers_hi >= 2))
    if dilate_px > 0:
        core3 = n_3 >= 3
        if np.any(core3):
            hard_mask |= ndimage.binary_dilation(core3, iterations=int(dilate_px))

    inv_ex_arr: np.ndarray | None = None
    var_down_frac = 0.0
    if var_slack is not None:
        enough = n_valid >= 6
        var_drop1 = np.ones((gh, gw), dtype=np.float32)
        var_drop1[enough] = (sum_z2[enough] - max_z2[enough]) / np.maximum(n_valid[enough] - 1, 1)
        excess = np.maximum(var_drop1 / float(var_slack), 1.0).astype(np.float32)
        has_down = excess > 1.0
        var_down_frac = float(np.mean(has_down))
        if np.any(has_down):
            inv_ex_arr = np.ascontiguousarray(
                np.where(has_down, (1.0 / excess).astype(np.float32), np.float32(1.0)),
                dtype=np.float32,
            )

    hard_u8 = np.ascontiguousarray(hard_mask, dtype=np.uint8)
    inv_ex_ptr = inv_ex_arr.ctypes.data if inv_ex_arr is not None else None
    need_apply = bool(np.any(hard_mask)) or (inv_ex_arr is not None)

    out_layers: list[SeasonLayer] = []
    for L, (x0, y0, w, h) in zip(layers, bounds, strict=True):
        if in_place:
            psi_out, phi_out = L.psi, L.phi
        else:
            psi_out = np.ascontiguousarray(L.psi, dtype=np.float32).copy()
            phi_out = np.ascontiguousarray(L.phi, dtype=np.float32).copy()
        if need_apply:
            oy0 = max(0, y0 - gy0)
            oy1 = min(gh, y0 + h - gy0)
            _run_chunks(
                lib.mask_static_apply_layer, oy0, oy1,
                int(len(L.mjd)), int(h), int(w), psi_out, phi_out,
                int(gx0), int(gy0), int(gw), int(x0), int(y0),
                hard_u8, inv_ex_ptr,
            )
        out_layers.append(
            SeasonLayer(
                name=L.name,
                mjd=L.mjd.copy(),
                psi=psi_out,
                phi=phi_out,
                origin_e=L.origin_e,
                origin_n=L.origin_n,
                pix=L.pix,
                season_ids=L.season_ids.copy(),
            )
        )

    stats = {
        "masked_frac": round(float(np.mean(hard_mask)), 6),
        "var_down_frac": round(var_down_frac, 6),
    }
    return out_layers, stats


def _mask_static_residuals_py(
    layers: list[SeasonLayer],
    z_thr: float = 3.5,
    min_nights: int = 2,
    z_thr_3: float = 3.0,
    dilate_px: int = 0,
    var_slack: float | None = None,
    in_place: bool = False,
) -> tuple[list[SeasonLayer], dict]:
    """Pure-NumPy reference implementation for parity testing."""
    if not layers:
        return [], {"masked_frac": 0.0, "var_down_frac": 0.0}
    if in_place and not all(
        m.dtype == np.float32 and m.flags.c_contiguous and m.flags.writeable for L in layers for m in (L.psi, L.phi)
    ):
        raise ValueError("in_place masking needs writable C-contiguous float32 maps")

    pix = float(layers[0].pix)
    bounds = []
    for L in layers:
        h, w = L.psi.shape[1], L.psi.shape[2]
        cx, cy = 0.5 * w - 0.5, 0.5 * h - 0.5
        x0 = int(round(-L.origin_e / pix - cx))
        y0 = int(round(L.origin_n / pix - cy))
        bounds.append((x0, y0, w, h))

    gx0 = min(b[0] for b in bounds)
    gy0 = min(b[1] for b in bounds)
    gx1 = max(b[0] + b[2] for b in bounds)
    gy1 = max(b[1] + b[3] for b in bounds)
    gw, gh = gx1 - gx0, gy1 - gy0

    n_hi = np.zeros((gh, gw), dtype=np.int16)
    n_3 = np.zeros((gh, gw), dtype=np.int16)
    n_layers_hi = np.zeros((gh, gw), dtype=np.int16)
    n_valid = np.zeros((gh, gw), dtype=np.int16)
    sum_z2 = np.zeros((gh, gw), dtype=np.float32)
    max_z2 = np.zeros((gh, gw), dtype=np.float32)

    for L, (x0, y0, w, h) in zip(layers, bounds, strict=True):
        sx = slice(x0 - gx0, x0 - gx0 + w)
        sy = slice(y0 - gy0, y0 - gy0 + h)
        layer_hit = np.zeros((h, w), dtype=bool)
        for k in range(len(L.mjd)):
            pk = L.psi[k]
            fk = L.phi[k]
            ok = np.isfinite(pk) & np.isfinite(fk) & (fk > 0.0)
            z = np.zeros((h, w), dtype=np.float32)
            z[ok] = pk[ok] / np.sqrt(fk[ok])
            az = np.abs(z)
            hi_k = ok & (az > z_thr)
            n_hi[sy, sx] += hi_k
            n_3[sy, sx] += ok & (az > z_thr_3)
            layer_hit |= hi_k
            if var_slack is not None:
                n_valid[sy, sx] += ok
                z2 = z * z
                sum_z2[sy, sx] += z2
                max_z2[sy, sx] = np.maximum(max_z2[sy, sx], z2)
        n_layers_hi[sy, sx] += layer_hit

    hard_mask = (n_3 >= 3) | ((n_hi >= min_nights) & (n_layers_hi >= 2))
    if dilate_px > 0:
        core3 = n_3 >= 3
        if np.any(core3):
            hard_mask |= ndimage.binary_dilation(core3, iterations=int(dilate_px))

    excess = None
    var_down_frac = 0.0
    if var_slack is not None:
        enough = n_valid >= 6
        var_drop1 = np.ones((gh, gw), dtype=np.float32)
        var_drop1[enough] = (sum_z2[enough] - max_z2[enough]) / np.maximum(n_valid[enough] - 1, 1)
        excess = np.maximum(var_drop1 / float(var_slack), 1.0).astype(np.float32)
        var_down_frac = float(np.mean(excess > 1.0))

    out_layers: list[SeasonLayer] = []
    for L, (x0, y0, w, h) in zip(layers, bounds, strict=True):
        sx = slice(x0 - gx0, x0 - gx0 + w)
        sy = slice(y0 - gy0, y0 - gy0 + h)
        m_local = hard_mask[sy, sx]
        psi_out = L.psi.copy()
        phi_out = L.phi.copy()
        if np.any(m_local):
            psi_out[:, m_local] = 0.0
            phi_out[:, m_local] = 0.0
        if excess is not None:
            ex_local = excess[sy, sx]
            if np.any(ex_local > 1.0):
                inv_ex = (1.0 / ex_local).astype(np.float32)
                psi_out *= inv_ex[None, :, :]
                phi_out *= inv_ex[None, :, :]
        out_layers.append(
            SeasonLayer(
                name=L.name,
                mjd=L.mjd.copy(),
                psi=psi_out,
                phi=phi_out,
                origin_e=L.origin_e,
                origin_n=L.origin_n,
                pix=L.pix,
                season_ids=L.season_ids.copy(),
            )
        )

    stats = {
        "masked_frac": round(float(np.mean(hard_mask)), 6),
        "var_down_frac": round(var_down_frac, 6),
    }
    return out_layers, stats
