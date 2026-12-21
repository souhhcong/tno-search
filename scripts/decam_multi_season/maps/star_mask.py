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

from season_layers import SeasonLayer

_CLEAN_LIB: ct.CDLL | None = None
PATCH_WIN, PATCH_DILATE = 33, 4  # pixels


def _load_v17_clean_kernel() -> ct.CDLL:
    global _CLEAN_LIB
    if _CLEAN_LIB is not None:
        return _CLEAN_LIB
    here = Path(__file__).resolve().parent
    src = here.parent / "detect" / "linker.c"
    repo_root = here.parents[2]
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
    lib.mask_broad_patch_plane.argtypes = [
        ct.c_int, ct.c_int,
        f32p, f32p,
        ct.c_float, ct.c_int, ct.c_double, ct.c_int, ct.c_int, ct.c_int,
        ct.POINTER(ct.c_int64), ct.POINTER(ct.c_int64), ct.POINTER(ct.c_double),
    ]
    lib.mask_broad_patch_plane.restype = None
    lib.mask_static_finalize_chunk.argtypes = [
        ct.c_int, ct.c_int, ct.c_int, ct.c_int,
        i16p, i16p, i16p, i16p, f32p, f32p,
        ct.c_int, ct.c_int, ct.c_int, ct.c_float,
        u8p, ct.POINTER(ct.c_int64), ct.POINTER(ct.c_int64),
    ]
    lib.mask_static_finalize_chunk.restype = None
    lib.mask_static_dilate_core3.argtypes = [
        ct.c_int, ct.c_int, i16p, ct.c_int, u8p, ct.POINTER(ct.c_int64),
    ]
    lib.mask_static_dilate_core3.restype = None
    lib.mask_static_anchor_counts.argtypes = [
        ct.c_int, ct.c_int, ct.c_int, f32p,
        ct.c_int, ct.c_int, ct.c_int, ct.c_int, ct.c_int,
        u8p, ct.POINTER(ct.c_int64), ct.POINTER(ct.c_int64),
    ]
    lib.mask_static_anchor_counts.restype = None
    _CLEAN_LIB = lib
    return lib


def _box_sum_u8(arr_u8: np.ndarray, win: int) -> np.ndarray:
    """Exact 2D box sum over a win x win window (odd win) via zero-padded integral image."""
    r = win // 2
    cs = np.pad(arr_u8, ((r + 1, r), (r + 1, r)), mode="constant").astype(np.int32)
    np.cumsum(cs, axis=0, out=cs)
    np.cumsum(cs, axis=1, out=cs)
    h, w = arr_u8.shape
    return cs[win:win + h, win:win + w] - cs[:h, win:win + w] - cs[win:win + h, :w] + cs[:h, :w]


def _mask_broad_patches_layers_c(
    lib: ct.CDLL,
    psis: list[np.ndarray],
    phis: list[np.ndarray],
    z_thr: float,
    win: int,
    frac_thr: float,
    min_hi: int,
    dilate_px: int,
    min_ok: int = 100,
) -> tuple[float, float]:
    """C-accelerated per-night broad artifact patch removal before cross-layer static accumulation."""
    planes = [(psi[k], phi[k]) for psi, phi in zip(psis, phis, strict=True) for k in range(psi.shape[0])]
    if not planes:
        return 0.0, 0.0

    def _one(pf: tuple[np.ndarray, np.ndarray]) -> tuple[int, int, float]:
        p, f = pf
        h, w = p.shape
        out_bad = ct.c_int64(0)
        out_ok = ct.c_int64(0)
        out_hi = ct.c_double(0.0)
        lib.mask_broad_patch_plane(
            int(h), int(w), p, f,
            float(z_thr), int(win), float(frac_thr), int(min_hi), int(dilate_px), int(min_ok),
            ct.byref(out_bad), ct.byref(out_ok), ct.byref(out_hi),
        )
        return (int(out_bad.value), int(out_ok.value), float(out_hi.value))

    use_threads = len(planes) > 1 and any(p.shape[0] * p.shape[1] >= 64_000 for p, _ in planes)
    if use_threads:
        n_workers = min(8, os.cpu_count() or 1, len(planes))
        with ThreadPoolExecutor(max_workers=n_workers) as ex:
            results = list(ex.map(_one, planes))
    else:
        results = [_one(pf) for pf in planes]

    tot_bad = sum(b for b, _, _ in results)
    tot_ok = sum(o for _, o, _ in results)
    max_hi = max((h for _, _, h in results), default=0.0)
    return float(tot_bad / max(tot_ok, 1)), float(max_hi)


def _mask_broad_patches_layers(
    psis: list[np.ndarray],
    phis: list[np.ndarray],
    z_thr: float,
    win: int,
    frac_thr: float,
    min_hi: int,
    dilate_px: int,
    min_ok: int = 100,
) -> tuple[float, float]:
    """Zero broad single-night artifact patches in-place before cross-layer static accumulation.

    Returns (patch_masked_frac, max_night_hi_frac) where max_night_hi_frac is the worst
    single-night |Z| > z_thr fraction remaining after broad-patch removal.
    """
    win = int(win)
    if win > 0:
        win |= 1
    planes = [(psi[k], phi[k]) for psi, phi in zip(psis, phis, strict=True) for k in range(psi.shape[0])]
    if not planes:
        return 0.0, 0.0
    z_thr_f = np.float32(z_thr)
    one_f = np.float32(1.0)

    def _one(pf: tuple[np.ndarray, np.ndarray]) -> tuple[int, int, float]:
        p, f = pf
        h, w = p.shape
        ok = np.isfinite(p) & np.isfinite(f) & (f > 0.0)
        n_ok = int(ok.sum())
        if n_ok == 0:
            return (0, 0, 0.0)
        hi = ok & (np.abs(p) > z_thr_f * np.sqrt(np.where(ok, f, one_f)))
        n_hi = int(hi.sum())
        if win <= 0 or h < win or w < win or n_hi < min_hi:
            return (0, n_ok, float(n_hi / n_ok))
        s_hi = _box_sum_u8(hi.view(np.uint8), win)
        s_ok = _box_sum_u8(ok.view(np.uint8), win)
        bad = ok & (s_ok >= min_ok) & (s_hi >= min_hi) & (s_hi > frac_thr * s_ok)
        if not bad.any():
            return (0, n_ok, float(n_hi / n_ok))
        if dilate_px > 0:
            bad = ndimage.binary_dilation(bad, iterations=int(dilate_px)) & ok
        p[bad] = 0.0
        f[bad] = 0.0
        n_bad = int(bad.sum())
        rem_ok = n_ok - n_bad
        rem_hi = int((hi & ~bad).sum())
        post_hi_frac = float(rem_hi / rem_ok) if rem_ok > 0 else 0.0
        return (n_bad, n_ok, post_hi_frac)

    use_threads = len(planes) > 1 and any(p.shape[0] * p.shape[1] >= 250_000 for p, _ in planes)
    if use_threads:
        with ThreadPoolExecutor(max_workers=min(4, len(planes))) as ex:
            results = list(ex.map(_one, planes))
    else:
        results = [_one(pf) for pf in planes]

    tot_bad = sum(b for b, _, _ in results)
    tot_ok = sum(o for _, o, _ in results)
    max_hi = max((h for _, _, h in results), default=0.0)
    return float(tot_bad / max(tot_ok, 1)), float(max_hi)


def mask_reach(cfg) -> int:
    """How far, in pixels, a map value can influence the mask of another pixel."""
    return PATCH_WIN // 2 + PATCH_DILATE + int(cfg.static_dilate_px)


def static_masks(layer: SeasonLayer, **settings) -> tuple[np.ndarray, np.ndarray]:
    """The masks of one layer, for maps that are masked later. Its broad patches are zeroed in place.

    zeroed: per pixel, one bit for each night whose weight is zero after the broad-patch step.
    scale: factor for every night of a pixel, 0 where it is masked.
    """
    if len(layer.mjd) > 16:
        raise ValueError("one bit per night, at most sixteen")
    record: dict = {}
    mask_static_residuals([layer], in_place=True, record=record, **settings)
    return record["zeroed"], record["scale"]


def _zero_nights(phi: np.ndarray) -> np.ndarray:
    out = np.zeros(phi.shape[1:], np.uint16)

    def rows(part):
        for k in range(len(phi)):
            out[part] |= (phi[k, part] == 0).astype(np.uint16) << k

    with ThreadPoolExecutor(8) as pool:
        list(pool.map(rows, [slice(y, y + 64) for y in range(0, phi.shape[1], 64)]))
    return out


def mask_static_residuals(
    layers: list[SeasonLayer],
    z_thr: float = 3.5,
    min_nights: int = 2,
    z_thr_3: float = 3.0,
    dilate_px: int = 0,
    var_slack: float | None = None,
    in_place: bool = False,
    patch_win: int = PATCH_WIN,
    patch_frac: float = 0.20,
    patch_min_hi: int = 80,
    patch_dilate: int = PATCH_DILATE,
    record: dict | None = None,
) -> tuple[list[SeasonLayer], dict]:
    """Zero out sky pixels with repeating static artifacts and optionally downweight noisy pixels.

    First, each night is pre-scanned independently for broad artifact patches (halos,
    scattered light, unsubtracted clouds) where > patch_frac of valid pixels in a
    patch_win x patch_win window (and >= patch_min_hi pixels) exceed |Z| > z_thr; those
    patches are zeroed only on the affected night (dilated by patch_dilate) so a single
    corrupted night cannot trigger cross-layer static masking on moving sources. Because
    each night is filtered independently, this step is invariant to night permutations.

    A sky pixel is then hard-masked if:
      - |Z| > z_thr_3 on >= 3 distinct nights across the dataset, OR
      - |Z| > z_thr on >= min_nights nights spanning >= 2 distinct layers.

    If var_slack is not None (e.g. 1.8), pixels with >= 6 valid nights also have their
    drop-max-1 temporal variance var_drop1 = (sum(Z^2) - max(Z^2)) / (n_valid - 1)
    compared against var_slack; where var_drop1 > var_slack, psi and phi are divided
    by (var_drop1 / var_slack). Dropping the single brightest night ensures a moving
    fake never inflates its own pixel variance.

    in_place masks the given maps instead of copies (same values, no second copy); they must be writable
    C-contiguous float32. record (see static_masks) receives the masks of a single layer, which stays unmasked.
    """
    if not layers:
        return [], {
            "masked_frac": 0.0,
            "var_down_frac": 0.0,
            "patch_masked_frac": 0.0,
            "anchor_masked_frac": 0.0,
            "max_night_hi_frac": 0.0,
        }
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

    if in_place:
        work_psis = [L.psi for L in layers]
        work_phis = [L.phi for L in layers]
    else:
        work_psis = [np.ascontiguousarray(L.psi, dtype=np.float32).copy() for L in layers]
        work_phis = [np.ascontiguousarray(L.phi, dtype=np.float32).copy() for L in layers]

    patch_masked_frac, max_night_hi_frac = _mask_broad_patches_layers_c(
        lib,
        work_psis,
        work_phis,
        z_thr=z_thr,
        win=int(patch_win),
        frac_thr=float(patch_frac),
        min_hi=int(patch_min_hi),
        dilate_px=int(patch_dilate),
    )

    if record is not None:
        if len(layers) != 1 or var_slack is None:
            raise ValueError("masks are recorded for one layer with variance weighting")
        record["zeroed"] = _zero_nights(work_phis[0])

    for L, psi32, phi32, (x0, y0, w, h) in zip(layers, work_psis, work_phis, bounds, strict=True):
        oy0 = max(0, y0 - gy0)
        oy1 = min(gh, y0 + h - gy0)
        _run_chunks(
            lib.mask_static_accum_layer, oy0, oy1,
            int(len(L.mjd)), int(h), int(w), psi32, phi32,
            int(gx0), int(gy0), int(gw), int(x0), int(y0),
            float(z_thr), float(z_thr_3), int(track_var),
            n_hi, n_3, n_layers_hi, n_valid, sum_z2, max_z2,
        )

    hard_u8 = np.empty((gh, gw), dtype=np.uint8)
    fin_dilate = int(dilate_px) if int(dilate_px) <= 1 else 0
    vs_f = float(var_slack) if var_slack is not None else 1.0
    if n_workers <= 1 or gh < 64:
        hc = ct.c_int64(0)
        dc = ct.c_int64(0)
        lib.mask_static_finalize_chunk(
            0, gh, gh, gw,
            n_hi, n_3, n_layers_hi, n_valid, sum_z2, max_z2,
            int(min_nights), fin_dilate, int(track_var), vs_f,
            hard_u8, ct.byref(hc), ct.byref(dc),
        )
        hard_cnt = int(hc.value)
        down_cnt = int(dc.value)
    else:
        step = max(1, (gh + n_workers - 1) // n_workers)
        ranges = [(y, min(y + step, gh)) for y in range(0, gh, step)]
        hcs = [ct.c_int64(0) for _ in ranges]
        dcs = [ct.c_int64(0) for _ in ranges]
        with ThreadPoolExecutor(max_workers=len(ranges)) as ex:
            futs = [
                ex.submit(
                    lib.mask_static_finalize_chunk, a, b, gh, gw,
                    n_hi, n_3, n_layers_hi, n_valid, sum_z2, max_z2,
                    int(min_nights), fin_dilate, int(track_var), vs_f,
                    hard_u8, ct.byref(hc), ct.byref(dc),
                )
                for (a, b), hc, dc in zip(ranges, hcs, dcs, strict=True)
            ]
            for fut in futs:
                fut.result()
        hard_cnt = sum(int(hc.value) for hc in hcs)
        down_cnt = sum(int(dc.value) for dc in dcs)

    if int(dilate_px) > 1:
        hc_all = ct.c_int64(0)
        lib.mask_static_dilate_core3(gh, gw, n_3, int(dilate_px), hard_u8, ct.byref(hc_all))
        hard_cnt = int(hc_all.value)

    if record is not None:
        record["scale"] = np.where(hard_u8, np.float32(0), sum_z2)
        return layers, {}

    npix_g = max(gh * gw, 1)
    var_down_frac = float(down_cnt / npix_g) if track_var else 0.0
    inv_ex_ptr = sum_z2.ctypes.data if (track_var and down_cnt > 0) else None

    x0_a, y0_a, w_a, h_a = bounds[0]
    a_val = ct.c_int64(0)
    a_msk = ct.c_int64(0)
    lib.mask_static_anchor_counts(
        int(len(layers[0].mjd)), int(h_a), int(w_a), work_phis[0],
        int(gx0), int(gy0), int(gw), int(x0_a), int(y0_a),
        hard_u8, ct.byref(a_val), ct.byref(a_msk),
    )
    anchor_masked_frac = float(a_msk.value / a_val.value) if a_val.value > 0 else 0.0

    need_apply = (hard_cnt > 0) or (inv_ex_ptr is not None)

    out_layers: list[SeasonLayer] = []
    for L, psi_out, phi_out, (x0, y0, w, h) in zip(layers, work_psis, work_phis, bounds, strict=True):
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
        "masked_frac": round(float(hard_cnt / npix_g), 6),
        "var_down_frac": round(var_down_frac, 6),
        "patch_masked_frac": round(float(patch_masked_frac), 6),
        "anchor_masked_frac": round(anchor_masked_frac, 6),
        "max_night_hi_frac": round(float(max_night_hi_frac), 6),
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
    patch_win: int = 33,
    patch_frac: float = 0.20,
    patch_min_hi: int = 80,
    patch_dilate: int = 4,
) -> tuple[list[SeasonLayer], dict]:
    """Pure-NumPy reference implementation for parity testing."""
    if not layers:
        return [], {
            "masked_frac": 0.0,
            "var_down_frac": 0.0,
            "patch_masked_frac": 0.0,
            "anchor_masked_frac": 0.0,
            "max_night_hi_frac": 0.0,
        }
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

    if in_place:
        work_psis = [L.psi for L in layers]
        work_phis = [L.phi for L in layers]
    else:
        work_psis = [np.ascontiguousarray(L.psi, dtype=np.float32).copy() for L in layers]
        work_phis = [np.ascontiguousarray(L.phi, dtype=np.float32).copy() for L in layers]

    patch_masked_frac, max_night_hi_frac = _mask_broad_patches_layers(
        work_psis,
        work_phis,
        z_thr=z_thr,
        win=int(patch_win),
        frac_thr=float(patch_frac),
        min_hi=int(patch_min_hi),
        dilate_px=int(patch_dilate),
    )

    for L, psi_w, phi_w, (x0, y0, w, h) in zip(layers, work_psis, work_phis, bounds, strict=True):
        sx = slice(x0 - gx0, x0 - gx0 + w)
        sy = slice(y0 - gy0, y0 - gy0 + h)
        layer_hit = np.zeros((h, w), dtype=bool)
        for k in range(len(L.mjd)):
            pk = psi_w[k]
            fk = phi_w[k]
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

    x0_a, y0_a, w_a, h_a = bounds[0]
    sx0 = slice(x0_a - gx0, x0_a - gx0 + w_a)
    sy0 = slice(y0_a - gy0, y0_a - gy0 + h_a)
    anchor_valid = np.any(np.isfinite(work_phis[0]) & (work_phis[0] > 0.0), axis=0)
    n_anchor_valid = int(anchor_valid.sum())
    anchor_masked_frac = float(np.sum(hard_mask[sy0, sx0] & anchor_valid) / n_anchor_valid) if n_anchor_valid > 0 else 0.0

    out_layers: list[SeasonLayer] = []
    for L, psi_out, phi_out, (x0, y0, w, h) in zip(layers, work_psis, work_phis, bounds, strict=True):
        sx = slice(x0 - gx0, x0 - gx0 + w)
        sy = slice(y0 - gy0, y0 - gy0 + h)
        m_local = hard_mask[sy, sx]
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
        "patch_masked_frac": round(float(patch_masked_frac), 6),
        "anchor_masked_frac": round(anchor_masked_frac, 6),
        "max_night_hi_frac": round(float(max_night_hi_frac), 6),
    }
    return out_layers, stats
