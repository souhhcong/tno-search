"""Optimized Metal GPU acceleration for v11_dist / v12_native / v12_color (scan_dist) and v13_multiseason (link_seeds_27)."""

from __future__ import annotations

import ctypes as ct
import hashlib
import subprocess
import sys
import tempfile
from collections import OrderedDict
from functools import lru_cache
from pathlib import Path

import numpy as np
sys.path.insert(0, str(next(p for p in Path(__file__).resolve().parents if p.name == "scripts")))
import codepaths; codepaths.add()  # noqa: E401,E402


class _LinkParamsFast(ct.Structure):
    _fields_ = [
        ("n_seeds", ct.c_int32),
        ("seed_offset", ct.c_int32),
        ("n_nights", ct.c_int32),
        ("s_hat_e", ct.c_float),
        ("s_hat_n", ct.c_float),
        ("p_hat_e", ct.c_float),
        ("p_hat_n", ct.c_float),
        ("slope_norm", ct.c_float),
        ("escape_const", ct.c_float),
        ("inv_min", ct.c_float),
        ("inv_max", ct.c_float),
    ]


class _NightFast(ct.Structure):
    _fields_ = [
        ("base_sm2", ct.c_uint32),
        ("w_sm2", ct.c_uint32),
        ("h_sm2", ct.c_uint32),
        ("season_bit", ct.c_uint32),
        ("par_ex_sm2", ct.c_float),
        ("dt_ex_sm2", ct.c_float),
        ("ox_sm2", ct.c_float),
        ("inv_pix_sm2", ct.c_float),
        ("par_ny_sm2", ct.c_float),
        ("dt_ny_sm2", ct.c_float),
        ("oy_sm2", ct.c_float),
        ("base_sm", ct.c_uint32),
        ("w_sm", ct.c_uint32),
        ("h_sm", ct.c_uint32),
        ("par_ex_sm", ct.c_float),
        ("dt_ex_sm", ct.c_float),
        ("ox_sm", ct.c_float),
        ("inv_pix_sm", ct.c_float),
        ("par_ny_sm", ct.c_float),
        ("dt_ny_sm", ct.c_float),
        ("oy_sm", ct.c_float),
        ("base_hi", ct.c_uint32),
        ("w_hi", ct.c_uint32),
        ("h_hi", ct.c_uint32),
        ("season_id", ct.c_int32),
        ("par_ex_hi", ct.c_float),
        ("dt_ex_hi", ct.c_float),
        ("ox_hi", ct.c_float),
        ("inv_pix_hi", ct.c_float),
        ("par_ny_hi", ct.c_float),
        ("dt_ny_hi", ct.c_float),
        ("oy_hi", ct.c_float),
    ]


class _LinkResult(ct.Structure):
    _fields_ = [
        ("score", ct.c_float),
        ("rem_snr", ct.c_float),
        ("e0", ct.c_float),
        ("n0", ct.c_float),
        ("inv_d", ct.c_float),
        ("ve", ct.c_float),
        ("vn", ct.c_float),
        ("n_val", ct.c_int32),
        ("n_seas", ct.c_int32),
    ]


class _LinkParams4(ct.Structure):
    _fields_ = [
        ("n_seeds", ct.c_int32),
        ("seed_offset", ct.c_int32),
        ("n_nights", ct.c_int32),
        ("s_hat_e", ct.c_float),
        ("s_hat_n", ct.c_float),
        ("p_hat_e", ct.c_float),
        ("p_hat_n", ct.c_float),
        ("slope_norm", ct.c_float),
        ("escape_const", ct.c_float),
        ("inv_min", ct.c_float),
        ("inv_max", ct.c_float),
        ("cap", ct.c_float),
        ("k0", ct.c_int32),
        ("k1", ct.c_int32),
        ("k2", ct.c_int32),
        ("n_anchor", ct.c_int32),
        ("n_inner", ct.c_int32),
    ]


class _Night4(ct.Structure):
    _fields_ = [
        ("base_sm4", ct.c_uint32), ("w_sm4", ct.c_uint32), ("h_sm4", ct.c_uint32), ("season_bit", ct.c_uint32),
        ("par_ex_sm4", ct.c_float), ("dt_ex_sm4", ct.c_float), ("ox_sm4", ct.c_float), ("inv_pix_sm4", ct.c_float),
        ("par_ny_sm4", ct.c_float), ("dt_ny_sm4", ct.c_float), ("oy_sm4", ct.c_float),
        ("base_sm2", ct.c_uint32), ("w_sm2", ct.c_uint32), ("h_sm2", ct.c_uint32),
        ("par_ex_sm2", ct.c_float), ("dt_ex_sm2", ct.c_float), ("ox_sm2", ct.c_float), ("inv_pix_sm2", ct.c_float),
        ("par_ny_sm2", ct.c_float), ("dt_ny_sm2", ct.c_float), ("oy_sm2", ct.c_float),
        ("base_sm", ct.c_uint32), ("w_sm", ct.c_uint32), ("h_sm", ct.c_uint32),
        ("par_ex_sm", ct.c_float), ("dt_ex_sm", ct.c_float), ("ox_sm", ct.c_float), ("inv_pix_sm", ct.c_float),
        ("par_ny_sm", ct.c_float), ("dt_ny_sm", ct.c_float), ("oy_sm", ct.c_float),
        ("layer_id", ct.c_uint32), ("nl_hi", ct.c_uint32), ("w_hi", ct.c_uint32), ("h_hi", ct.c_uint32),
        ("season_id", ct.c_int32),
        ("par_ex_hi", ct.c_float), ("dt_ex_hi", ct.c_float), ("ox_hi", ct.c_float), ("inv_pix_hi", ct.c_float),
        ("par_ny_hi", ct.c_float), ("dt_ny_hi", ct.c_float), ("oy_hi", ct.c_float),
    ]


@lru_cache(None)
def _load_metal():
    here = Path(__file__).resolve()
    src_m = here.with_name("season_gpu.m")
    src_metal = here.with_name("season_gpu.metal")
    try:
        with tempfile.TemporaryDirectory() as tmp:
            lib_path = Path(tmp) / "v13_metal.dylib"
            subprocess.run(
                [
                    "cc",
                    "-O3",
                    "-fobjc-arc",
                    "-dynamiclib",
                    "-framework",
                    "Metal",
                    "-framework",
                    "Foundation",
                    str(src_m),
                    "-o",
                    str(lib_path),
                ],
                check=True,
                capture_output=True,
            )
            lib = ct.CDLL(str(lib_path))
    except subprocess.CalledProcessError as exc:
        print(f"v13 Metal host build failed:\n{exc.stderr.decode(errors='replace')}", file=sys.stderr, flush=True)
        return None
    except Exception as exc:
        print(f"v13 Metal host build failed: {exc}", file=sys.stderr, flush=True)
        return None

    f32p = np.ctypeslib.ndpointer(dtype=np.float32, flags="C_CONTIGUOUS")
    u32p = np.ctypeslib.ndpointer(dtype=np.uint32, flags="C_CONTIGUOUS")
    i32p = np.ctypeslib.ndpointer(dtype=np.int32, flags="C_CONTIGUOUS")

    lib.v13_setup.argtypes = [ct.c_char_p]
    lib.v13_setup.restype = ct.c_int
    lib.v13_device_name.argtypes = [ct.c_char_p, ct.c_uint32]
    lib.v13_device_name.restype = ct.c_int
    lib.v13_scan_dist.argtypes = [
        f32p, f32p, ct.c_size_t,
        u32p, f32p,
        ct.c_uint32, ct.c_uint32, ct.c_uint32, ct.c_uint32, ct.c_uint32,
        ct.c_uint32,
        f32p, f32p, i32p, i32p,
    ]
    lib.v13_scan_dist.restype = ct.c_int
    lib.v13_scan_dist_pruned.argtypes = [
        f32p, f32p, ct.c_size_t,
        u32p, f32p,
        ct.c_uint32, ct.c_uint32, ct.c_uint32, ct.c_uint32,
        ct.c_uint32, ct.c_uint32,
        ct.c_uint32, ct.c_void_p,
        ct.c_uint32, ct.POINTER(ct.c_void_p), ct.POINTER(ct.c_size_t),
        f32p, f32p, ct.c_uint32,
        ct.c_float, ct.c_uint32,
        f32p, f32p, i32p, i32p,
    ]
    lib.v13_scan_dist_pruned.restype = ct.c_int
    lib.v13_scan_dist_pruned_ex.argtypes = [
        f32p, f32p, ct.c_size_t,
        u32p, f32p,
        ct.c_uint32, ct.c_uint32, ct.c_uint32, ct.c_uint32,
        ct.c_uint32, ct.c_uint32,
        ct.c_uint32, ct.c_void_p,
        ct.c_uint32, ct.POINTER(ct.c_void_p), ct.POINTER(ct.c_size_t),
        f32p, f32p, ct.c_uint32,
        ct.c_float, ct.c_uint32, ct.c_uint32,
        f32p, f32p, i32p, i32p,
    ]
    lib.v13_scan_dist_pruned_ex.restype = ct.c_int
    lib.v13_scan_anchor_u8.argtypes = [
        f32p, f32p, ct.c_int32, ct.c_int32, ct.c_int32,
        ct.c_int32, ct.c_int32, ct.c_int32, ct.c_int32, ct.c_int32, ct.c_float,
        u32p, ct.c_uint32, ct.c_uint32, ct.c_uint32,
        ct.c_uint32, ct.c_void_p, ct.c_uint32,
        ct.POINTER(ct.c_void_p), ct.POINTER(ct.c_size_t),
        ct.c_uint64, ct.c_float, f32p, i32p,
    ]
    lib.v13_scan_anchor_u8.restype = ct.c_int
    lib.v13_link_seeds_raw.argtypes = [
        ct.POINTER(_LinkParamsFast),
        f32p,
        ct.POINTER(_NightFast),
        ct.c_float,
        f32p, f32p, ct.c_uint32, ct.c_uint32, ct.c_uint32,
        f32p, f32p, ct.c_uint32, ct.c_uint32, ct.c_uint32,
        f32p, f32p, ct.c_uint32, ct.c_uint32, ct.c_uint32,
        ct.POINTER(_LinkResult),
    ]
    lib.v13_link_seeds_raw.restype = ct.c_int
    lib.v13_link_seeds_raw_ex.argtypes = [
        ct.POINTER(_LinkParamsFast),
        f32p,
        ct.POINTER(_NightFast),
        ct.c_float,
        f32p, f32p, ct.c_uint32, ct.c_uint32, ct.c_uint32,
        f32p, f32p, ct.c_uint32, ct.c_uint32, ct.c_uint32,
        f32p, f32p, ct.c_uint32, ct.c_uint32, ct.c_uint32,
        ct.c_uint32,
        ct.POINTER(_LinkResult),
    ]
    lib.v13_link_seeds_raw_ex.restype = ct.c_int
    lib.v13_link_seeds_4stage.argtypes = [
        ct.POINTER(_LinkParams4),
        f32p,
        ct.POINTER(_Night4),
        f32p, f32p, ct.c_uint32, ct.c_uint32, ct.c_uint32,
        f32p, f32p, ct.c_uint32, ct.c_uint32, ct.c_uint32,
        f32p, f32p, ct.c_uint32, ct.c_uint32, ct.c_uint32,
        ct.c_uint32,
        ct.POINTER(_LinkResult),
    ]
    lib.v13_link_seeds_4stage.restype = ct.c_int

    sizes = (ct.c_uint32 * 3)()
    lib.v13_struct_sizes(sizes)
    if list(sizes) != [ct.sizeof(t) for t in (_LinkParams4, _Night4, _LinkResult)]:
        raise RuntimeError("season_gpu.py and season_gpu.m disagree on a struct layout")

    code = lib.v13_setup(src_metal.read_bytes())
    if code != 0:
        return None
    return lib


def metal_available() -> bool:
    return _load_metal() is not None


def use_gpu(device: str) -> bool:
    """True for the GPU, False only when the caller asked for "cpu" by name.

    A GPU that is missing or whose code does not compile is an error, never a
    reason to carry on on the CPU: that is slower by far and takes every core.
    """
    if device == "cpu":
        return False
    if device not in ("auto", "gpu"):
        raise ValueError(f"unknown device {device!r}")
    if not metal_available():
        raise RuntimeError("Metal GPU is unavailable or its code failed to compile; not falling back to the CPU")
    return True


def device_name() -> str | None:
    lib = _load_metal()
    if lib is None:
        return None
    buf = ct.create_string_buffer(256)
    if lib.v13_device_name(buf, 256) != 0:
        return None
    return buf.value.decode("utf-8", errors="replace")


def _track_groups_dist(x: np.ndarray, y: np.ndarray, stride: int, rows: int, bonus: np.ndarray, cells=(4, 2)):
    """2-level nested track groups with per-group max bonus for exact pruned scan."""
    ends = np.column_stack((x[:, 0], y[:, 0], x[:, -1], y[:, -1]))
    keys = np.column_stack([ends // c for c in cells])
    order = np.lexsort(keys.T[::-1])
    keys, x, y = keys[order], x[order], y[order]
    bon_ord = bonus[order]
    change = keys[1:] != keys[:-1]
    n = x.shape[1]
    starts, boxes = [], []
    for columns in (4, 8):
        begin = np.r_[0, np.flatnonzero(change[:, :columns].any(1)) + 1]
        low = [np.minimum.reduceat(a, begin) for a in (x, y)]
        high = [np.maximum.reduceat(a, begin) for a in (x, y)]
        size = np.maximum(*(b - a for a, b in zip(low, high, strict=True))) + 1
        starts.append(begin)
        boxes.append((*low, size))
    if len(starts[1]) * 2 > len(x) or max(b[2].max() for b in boxes) > 8:
        return None
    night = np.arange(n)
    slabs = sorted({(k, int(w)) for _, _, s in boxes for k in night for w in np.unique(s[:, k])})
    if len(slabs) * rows * stride >= 2**32:
        return None
    lookup = np.zeros((n, 9), np.int64)
    for i, (k, w) in enumerate(slabs):
        lookup[k, w] = i
    corners = [((lookup[night, s] * rows + b) * stride + a) for a, b, s in boxes]
    first = np.r_[np.searchsorted(starts[1], starts[0]), len(starts[1])]
    lists = (*corners, first, np.r_[starts[1], len(x)], order)
    coarse_bon = np.ascontiguousarray(np.maximum.reduceat(bon_ord, starts[0]), dtype=np.float32)
    fine_bon = np.ascontiguousarray(np.maximum.reduceat(bon_ord, starts[1]), dtype=np.float32)
    return (
        order,
        np.ascontiguousarray(np.array(slabs, np.uint32)),
        [np.ascontiguousarray(a, np.uint32) for a in lists],
        coarse_bon,
        fine_bon,
    )


_TRACK_GROUP_CACHE: OrderedDict[tuple, tuple] = OrderedDict()
_NEXT_GROUP_ID = 0


def _track_groups_dist_cached(x: np.ndarray, y: np.ndarray, stride: int, rows: int, bon: np.ndarray, shifts: np.ndarray):
    """Cached wrapper for _track_groups_dist + ordered shifts/bonus across shuffles and tiles."""
    global _NEXT_GROUP_ID
    h_x = hashlib.blake2b(x.tobytes(), digest_size=16).digest()
    h_y = hashlib.blake2b(y.tobytes(), digest_size=16).digest()
    bon_zero = not np.any(bon)
    h_b = b"\x00" if bon_zero else hashlib.blake2b(bon.tobytes(), digest_size=16).digest()
    key = (x.shape, stride, rows, h_x, h_y, h_b)
    hit = _TRACK_GROUP_CACHE.get(key)
    if hit is not None:
        _TRACK_GROUP_CACHE.move_to_end(key)
        return hit
    groups = _track_groups_dist(x, y, stride, rows, bon)
    if groups is None:
        res = None
    else:
        _NEXT_GROUP_ID += 1
        order, slabs, lists, coarse_bon, fine_bon = groups
        shifts_ord = np.ascontiguousarray(shifts[order], dtype=np.uint32)
        bon_ord = np.ascontiguousarray(bon[order], dtype=np.float32)
        res = (shifts_ord, bon_ord, slabs, lists, coarse_bon, fine_bon, _NEXT_GROUP_ID)
    _TRACK_GROUP_CACHE[key] = res
    if len(_TRACK_GROUP_CACHE) > 16:
        _TRACK_GROUP_CACHE.popitem(last=False)
    return res


def scan_dist_gpu(
    p: np.ndarray,
    f: np.ndarray,
    offs: np.ndarray,
    bonus: np.ndarray,
    x0: int,
    y0: int,
    width: int,
    height: int,
    batch: int = 16384,
    floor: float | None = None,
    positive_only: bool = False,
) -> dict[int, tuple[np.ndarray, np.ndarray]]:
    """Optimized Metal GPU distance-stratified shift-and-stack discovery scan."""
    lib = _load_metal()
    if lib is None:
        raise RuntimeError("Metal GPU is unavailable")
    p32 = np.ascontiguousarray(p, dtype=np.float32)
    f32 = np.ascontiguousarray(f, dtype=np.float32)
    n, h, w = p32.shape
    if p32.size >= 2**31:
        raise ValueError("map too large for 32-bit GPU offsets")
    d = np.asarray(offs, dtype=np.int64)
    x, y = d[:, 0] + x0, d[:, 1] + y0
    if x.min() < 0 or y.min() < 0 or x.max() + width > w or y.max() + height > h:
        raise ValueError("track outside maps")
    shifts = np.ascontiguousarray((np.arange(n) * h + y) * w + x, dtype=np.uint32)
    bon = np.ascontiguousarray(bonus, dtype=np.float32)

    high = np.empty((height, width), dtype=np.float32)
    low = np.empty((height, width), dtype=np.float32)
    hi = np.empty((height, width), dtype=np.int32)
    lo = np.empty((height, width), dtype=np.int32)

    groups = _track_groups_dist_cached(x, y, w, h, bon, shifts) if floor is not None else None
    if groups is not None:
        shifts_ord, bon_ord, slabs, lists, coarse_bon, fine_bon, _gid = groups
        code = lib.v13_scan_dist_pruned_ex(
            p32, f32, p32.size,
            shifts_ord, bon_ord,
            len(d), n, w, h, width, height,
            len(slabs), slabs.ctypes.data,
            len(coarse_bon),
            (ct.c_void_p * 5)(*(a.ctypes.data for a in lists)),
            (ct.c_size_t * 5)(*(a.nbytes for a in lists)),
            coarse_bon, fine_bon, len(fine_bon),
            float(floor), 1024, 1 if positive_only else 0,
            high, low, hi, lo,
        )
        if code != 0:
            raise RuntimeError(f"v13_scan_dist_pruned_ex failed with code {code}")
        return {1: (high, hi), -1: (low, lo)}

    code = lib.v13_scan_dist(
        p32, f32, p32.size,
        shifts, bon,
        len(d), n, w, width, height,
        batch,
        high, low, hi, lo,
    )
    if code != 0:
        raise RuntimeError(f"v13_scan_dist failed with code {code}")
    return {1: (high, hi), -1: (low, lo)}


def scan_anchor_gpu(
    psi: np.ndarray,
    phi: np.ndarray,
    offs: np.ndarray,
    x0: int,
    y0: int,
    width: int,
    height: int,
    step: int = 2,
    cap: float = 4.0,
    floor: float = 4.2,
) -> tuple[np.ndarray, np.ndarray]:
    """Zero-copy cropped uchar2 anchor scan directly from full-res (psi, phi)."""
    lib = _load_metal()
    if lib is None:
        raise RuntimeError("Metal GPU is unavailable")
    psi32 = np.ascontiguousarray(psi, dtype=np.float32)
    phi32 = np.ascontiguousarray(phi, dtype=np.float32)
    n, h_hi, w_hi = psi32.shape
    d = np.asarray(offs, dtype=np.int64)
    min_dx, max_dx = int(d[:, 0, :].min()), int(d[:, 0, :].max())
    min_dy, max_dy = int(d[:, 1, :].min()), int(d[:, 1, :].max())
    ox_s = int(x0) + min_dx
    oy_s = int(y0) + min_dy
    w_c = int(width) + (max_dx - min_dx) + 8
    h_c = int(height) + (max_dy - min_dy) + 8
    gx = d[:, 0, :] - min_dx
    gy = d[:, 1, :] - min_dy
    shifts = np.ascontiguousarray((np.arange(n) * h_c + gy) * w_c + gx, dtype=np.uint32)
    bon = np.zeros(len(d), dtype=np.float32)
    groups = _track_groups_dist_cached(gx, gy, w_c, h_c, bon, shifts)
    if groups is None or int(psi32.size) >= 2**31:
        # Fallback to padded scan_dist_gpu
        import fast_stack
        p_prep, f_prep = fast_stack.prepare(psi32[:, ::step, ::step], phi32[:, ::step, ::step], cap)
        mx_x = int(np.abs(d[:, 0, :]).max()) + 1
        mx_y = int(np.abs(d[:, 1, :]).max()) + 1
        p_pad = np.ascontiguousarray(np.pad(p_prep, ((0, 0), (mx_y, mx_y), (mx_x, mx_x))), dtype=np.float32)
        f_pad = np.ascontiguousarray(np.pad(f_prep, ((0, 0), (mx_y, mx_y), (mx_x, mx_x))), dtype=np.float32)
        return scan_dist_gpu(
            p_pad, f_pad, offs, bon, int(x0) + mx_x, int(y0) + mx_y, int(width), int(height),
            floor=float(floor), positive_only=True,
        )[1]

    shifts_ord, _bon_ord, slabs, lists, coarse_bon, _fine_bon, group_id = groups
    high = np.empty((height, width), dtype=np.float32)
    hi = np.empty((height, width), dtype=np.int32)
    code = lib.v13_scan_anchor_u8(
        psi32, phi32, int(n), int(h_hi), int(w_hi),
        int(h_c), int(w_c), int(ox_s), int(oy_s), int(step), float(cap),
        shifts_ord, len(d), int(width), int(height),
        len(slabs), slabs.ctypes.data, len(coarse_bon),
        (ct.c_void_p * 5)(*(a.ctypes.data for a in lists)),
        (ct.c_size_t * 5)(*(a.nbytes for a in lists)),
        int(group_id), float(floor), high, hi,
    )
    if code != 0:
        raise RuntimeError(f"v13_scan_anchor_u8 failed with code {code}")
    return high, hi


INNER_DAYS = 400.0  # seasons next to the anchor season


def link_seeds_gpu(
    se: np.ndarray,
    sn: np.ndarray,
    su_par: np.ndarray,
    su_perp: np.ndarray,
    s_hat: np.ndarray,
    p_hat: np.ndarray,
    slope_norm: float,
    escape_const: float,
    inv_min: float,
    inv_max: float,
    dt_all: np.ndarray,
    par_e: np.ndarray,
    par_n: np.ndarray,
    season_id: np.ndarray,
    layer_id: np.ndarray,
    night_in_layer: np.ndarray,
    psi_list: list[np.ndarray],
    phi_list: list[np.ndarray],
    orig_e: np.ndarray,
    orig_n: np.ndarray,
    pix_hi: np.ndarray,
    cap: float = 4.0,
    reuse_pyramid: bool = False,
    k0: int = 8,
    k1: int = 48,
    k2: int = 24,
):
    """Optimized Metal GPU zero-copy tiled pyramid + 4-stage L2-resident 27-night linker."""
    lib = _load_metal()
    if lib is None:
        raise RuntimeError("Metal GPU is unavailable")

    n_seeds = len(se)
    n_nights = len(dt_all)
    # Stage 1AB ranks paths on the inner seasons first, so group the nights: anchor, inner, outer.
    night_class = np.where(np.asarray(layer_id) == 0, 0, np.where(np.abs(dt_all) <= INNER_DAYS, 1, 2))
    night_ord = np.argsort(night_class, kind="stable")
    dt_all, par_e, par_n, season_id, layer_id, night_in_layer = (
        np.asarray(a)[night_ord] for a in (dt_all, par_e, par_n, season_id, layer_id, night_in_layer)
    )
    # Sort seeds spatially into 16"x16" tiles for L2 cache locality across concurrent threadgroups
    bx = np.floor(se / 16.0).astype(np.int32)
    by = np.floor(sn / 16.0).astype(np.int32)
    seed_ord = np.lexsort((by, bx))
    inv_ord = np.empty(n_seeds, dtype=np.intp)
    inv_ord[seed_ord] = np.arange(n_seeds)
    seeds4 = np.ascontiguousarray(np.column_stack([se[seed_ord], sn[seed_ord], su_par[seed_ord], su_perp[seed_ord]]), dtype=np.float32)

    psis = [np.ascontiguousarray(a, dtype=np.float32) for a in psi_list]
    phis = [np.ascontiguousarray(a, dtype=np.float32) for a in phi_list]

    layer_off_sm = [0, 0, 0]
    layer_off_sm2 = [0, 0, 0]
    layer_off_sm4 = [0, 0, 0]
    h_hi = [a.shape[1] for a in psis]
    w_hi = [a.shape[2] for a in psis]
    h_sm = [(h + 1) // 2 for h in h_hi]
    w_sm = [(w + 1) // 2 for w in w_hi]
    h_sm2 = [(h + 1) // 2 for h in h_sm]
    w_sm2 = [(w + 1) // 2 for w in w_sm]
    h_sm4 = [(h + 1) // 2 for h in h_sm2]
    w_sm4 = [(w + 1) // 2 for w in w_sm2]
    tot_sm = 0
    tot_sm2 = 0
    tot_sm4 = 0
    for l in range(3):
        layer_off_sm[l] = tot_sm
        layer_off_sm2[l] = tot_sm2
        layer_off_sm4[l] = tot_sm4
        tot_sm += psis[l].shape[0] * h_sm[l] * w_sm[l]
        tot_sm2 += psis[l].shape[0] * h_sm2[l] * w_sm2[l]
        tot_sm4 += psis[l].shape[0] * h_sm4[l] * w_sm4[l]

    cfg = _LinkParams4()
    cfg.n_seeds = n_seeds
    cfg.seed_offset = 0
    cfg.n_nights = n_nights
    cfg.s_hat_e = float(s_hat[0])
    cfg.s_hat_n = float(s_hat[1])
    cfg.p_hat_e = float(p_hat[0])
    cfg.p_hat_n = float(p_hat[1])
    cfg.slope_norm = float(slope_norm)
    cfg.escape_const = float(escape_const)
    cfg.inv_min = float(inv_min)
    cfg.inv_max = float(inv_max)
    cfg.cap = float(cap)
    cfg.k0 = int(k0)
    cfg.k1 = int(k1)
    cfg.k2 = int(k2)
    cfg.n_anchor = int((night_class == 0).sum())
    cfg.n_inner = int((night_class == 1).sum())

    nights_arr = (_Night4 * n_nights)()
    for k in range(n_nights):
        lid = int(layer_id[k])
        nl = int(night_in_layer[k])
        sid = int(season_id[k])
        dt = float(dt_all[k])
        pe = float(par_e[k])
        pn = float(par_n[k])
        oe = float(orig_e[lid])
        on = float(orig_n[lid])
        ip_hi = 1.0 / float(pix_hi[lid])
        ip_sm = 0.5 * ip_hi
        ip_sm2 = 0.25 * ip_hi
        ip_sm4 = 0.125 * ip_hi
        cx_hi = 0.5 * w_hi[lid] - 0.5
        cy_hi = 0.5 * h_hi[lid] - 0.5
        cx_sm = 0.5 * cx_hi
        cy_sm = 0.5 * cy_hi
        cx_sm2 = 0.25 * cx_hi
        cy_sm2 = 0.25 * cy_hi
        cx_sm4 = 0.5 * cx_sm2
        cy_sm4 = 0.5 * cy_sm2

        nm = nights_arr[k]
        nm.season_bit = (1 << sid) if (0 <= sid < 5) else 0
        if abs(dt) <= INNER_DAYS:
            nm.base_sm4 = layer_off_sm2[lid] + nl * h_sm2[lid] * w_sm2[lid]
            nm.w_sm4 = w_sm2[lid]
            nm.h_sm4 = h_sm2[lid]
            nm.par_ex_sm4 = -pe * ip_sm2
            nm.dt_ex_sm4 = -dt * ip_sm2
            nm.ox_sm4 = cx_sm2 + oe * ip_sm2
            nm.inv_pix_sm4 = ip_sm2
            nm.par_ny_sm4 = pn * ip_sm2
            nm.dt_ny_sm4 = dt * ip_sm2
            nm.oy_sm4 = cy_sm2 - on * ip_sm2
        else:
            nm.base_sm4 = tot_sm2 + layer_off_sm4[lid] + nl * h_sm4[lid] * w_sm4[lid]
            nm.w_sm4 = w_sm4[lid]
            nm.h_sm4 = h_sm4[lid]
            nm.par_ex_sm4 = -pe * ip_sm4
            nm.dt_ex_sm4 = -dt * ip_sm4
            nm.ox_sm4 = cx_sm4 + oe * ip_sm4
            nm.inv_pix_sm4 = ip_sm4
            nm.par_ny_sm4 = pn * ip_sm4
            nm.dt_ny_sm4 = dt * ip_sm4
            nm.oy_sm4 = cy_sm4 - on * ip_sm4

        nm.base_sm2 = layer_off_sm2[lid] + nl * h_sm2[lid] * w_sm2[lid]
        nm.w_sm2 = w_sm2[lid]
        nm.h_sm2 = h_sm2[lid]
        nm.par_ex_sm2 = -pe * ip_sm2
        nm.dt_ex_sm2 = -dt * ip_sm2
        nm.ox_sm2 = cx_sm2 + oe * ip_sm2
        nm.inv_pix_sm2 = ip_sm2
        nm.par_ny_sm2 = pn * ip_sm2
        nm.dt_ny_sm2 = dt * ip_sm2
        nm.oy_sm2 = cy_sm2 - on * ip_sm2

        nm.base_sm = layer_off_sm[lid] + nl * h_sm[lid] * w_sm[lid]
        nm.w_sm = w_sm[lid]
        nm.h_sm = h_sm[lid]
        nm.par_ex_sm = -pe * ip_sm
        nm.dt_ex_sm = -dt * ip_sm
        nm.ox_sm = cx_sm + oe * ip_sm
        nm.inv_pix_sm = ip_sm
        nm.par_ny_sm = pn * ip_sm
        nm.dt_ny_sm = dt * ip_sm
        nm.oy_sm = cy_sm - on * ip_sm

        nm.layer_id = lid
        nm.nl_hi = nl
        nm.w_hi = w_hi[lid]
        nm.h_hi = h_hi[lid]
        nm.season_id = sid
        nm.par_ex_hi = -pe * ip_hi
        nm.dt_ex_hi = -dt * ip_hi
        nm.ox_hi = cx_hi + oe * ip_hi
        nm.inv_pix_hi = ip_hi
        nm.par_ny_hi = pn * ip_hi
        nm.dt_ny_hi = dt * ip_hi
        nm.oy_hi = cy_hi - on * ip_hi

    res_arr = (_LinkResult * n_seeds)()
    code = lib.v13_link_seeds_4stage(
        ct.byref(cfg),
        seeds4,
        nights_arr,
        psis[0], phis[0], psis[0].shape[0], h_hi[0], w_hi[0],
        psis[1], phis[1], psis[1].shape[0], h_hi[1], w_hi[1],
        psis[2], phis[2], psis[2].shape[0], h_hi[2], w_hi[2],
        1 if reuse_pyramid else 0,
        res_arr,
    )
    if code != 0:
        raise RuntimeError(f"v13_link_seeds_4stage failed with code {code}")

    res_dtype = np.dtype([
        ("score", np.float32),
        ("rem_snr", np.float32),
        ("e0", np.float32),
        ("n0", np.float32),
        ("inv_d", np.float32),
        ("ve", np.float32),
        ("vn", np.float32),
        ("n_val", np.int32),
        ("n_seas", np.int32),
    ])
    view = np.frombuffer(res_arr, dtype=res_dtype, count=n_seeds)
    return (
        view["score"][inv_ord].copy(),
        view["rem_snr"][inv_ord].copy(),
        view["e0"][inv_ord].copy(),
        view["n0"][inv_ord].copy(),
        view["inv_d"][inv_ord].copy(),
        view["ve"][inv_ord].copy(),
        view["vn"][inv_ord].copy(),
        view["n_val"][inv_ord].copy(),
        view["n_seas"][inv_ord].copy(),
    )
