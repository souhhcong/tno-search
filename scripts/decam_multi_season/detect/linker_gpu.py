"""Metal GPU acceleration for v17 unified multi-season linker."""

from __future__ import annotations

import ctypes as ct
import hashlib
import subprocess
import sys
import tempfile
import threading
from functools import lru_cache
from pathlib import Path

import numpy as np
sys.path.insert(0, str(next(p for p in Path(__file__).resolve().parents if p.name == "scripts")))
import codepaths; codepaths.add()  # noqa: E401,E402

INNER_DAYS = 400.0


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
        ("min_seas", ct.c_int32),
        ("min_nights_2s", ct.c_int32),
        ("pen_2s", ct.c_float),
        ("dist_pen_k", ct.c_float),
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


@lru_cache(None)
def _load_metal():
    here = Path(__file__)
    return build(here.with_suffix(".m"), here.with_suffix(".metal"))


def build(src_m: Path, src_metal: Path):
    """Compile a Metal library with this module's C interface, or None if this machine cannot."""
    try:
        with tempfile.TemporaryDirectory() as tmp:
            lib_path = Path(tmp) / "linker.dylib"
            subprocess.run(
                [
                    "cc", "-O3", "-fobjc-arc", "-dynamiclib",
                    "-framework", "Metal", "-framework", "Foundation",
                    str(src_m), "-o", str(lib_path),
                ],
                check=True,
                capture_output=True,
            )
            lib = ct.CDLL(str(lib_path))
    except subprocess.CalledProcessError as exc:
        print(f"{src_m.name} build failed:\n{exc.stderr.decode(errors='replace')}", file=sys.stderr, flush=True)
        return None
    except Exception as exc:
        print(f"{src_m.name} build failed: {exc}", file=sys.stderr, flush=True)
        return None

    f32p = np.ctypeslib.ndpointer(dtype=np.float32, flags="C_CONTIGUOUS")
    u32p = np.ctypeslib.ndpointer(dtype=np.uint32, flags="C_CONTIGUOUS")
    i32p = np.ctypeslib.ndpointer(dtype=np.int32, flags="C_CONTIGUOUS")
    lib.v17_setup.argtypes = [ct.c_char_p]
    lib.v17_setup.restype = ct.c_int
    lib.v17_link_seeds_4stage.argtypes = [
        ct.POINTER(_LinkParams4),
        f32p,
        ct.POINTER(_Night4),
        f32p, f32p, ct.c_uint32, ct.c_uint32, ct.c_uint32,
        f32p, f32p, ct.c_uint32, ct.c_uint32, ct.c_uint32,
        f32p, f32p, ct.c_uint32, ct.c_uint32, ct.c_uint32,
        ct.c_uint32,
        ct.POINTER(_LinkResult),
    ]
    lib.v17_link_seeds_4stage.restype = ct.c_int
    lib.v17_scan_anchor_u8.argtypes = [
        f32p, f32p, u32p, ct.c_uint64, ct.c_int32, ct.c_int32, ct.c_int32,
        ct.c_int32, ct.c_int32, ct.c_int32, ct.c_int32, ct.c_int32, ct.c_float,
        u32p, ct.c_uint32, ct.c_uint32, ct.c_uint32,
        ct.c_uint32, ct.c_void_p, ct.c_uint32,
        ct.POINTER(ct.c_void_p), ct.POINTER(ct.c_size_t),
        ct.c_uint64, ct.c_float, f32p, i32p,
    ]
    lib.v17_scan_anchor_u8.restype = ct.c_int
    lib.v17_release_maps.argtypes = []
    lib.v17_release_maps.restype = None
    lib.v17_stage_times.argtypes = [ct.POINTER(ct.c_double)]
    lib.v17_stage_times.restype = None

    sizes = (ct.c_uint32 * 3)()
    lib.v17_struct_sizes(sizes)
    if list(sizes) != [ct.sizeof(t) for t in (_LinkParams4, _Night4, _LinkResult)]:
        raise RuntimeError(f"linker_gpu.py and {src_m.name} disagree on a struct layout")

    if lib.v17_setup(src_metal.read_bytes()) != 0:
        return None
    return lib


# The Metal linker has one process-wide pyramid. Only a successful call
# with the same live batch token can reuse it. Never identify maps by address.
_link_lock = threading.Lock()
_pyramid_owner = None


def release_maps(lib=None) -> None:
    """End of a control batch: drop the Metal wrappers of its maps and never reuse its pyramid. lib: see link_seeds_gpu."""
    global _pyramid_owner
    if lib is None and _load_metal.cache_info().currsize:  # nothing to release if never loaded
        lib = _load_metal()
    with _link_lock:
        _pyramid_owner = None
        if lib is not None:
            lib.v17_release_maps()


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
    min_seas: int = 2,
    min_nights_2s: int = 8,
    pen_2s: float = 0.0,
    dist_pen_k: float = 0.0,
    pyramid_token=None,
    lib=None,
):
    """Run v17 4-stage Metal GPU linker supporting 2 or 3 layers and 2+/3+ seasons.

    lib: a library with the same interface to use instead (detector.library()).
    """
    lib = lib or _load_metal()
    if lib is None:
        raise RuntimeError("Metal GPU is unavailable for v17")

    n_seeds = len(se)
    n_nights = len(dt_all)
    if n_nights > 48:
        raise ValueError(f"v17 Metal linker supports up to 48 nights, got {n_nights}")
    if not 1 <= len(psi_list) <= 3:
        raise ValueError(f"Expected 1 to 3 layers, got {len(psi_list)}")

    night_class = np.where(np.asarray(layer_id) == 0, 0, np.where(np.abs(dt_all) <= INNER_DAYS, 1, 2))
    night_ord = np.argsort(night_class, kind="stable")
    dt_all, par_e, par_n, season_id, layer_id, night_in_layer = (
        np.asarray(a)[night_ord] for a in (dt_all, par_e, par_n, season_id, layer_id, night_in_layer)
    )

    bx = np.floor(se / 16.0).astype(np.int32)
    by = np.floor(sn / 16.0).astype(np.int32)
    # Nearby velocities probe nearby parts of the other seasons' maps.
    # Bucket only the dispatch order. The GPU gets the original floats and
    # inv_ord restores seed order before any candidate selection.
    keys = (by, bx)
    if pyramid_token is not None:
        keys += (np.floor(su_perp * 2), np.floor(su_par * 2))
    seed_ord = np.lexsort(keys)
    inv_ord = np.empty(n_seeds, dtype=np.intp)
    inv_ord[seed_ord] = np.arange(n_seeds)
    seeds4 = np.ascontiguousarray(np.column_stack([se[seed_ord], sn[seed_ord], su_par[seed_ord], su_perp[seed_ord]]), dtype=np.float32)

    psis = [np.ascontiguousarray(a, dtype=np.float32) for a in psi_list]
    phis = [np.ascontiguousarray(a, dtype=np.float32) for a in phi_list]
    while len(psis) < 3:
        psis.append(np.zeros((0, 1, 1), dtype=np.float32))
        phis.append(np.zeros((0, 1, 1), dtype=np.float32))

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
    tot_sm = tot_sm2 = tot_sm4 = 0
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
    cfg.min_seas = int(min_seas)
    cfg.min_nights_2s = int(min_nights_2s)
    cfg.pen_2s = float(pen_2s)
    cfg.dist_pen_k = float(dist_pen_k)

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
        ip_sm, ip_sm2, ip_sm4 = 0.5 * ip_hi, 0.25 * ip_hi, 0.125 * ip_hi
        cx_hi, cy_hi = 0.5 * w_hi[lid] - 0.5, 0.5 * h_hi[lid] - 0.5
        cx_sm, cy_sm = 0.5 * cx_hi, 0.5 * cy_hi
        cx_sm2, cy_sm2 = 0.25 * cx_hi, 0.25 * cy_hi
        cx_sm4, cy_sm4 = 0.5 * cx_sm2, 0.5 * cy_sm2

        nm = nights_arr[k]
        nm.season_bit = (1 << sid) if (0 <= sid < 5) else 0
        if abs(dt) <= INNER_DAYS:
            nm.base_sm4 = layer_off_sm2[lid] + nl * h_sm2[lid] * w_sm2[lid]
            nm.w_sm4, nm.h_sm4 = w_sm2[lid], h_sm2[lid]
            nm.par_ex_sm4, nm.dt_ex_sm4, nm.ox_sm4, nm.inv_pix_sm4 = -pe * ip_sm2, -dt * ip_sm2, cx_sm2 + oe * ip_sm2, ip_sm2
            nm.par_ny_sm4, nm.dt_ny_sm4, nm.oy_sm4 = pn * ip_sm2, dt * ip_sm2, cy_sm2 - on * ip_sm2
        else:
            nm.base_sm4 = tot_sm2 + layer_off_sm4[lid] + nl * h_sm4[lid] * w_sm4[lid]
            nm.w_sm4, nm.h_sm4 = w_sm4[lid], h_sm4[lid]
            nm.par_ex_sm4, nm.dt_ex_sm4, nm.ox_sm4, nm.inv_pix_sm4 = -pe * ip_sm4, -dt * ip_sm4, cx_sm4 + oe * ip_sm4, ip_sm4
            nm.par_ny_sm4, nm.dt_ny_sm4, nm.oy_sm4 = pn * ip_sm4, dt * ip_sm4, cy_sm4 - on * ip_sm4

        nm.base_sm2 = layer_off_sm2[lid] + nl * h_sm2[lid] * w_sm2[lid]
        nm.w_sm2, nm.h_sm2 = w_sm2[lid], h_sm2[lid]
        nm.par_ex_sm2, nm.dt_ex_sm2, nm.ox_sm2, nm.inv_pix_sm2 = -pe * ip_sm2, -dt * ip_sm2, cx_sm2 + oe * ip_sm2, ip_sm2
        nm.par_ny_sm2, nm.dt_ny_sm2, nm.oy_sm2 = pn * ip_sm2, dt * ip_sm2, cy_sm2 - on * ip_sm2

        nm.base_sm = layer_off_sm[lid] + nl * h_sm[lid] * w_sm[lid]
        nm.w_sm, nm.h_sm = w_sm[lid], h_sm[lid]
        nm.par_ex_sm, nm.dt_ex_sm, nm.ox_sm, nm.inv_pix_sm = -pe * ip_sm, -dt * ip_sm, cx_sm + oe * ip_sm, ip_sm
        nm.par_ny_sm, nm.dt_ny_sm, nm.oy_sm = pn * ip_sm, dt * ip_sm, cy_sm - on * ip_sm

        nm.layer_id, nm.nl_hi, nm.w_hi, nm.h_hi, nm.season_id = lid, nl, w_hi[lid], h_hi[lid], sid
        nm.par_ex_hi, nm.dt_ex_hi, nm.ox_hi, nm.inv_pix_hi = -pe * ip_hi, -dt * ip_hi, cx_hi + oe * ip_hi, ip_hi
        nm.par_ny_hi, nm.dt_ny_hi, nm.oy_hi = pn * ip_hi, dt * ip_hi, cy_hi - on * ip_hi

    res_arr = (_LinkResult * n_seeds)()
    global _pyramid_owner
    with _link_lock:
        if pyramid_token is not None:
            reuse_pyramid = pyramid_token is _pyramid_owner
        _pyramid_owner = None
        code = lib.v17_link_seeds_4stage(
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
            raise RuntimeError(f"v17_link_seeds_4stage failed with code {code}")
        _pyramid_owner = pyramid_token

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


_ANCHOR_GROUP_CACHE: dict[tuple, object] = {}
_ANCHOR_NEXT_GROUP_ID = 0


def _get_anchor_groups(gx, gy, w_c, h_c, bon, shifts, n_nights: int, cells_override=None):
    global _ANCHOR_NEXT_GROUP_ID
    import season_gpu

    h_x = hashlib.blake2b(gx.tobytes(), digest_size=16).digest()
    h_y = hashlib.blake2b(gy.tobytes(), digest_size=16).digest()
    h_b = b"\x00" if not np.any(bon) else hashlib.blake2b(bon.tobytes(), digest_size=16).digest()
    key = (gx.shape, int(w_c), int(h_c), h_x, h_y, h_b, int(n_nights), cells_override)
    cached = _ANCHOR_GROUP_CACHE.get(key)
    if cached is not None:
        return cached

    if cells_override is not None:
        cell_seq = [cells_override]
    elif n_nights >= 10:
        cell_seq = [(2, 1), (3, 1), (4, 2)]
    else:
        cell_seq = [(4, 2)]

    raw = None
    for cells in cell_seq:
        raw = season_gpu._track_groups_dist(gx, gy, w_c, h_c, bon, cells=cells)
        if raw is not None:
            break
    if raw is None:
        return None
    _ANCHOR_NEXT_GROUP_ID += 1
    order, slabs, lists, coarse_bon, fine_bon = raw
    shifts_ord = np.ascontiguousarray(shifts[order], dtype=np.uint32)
    bon_ord = np.ascontiguousarray(bon[order], dtype=np.float32)
    res = (shifts_ord, bon_ord, slabs, lists, coarse_bon, fine_bon, _ANCHOR_NEXT_GROUP_ID)
    if len(_ANCHOR_GROUP_CACHE) >= 32:
        _ANCHOR_GROUP_CACHE.clear()
    _ANCHOR_GROUP_CACHE[key] = res
    return res


def _direct_groups(shifts, bon):
    """The scan's arguments without window tables, for a library that scans every track. Slot 5 counts tracks."""
    global _ANCHOR_NEXT_GROUP_ID
    _ANCHOR_NEXT_GROUP_ID += 1
    stub = np.zeros(1, dtype=np.uint32)
    return shifts, bon, np.array([[0, 1]], np.uint32), [stub] * 5, bon, bon, _ANCHOR_NEXT_GROUP_ID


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
    cells_override=None,
    anchor_cache=None,
    perm=None,
    map_token: int = 0,
    lib=None,
    direct: bool = False,
) -> tuple[np.ndarray, np.ndarray]:
    """Function-constant tiled uchar2 anchor scan directly from full-res (psi, phi).

    perm: night k of the scan reads map perm[k], as if the maps had been reordered by psi[perm].
    map_token: nonzero only within one control batch whose maps stay the same; lets Metal keep their wrappers.
    lib: a library with the same interface to use instead; then maps it cannot scan are an error, not a
    fallback to the v13 scan. direct: that library scans every track, without window tables.
    """
    import season_gpu

    fallback = lib is None
    lib = lib or _load_metal()
    if lib is None:
        raise RuntimeError("Metal GPU is unavailable")
    psi32 = np.ascontiguousarray(psi, dtype=np.float32)
    phi32 = np.ascontiguousarray(phi, dtype=np.float32)
    n, h_hi, w_hi = psi32.shape
    if perm is None:
        order = np.arange(n, dtype=np.uint32)
    else:
        order = np.ascontiguousarray(perm, dtype=np.uint32)
        if sorted(order.tolist()) != list(range(n)):
            raise ValueError("perm must reorder every night")
    if n < 1 or n > 24 or int(psi32.size) >= 2**31:
        if not fallback:
            raise ValueError(f"the anchor scan takes 1 to 24 nights and under 2^31 pixels, got {psi32.shape}")
        if perm is not None:
            psi32, phi32 = psi32[order], phi32[order]
        return season_gpu.scan_anchor_gpu(
            psi32, phi32, offs, x0, y0, width, height, step=step, cap=cap, floor=floor,
        )

    # The track grid is immutable within a control batch. Keep a strong
    # reference alongside its identity so an array address cannot be recycled.
    key = (id(offs), n, width, height, cells_override)
    if anchor_cache is not None and key in anchor_cache:
        _, min_dx, min_dy, w_c, h_c, groups = anchor_cache[key]
    else:
        d = np.asarray(offs, dtype=np.int64)
        min_dx, max_dx = int(d[:, 0, :].min()), int(d[:, 0, :].max())
        min_dy, max_dy = int(d[:, 1, :].min()), int(d[:, 1, :].max())
        w_c = int(width) + (max_dx - min_dx) + 8
        h_c = int(height) + (max_dy - min_dy) + 8
        gx = d[:, 0, :] - min_dx
        gy = d[:, 1, :] - min_dy
        shifts = np.ascontiguousarray((np.arange(n) * h_c + gy) * w_c + gx, dtype=np.uint32)
        bon = np.zeros(len(d), dtype=np.float32)
        groups = (_direct_groups(shifts, bon) if direct else
                  _get_anchor_groups(gx, gy, w_c, h_c, bon, shifts, n, cells_override=cells_override))
        if anchor_cache is not None:
            anchor_cache[key] = (offs, min_dx, min_dy, w_c, h_c, groups)
    ox_s, oy_s = int(x0) + min_dx, int(y0) + min_dy
    if groups is None:
        if not fallback:
            raise ValueError("no track groups for the anchor scan")
        if perm is not None:
            psi32, phi32 = psi32[order], phi32[order]
        return season_gpu.scan_anchor_gpu(
            psi32, phi32, offs, x0, y0, width, height, step=step, cap=cap, floor=floor,
        )

    shifts_ord, _bon_ord, slabs, lists, coarse_bon, _fine_bon, group_id = groups
    high = np.empty((height, width), dtype=np.float32)
    hi = np.empty((height, width), dtype=np.int32)
    code = lib.v17_scan_anchor_u8(
        psi32, phi32, order, int(map_token), int(n), int(h_hi), int(w_hi),
        int(h_c), int(w_c), int(ox_s), int(oy_s), int(step), float(cap),
        shifts_ord, len(offs), int(width), int(height),
        len(slabs), slabs.ctypes.data, len(coarse_bon),
        (ct.c_void_p * 5)(*(a.ctypes.data for a in lists)),
        (ct.c_size_t * 5)(*(a.nbytes for a in lists)),
        int(group_id), float(floor), high, hi,
    )
    if code != 0:
        raise RuntimeError(f"v17_scan_anchor_u8 failed with code {code}")
    return high, hi
