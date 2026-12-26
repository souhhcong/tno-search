"""Cross-season pairs of short within-season doublets (doublets.c) for slow distant bodies.

The second pass can skip quads already searched in the first window. It still needs the
short doublets in each season because the other season may supply a newly allowed pair.
Surviving 4-night quads go straight into season_gpu.settle and season_gpu.follow.
"""
from __future__ import annotations

import ctypes as ct
import math
import queue
import subprocess
import sys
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
MAX_OUT_PER_G = 1_500_000   # initial capacity, retried at the exact count
WORKERS = 7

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
        ct.c_double, ct.POINTER(_HLQuad), ct.c_long, ct.POINTER(_HLStats),
    ]
    lib.hl_run_g_group.restype = None
    lib.hl_first.argtypes = [ct.c_int, ct.POINTER(ct.c_void_p), ct.POINTER(ct.c_size_t),
                             ct.POINTER(ct.c_uint64), ct.POINTER(ct.c_uint8)]
    lib.hl_first.restype = ct.c_int
    lib.hl_seen_new.argtypes = [ct.POINTER(ct.c_uint64), ct.c_size_t]
    lib.hl_seen_new.restype = ct.c_void_p
    lib.hl_seen_free.argtypes = [ct.c_void_p]
    lib.hl_seen_free.restype = None
    lib.hl_seen_filter.argtypes = [ct.c_void_p, ct.c_void_p, ct.c_size_t, ct.POINTER(ct.c_uint8)]
    lib.hl_seen_filter.restype = ct.c_int
    return lib


@lru_cache(None)
def _gpu_library():
    here = Path(__file__).parent
    src = here / "doublets_gpu.m"
    metal = here / "doublets_gpu.metal"
    if not src.is_file() or not metal.is_file():
        print("doublets: Metal GPU files missing, falling back to CPU doublets.c", file=sys.stderr, flush=True)
        return None
    try:
        with tempfile.TemporaryDirectory() as tmp:
            so = f"{tmp}/d_gpu.dylib"
            subprocess.run(
                ["cc", "-O3", "-fobjc-arc", "-dynamiclib",
                 "-framework", "Metal", "-framework", "Foundation",
                 str(src), "-o", so],
                check=True,
                capture_output=True,
            )
            lib = ct.CDLL(so)
    except (OSError, subprocess.CalledProcessError) as err:
        detail = getattr(err, "stderr", b"") or b""
        if isinstance(detail, bytes):
            detail = detail.decode(errors="replace")
        print(f"doublets: Metal GPU build failed ({err}) {detail[:240].strip()}, falling back to CPU doublets.c", file=sys.stderr, flush=True)
        return None
    lib.gpu_setup.argtypes = [ct.c_char_p]
    lib.gpu_setup.restype = ct.c_int
    if not lib.gpu_setup(str(metal).encode()):
        print("doublets: Metal GPU unavailable, falling back to CPU doublets.c", file=sys.stderr, flush=True)
        return None
    lib.doublets_gpu_ctx_new.argtypes = []
    lib.doublets_gpu_ctx_new.restype = ct.c_void_p
    lib.doublets_gpu_ctx_free.argtypes = [ct.c_void_p]
    lib.doublets_gpu_ctx_free.restype = None
    lib.hl_run_g_group_gpu.argtypes = [
        ct.c_void_p,
        ct.POINTER(_HLDet), ct.c_int,
        ct.POINTER(ct.c_int), ct.c_int,
        ct.POINTER(ct.c_double), ct.POINTER(ct.c_int), ct.c_int,
        ct.c_double, ct.c_double, ct.POINTER(ct.c_double), ct.c_int,
        ct.c_double, ct.c_double, ct.c_double, ct.c_double,
        ct.c_double, ct.c_double, ct.c_double, ct.c_double,
        ct.c_double, ct.POINTER(_HLQuad), ct.c_long, ct.POINTER(_HLStats),
    ]
    lib.hl_run_g_group_gpu.restype = None
    return lib


WIDE = (20., 45., 80.)
LONGER = (25., 80., 80.)


def dt_max_for(distance_au: float, limits: tuple = WIDE) -> float:
    """Maximum separation in days in the <50, 50–75 and >=75 AU bands."""
    return limits[0 if distance_au < 50 else 1 if distance_au < 75 else 2]


def has_cross_season_doublets(nights: np.ndarray, distance_au: float) -> bool:
    """Whether `nights` holds at least one doublet (<= dt_max days) in each of two separate seasons."""
    u = np.sort(np.unique(nights))
    if len(u) < 4:
        return False
    dt_max = dt_max_for(distance_au, LONGER)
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


def _g_groups(gmin: float, gmax: float, half_span: float, step_g: float, limits: tuple = WIDE, previous: tuple | None = None) -> list[dict]:
    ng = max(1, int(math.ceil((gmax - gmin) / step_g)))
    gs = np.linspace(gmin, gmax, ng + 1)
    g_mids = 0.5 * (gs[:-1] + gs[1:])
    groups: list[dict] = []
    for g in g_mids:
        r_au = 1.0 / g
        dt_max = dt_max_for(r_au, limits)
        previous_max = dt_max_for(r_au, previous) if previous else 0.
        if previous_max >= dt_max:
            continue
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
            g=float(g), w_mids=w_mids.tolist(), dt_max=dt_max, previous_max=previous_max,
            r_pos=r_pos, r_vel=r_vel, r_mag=0.90,
        ))
    return groups


def _unique_quads_packed(groups: list[np.ndarray]) -> np.ndarray:
    """Deduplicate contiguous HLQuad batches into one compact HLQuad array in first-seen order."""
    if any(g.dtype != _HLQUAD_DTYPE or g.ndim != 1 or not g.flags.c_contiguous for g in groups):
        raise ValueError("expected contiguous quad batches")
    n = len(groups)
    data = (ct.c_void_p * n)(*(g.ctypes.data for g in groups))
    sizes = (ct.c_size_t * n)(*map(len, groups))
    weights = np.random.default_rng(0).integers(1, 2 ** 63, 4, dtype="u8") | np.uint64(1)
    keep = np.empty(sum(sizes), bool)
    if not _library().hl_first(n, data, sizes, weights.ctypes.data_as(ct.POINTER(ct.c_uint64)),
                               keep.ctypes.data_as(ct.POINTER(ct.c_uint8))):
        raise MemoryError("could not allocate quad table")
    out = np.empty(np.count_nonzero(keep), dtype=_HLQUAD_DTYPE)
    src = dst = 0
    groups.reverse()
    while groups:
        group = groups.pop()
        kept = group[keep[src:src + len(group)]]
        out[dst:dst + len(kept)] = kept
        src += len(group)
        dst += len(kept)
    return out


def _unique_quads(groups: list[np.ndarray]) -> tuple[np.ndarray, np.ndarray]:
    """Consume contiguous HLQuad batches in order, copying just the first state of each quad."""
    packed = _unique_quads_packed(groups)
    return packed["rows"].astype(np.int64), packed["state"].astype(np.float64)


def _run_quads(
    sky,
    on_batch: Callable[[np.ndarray], None],
    *,
    near: float = 35.0,
    far: float = 150.0,
    chance_p: float = 1e-3,
    mag_fn: Callable | None = None,
    step_g: float = STEP_G,
    lin_rms: float = LIN_RMS,
    workers: int = WORKERS,
    limits: tuple = WIDE,
    previous: tuple | None = None,
    use_gpu: bool | None = None,
    batch_size: int = SETTLE_BATCH,
) -> tuple[float, dict]:
    """Stream deduplicated cross-season 4-night candidate quads into `on_batch`: (t_mid, stats)."""
    x = sky.pts["x"].astype(np.float64)
    y = sky.pts["y"].astype(np.float64)
    t_raw = sky.pts["t"].astype(np.float64)
    if len(t_raw) < 4:
        return 0.0, dict(g_steps=0, slices=0, doublets=0, kd_pairs=0, lin_ok=0, unique_lin=0, overflow=0)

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
        return t_mid, dict(g_steps=0, slices=0, doublets=0, kd_pairs=0, lin_ok=0, unique_lin=0, overflow=0)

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

    gpu_lib = _gpu_library() if use_gpu is not False else None
    if use_gpu is True and gpu_lib is None:
        raise RuntimeError("Metal GPU unavailable for doublets_gpu")
    on_gpu = gpu_lib is not None
    lib = _library()
    dets_ptr = dets.ctypes.data_as(ct.POINTER(_HLDet))
    ns_ptr = night_start.ctypes.data_as(ct.POINTER(ct.c_int))
    nd_ptr = night_day.ctypes.data_as(ct.POINTER(ct.c_double))
    nse_ptr = night_season.ctypes.data_as(ct.POINTER(ct.c_int))
    gmin, gmax = 1.0 / far, 1.0 / near
    max_rms_rad = lin_rms / AS
    groups = _g_groups(gmin, gmax, half_span, step_g, limits, previous)

    if on_gpu:
        workers = 1 if len(dets) > 700_000 else max(1, min(workers, 2))
        ctxs = [gpu_lib.doublets_gpu_ctx_new() for _ in range(workers)]
        if not all(ctxs):
            for c in ctxs:
                if c:
                    gpu_lib.doublets_gpu_ctx_free(c)
            raise MemoryError("doublets_gpu_ctx_new failed")
    else:
        # A dense g slice can hold tens of millions of doublets. Retain the
        # four-worker memory budget above the size of the benchmark planes.
        if len(dets) > 700_000:
            workers = min(workers, 4)
        ctxs = [None] * max(1, workers)

    pool_q: queue.SimpleQueue | None = None
    single_ctx = ctxs[0] if ctxs else None
    single_cap = [MAX_OUT_PER_G]
    if workers > 1:
        pool_q = queue.SimpleQueue()
        for c in ctxs:
            pool_q.put((c, [MAX_OUT_PER_G]))

    def one(gr: dict):
        w_arr = np.ascontiguousarray(gr["w_mids"], dtype=np.float64)
        ctx, cap_box = pool_q.get() if pool_q is not None else (single_ctx, single_cap)
        capacity = max(MAX_OUT_PER_G, cap_box[0])
        try:
            while True:
                out_arr = np.empty(capacity, dtype=_HLQUAD_DTYPE)
                st = _HLStats()
                if on_gpu:
                    gpu_lib.hl_run_g_group_gpu(
                        ctx, dets_ptr, len(dets), ns_ptr, n_nights, nd_ptr, nse_ptr, n_seasons,
                        gr["g"], step_g, w_arr.ctypes.data_as(ct.POINTER(ct.c_double)), len(w_arr),
                        gr["dt_max"], gr["previous_max"], gr["r_pos"], gr["r_vel"], gr["r_mag"],
                        mag_chi, max_rms_rad, gmin, gmax,
                        out_arr.ctypes.data_as(ct.POINTER(_HLQuad)), capacity, ct.byref(st),
                    )
                else:
                    lib.hl_run_g_group(
                        dets_ptr, len(dets), ns_ptr, n_nights, nd_ptr, nse_ptr, n_seasons,
                        gr["g"], step_g, w_arr.ctypes.data_as(ct.POINTER(ct.c_double)), len(w_arr),
                        gr["dt_max"], gr["previous_max"], gr["r_pos"], gr["r_vel"], gr["r_mag"],
                        mag_chi, max_rms_rad, gmin, gmax,
                        out_arr.ctypes.data_as(ct.POINTER(_HLQuad)), capacity, ct.byref(st),
                    )
                if not st.overflow:
                    break
                if st.overflow != 1 or st.lin_ok <= capacity:
                    raise MemoryError(f"doublets failed at g={gr['g']:.8f}, status {st.overflow}")
                capacity = max(int(st.lin_ok), capacity + capacity // 2)
                del out_arr
            n_ok = int(st.lin_ok)
            # Adjacent distance slices often grow together. Reserve headroom
            # before the next slice so a small increase doesn't repeat all its fits.
            cap_box[0] = min(n_ok + n_ok // 3, 8_000_000)
        finally:
            if pool_q is not None:
                pool_q.put((ctx, cap_box))
        got = out_arr[:n_ok] if n_ok else None
        return got, (int(st.doublets) * len(w_arr), int(st.kd_pairs), n_ok, int(st.overflow))

    weights = np.random.default_rng(0).integers(1, 2 ** 63, 4, dtype="u8") | np.uint64(1)
    seen = lib.hl_seen_new(weights.ctypes.data_as(ct.POINTER(ct.c_uint64)), 65536)
    if not seen:
        for c in ctxs:
            if c is not None:
                gpu_lib.doublets_gpu_ctx_free(c)
        raise MemoryError("could not allocate quad seen table")

    pending: list[np.ndarray] = []
    pending_n = 0
    unique_lin = 0
    tot_d = tot_k = tot_l = tot_ovf = 0

    def consume(got: np.ndarray | None, counts: tuple[int, int, int, int]) -> None:
        nonlocal pending, pending_n, unique_lin, tot_d, tot_k, tot_l, tot_ovf
        nd, nk, nl, ovf = counts
        tot_d += nd
        tot_k += nk
        tot_l += nl
        tot_ovf += ovf
        if got is None or not len(got):
            return
        keep = np.empty(len(got), dtype=np.uint8)
        if not lib.hl_seen_filter(seen, got.ctypes.data, len(got), keep.ctypes.data_as(ct.POINTER(ct.c_uint8))):
            raise MemoryError("could not grow quad seen table")
        kept = got[keep.view(bool)]
        del got, keep
        if not len(kept):
            return
        unique_lin += len(kept)
        pending.append(kept)
        pending_n += len(kept)
        if pending_n >= batch_size:
            merged = pending[0] if len(pending) == 1 else np.concatenate(pending)
            pending = []
            lo = 0
            while len(merged) - lo >= batch_size:
                on_batch(merged[lo:lo + batch_size])
                lo += batch_size
            if lo < len(merged):
                tail = merged[lo:].copy()
                pending = [tail]
                pending_n = len(tail)
            else:
                pending_n = 0
            del merged

    try:
        if workers <= 1:
            for gr in groups:
                got, counts = one(gr)
                consume(got, counts)
        else:
            with ThreadPoolExecutor(max_workers=workers) as pool:
                for got, counts in pool.map(one, groups, buffersize=workers):
                    consume(got, counts)
        if pending_n:
            merged = pending[0] if len(pending) == 1 else np.concatenate(pending)
            pending = []
            pending_n = 0
            on_batch(merged)
    finally:
        lib.hl_seen_free(seen)
        if on_gpu:
            for c in ctxs:
                if c is not None:
                    gpu_lib.doublets_gpu_ctx_free(c)

    stats = dict(
        g_steps=len(groups), slices=sum(len(gr["w_mids"]) for gr in groups),
        doublets=tot_d, kd_pairs=tot_k, lin_ok=tot_l, unique_lin=unique_lin, overflow=tot_ovf,
    )
    return t_mid, stats


def quads(
    sky,
    near: float = 35.0,
    far: float = 150.0,
    chance_p: float = 1e-3,
    mag_fn: Callable | None = None,
    step_g: float = STEP_G,
    lin_rms: float = LIN_RMS,
    workers: int = WORKERS,
    limits: tuple = WIDE,
    previous: tuple | None = None,
    use_gpu: bool | None = None,
) -> tuple[np.ndarray, np.ndarray, float, dict]:
    """Find cross-season 4-night candidate quads: (rows (N,4), states (N,6), t_mid, stats)."""
    empty_r, empty_s = np.empty((0, 4), np.int64), np.empty((0, 6), np.float64)
    chunks: list[np.ndarray] = []
    t_mid, stats = _run_quads(
        sky, chunks.append,
        near=near, far=far, chance_p=chance_p, mag_fn=mag_fn, step_g=step_g,
        lin_rms=lin_rms, workers=workers, limits=limits, previous=previous, use_gpu=use_gpu,
    )
    if not chunks:
        return empty_r, empty_s, t_mid, stats
    packed = chunks[0] if len(chunks) == 1 else np.concatenate(chunks)
    return packed["rows"].astype(np.int64), packed["state"].astype(np.float64), t_mid, stats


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
    limits: tuple = WIDE,
    previous: tuple | None = None,
) -> tuple[int, dict]:
    """Find cross-season doublet quads and follow them across all nights on the Metal GPU."""
    found: dict = {}
    night = sky.night_id
    chi_cut = rule.per_dof * 4.5
    t_mid_box = [0.0]

    def settle_chunk(chunk: np.ndarray) -> None:
        r_b = chunk["rows"].astype(np.int64)
        four = sky.pts[r_b]
        track = np.zeros(len(r_b), O.TRACK)
        track["first"] = np.arange(len(r_b), dtype="u4") * 4
        track["count"] = 4
        track["epoch"] = np.float32(t_mid_box[0])
        track["state"] = chunk["state"].astype("f4")

        fit = O.settle(track, four.ravel(), rule)
        ok = (fit["state"][:, 4] > 0) & (fit["chi"] < chi_cut)
        if not ok.any():
            return

        r_ok, four_ok, track_ok = r_b[ok], four[ok], track[ok]
        track_ok["state"] = fit["state"][ok]
        track_ok["first"] = np.arange(len(track_ok), dtype="u4") * 4

        k, j, fits = O.follow(track_ok, four_ok.ravel(), sky.pts, night, further, rule, own=night[r_ok], index=sky.index)
        if not len(k):
            return
        hits = np.where(np.arange(o_hits) < fits["nights"][:, None], fits["hits"].astype("i8"), none_val)
        sets = np.sort(np.column_stack([r_ok[k], j.astype("i8"), hits]), axis=1)
        first = first_of_each_fn(np.column_stack([sets, sky.night[r_ok[k]]]))
        found.update(settled_fn(sky, sets[first], fits["state"][first], track_ok["epoch"][k[first]]))

    t_raw = sky.pts["t"].astype(np.float64)
    if len(t_raw) >= 4:
        t_mid_box[0] = 0.5 * (float(t_raw.min()) + float(t_raw.max()))
    _, stats = _run_quads(
        sky, settle_chunk,
        near=near, far=far, chance_p=chance_p, mag_fn=mag_fn,
        workers=workers, limits=limits, previous=previous, batch_size=SETTLE_BATCH,
    )
    if stats["overflow"]:
        raise MemoryError(f"doublets.c overflowed ({stats['overflow']} g groups)")
    return stats["unique_lin"], found
