"""Full-GPU Metal port of scripts/south/triples.c (with automatic CPU fallback)."""
from __future__ import annotations

import ctypes as ct
import math
import subprocess
import sys
import tempfile
from collections.abc import Iterator
from functools import lru_cache
from itertools import combinations
from pathlib import Path

import numpy as np

from scripts.common.rubin_orbit import AS, MU
from scripts.south.simulation import POLE

LANES = 4
MAX_WORK = 16_384
MAX_PAIRS = 256
MAX_WEIGHT = 131_072.0
MIN_CHUNK = 128


class _PairDesc(ct.Structure):
    _fields_ = [("c_grid", ct.c_int), ("mid_off", ct.c_int), ("nm", ct.c_int)]


class _WorkItem(ct.Structure):
    _fields_ = [("pair_idx", ct.c_int), ("a_det", ct.c_int)]


class _TriplesGpuStats(ct.Structure):
    _fields_ = [
        ("n_ac", ct.c_long),
        ("n_surv", ct.c_long),
        ("n_out", ct.c_long),
        ("t_prep", ct.c_double),
        ("t_gpu", ct.c_double),
        ("t_verify", ct.c_double),
        ("overflow", ct.c_int),
    ]


@lru_cache(None)
def _library():
    here = Path(__file__).parent
    src = here / "triples_gpu.m"
    metal = here / "triples_gpu.metal"
    if not src.is_file() or not metal.is_file():
        print("triples_gpu: Metal GPU files missing, falling back to CPU triples.c", file=sys.stderr, flush=True)
        return None
    try:
        with tempfile.TemporaryDirectory() as tmp:
            so = f"{tmp}/triples_gpu.dylib"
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
        print(f"triples_gpu: Metal GPU build failed ({err}) {detail[:240].strip()}, falling back to CPU triples.c", file=sys.stderr, flush=True)
        return None

    lib.triples_gpu_setup.argtypes = [ct.c_char_p]
    lib.triples_gpu_setup.restype = ct.c_int
    if not lib.triples_gpu_setup(str(metal).encode()):
        print("triples_gpu: Metal GPU unavailable, falling back to CPU triples.c", file=sys.stderr, flush=True)
        return None

    lib.triples_ctx_new.argtypes = [ct.c_void_p, ct.c_int]
    lib.triples_ctx_new.restype = ct.c_void_p
    lib.triples_ctx_free.argtypes = [ct.c_void_p]
    lib.triples_ctx_free.restype = None
    lib.triples_ctx_add_grid.argtypes = [ct.c_void_p, ct.POINTER(ct.c_int), ct.c_int, ct.c_double]
    lib.triples_ctx_add_grid.restype = ct.c_int
    lib.triples_ctx_upload.argtypes = [ct.c_void_p]
    lib.triples_ctx_upload.restype = ct.c_int
    lib.triples_gpu_run_batch.argtypes = [
        ct.c_void_p,
        ct.POINTER(_PairDesc), ct.c_int,
        ct.POINTER(ct.c_int), ct.c_int,
        ct.POINTER(_WorkItem), ct.c_int,
        ct.c_double, ct.c_double, ct.c_int,
        ct.c_double, ct.c_double, ct.c_double,
        ct.c_double, ct.c_double, ct.c_double,
        ct.c_int,
        ct.POINTER(_TriplesGpuStats),
    ]
    lib.triples_gpu_run_batch.restype = ct.c_long
    lib.triples_ctx_copy_out.argtypes = [
        ct.c_void_p,
        ct.POINTER(ct.c_int64),
        ct.POINTER(ct.c_double),
        ct.POINTER(ct.c_double),
        ct.c_long,
    ]
    lib.triples_ctx_copy_out.restype = ct.c_int
    return lib


def available() -> bool:
    return _library() is not None


def _stream_batches(
    lib, ctx, pair_list, *,
    near: float, far: float, bins: int, error: float, mag_chi: float,
    prograde: tuple[float, float] | None, mag_limit: float,
    lanes: int = LANES, max_work: int = MAX_WORK, max_pairs: int = MAX_PAIRS,
    max_weight: float = MAX_WEIGHT,
) -> Iterator[tuple[np.ndarray, np.ndarray, np.ndarray]]:
    if not pair_list:
        return
    if not lib.triples_ctx_upload(ctx):
        raise MemoryError("triples_ctx_upload failed")

    gmin, gmax = 1.0 / far, 1.0 / near
    fastest = AS * math.sqrt(2.0 * MU)
    ex, ey = prograde if prograde is not None else (0.0, 0.0)

    def flush(batch):
        n_p = len(batch)
        p_arr = (_PairDesc * n_p)()
        mids: list[int] = []
        works = []
        for pidx, (ia, m_ids, c_gid) in enumerate(batch):
            p_arr[pidx] = _PairDesc(c_gid, len(mids), len(m_ids))
            mids.extend(m_ids)
            arr = np.empty(len(ia), dtype=[("p", "i4"), ("a", "i4")])
            arr["p"] = pidx
            arr["a"] = ia
            works.append(arr)
        mids_np = np.ascontiguousarray(mids, dtype=np.int32)
        work_np = np.ascontiguousarray(np.concatenate(works))
        n_w = len(work_np)

        st = _TriplesGpuStats()
        n = lib.triples_gpu_run_batch(
            ctx, p_arr, n_p,
            mids_np.ctypes.data_as(ct.POINTER(ct.c_int)), len(mids_np),
            work_np.ctypes.data_as(ct.POINTER(_WorkItem)), n_w,
            gmin, gmax, bins, fastest, error, mag_chi,
            ex, ey, mag_limit, lanes,
            ct.byref(st),
        )
        if st.overflow != 0:
            raise MemoryError(f"triples_gpu_run_batch failed (overflow={st.overflow}, n={n})")
        if n > 0:
            rows = np.empty((n, 3), dtype=np.int64)
            g = np.empty(n, dtype=np.float64)
            w = np.empty(n, dtype=np.float64)
            ok = lib.triples_ctx_copy_out(
                ctx,
                rows.ctypes.data_as(ct.POINTER(ct.c_int64)),
                g.ctypes.data_as(ct.POINTER(ct.c_double)),
                w.ctypes.data_as(ct.POINTER(ct.c_double)),
                n,
            )
            if not ok:
                raise MemoryError(f"triples_ctx_copy_out failed (n={n})")
            return rows, g, w
        return None

    batch = []
    w_sum = 0
    cost_sum = 0.0
    for item in pair_list:
        ia, m_ids, c_gid, weight = item if len(item) == 4 else (*item, 1.0)
        if len(ia) == 0 or len(m_ids) == 0:
            continue
        chunk = max(MIN_CHUNK, min(max_work, int(max_weight / max(weight, 1.0))))
        for lo in range(0, len(ia), chunk):
            sub = ia[lo:lo + chunk]
            if batch and (w_sum + len(sub) > max_work or cost_sum + len(sub) * weight > max_weight or len(batch) >= max_pairs):
                got = flush(batch)
                if got is not None:
                    yield got
                batch, w_sum, cost_sum = [], 0, 0.0
            batch.append((sub, m_ids, c_gid))
            w_sum += len(sub)
            cost_sum += len(sub) * weight
            if w_sum >= max_work or cost_sum >= max_weight or len(batch) >= max_pairs:
                got = flush(batch)
                if got is not None:
                    yield got
                batch, w_sum, cost_sum = [], 0, 0.0
    if batch:
        got = flush(batch)
        if got is not None:
            yield got


def all_starts(
    sky, most: int, *,
    window: tuple, skip: tuple | None, error: float,
    packed_fn, brightness_fn, near: float, far: float, bins: int, mag_chi: float,
    cells: tuple[float, float],
) -> Iterator[tuple[np.ndarray, np.ndarray, np.ndarray]]:
    lib = _library()
    if lib is None:
        raise RuntimeError("Metal GPU unavailable for triples_gpu")
    points = np.ascontiguousarray(packed_fn(sky.pts, *brightness_fn(sky.d)))
    ids, offset = np.unique(sky.night, return_index=True)
    if len(ids) < 3:
        return
    rows_by_n = np.split(np.arange(len(sky.night), dtype=np.int32), offset[1:])
    begin = [np.ascontiguousarray(r[sky.first[r]], dtype=np.int32) for r in rows_by_n]
    pairs_idx = [
        (i, k) for i, k in combinations(range(len(ids)), 2)
        if k > i + 1 and len(begin[i])
        and window[0] <= ids[k] - ids[i] <= window[1]
        and not (skip and skip[0] <= ids[k] - ids[i] <= skip[1])
    ]
    if not pairs_idx:
        return

    ctx = lib.triples_ctx_new(points.ctypes.data_as(ct.c_void_p), len(points))
    if not ctx:
        raise MemoryError("triples_ctx_new failed")
    try:
        mid_g = [lib.triples_ctx_add_grid(ctx, r.ctypes.data_as(ct.POINTER(ct.c_int)), len(r), cells[0]) for r in rows_by_n]
        last_g = [lib.triples_ctx_add_grid(ctx, r.ctypes.data_as(ct.POINTER(ct.c_int)), len(r), cells[1]) for r in rows_by_n]
        if any(g < 0 for g in mid_g) or any(g < 0 for g in last_g):
            raise MemoryError("triples_ctx_add_grid failed")
        pair_list = [
            (
                begin[i],
                mid_g[i + 1:k],
                last_g[k],
                max(1.0, (len(rows_by_n[k]) / 4000.0) * (sum(len(rows_by_n[j]) for j in range(i + 1, k)) / 20_000.0)),
            )
            for i, k in pairs_idx
        ]

        ready, size = [], 0
        for got in _stream_batches(
            lib, ctx, pair_list,
            near=near, far=far, bins=bins, error=error, mag_chi=mag_chi,
            prograde=None, mag_limit=0.0,
            # On long spans adjacent threads scan the same middle night more efficiently.
            lanes=1 if skip is not None else LANES,
        ):
            ready.append(got)
            size += len(got[1])
            if size > most:
                yield ready[0] if len(ready) == 1 else tuple(np.concatenate(x) for x in zip(*ready))
                ready, size = [], 0
        if size:
            yield ready[0] if len(ready) == 1 else tuple(np.concatenate(x) for x in zip(*ready))
    finally:
        lib.triples_ctx_free(ctx)


def long_starts(
    sky, keep: np.ndarray, mode: str, *,
    packed_fn, brightness_fn, near_local: float, far: float, error: float, mag_chi: float,
    local_cells: tuple[float, float],
) -> Iterator[tuple[np.ndarray, np.ndarray, np.ndarray]]:
    lib = _library()
    if lib is None:
        raise RuntimeError("Metal GPU unavailable for triples_gpu")
    near, limit, bins = {"cross": (70.0, 1120, 6), "sparse": (80.0, 1120, 6), "local": (near_local, 1550, 3)}[mode]
    ids, offset = np.unique(sky.night[keep], return_index=True)
    if len(ids) < 3:
        return
    pole = sky.watch.frame @ POLE
    east = np.array([pole[1], -pole[0]])
    if not np.linalg.norm(east):
        return
    prograde = tuple(east / np.linalg.norm(east))
    rows_by_n = np.split(np.ascontiguousarray(keep, dtype=np.int32), offset[1:])
    points = np.ascontiguousarray(packed_fn(sky.pts, *brightness_fn(sky.d)))
    cells = local_cells if mode == "local" else (115.0, 400.0)
    repeated = sky.d.repeats.values > 1

    ctx = lib.triples_ctx_new(points.ctypes.data_as(ct.c_void_p), len(points))
    if not ctx:
        raise MemoryError("triples_ctx_new failed")
    try:
        mid_g = [lib.triples_ctx_add_grid(ctx, r.ctypes.data_as(ct.POINTER(ct.c_int)), len(r), cells[0]) for r in rows_by_n]
        if any(g < 0 for g in mid_g):
            raise MemoryError("triples_ctx_add_grid failed")
        last_cache: dict[tuple[int, str], tuple[np.ndarray, int]] = {}
        ia_cache: dict[tuple[int, str], np.ndarray] = {}

        def get_last(i: int, kind: str) -> tuple[np.ndarray, int]:
            key = (i, kind)
            if key not in last_cache:
                r = rows_by_n[i]
                if kind != "all":
                    r = r[repeated[r] == (kind == "many")]
                r = np.ascontiguousarray(r, dtype=np.int32)
                gid = lib.triples_ctx_add_grid(ctx, r.ctypes.data_as(ct.POINTER(ct.c_int)), len(r), cells[1])
                if gid < 0:
                    raise MemoryError("triples_ctx_add_grid failed")
                last_cache[key] = (r, gid)
            return last_cache[key]

        def get_ia(i: int, kind: str) -> np.ndarray:
            key = (i, kind)
            if key not in ia_cache:
                r = rows_by_n[i]
                r = r[sky.first[r]]
                if kind != "all":
                    r = r[repeated[r] == (kind == "many")]
                ia_cache[key] = np.ascontiguousarray(r, dtype=np.int32)
            return ia_cache[key]

        kinds = {"cross": [("many", "all"), ("single", "many")],
                 "sparse": [("single", "single")], "local": [("all", "all")]}[mode]
        pairs = []
        for left, right in kinds:
            for i, k in combinations(range(len(ids)), 2):
                if k <= i + 1 or not 330 < ids[k] - ids[i] <= limit:
                    continue
                if mode == "cross" and min(len(rows_by_n[i]), len(rows_by_n[k])) > 3200:
                    continue
                if mode == "sparse" and max(len(rows_by_n[i]), len(rows_by_n[k])) > 2500:
                    continue
                ia = get_ia(i, left)
                ic, c_gid = get_last(k, right)
                if not (len(ia) and len(ic)):
                    continue
                between = np.arange(i + 1, k)
                if mode != "local":
                    between = between[(ids[between] - ids[i] > 100) & (ids[k] - ids[between] > 100)]
                    if mode == "sparse":
                        between = np.array([j for j in between if len(rows_by_n[j]) <= 2500], int)
                if not len(between):
                    continue
                cost = len(ia) * len(ic) if mode == "local" else len(rows_by_n[i]) * len(rows_by_n[k])
                weight = max(1.0, (len(ic) / 4000.0) * (sum(len(rows_by_n[j]) for j in between) / 20_000.0))
                pairs.append((cost, (ia, [mid_g[j] for j in between], c_gid, weight)))

        if not pairs:
            return
        pairs.sort(key=lambda p: -p[0])
        yield from _stream_batches(
            lib, ctx, [p[1] for p in pairs],
            near=near, far=far, bins=bins, error=error, mag_chi=mag_chi,
            prograde=prograde, mag_limit=0.64,
        )
    finally:
        lib.triples_ctx_free(ctx)
