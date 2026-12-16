"""Optional Metal preselection. Finalists are rescored on CPU."""

import ctypes as ct
import subprocess
import tempfile
from functools import lru_cache
from pathlib import Path

import numpy as np
import sys
sys.path.insert(0, str(next(p for p in Path(__file__).resolve().parents if p.name == "scripts")))
import codepaths; codepaths.add()  # noqa: E401,E402

ARC = np.degrees(1.0) * 3600


class Unavailable(RuntimeError):
    """Metal could not be set up, as opposed to failing during a search."""


def checked(code):
    if code:
        raise RuntimeError(
            f"Metal call failed ({code}). Check GPU access or use --device cpu."
        )


class Metal:
    def __init__(self, groups, *, generate=True):
        self.generate = generate
        if len(groups) != 3:
            raise ValueError("Expected three groups")
        self.m = library("v10_score.metal")
        for i, (m, p, f, origin, pix) in enumerate(groups):
            n, h, w = p.shape
            times = np.column_stack((m.dt, m.delta))
            if (
                f.shape != p.shape
                or times.shape != (n, 4)
                or min(w, h) < 2
                or p.size >= 2**32
                or len(origin) != 2
                or pix <= 0
            ):
                raise ValueError("invalid map")
            for slot, a in enumerate((p, f, times, [w, h, n, *origin, pix, ARC])):
                a = np.ascontiguousarray(a, np.float32)
                checked(self.m.upload(i, slot, a, a.nbytes))

    def generate_batch(self, models, signs):
        n = len(signs)
        models = np.ascontiguousarray(models, np.float32)
        if not 0 < n <= 64 or models.shape != (n, 42) or not np.isfinite(models).all():
            raise ValueError("invalid motion grid")
        result = np.empty((n, 15625, 4), np.float32)
        checked(self.m.generate_grid(n, models, result))
        return [self.finalists(r, sign) for r, sign in zip(result, signs, strict=True)]

    def select_batch(self, prepared):
        # Pack variable-length orbit lists once. Each peak retains independent
        # positive/negative selection, trial counts and near-tie checks.
        offsets = np.cumsum([0] + [len(trial) for trial, _, _, _ in prepared])
        if not offsets[-1]:
            return [(np.empty(0, dtype=int), {}) for _ in prepared]
        states = np.empty((offsets[-1], 7), np.float32)
        for i, (trial, base, v, sign) in enumerate(prepared):
            a = states[offsets[i] : offsets[i + 1]]
            a[:, :3] = base
            a[:, 3:6] = v
            a[:, 6] = trial[:, 4]
        n = len(states)
        if states.shape != (n, 7) or not np.isfinite(states).all() or not 0 < n < 2**26:
            raise ValueError("invalid states")
        result = np.empty((n, 4), np.float32)
        checked(self.m.evaluate(n, states, result))
        return [
            self.finalists(result[offsets[i] : offsets[i + 1]], row[3])
            for i, row in enumerate(prepared)
        ]

    @staticmethod
    def finalists(result, sign):
        keep = []
        sizes = {}
        for i in (0, 2):
            count = result[:, i + 1]
            ok = np.flatnonzero(count > 0)
            sizes[str(i + 3)] = len(ok)
            if len(ok):
                score = sign * result[ok, i] / np.sqrt(count[ok])
                keep.extend(ok[score >= score.max() - 0.002])
                keep.extend(ok[np.argpartition(score, -min(len(score), 8))[-8:]])
        return np.unique(np.asarray(keep, int)), sizes


def library(shader, prefix=b""):
    source = Path(__file__)
    with tempfile.TemporaryDirectory() as tmp:
        lib = Path(tmp) / "gpu.dylib"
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
                str(source.with_name("v10_metal.m")),
                "-o",
                str(lib),
            ],
            check=True,
        )
        m = ct.CDLL(str(lib))
    ptr = np.ctypeslib.ndpointer(dtype=np.float32, flags="C_CONTIGUOUS")
    m.setup.argtypes = [ct.c_char_p]
    m.upload.argtypes = [ct.c_uint, ct.c_uint, ptr, ct.c_size_t]
    m.evaluate.argtypes = [ct.c_uint, ptr, ptr]
    m.generate_grid.argtypes = [ct.c_uint, ptr, ptr]
    code = prefix + source.with_name(shader).read_bytes()
    if shader == "v10_score.metal":
        code += source.with_name("v10_motion.metal").read_bytes()
    status = m.setup(code)
    if status:
        raise Unavailable(f"Metal setup failed ({status})")
    return m


@lru_cache(2)
def scan_library(shader, prefix):
    """Compiled scan, reused by later tiles in the same process."""
    return library(shader, prefix)


def track_groups(x, y, stride, rows, cells=(4, 2)):
    """Nested groups of nearby tracks for the pruned scan, or None if too spread out.

    Coordinates are map pixels of the first output pixel, [track, night]. Groups
    share a cell at the first and last night. Each night uses the smallest window
    that covers the group's positions.
    """
    ends = np.column_stack((x[:, 0], y[:, 0], x[:, -1], y[:, -1]))
    keys = np.column_stack([ends // c for c in cells])
    order = np.lexsort(keys.T[::-1])
    keys, x, y = keys[order], x[order], y[order]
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
    lookup = np.zeros((n, 9), np.int64)
    for i, (k, w) in enumerate(slabs):
        lookup[k, w] = i
    corners = [
        ((lookup[night, s] * rows + b) * stride + a) for a, b, s in boxes
    ]
    first = np.r_[np.searchsorted(starts[1], starts[0]), len(starts[1])]
    lists = (*corners, first, np.r_[starts[1], len(x)], order)
    return (
        order,
        np.array(slabs, np.uint32),
        [np.ascontiguousarray(a, np.uint32) for a in lists],
    )


def pruned_scan(lib, pixels, shape, groups, floor, scores, idx, batch=512):
    h, w = shape
    _, slabs, lists = groups
    if len(slabs) * h * w >= 2**32:
        raise ValueError("too many bound maps")
    lib.discover_pruned.argtypes = [
        *[ct.c_uint] * 6,
        ct.c_void_p,
        ct.POINTER(ct.c_void_p),
        ct.POINTER(ct.c_size_t),
        ct.c_float,
        ct.c_void_p,
        ct.c_void_p,
    ]
    checked(
        lib.discover_pruned(
            pixels,
            len(lists[2]) - 1,
            batch,
            w,
            h,
            len(slabs),
            slabs.ctypes.data,
            (ct.c_void_p * 5)(*(a.ctypes.data for a in lists)),
            (ct.c_size_t * 5)(*(a.nbytes for a in lists)),
            floor,
            scores.ctypes.data,
            idx.ctypes.data,
        )
    )


def contenders(lib, strips, scores, width, groups, floor, capacity=1 << 20):
    """Tracks near the best at any seed pixel of each strip, or None if too many.

    The CPU and GPU agree far within the margin, so the CPU winner of every
    seed pixel is always included.
    """
    ptr = np.ctypeslib.ndpointer(dtype=np.uint32, flags="C_CONTIGUOUS")
    lib.near_best.argtypes = [ct.c_uint, ptr, ct.c_uint, ct.c_float, ct.c_uint, ptr]
    lib.near_best.argtypes += [ct.POINTER(ct.c_uint)]
    seed = (scores >= 4.99999).any(axis=2)
    picks = [
        (y * width + x, i)
        for i, (y, left) in enumerate(strips)
        for x in left + np.flatnonzero(seed[y, left : left + 24])
    ]
    picks = np.array(picks, np.uint32).reshape(-1, 2)
    pairs = np.empty((capacity, 2), np.uint32)
    count = ct.c_uint()
    n = len(groups[2][2]) - 1
    checked(
        lib.near_best(len(picks), picks, n, floor, capacity, pairs, ct.byref(count))
    )
    if count.value > capacity:
        return None
    pairs = np.unique(pairs[: count.value], axis=0)
    edges = np.searchsorted(pairs[:, 0], np.arange(len(strips) + 1))
    return [pairs[a:b, 1].astype(np.int64) for a, b in zip(edges, edges[1:])]


def grid_search(
    p,
    f,
    offsets,
    x0,
    y0,
    width,
    height,
    threads=1,
    *,
    batch=4096,
    specialize=True,
    floor=None,
):
    """Best track per pixel and sign. With a floor, lower scores may be -inf."""
    n, h, w = p.shape
    d = np.asarray(offsets, dtype=np.int64)
    if (
        f.shape != p.shape
        or d.shape != (len(d), 2, n)
        or not len(d)
        or min(n, width, height) < 1
        or max(p.size, d.size, width * height) >= 2**31
    ):
        raise ValueError("incompatible maps or tracks")
    x, y = d[:, 0] + x0, d[:, 1] + y0
    if x.min() < 0 or y.min() < 0 or x.max() + width > w or y.max() + height > h:
        raise ValueError("track outside maps")
    shifts = np.ascontiguousarray((np.arange(n) * h + y) * w + x, dtype=np.uint32)
    groups = track_groups(x, y, w, h) if floor is not None else None
    lib = scan_library(
        "v10_discovery.metal",
        b"#define FIXED_NIGHTS 8\n" if specialize and n == 8 else b"",
    )
    lib.upload.argtypes = [ct.c_uint, ct.c_uint, ct.c_void_p, ct.c_size_t]
    for j, a in enumerate(
        (
            np.ascontiguousarray(p, np.float32),
            np.ascontiguousarray(f, np.float32),
            shifts if groups is None else shifts[groups[0]],
            np.array([w, width, n, width * height], np.uint32),
        )
    ):
        checked(lib.upload(0, j, a.ctypes.data, a.nbytes))
    scores = np.empty((height, width, 2), np.float32)
    idx = np.empty_like(scores, dtype=np.int32)
    lib.discover.argtypes = [ct.c_uint, ct.c_uint, ct.c_uint, ct.c_void_p, ct.c_void_p]
    if groups is None:
        checked(
            lib.discover(
                width * height, len(d), batch, scores.ctypes.data, idx.ctypes.data
            )
        )
    else:
        pruned_scan(lib, width * height, (h, w), groups, floor, scores, idx)
    # The CPU discovery kernel uses 24-pixel SIMD strips. Revisit strips
    # containing ambiguous winners before the local-maximum filter.
    from fast_stack import kernel

    scan = kernel()
    # Only scores >= 5 can seed V9 refinement.
    ys, xs = np.where(((idx < 0) & (scores >= 4.99999)).any(axis=2))
    idx &= 0x7FFFFFFF
    print("Ambiguous seed pixels", len(xs), flush=True)
    shifts64 = shifts.astype(np.int64)
    from concurrent.futures import ThreadPoolExecutor

    flat_p, flat_f = p.ravel(), f.ravel()

    strips = sorted(set(zip(ys.tolist(), ((xs // 24) * 24).tolist())))
    subset = None
    if groups is not None:
        subset = contenders(lib, strips, scores, width, groups, floor)

    def recheck(i):
        y, left = strips[i]
        start = y * w + left
        size = min(width - left, 24)
        tracks = shifts64 if subset is None else shifts64[subset[i]]
        best = np.full((2, size), -np.inf, np.float32)
        winner = np.zeros((2, size), np.int32)
        scan(
            flat_p[start:],
            flat_f[start:],
            tracks,
            len(tracks),
            n,
            w,
            size,
            0,
            1,
            *best,
            *winner,
        )
        scores[y, left : left + size] = best.T
        idx[y, left : left + size] = winner.T if subset is None else subset[i][winner].T

    with ThreadPoolExecutor(max_workers=threads) as pool:
        list(pool.map(recheck, range(len(strips))))
    return {sign: (scores[:, :, k], idx[:, :, k]) for k, sign in enumerate((1, -1))}
