"""Optional Metal preselection. Finalists are rescored on CPU."""

import ctypes as ct
import subprocess
import tempfile
from pathlib import Path

import numpy as np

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


def grid_search(
    p, f, offsets, x0, y0, width, height, threads=1, *, batch=4096, specialize=True
):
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
    lib = library(
        "v10_discovery.metal",
        b"#define FIXED_NIGHTS 8\n" if specialize and n == 8 else b"",
    )
    lib.upload.argtypes = [ct.c_uint, ct.c_uint, ct.c_void_p, ct.c_size_t]
    for j, a in enumerate(
        (
            np.ascontiguousarray(p, np.float32),
            np.ascontiguousarray(f, np.float32),
            shifts,
            np.array([w, width, n, width * height], np.uint32),
        )
    ):
        checked(lib.upload(0, j, a.ctypes.data, a.nbytes))
    scores = np.empty((height, width, 2), np.float32)
    idx = np.empty_like(scores, dtype=np.int32)
    lib.discover.argtypes = [ct.c_uint, ct.c_uint, ct.c_uint, ct.c_void_p, ct.c_void_p]
    checked(
        lib.discover(width * height, len(d), batch, scores.ctypes.data, idx.ctypes.data)
    )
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

    def recheck(pair):
        y, left = pair
        start = y * w + left
        size = min(width - left, 24)
        best = np.full((2, size), -np.inf, np.float32)
        winner = np.zeros((2, size), np.int32)
        scan(
            flat_p[start:],
            flat_f[start:],
            shifts64,
            len(d),
            n,
            w,
            size,
            0,
            1,
            *best,
            *winner,
        )
        scores[y, left : left + size] = best.T
        idx[y, left : left + size] = winner.T

    with ThreadPoolExecutor(max_workers=threads) as pool:
        list(pool.map(recheck, sorted(set(zip(ys, (xs // 24) * 24)))))
    return {sign: (scores[:, :, k], idx[:, :, k]) for k, sign in enumerate((1, -1))}
