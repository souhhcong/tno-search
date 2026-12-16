"""Paired positive and negative matched-filter search on integer trajectories."""
import ctypes
from concurrent.futures import ThreadPoolExecutor
from functools import lru_cache
import os
from pathlib import Path
import subprocess
import tempfile

import numpy as np


CAP = 4.0


@lru_cache(None)
def kernel():
    with tempfile.TemporaryDirectory() as tmp:
        lib = Path(tmp) / "stack.so"
        subprocess.run([os.getenv("CC", "cc"), "-O3", "-ffast-math", "-shared", "-fPIC",
                        str(Path(__file__).with_name("stack_kernel.c")), "-o", str(lib), "-lm"], check=True)
        scan = ctypes.CDLL(str(lib)).scan
    ptr = lambda dtype: np.ctypeslib.ndpointer(dtype=dtype, flags="C_CONTIGUOUS")
    scan.argtypes = ([ptr(np.float32)] * 2 + [ptr(np.int64)] + [ctypes.c_int] * 6
                     + [ptr(np.float32)] * 2 + [ptr(np.int32)] * 2)
    scan.restype = None
    return scan


def prepare(psi, phi, cap=CAP):
    """Winsorise each nightly SNR symmetrically before combining with inverse variance."""
    valid = np.isfinite(psi) & np.isfinite(phi) & (phi > 0)
    f = np.ascontiguousarray(np.where(valid, phi, 0), dtype=np.float32)
    p = np.ascontiguousarray(np.where(valid, psi, 0), dtype=np.float32)
    if cap is not None:
        limit = cap * np.sqrt(f)
        np.clip(p, -limit, limit, out=p)
    return p, f


def search(p, f, offsets, x0, y0, width, height, threads=1):
    """Return (maximum, track index) for each sign, offsets[track, x/y, night]."""
    n, h, w = p.shape
    d = np.asarray(offsets, dtype=np.int64)
    if f.shape != p.shape or d.shape != (len(d), 2, n) or not len(d):
        raise ValueError("incompatible maps or tracks")
    x, y = d[:, 0] + x0, d[:, 1] + y0
    if x.min() < 0 or y.min() < 0 or x.max()+width > w or y.max()+height > h:
        raise ValueError("track outside maps")
    shifts = np.ascontiguousarray((np.arange(n)*h + y)*w + x)
    scores = np.full((2, height, width), -np.inf, np.float32)
    indices = np.zeros(scores.shape, np.int32)
    scan = kernel()

    def rows(bounds):
        scan(p, f, shifts, len(d), n, w, width, *bounds, *scores, *indices)

    if threads == 1:
        rows((0, height))
    else:
        edges = np.linspace(0, height, min(height, threads*4)+1, dtype=int)
        with ThreadPoolExecutor(threads) as pool:
            list(pool.map(rows, zip(edges, edges[1:])))
    return dict(zip((1, -1), zip(scores, indices)))
