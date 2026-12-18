"""Scan backends for any number of exposures. Explicit device choice, no fallback.

scanner(device, run, size) returns scan(p, f, nights, offsets) -> (best, ids):
p, f are float32 [exposure, y, x] maps; nights are 0-based night indices below 32;
offsets are [track, exposure, 2] pixel shifts from the midpoint.
"""
import ctypes
from pathlib import Path
import subprocess

import numpy as np

HERE = Path(__file__).resolve().parent
INT = ctypes.c_int
PTR = ctypes.c_void_p


def _check(p, f, nights, offsets, size):
    nights = np.ascontiguousarray(nights, dtype=np.int32)
    offsets = np.ascontiguousarray(offsets, dtype=np.float64)
    m = len(p)
    if (p.ndim != 3 or p.shape != f.shape or not m or size < 1
            or any(a.dtype != np.float32 or not a.flags.c_contiguous for a in (p, f))
            or nights.shape != (m,) or nights.min() < 0 or nights.max() > 31
            or offsets.ndim != 3 or offsets.shape[1:] != (m, 2) or not len(offsets)
            or not np.isfinite(offsets).all() or p.size >= 2**31 or size > min(p.shape[1:])):
        raise ValueError("Invalid scan input")
    h, w = p.shape[1:]
    lo = np.floor(offsets).min(axis=(0, 1))
    hi = np.floor(offsets).max(axis=(0, 1))
    if (w//2-size//2+lo[0] < 0 or h//2-size//2+lo[1] < 0 or
            w//2-size//2+hi[0]+size >= w or h//2-size//2+hi[1]+size >= h):
        raise ValueError("Insufficient map margins for these motions")
    return nights, offsets


def _compile(run, sources, out, frameworks=()):
    cmd = ["clang", "-O3", "-shared", "-fPIC", *map(str, sources), "-o", str(out)]
    for fw in frameworks:
        cmd += ["-framework", fw]
    if frameworks:
        cmd.insert(2, "-fobjc-arc")
    subprocess.run(cmd, check=True)
    return ctypes.CDLL(str(out.resolve()))


def cpu(run, size):
    fn = _compile(run, [HERE/"field_scan.c"], run/"field_scan.dylib").scan
    fn.argtypes = [INT]*5 + [PTR]*6
    fn.restype = None

    def scan(p, f, nights, offsets):
        nights, offsets = _check(p, f, nights, offsets, size)
        best = np.full((size, size), -np.inf, np.float32)
        ids = np.full(best.shape, -1, np.int32)
        fn(*p.shape[1:], size, len(p), len(offsets),
           *[a.ctypes.data for a in (nights, p, f, offsets, best, ids)])
        return best, ids
    return scan


def metal(run, size):
    lib = _compile(run, [HERE/"field_scan.m"], run/"field_metal.dylib", ("Foundation", "Metal"))
    lib.setup.argtypes = [ctypes.c_char_p]
    status = lib.setup((HERE/"field_scan.metal").read_bytes())
    if status:
        raise RuntimeError(f"Metal initialization failed ({status})")
    fn = lib.run
    fn.argtypes = [INT]*5 + [PTR]*6
    fn.restype = INT

    def scan(p, f, nights, offsets):
        nights, offsets = _check(p, f, nights, offsets, size)
        best = np.empty((size, size), np.float32)
        ids = np.empty((size, size), np.int32)
        status = fn(*p.shape[1:], size, len(p), len(offsets),
                    *[a.ctypes.data for a in (nights, p, f, offsets, best, ids)])
        if status:
            raise RuntimeError(f"Metal scan failed ({status})")
        return best, ids
    return scan


def scanner(device, run, size):
    if device not in ("cpu", "metal"):
        raise ValueError("device must be cpu or metal")
    return (cpu if device == "cpu" else metal)(Path(run), size)
