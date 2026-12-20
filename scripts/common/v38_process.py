"""v10_process.Preparation with the star-removal median on the GPU for up to 256 exposures per filter.

v10_process sends more than 16 exposures per filter to np.nanmedian on one CPU core; v16_process stops at 32. The
Planet X2 fields have 60-100 per filter in a tile's other-season layer, where that median took 85% of the tile.
v38_median.metal is v16_median.metal with a 256-deep buffer: the same insertion sort and the same middle or mean of
the two middles in float32 as np.nanmedian. More than 256 is an error; the CPU is used only when asked for by name.
"""
from pathlib import Path
import subprocess
import sys
import tempfile
import ctypes as ct

import numpy as np

sys.path.insert(0, str(next(p for p in Path(__file__).resolve().parents if p.name == "scripts")))
import codepaths; codepaths.add()  # noqa: E401,E402
import v10_process as v10
from v10_prep_gpu import MetalError

DEPTH = 256
STRIP = 1_000_000  # max values per GPU call and exposure
STRIP_FLOATS = 64_000_000  # cap each GPU buffer to ~256 MB regardless of depth


class Median:
    def __init__(self):
        src = Path(__file__).with_name("v38_median.m")
        with tempfile.TemporaryDirectory() as d:
            out = Path(d) / "median.dylib"
            subprocess.run(["cc", "-O3", "-dynamiclib", "-fobjc-arc", "-framework", "Metal", "-framework", "Foundation",
                            str(src), "-o", str(out)], check=True)
            self.lib = ct.CDLL(str(out))
        f = np.ctypeslib.ndpointer(dtype=np.float32, flags="C_CONTIGUOUS")
        self.lib.median_open.argtypes = [ct.c_char_p]
        self.lib.median_strip.argtypes = [f, ct.c_uint, ct.c_uint, ct.c_uint, f]
        self.lib.median_planes.argtypes = [ct.POINTER(ct.c_void_p), ct.c_uint, ct.c_size_t, ct.c_uint, ct.c_uint, f]
        self.check(self.lib.median_open(src.with_suffix(".metal").read_bytes()))

    @staticmethod
    def check(code):
        if code:
            raise MetalError(f"Metal median failed ({code})")

    def __call__(self, cube, min_n: int = 1):
        if cube.ndim != 3 or not 1 <= len(cube) <= DEPTH:
            raise ValueError(f"star removal takes 1 to {DEPTH} exposures per filter, got {len(cube)}")
        out = np.empty(cube.shape[1:], np.float32)
        pixels = max(1, min(STRIP, STRIP_FLOATS // len(cube)))
        rows = max(1, pixels // cube.shape[2])
        mn = max(1, int(min_n))
        for y in range(0, cube.shape[1], rows):
            part = np.ascontiguousarray(cube[:, y : y + rows], np.float32)
            self.check(self.lib.median_strip(part, part[0].size, len(part), mn, out[y : y + rows]))
        return out

    def from_images(self, images, min_n: int = 1):
        if not 1 <= len(images) <= DEPTH:
            raise ValueError(f"star removal takes 1 to {DEPTH} exposures per filter, got {len(images)}")
        arrs = [a if (a.dtype == np.float32 and a.flags.c_contiguous) else np.ascontiguousarray(a, np.float32) for a in images]
        shape = arrs[0].shape
        if len(shape) != 2 or any(a.shape != shape for a in arrs):
            raise ValueError("incompatible exposure arrays for star removal")
        h, w = shape
        depth = len(arrs)
        out = np.empty((h, w), np.float32)
        table = (ct.c_void_p * depth)(*(a.ctypes.data for a in arrs))
        pixels = max(1, min(STRIP, STRIP_FLOATS // depth))
        rows = max(1, pixels // w)
        mn = max(1, int(min_n))
        for y in range(0, h, rows):
            y1 = min(y + rows, h)
            self.check(self.lib.median_planes(table, depth, y * w, (y1 - y) * w, mn, out[y:y1]))
        return out


class Preparation(v10.Preparation):
    median = None

    def template(self, cube, min_n: int = 1):
        if not self.backend:  # only when the CPU was asked for by name
            out = np.nanmedian(cube, axis=0)
            if min_n > 1:
                out = np.where(np.isfinite(cube).sum(axis=0) >= min_n, out, np.nan).astype(np.float32)
            return out
        if len(cube) <= 16 and min_n <= 1:
            return self.backend.template(cube)  # the V10 GPU routine, as v10_process
        if Preparation.median is None:
            Preparation.median = Median()
        return Preparation.median(cube, min_n=min_n)

    def template_from_images(self, images, min_n: int = 1):
        if not self.backend:
            cube = np.stack(images)
            out = np.nanmedian(cube, axis=0)
            if min_n > 1:
                out = np.where(np.isfinite(cube).sum(axis=0) >= min_n, out, np.nan).astype(np.float32)
            return out
        if Preparation.median is None:
            Preparation.median = Median()
        return Preparation.median.from_images(images, min_n=min_n)
