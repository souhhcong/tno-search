"""Metal operations on native and common-grid float32 images."""

import ctypes as ct
import subprocess
import tempfile
from pathlib import Path

import numpy as np


class MetalError(RuntimeError):
    code = None


def check(code):
    if code:
        exc = MetalError(f"Metal preparation failed ({code})")
        exc.code = code
        raise exc


class Backend:
    def __init__(self):
        src = Path(__file__).with_name("v10_prep.m")
        with tempfile.TemporaryDirectory() as d:
            out = Path(d) / "prep.dylib"
            subprocess.run(
                [
                    "cc",
                    "-O3",
                    "-ffp-contract=off",
                    "-dynamiclib",
                    "-fobjc-arc",
                    "-framework",
                    "Metal",
                    "-framework",
                    "Foundation",
                    str(src),
                    str(src.with_name("v10_interpolate.c")),
                    "-o",
                    str(out),
                ],
                check=True,
            )
            lib = self.lib = ct.CDLL(str(out))
        f = np.ctypeslib.ndpointer(dtype=np.float32, flags="C_CONTIGUOUS")
        dbl = np.ctypeslib.ndpointer(dtype=np.float64, flags="C_CONTIGUOUS")
        u = ct.c_uint
        lib.initialize.argtypes = [ct.c_char_p]
        lib.filter_image.argtypes = [f, u, u, dbl, u, f]
        lib.block_medians.argtypes = [f, u, u, f]
        lib.median_image.argtypes = [f, u, u, f]
        lib.zoom_grid.argtypes = [f, u, u, f, u, u]
        lib.zoom_grid.restype = None
        lib.sample_grid.argtypes = [f, u, u, f, f, u, f, f]
        lib.sample_grid.restype = None
        lib.mesh_grid.argtypes = [dbl, dbl, u, u, f, f, u, u, f, f]
        lib.mesh_grid.restype = None
        check(lib.initialize(src.with_suffix(".metal").read_bytes()))

    def blur(self, data, sigma):
        h, w = data.shape
        if not np.isfinite(sigma) or not 0 <= sigma <= 4:
            raise ValueError("sigma outside blur support")
        r = int(sigma * 4 + 0.5)
        if r == 0:
            valid = np.isfinite(data)
            return np.where(valid, data, 0), valid.astype(np.float32)
        k = np.exp((-0.5 / (sigma * sigma)) * np.arange(-r, r + 1) ** 2)
        weights = (k / k.sum())[r:]
        result = np.empty((h, w, 2), np.float32)
        check(
            self.lib.filter_image(
                np.ascontiguousarray(data, np.float32), w, h, weights, r, result
            )
        )
        return result[:, :, 0], result[:, :, 1]

    def template(self, cube):
        if cube.ndim != 3 or not 1 <= len(cube) <= 16:
            raise ValueError("invalid template dimensions")
        out = np.empty(cube.shape[1:], np.float32)
        check(
            self.lib.median_image(
                np.ascontiguousarray(cube, np.float32), out.size, len(cube), out
            )
        )
        return out

    def zoom(self, med, shape):
        h, w = med.shape
        if (
            len(shape) != 2
            or min(shape) < 2
            or min(h, w) < 1
            or max(h * w, shape[0] * shape[1]) >= 2**31
        ):
            raise ValueError("invalid zoom shape")
        result = np.empty(shape, np.float32)
        self.lib.zoom_grid(
            np.ascontiguousarray(med, np.float32), w, h, result, shape[1], shape[0]
        )
        return result

    def sample(self, num, den, coords):
        h, w = num.shape
        if num.shape != den.shape or num.size >= 2**30:
            raise ValueError("invalid sample dimensions")
        pair = num.base
        if not (
            pair is den.base
            and isinstance(pair, np.ndarray)
            and pair.shape == (h, w, 2)
        ):
            pair = np.stack((num, den), axis=-1)
        y, x = coords
        if y.shape != x.shape or y.size >= 2**31:
            raise ValueError("coordinate shapes")
        a = np.empty(y.shape, np.float32)
        b = np.empty_like(a)
        self.lib.sample_grid(pair, w, h, y, x, y.size, a, b)
        return a, b

    def blocks(self, data):
        h, w = data.shape
        result = np.empty((h // 128, w // 128), np.float32)
        check(
            self.lib.block_medians(np.ascontiguousarray(data, np.float32), w, h, result)
        )
        return result

    def mesh(self, v, u, gy, gx):
        h, w = v.shape
        y = np.ascontiguousarray(gy, np.float32)
        x = np.ascontiguousarray(gx, np.float32)
        if (
            x.size * y.size >= 2**31
            or v.size >= 2**31
            or u.shape != v.shape
            or not (0 <= x.min() <= x.max() < w and 0 <= y.min() <= y.max() < h)
        ):
            raise ValueError("invalid WCS grid")
        a = np.empty((y.size, x.size), np.float32)
        b = np.empty_like(a)
        self.lib.mesh_grid(
            np.ascontiguousarray(v, np.float64),
            np.ascontiguousarray(u, np.float64),
            w,
            h,
            y,
            x,
            y.size,
            x.size,
            a,
            b,
        )
        return a, b
