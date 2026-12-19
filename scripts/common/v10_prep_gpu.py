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


def gaussian(sigma, r):
    """Half of the ndimage.gaussian_filter kernel, from the center outward."""
    k = np.exp((-0.5 / (sigma * sigma)) * np.arange(-r, r + 1) ** 2)
    return (k / k.sum())[r:]


def check_grid(out, v, gy, gx):
    if (
        out.dtype != np.float32
        or out.shape != (len(gy), len(gx))
        or out.strides[1] != 4
        or out.strides[0] % 4
        or not (0 <= gy.min() <= gy.max() < len(v))
        or not (0 <= gx.min() <= gx.max() < v.shape[1])
    ):
        raise ValueError("invalid output grid")


class Frame:
    """A window of one CCD inside a pooled GPU buffer. Close it after use."""

    def __init__(self, lib, shape):
        self.lib, self.shape = lib, shape
        address = ct.c_void_p()
        self.slot = lib.frame_open(shape[0] * shape[1], ct.byref(address))
        if self.slot < 0:
            check(2)
        self.address = address.value
        self.window = (0, shape[1], 0, shape[0])

    def __enter__(self):
        return self

    def __exit__(self, *_):
        self.lib.frame_close(self.slot)
        self.address = None

    @property
    def pixels(self):
        """The window as an array, valid only while the frame is open."""
        x0, x1, y0, y1 = self.window
        size = (x1 - x0) * (y1 - y0)
        data = (ct.c_float * size).from_address(self.address)
        return np.frombuffer(data, np.float32).reshape(y1 - y0, x1 - x0)

    def crop(self, window):
        """Pack a smaller window of a full frame at the start of the buffer."""
        if self.window != (0, self.shape[1], 0, self.shape[0]):
            raise ValueError("already cropped")
        x0, x1, y0, y1 = window
        h, w = self.shape
        if not (0 <= x0 < x1 <= w and 0 <= y0 < y1 <= h):
            raise ValueError("window outside the frame")
        self.lib.pack_window(self.address, w, (ct.c_int * 4)(*window))
        self.window = window

    def sky(self):
        """Median and robust noise, as artifacts.sky."""
        if self.window != (0, self.shape[1], 0, self.shape[0]):
            raise ValueError("needs the full frame")
        out = np.empty(2, np.float32)
        check(self.lib.sky_level(self.address, self.shape[1], self.shape[0], 9, out))
        return out[0], 1.4826 * out[1]

    def blocks(self):
        h, w = self.shape
        out = np.empty((h // 128, w // 128), np.float32)
        check(self.lib.frame_medians(self.slot, w, h, out))
        return out

    def flatten(self, med, scale):
        h, w = self.shape
        med = np.ascontiguousarray(med, np.float32)
        window = (ct.c_int * 4)(*self.window)
        check(
            self.lib.flatten_window(
                self.address, w, h, window, med, med.shape[1], med.shape[0], scale
            )
        )

    def place(self, sigma, v, u, gy, gx, scale, out):
        h, w = self.shape
        check_grid(out, v, gy, gx)
        r = int(sigma * 4 + 0.5)
        check(
            self.lib.frame_place(
                self.slot,
                (ct.c_int * 4)(*self.window),
                w,
                h,
                gaussian(sigma, r),
                r,
                np.ascontiguousarray(v, np.float64),
                np.ascontiguousarray(u, np.float64),
                v.shape[1],
                v.shape[0],
                np.ascontiguousarray(gy, np.float32),
                np.ascontiguousarray(gx, np.float32),
                len(gy),
                len(gx),
                float(scale),
                out.ctypes.data,
                out.strides[0] // 4,
            )
        )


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
                    str(src.with_name("v10_combine.c")),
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
        size, ptr = ct.c_size_t, ct.c_void_p
        lib.homogenize_image.argtypes = [f, u, u, dbl, u, f]
        lib.place_image.argtypes = [f, u, u, ct.POINTER(u), dbl, u, dbl, dbl]
        lib.place_image.argtypes += [u, u, f, f, u, u, ct.c_double, ptr, u]
        lib.flatten.argtypes = [f, u, u, f, u, u, ct.c_float]
        lib.difference.argtypes = [f, f, ptr, size, f]
        lib.combine_night.argtypes = [ct.POINTER(ptr), f, u, u, u, dbl, dbl, u, f, f]
        lib.smooth_line.argtypes = [ptr, u, dbl, u, dbl]
        lib.smooth_line.restype = None
        lib.positive_median.argtypes = [f, size, f]
        lib.noise.argtypes = [f, f, size, ct.c_float, f]
        lib.spread.argtypes = [f, size, f]
        lib.grow.argtypes = [f, u, u, ct.c_float, u, ptr]
        lib.grow.restype = None
        lib.local_maxima.argtypes = [f, u, u, ct.c_float, ptr, ct.c_int64]
        lib.local_maxima.restype = ct.c_int64
        win = ct.POINTER(ct.c_int)
        lib.flatten_window.argtypes = [ptr, u, u, win, f, u, u, ct.c_float]
        lib.pack_window.argtypes = [ptr, u, win]
        lib.pack_window.restype = None
        lib.sky_level.argtypes = [ptr, u, u, u, f]
        lib.frame_open.argtypes = [size, ct.POINTER(ptr)]
        lib.frame_close.argtypes = [ct.c_int]
        lib.frame_close.restype = None
        lib.frame_medians.argtypes = [ct.c_int, u, u, f]
        lib.frame_place.argtypes = [ct.c_int, win, u, u, dbl, u, dbl, dbl]
        lib.frame_place.argtypes += [u, u, f, f, u, u, ct.c_double, ptr, u]
        check(lib.initialize(src.with_suffix(".metal").read_bytes()))

    def blur(self, data, sigma):
        h, w = data.shape
        if not np.isfinite(sigma) or not 0 <= sigma <= 4:
            raise ValueError("sigma outside blur support")
        r = int(sigma * 4 + 0.5)
        if r == 0:
            valid = np.isfinite(data)
            return np.where(valid, data, 0), valid.astype(np.float32)
        weights = gaussian(sigma, r)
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

    def frame(self, shape):
        return Frame(self.lib, shape)

    def release(self):
        """Free the pooled GPU buffers that no frame holds. Returns the number of slots freed."""
        return self.lib.pool_release()

    def homogenize(self, data, sigma):
        """Blurred image over blurred coverage, or None outside blur support."""
        h, w = data.shape
        r = int(sigma * 4 + 0.5)
        if not np.isfinite(sigma) or not 0 < r <= 16:
            return None
        out = np.empty((h, w), np.float32)
        check(
            self.lib.homogenize_image(
                np.ascontiguousarray(data, np.float32), w, h, gaussian(sigma, r), r, out
            )
        )
        return out

    def place(self, data, sigma, v, u, gy, gx, scale, out):
        """Resample a CCD onto a view of the exposure, keeping covered pixels only."""
        h, w = data.shape
        r = int(sigma * 4 + 0.5)
        # Interpolated coordinates stay within the mesh extremes. Leave room
        # for the kernel and the second bilinear neighbor.
        low = [max(0, int(np.floor(a.min())) - r - 2) for a in (u, v)]
        high = [
            min(n, int(np.ceil(a.max())) + r + 3)
            for a, n in zip((u, v), (w, h), strict=True)
        ]
        size = [b - a for a, b in zip(low, high, strict=True)]
        if min(size) <= r:
            if max(min(a.max(), n - 1) - max(a.min(), 0) for a, n in ((u, w), (v, h))) < 0:
                return
            low, size = [0, 0], [w, h]
        check_grid(out, v, gy, gx)
        check(
            self.lib.place_image(
                np.ascontiguousarray(data, np.float32),
                w,
                h,
                (ct.c_uint * 4)(*low, *size),
                gaussian(sigma, r),
                r,
                np.ascontiguousarray(v, np.float64),
                np.ascontiguousarray(u, np.float64),
                v.shape[1],
                v.shape[0],
                np.ascontiguousarray(gy, np.float32),
                np.ascontiguousarray(gx, np.float32),
                len(gy),
                len(gx),
                float(scale),
                out.ctypes.data,
                out.strides[0] // 4,
            )
        )

    def flatten(self, data, med, scale):
        """Subtract the interpolated block background and scale, in place."""
        h, w = data.shape
        med = np.ascontiguousarray(med, np.float32)
        check(self.lib.flatten(data, w, h, med, med.shape[1], med.shape[0], scale))

    def stars(self, template, radius):
        """Neighborhood of everything 30 robust sigma above the sky."""
        h, w = template.shape
        if not 0 <= radius < 250:
            raise ValueError("invalid star radius")
        template = np.ascontiguousarray(template, np.float32)
        mad = np.empty(1, np.float32)
        check(self.lib.spread(template, template.size, mad))
        out = np.empty((h, w), np.uint8)
        cut = 30 * (1.4826 * mad[0])
        self.lib.grow(template, w, h, cut, radius, out.ctypes.data)
        return out.view(bool)

    def maxima(self, image, cut):
        """Rows and columns of interior local maxima above the cut."""
        h, w = image.shape
        capacity = 1 << 16
        while True:
            out = np.empty((capacity, 2), np.int32)
            n = self.lib.local_maxima(image, w, h, cut, out.ctypes.data, capacity)
            if n <= capacity:
                return out[:n].T.astype(np.int64)
            capacity = n

    def difference(self, image, template, stars):
        """Subtract in place and return the median absolute deviation."""
        stars = np.ascontiguousarray(stars, np.uint8)
        if not image.shape == template.shape == stars.shape:
            raise ValueError("incompatible difference")
        out = np.empty(1, np.float32)
        template = np.ascontiguousarray(template, np.float32)
        check(
            self.lib.difference(image, template, stars.ctypes.data, image.size, out)
        )
        return out[0]

    def combine(self, images, sigma, kernel):
        """Matched-filter maps of one night before noise scaling."""
        h, w = images[0].shape
        if any(
            a.shape != (h, w) or a.dtype != np.float32 or not a.flags.c_contiguous
            for a in images
        ):
            raise ValueError("incompatible exposures")
        weight = np.array([1 / s**2 for s in sigma])
        if weight.dtype != np.float32 or np.abs(kernel - kernel[::-1]).max() > 2.0e-16:
            raise ValueError("expected float32 noise and a symmetric kernel")
        psi, phi = (np.empty((h, w), np.float32) for _ in range(2))
        table = (ct.c_void_p * len(images))(*(a.ctypes.data for a in images))
        r = len(kernel) // 2
        check(
            self.lib.combine_night(
                table, weight, len(images), w, h, kernel, kernel**2, r, psi, phi
            )
        )
        return psi, phi

    def noise(self, psi, phi):
        """Median absolute deviation of psi/sqrt(phi) over well-covered pixels."""
        out = np.empty(1, np.float32)
        check(self.lib.positive_median(phi, phi.size, out))
        check(self.lib.noise(psi, phi, phi.size, 0.5 * out[0], out))
        return out[0]
