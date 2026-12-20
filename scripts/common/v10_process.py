"""Profile and accelerate a staged s2_process.py, keeping the baseline available."""

import json
import os
import runpy
import subprocess
import sys
import threading
import time
from collections import Counter
from pathlib import Path

import numpy as np
from astropy.io import fits
from astropy.wcs import WCS
sys.path.insert(0, str(next(p for p in Path(__file__).resolve().parents if p.name == "scripts")))
import codepaths; codepaths.add()  # noqa: E401,E402
from logged import alert
from scipy import ndimage

RESTARTED = "V10_METAL_RESTARTED"


class Preparation:
    def __init__(self, backend=None, decoder=None):
        self.backend = backend
        self.decoder = decoder
        self.local = threading.local()
        self.lock = threading.Lock()
        self.cards = {}
        self.known = {}
        self.reset()

    @staticmethod
    def version(path):
        path = os.path.realpath(path)
        stat = os.stat(path)
        return path, stat.st_size, stat.st_mtime_ns

    def headers(self, path):
        """Primary and image headers, read once per file version."""
        key = self.version(path)
        if key not in self.cards:
            with fits.open(path) as f:
                self.cards[key] = f[0].header, f[1].header
        return self.cards[key]

    def reset(self):
        self.seconds = Counter()
        self.calls = Counter()

    def tick(self, stage):
        now = time.perf_counter()
        if stage:
            elapsed = now - self.local.previous
            with self.lock:
                self.seconds[stage] += elapsed
                self.calls[stage] += 1
        self.local.previous = now

    def read(self, image, mask):
        """Masked native pixels, or None to use the astropy reference path."""
        if not self.decoder:
            return None
        data = self.decoder.read(image, mask)
        self.tick("native_decode_and_mask" if data is not None else "native_declined")
        return data

    def wcs(self, path, header):
        """Parsed WCS, kept between tiles. One thread at a time uses a CCD."""
        key = "wcs", *self.version(path)
        if key not in self.known:
            self.known[key] = WCS(header)
        return self.known[key]

    def ccd(self, image, mask, gain, fwhm, coords, scale, out):
        """Decode, flatten, clean and resample one CCD. False means unsupported.

        The background grid and sky level need every pixel. They are kept, so a
        later tile decodes only the part that it covers. Anything added to the
        pixels would change them, so injections take the ordinary path.
        """
        from artifacts import mask_impulses
        from resample import SIGMA

        if not (self.backend and self.decoder):
            return False
        found = self.decoder.open(image, mask)
        if found is None:
            return False
        shape, decode = found
        v, u, gy, gx = coords
        # Room for the smoothing kernel, the second bilinear neighbor, and an
        # impulse whose stamp reaches the edge of the window.
        pad = int(SIGMA * 4 + 0.5) + 2 + 6
        low = [max(0, int(np.floor(a.min())) - pad) for a in (u, v)]
        high = [
            min(n, int(np.ceil(a.max())) + pad + 1)
            for a, n in zip((u, v), shape[::-1], strict=True)
        ]
        if min(b - a for a, b in zip(low, high, strict=True)) < 2 * pad:
            # Nothing but padding overlaps, or barely more. Stay on the plain path.
            return False
        window = low[0], high[0], low[1], high[1]
        key = "sky", *self.version(image), *(self.version(mask) if os.path.exists(mask) else ()), gain
        with self.backend.frame(shape) as frame:
            known = self.known.get(key)
            if known:
                frame.window = window
            if not decode(frame.window, frame.address):
                return False
            self.tick("decode_window" if known else "decode_full")
            edge_border = int(os.environ.get("S2_EDGE_BORDER", "32"))
            h, w = shape
            if edge_border > 0 and min(h, w) > 4 * edge_border:
                wx0, wx1, wy0, wy1 = frame.window
                pix = frame.pixels
                if wy0 < edge_border:
                    pix[: min(edge_border - wy0, pix.shape[0]), :] = np.nan
                if wy1 > h - edge_border:
                    pix[max(0, h - edge_border - wy0) :, :] = np.nan
                if wx0 < edge_border:
                    pix[:, : min(edge_border - wx0, pix.shape[1])] = np.nan
                if wx1 > w - edge_border:
                    pix[:, max(0, w - edge_border - wx0) :] = np.nan
            if known:
                med, level = known
            else:
                med = frame.blocks()
                med = np.where(np.isfinite(med), med, np.nanmedian(med))
                self.tick("background_blocks")
            frame.flatten(med, gain)
            self.tick("background_zoom_scale")
            if not known:
                level = frame.sky()
                self.known[key] = med, level
                frame.crop(window)
                self.tick("sky_and_crop")
            mask_impulses(frame.pixels, fwhm, self.backend.maxima, level)
            self.tick("impulses")
            frame.place(SIGMA, v, u, gy, gx, scale, out)
            self.tick("place")
        return True

    def project(self, *args):
        from resample import project

        return project(*args, prep=self)

    def blur(self, data, sigma):
        if self.backend and int(4 * sigma + 0.5) < min(*data.shape, 17):
            return self.backend.blur(data, sigma)
        valid = np.isfinite(data)
        return ndimage.gaussian_filter(
            np.where(valid, data, 0), sigma
        ), ndimage.gaussian_filter(valid.astype(np.float32), sigma)

    def resample(self, data, coords):
        from resample import SIGMA

        num, den = self.blur(data, SIGMA)
        self.tick("antialias")
        if self.backend:
            value, weight = self.backend.sample(num, den, coords)
        else:
            weight = ndimage.map_coordinates(den, coords, order=1)
            value = ndimage.map_coordinates(num, coords, order=1)
        self.tick("interpolate")
        return value / np.maximum(weight, 1e-6), weight

    def template(self, cube):
        if self.backend and len(cube) <= 16:
            return self.backend.template(cube)
        return np.nanmedian(cube, axis=0)


def select_backend(mode):
    if mode not in ("auto", "cpu", "metal"):
        raise ValueError("V10_PREP must be auto, cpu or metal")
    if mode == "cpu" or (
        mode == "auto" and (sys.platform != "darwin" or os.uname().machine != "arm64")
    ):
        return None
    from v10_prep_gpu import Backend

    try:
        return Backend()
    except (OSError, RuntimeError, subprocess.CalledProcessError) as exc:
        if mode == "metal":
            raise
        alert(f"Using CPU preparation because Metal is unavailable: {exc}")
        return None


def select_decoder(mode):
    if mode not in ("auto", "astropy", "native"):
        raise ValueError("V10_DECODE must be auto, astropy or native")
    if mode == "astropy":
        return None
    from v10_decode import Decoder

    try:
        return Decoder()
    except (OSError, RuntimeError, subprocess.CalledProcessError) as exc:
        if mode == "native":
            raise
        alert(f"Using astropy decoding because the native build failed: {exc}")
        return None


def setup():
    mode = os.getenv("V10_PREP", os.getenv("V10_DEVICE", "auto"))
    # Forced CPU preparation stays on the astropy reference path by default.
    decode = os.getenv("V10_DECODE", "astropy" if mode == "cpu" else "auto")
    return Preparation(select_backend(mode), select_decoder(decode))


def build(entry, prep, start, setup_time):
    """Run one staged s2_process.py with the arguments left in sys.argv."""
    result = runpy.run_path(
        str(entry), init_globals=dict(preparation=prep), run_name="__main__"
    )
    report = dict(
        device="metal" if prep.backend else "cpu",
        decoder="native" if prep.decoder else "astropy",
        metal_restarted=bool(os.getenv(RESTARTED)),
        setup=setup_time,
        seconds=prep.seconds,
        calls=prep.calls,
        wall=time.perf_counter() - start,
    )
    (Path(result["WORK"]) / "profile.json").write_text(json.dumps(report, indent=2))
    print(report, flush=True)


def main():
    entry = Path(sys.argv.pop(1)).resolve()
    sys.path.insert(0, str(entry.parent))
    start = time.perf_counter()
    prep = setup()
    from v10_prep_gpu import MetalError

    try:
        build(entry, prep, start, time.perf_counter() - start)
    except MetalError as exc:
        # One retry on Metal in a fresh process, so no partial maps survive.
        # A repeated failure stops the build instead of hiding it on the CPU.
        if os.getenv(RESTARTED):
            alert(f"Metal failed again, stopping. V10_PREP=cpu avoids it: {exc}")
            raise
        alert(f"Metal failed during preparation, restarting it on Metal: {exc}")
        os.execve(
            sys.executable,
            [sys.executable, "-B", __file__, str(entry), *sys.argv[1:]],
            dict(os.environ, V10_PREP="metal", **{RESTARTED: "1"}),
        )


if __name__ == "__main__":
    main()
