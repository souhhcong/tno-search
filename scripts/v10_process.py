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
from logged import alert
from scipy import ndimage

RESTARTED = "V10_METAL_RESTARTED"


class Preparation:
    def __init__(self, backend=None, decoder=None):
        self.backend = backend
        self.decoder = decoder
        self.local = threading.local()
        self.lock = threading.Lock()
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


def main():
    entry = Path(sys.argv.pop(1)).resolve()
    sys.path.insert(0, str(entry.parent))
    start = time.perf_counter()
    mode = os.getenv("V10_PREP", os.getenv("V10_DEVICE", "auto"))
    # Forced CPU preparation stays on the astropy reference path by default.
    decode = os.getenv("V10_DECODE", "astropy" if mode == "cpu" else "auto")
    prep = Preparation(select_backend(mode), select_decoder(decode))
    setup = time.perf_counter() - start
    from v10_prep_gpu import MetalError

    try:
        result = runpy.run_path(
            str(entry), init_globals=dict(preparation=prep), run_name="__main__"
        )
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
    report = dict(
        device="metal" if prep.backend else "cpu",
        decoder="native" if prep.decoder else "astropy",
        metal_restarted=bool(os.getenv(RESTARTED)),
        setup=setup,
        seconds=prep.seconds,
        calls=prep.calls,
        wall=time.perf_counter() - start,
    )
    (Path(result["WORK"]) / "profile.json").write_text(json.dumps(report, indent=2))
    print(report, flush=True)


if __name__ == "__main__":
    main()
