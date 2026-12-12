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
from scipy import ndimage


class Preparation:
    def __init__(self, backend=None):
        self.backend = backend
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
        print("Using CPU preparation because Metal is unavailable", exc, flush=True)
        return None


def main():
    entry = Path(sys.argv.pop(1)).resolve()
    sys.path.insert(0, str(entry.parent))
    start = time.perf_counter()
    mode = os.getenv("V10_PREP", os.getenv("V10_DEVICE", "auto"))
    prep = Preparation(select_backend(mode))
    setup = time.perf_counter() - start
    from v10_prep_gpu import MetalError

    try:
        result = runpy.run_path(
            str(entry), init_globals=dict(preparation=prep), run_name="__main__"
        )
    except MetalError as exc:
        if mode != "auto":
            raise
        # Restart in a fresh process to avoid mixing stages or retaining maps.
        print("Restarting preparation on CPU", exc, flush=True)
        os.execve(
            sys.executable,
            [sys.executable, "-B", __file__, str(entry), *sys.argv[1:]],
            dict(os.environ, V10_PREP="cpu"),
        )
    report = dict(
        device="metal" if prep.backend else "cpu",
        setup=setup,
        seconds=prep.seconds,
        calls=prep.calls,
        wall=time.perf_counter() - start,
    )
    (Path(result["WORK"]) / "profile.json").write_text(json.dumps(report, indent=2))
    print(report, flush=True)


if __name__ == "__main__":
    main()
