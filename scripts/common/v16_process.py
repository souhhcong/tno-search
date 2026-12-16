"""Build nightly maps as v10_process.py does, with GPU star removal for up to 32 exposures per filter.

v10_process.py sends more than 16 exposures to a slow CPU routine without saying so. Here they stay on the GPU,
and more than 32 is an error. The CPU is used only with V10_PREP=cpu or V10_DEVICE=cpu.
"""

import ctypes as ct
import subprocess
import tempfile
from pathlib import Path

import numpy as np
import sys
sys.path.insert(0, str(next(p for p in Path(__file__).resolve().parents if p.name == "scripts")))
import codepaths; codepaths.add()  # noqa: E401,E402
import v10_process as v10
from v10_prep_gpu import MetalError

DEPTH = 32
STRIP = 4_000_000  # values per GPU call and exposure


class Median:
    def __init__(self):
        src = Path(__file__).with_name("v16_median.m")
        with tempfile.TemporaryDirectory() as d:
            out = Path(d) / "median.dylib"
            subprocess.run(["cc", "-O3", "-dynamiclib", "-fobjc-arc", "-framework", "Metal", "-framework", "Foundation",
                            str(src), "-o", str(out)], check=True)
            self.lib = ct.CDLL(str(out))
        f = np.ctypeslib.ndpointer(dtype=np.float32, flags="C_CONTIGUOUS")
        self.lib.median_open.argtypes = [ct.c_char_p]
        self.lib.median_strip.argtypes = [f, ct.c_uint, ct.c_uint, f]
        self.check(self.lib.median_open(src.with_suffix(".metal").read_bytes()))

    @staticmethod
    def check(code):
        if code:
            raise MetalError(f"Metal median failed ({code})")

    def __call__(self, cube):
        if cube.ndim != 3 or not 1 <= len(cube) <= DEPTH:
            raise ValueError(f"star removal takes 1 to {DEPTH} exposures per filter, got {len(cube)}")
        out = np.empty(cube.shape[1:], np.float32)
        rows = max(1, STRIP // cube.shape[2])
        for y in range(0, cube.shape[1], rows):
            part = np.ascontiguousarray(cube[:, y : y + rows], np.float32)
            self.check(self.lib.median_strip(part, part[0].size, len(part), out[y : y + rows]))
        return out


class Preparation(v10.Preparation):
    median = None

    def template(self, cube):
        if not self.backend:  # only when the CPU was asked for by name
            return np.nanmedian(cube, axis=0)
        if len(cube) <= 16:
            return self.backend.template(cube)  # the V10 GPU routine, already compiled
        if self.median is None:
            self.median = Median()
        return self.median(cube)


def main():
    if v10.os.getenv("V10_PREP", v10.os.getenv("V10_DEVICE", "metal")) == "auto":
        raise SystemExit("choose metal or cpu; auto could fall back to the CPU")
    v10.os.environ.setdefault("V10_DEVICE", "metal")
    v10.Preparation = Preparation
    v10.__file__ = __file__  # a restart after a GPU error must come back here
    v10.main()


if __name__ == "__main__":
    main()
