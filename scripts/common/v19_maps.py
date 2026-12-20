"""Opt-in Metal map kernels for the v17 fast build worker."""
import ctypes as ct
from pathlib import Path
import subprocess
import tempfile

import v10_prep_gpu as base


class Backend(base.Backend):
    def __init__(self):
        super().__init__()
        src = Path(__file__).with_suffix(".m")
        with tempfile.TemporaryDirectory() as d:
            out = Path(d) / "maps.dylib"
            subprocess.run(["cc", "-O3", "-ffp-contract=off", "-dynamiclib", "-fobjc-arc",
                            "-framework", "Metal", "-framework", "Foundation", str(src),
                            str(src.with_name("v10_interpolate.c")), str(src.with_name("v10_combine.c")),
                            "-o", str(out)], check=True)
            lib = ct.CDLL(str(out))
        lib.maps_open.argtypes = [ct.c_char_p]
        base.check(lib.maps_open(src.with_name("v10_prep.metal").read_bytes() + b"\n" +
                                 src.with_suffix(".metal").read_bytes()))
        # Keep the original Python validation and ABI. All frame operations
        # must share one native pool, including release between layers.
        self.reference_combine = self.lib.combine_night
        for name in ("frame_open", "frame_close", "frame_medians", "frame_place", "place_image",
                     "homogenize_image", "filter_image", "combine_night"):
            old = getattr(self.lib, name)
            new = getattr(lib, "maps_combine" if name == "combine_night" else name)
            new.argtypes, new.restype = old.argtypes, old.restype
            setattr(self.lib, name, new)
        self.maps = lib

    def combine(self, images, sigma, kernel):
        if not 1 <= len(images) <= 128 or len(sigma) != len(images):
            raise ValueError("expected one noise estimate per exposure, up to 128")
        if kernel.ndim != 1 or len(kernel) % 2 != 1 or len(kernel) > 129:
            raise ValueError("expected an odd filter of radius at most 64")
        return super().combine(images, sigma, kernel)


    def release(self):
        return self.maps.pool_release()
