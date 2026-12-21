"""v23 Metal library: v17 with a faster exact anchor scan. Exploratory until the speed-parity set passes.

anchor_gpu.m is linker_gpu.m plus one more set of anchor window maps, with the same C interface. In
anchor_gpu.metal the anchor scoring kernel score_pruned_u8_k shares each SIMD group's fine-group and track work
across its 32 lanes, and also prunes with a second bound (window maxima of p+^2/f) that still works where windows
reach uncovered sky. See the comments above the kernels. Each pixel's `high` and `hi` are the v17 values bit
for bit.

    install()   make linker_gpu use this library (call before the first Metal use in the process)

    V10_DEVICE=metal .venv/bin/python -B scripts/decam_multi_season/detect/anchor_gpu.py parity --quick
        runs parity_set.py check with this library in place of v17's
"""
from __future__ import annotations

import ctypes as ct
import inspect
import subprocess
import sys
import tempfile
from functools import lru_cache
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(next(p for p in Path(__file__).resolve().parents if p.name == "scripts")))
import codepaths; codepaths.add()  # noqa: E401,E402
import linker_gpu  # noqa: E402

SOURCES = (HERE / "anchor_gpu.m", HERE / "anchor_gpu.metal")
HAS_PERM = "perm" in inspect.signature(linker_gpu.scan_anchor_gpu).parameters


@lru_cache(None)
def load():
    """The v23 library with the argument types of linker_gpu's library, or None as linker_gpu returns on failure."""
    return build(*SOURCES)


def build(src_m: Path, src_metal: Path):
    """Compile an isolated library using the v23 host ABI."""
    try:
        with tempfile.TemporaryDirectory() as tmp:
            lib_path = Path(tmp) / "v23_metal.dylib"
            subprocess.run(["cc", "-O3", "-fobjc-arc", "-dynamiclib", "-framework", "Metal", "-framework", "Foundation",
                            str(src_m), "-o", str(lib_path)], check=True, capture_output=True)
            lib = ct.CDLL(str(lib_path))
    except subprocess.CalledProcessError as exc:
        print(f"v23 Metal host build failed:\n{exc.stderr.decode(errors='replace')}", file=sys.stderr, flush=True)
        return None
    np_ptr = __import__("numpy").ctypeslib.ndpointer
    f32p = np_ptr(dtype="float32", flags="C_CONTIGUOUS")
    u32p = np_ptr(dtype="uint32", flags="C_CONTIGUOUS")
    i32p = np_ptr(dtype="int32", flags="C_CONTIGUOUS")
    lib.v17_setup.argtypes = [ct.c_char_p]
    lib.v17_setup.restype = ct.c_int
    lib.v17_link_seeds_4stage.argtypes = [
        ct.POINTER(linker_gpu._LinkParams4), f32p, ct.POINTER(linker_gpu._Night4),
        f32p, f32p, ct.c_uint32, ct.c_uint32, ct.c_uint32,
        f32p, f32p, ct.c_uint32, ct.c_uint32, ct.c_uint32,
        f32p, f32p, ct.c_uint32, ct.c_uint32, ct.c_uint32,
        ct.c_uint32, ct.POINTER(linker_gpu._LinkResult),
    ]
    lib.v17_link_seeds_4stage.restype = ct.c_int
    lib.v17_scan_anchor_u8.argtypes = [
        f32p, f32p, u32p, ct.c_uint64, ct.c_int32, ct.c_int32, ct.c_int32,
        ct.c_int32, ct.c_int32, ct.c_int32, ct.c_int32, ct.c_int32, ct.c_float,
        u32p, ct.c_uint32, ct.c_uint32, ct.c_uint32,
        ct.c_uint32, ct.c_void_p, ct.c_uint32,
        ct.POINTER(ct.c_void_p), ct.POINTER(ct.c_size_t),
        ct.c_uint64, ct.c_float, f32p, i32p,
    ]
    lib.v17_scan_anchor_u8.restype = ct.c_int
    lib.v17_release_maps.argtypes = []
    lib.v17_release_maps.restype = None
    lib.v17_stage_times.argtypes = [ct.POINTER(ct.c_double)]
    lib.v17_stage_times.restype = None
    sizes = (ct.c_uint32 * 3)()
    lib.v17_struct_sizes(sizes)
    if list(sizes) != [ct.sizeof(t) for t in (linker_gpu._LinkParams4, linker_gpu._Night4, linker_gpu._LinkResult)]:
        raise RuntimeError("linker_gpu.py and anchor_gpu.m disagree on a struct layout")
    if lib.v17_setup(src_metal.read_bytes()) != 0:
        return None
    if not HAS_PERM:
        # The older public driver already passes maps in night order and
        # has no persistent control batch. Supply the two new ABI arguments.
        import numpy as np
        scan = lib.v17_scan_anchor_u8

        def ordered(psi, phi, nights, *args):
            return scan(psi, phi, np.arange(nights, dtype=np.uint32), 0, nights, *args)

        lib.v17_scan_anchor_u8 = ordered
    return lib


def install() -> None:
    """Route every linker_gpu Metal call in this process to the v23 library."""
    if linker_gpu._load_metal.cache_info().currsize:
        raise RuntimeError("the v17 library is already loaded in this process")
    linker_gpu._load_metal = load


if __name__ == "__main__":
    if sys.argv[1:2] != ["parity"]:
        raise SystemExit(__doc__)
    install()
    import parity_set
    ok = parity_set.check("--quick" in sys.argv[2:])
    print("v23 library used:", load.cache_info().currsize == 1 and linker_gpu._load_metal is load)
    raise SystemExit(0 if ok else 1)
