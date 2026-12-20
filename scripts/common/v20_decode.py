"""Use four independent FITS rows with the original mask and dither logic."""
import ctypes as ct
from pathlib import Path
import subprocess
import tempfile

import v10_decode


class Decoder(v10_decode.Decoder):
    def __init__(self):
        src = Path(__file__).with_suffix(".c")
        with tempfile.TemporaryDirectory() as d:
            out = Path(d) / "decode.dylib"
            subprocess.run(["cc", "-O3", "-ffp-contract=off", "-dynamiclib", str(src), "-o", str(out)], check=True)
            lib = self.lib = ct.CDLL(str(out))
        ptr, size, i = ct.c_void_p, ct.c_int64, ct.c_int
        lib.decode_four.argtypes = [ptr, ptr, size, ptr, ptr, size, i, i, i, size, i, i, i, i, ptr]
        lib.decode_window = lib.decode_four
        if lib.decode_setup():
            raise RuntimeError("dither sequence")
