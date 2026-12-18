"""Metal backend for the fixed 15-exposure E1 short-stack scan."""
import ctypes
from pathlib import Path
import subprocess

import numpy as np


class Metal:
    def __init__(self, run, size):
        self.size = size
        src = Path(__file__).with_name("shortstack.m")
        so = run/"shortstack.dylib"
        subprocess.run(["clang","-O3","-fobjc-arc","-shared","-framework","Foundation",
                        "-framework","Metal",str(src),"-o",str(so)],check=True)
        lib = ctypes.CDLL(str(so.resolve()))
        lib.setup.argtypes = [ctypes.c_char_p]
        status = lib.setup(src.with_suffix(".metal").read_bytes())
        if status:
            raise RuntimeError(f"Metal initialization failed ({status})")
        self.fn = lib.run
        self.fn.argtypes = [ctypes.c_int]*4+[ctypes.c_void_p]*5

    def __call__(self,p,f,offsets):
        n = self.size
        if (p.ndim!=3 or p.shape[0]!=15 or p.shape!=f.shape or n<1 or
                any(a.dtype!=np.float32 or not a.flags.c_contiguous for a in (p,f))
                or offsets.ndim!=3 or offsets.shape[1:]!=(15,2) or not len(offsets)
                or not np.isfinite(offsets).all() or np.max(abs(offsets))>max(p.shape)
                or p.size>=2**31 or n>min(p.shape[1:])):
            raise ValueError("Invalid Metal scan input")
        offsets = np.ascontiguousarray(offsets,dtype=np.float64)
        best = np.empty((n,n),np.float32)
        ids = np.empty((n,n),np.int32)
        status = self.fn(*p.shape[1:],n,len(offsets),
                         *[a.ctypes.data for a in (p,f,offsets,best,ids)])
        if status:
            raise RuntimeError(f"Metal scan failed ({status})")
        return best,ids
