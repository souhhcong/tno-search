"""Explicit GPU-only parity test, including masks, close ties and invalid weights."""
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np

from benchmark import cpu
from metal import Metal
from full_tile import SIZE, X, Y


def check():
    with TemporaryDirectory() as tmp:
        gpu = Metal(Path(tmp),SIZE)
        reference = cpu(Path(tmp))
        rng = np.random.default_rng(117)
        p = rng.standard_normal((15,2*Y+1,2*X+1),dtype=np.float32)
        f = np.broadcast_to(rng.uniform(.1,3,(15,1,1)),p.shape).astype(np.float32)
        p[:10,250:300] = f[:10,250:300] = np.nan
        p[1,::11,::7] = f[1,::11,::7] = np.nan
        shifts = rng.uniform(-6,6,(7,15,2))
        shifts[-1] = shifts[0]
        shifts[1] = shifts[0]+1e-8
        for a,b in zip(reference(p,f,shifts),gpu(p,f,shifts)):
            np.testing.assert_array_equal(a,b)
        f[0,0,0] = 10
        try:
            gpu(p,f,shifts)
        except RuntimeError as e:
            if "(12)" not in str(e):
                raise
        else:
            raise AssertionError("Variable pixel weights must be rejected")
        print("Full-array Metal parity and rejection checks passed.")


if __name__=="__main__":
    check()
