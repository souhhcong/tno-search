"""Compare the complete first E1 grid on CPU and Metal, including setup."""

import sys
import time

import numpy as np
from pathlib import Path
sys.path.insert(0, str(next(p for p in Path(__file__).resolve().parents if p.name == "scripts")))
import codepaths; codepaths.add()  # noqa: E401,E402
from v10_gpu import grid_search
from v10_prepare import FIELDS, discovery


def bench():
    tile = next(iter(FIELDS))
    root = discovery(tile, FIELDS[tile])
    sys.path.insert(0, str(root.parent / "code"))
    sys.modules.pop("s2_common", None)
    from fast_stack import prepare, search
    from refine import grid_tracks

    with np.load(root / "nightly_fakes120.npz") as z:
        offsets = grid_tracks(z["mjd"], float(z["ref"]), 1.0, 1.25)[0]
        p, f = prepare(z["psi"][:, ::2, ::2], z["phi"][:, ::2, ::2])
    args = (p, f, offsets, p.shape[2] // 2 - 300, p.shape[1] // 2 - 300, 600, 600)
    if "--sweep" in sys.argv:
        reference = None
        for batch, specialize in [
            (4096, False),
            (4096, True),
            (8192, True),
            (2048, True),
            (4096, False),
        ]:
            t = time.monotonic()
            result = grid_search(*args, threads=8, batch=batch, specialize=specialize)
            print(
                "batch", batch, "unrolled", specialize, time.monotonic() - t, flush=True
            )
            if reference is None:
                reference = result
            for sign in [1, -1]:
                for a, b in zip(result[sign], reference[sign], strict=True):
                    np.testing.assert_array_equal(a, b)
        return
    results = []
    for fn in [grid_search, search]:
        start = time.monotonic()
        results.append(fn(*args, threads=8))
        print(fn.__name__, len(offsets), time.monotonic() - start, flush=True)
    for sign in [1, -1]:
        a, i = results[0][sign]
        b, j = results[1][sign]
        print(
            sign,
            "max diff",
            np.max(np.abs(a[np.isfinite(b)] - b[np.isfinite(b)])),
            "argmax changes",
            (i != j).sum(),
            "above cut",
            ((i != j) & (b >= 5)).sum(),
        )
        np.testing.assert_allclose(a, b, atol=1e-5, rtol=1e-5)
        np.testing.assert_array_equal(a >= 5, b >= 5)
        np.testing.assert_array_equal(i[b >= 5], j[b >= 5])


if __name__ == "__main__":
    bench()
