"""Replay the v17 Metal linker with library variants on a retired development tile. Exploratory.

    V10_DEVICE=metal V17_STAGE_TIMES=1 .venv/bin/python -B scripts/decam_multi_season/v23_link_bench.py c2_t-04+00 \
        --variant v23

Runs the kept-map v17 profile search of the tile (v17_profile.py --maps keep must have built the maps) with the
v23 anchor scan. Every linker call is repeated with the same inputs by each variant library, in the same order,
so each keeps its own pyramid exactly as the reference does. Results must match byte for byte. GPU times of the
linker stages are summed per library. Variants: v17 (timing noise), v23, or FILE[@HOST] as in v23_anchor_bench.
"""
from __future__ import annotations

import argparse
import ctypes as ct
import json
import os
import sys
import threading
import time
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import v23_gpu  # noqa: E402

v23_gpu.install()
import v17_profile  # noqa: E402
import v23_anchor_bench as ab  # noqa: E402
from decam_multi_season import v17_gpu  # noqa: E402

OUT = v17_profile.OUT.parent / "v23_link"
STAGES = ("pyramid", "stage1ab", "stage1b", "stage23")


def link_ms(lib) -> list[float]:
    out = (ct.c_double * 7)()
    lib.v17_stage_times(out)
    return list(out[:4])


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("tile")
    ap.add_argument("--variant", action="append", default=[])
    ap.add_argument("--calls", type=int, default=0, help="stop comparing after this many calls (0: all)")
    ap.add_argument("--label", default="")
    a = ap.parse_args()
    if os.environ.get("V10_DEVICE") != "metal" or not os.environ.get("V17_STAGE_TIMES"):
        raise SystemExit("set V10_DEVICE=metal and V17_STAGE_TIMES=1")
    ref = v17_gpu._load_metal()
    if ref is None:
        raise SystemExit("Metal is unavailable")
    libs = {}
    for v in a.variant:
        if v == "v17":
            libs[v] = v17_load()
        elif v == "v23":
            libs[v] = ab.load((HERE / "v23_metal.metal").read_text(), "v23_metal.m")
        else:
            path, _, host = v.partition("@")
            libs[Path(path).stem] = ab.load(Path(path).read_text(), host or "v17_metal.m")
    for lib in libs.values():
        lib.v17_link_seeds_4stage.argtypes = ref.v17_link_seeds_4stage.argtypes
        lib.v17_link_seeds_4stage.restype = ct.c_int

    orig = ref.v17_link_seeds_4stage
    lock = threading.Lock()
    calls = []

    def link(*args):
        with lock:
            before = link_ms(ref)
            code = orig(*args)
            after = link_ms(ref)
            cfg = args[0]._obj
            row = dict(code=code, seeds=cfg.n_seeds, nights=cfg.n_nights, n_anchor=cfg.n_anchor, n_inner=cfg.n_inner,
                       reuse=int(args[-2]), ms={"ref": [y - x for x, y in zip(before, after)]})
            res = args[-1]
            for name, lib in libs.items():
                if a.calls and len(calls) >= a.calls:
                    break
                out = (res._type_ * cfg.n_seeds)()
                t = link_ms(lib)
                c2 = lib.v17_link_seeds_4stage(*args[:-1], out)
                row["ms"][name] = [y - x for x, y in zip(t, link_ms(lib))]
                if c2 != 0:
                    raise RuntimeError(f"{name} failed with code {c2}")
                n = cfg.n_seeds * ct.sizeof(res._type_)
                same = ct.string_at(res, n) == ct.string_at(out, n)
                row[name + "_same"] = same
            calls.append(row)
            print(json.dumps(dict(row, ms={k: [round(x, 1) for x in v] for k, v in row["ms"].items()})), flush=True)
            return code

    ref.v17_link_seeds_4stage = link
    T, per_search, layers_out = v17_profile.Timers(), [], []
    v17_profile.profile_tile(a.tile, None, 0, T, per_search, layers_out, None, keep_maps=True)
    names = ["ref", *libs]
    total = {n: dict(zip(STAGES, (round(sum(c["ms"][n][i] for c in calls if n in c["ms"]), 1) for i in range(4))))
             for n in names}
    same = {n: all(c.get(n + "_same", True) for c in calls) for n in libs}
    OUT.mkdir(parents=True, exist_ok=True)
    path = OUT / f"{a.tile}_{a.label or '_'.join(libs) or 'ref'}_{time.strftime('%H%M%S')}.json"
    path.write_text(json.dumps(dict(tile=a.tile, calls=calls, total_ms=total, identical=same,
                                    when=time.strftime("%Y-%m-%dT%H:%M:%S")), indent=1) + "\n")
    print("total GPU ms", json.dumps(total), "identical", same)
    print("saved", path)


def v17_load():
    return ab.load((HERE / "v17_metal.metal").read_text(), "v17_metal.m")


if __name__ == "__main__":
    main()
