"""Replay the v17 anchor scan with kernel variants on a retired development tile. Exploratory.

    V10_DEVICE=metal .venv/bin/python -B scripts/decam_multi_season/v23_anchor_bench.py c2_t-04+00 \
        --variant count --variant v23

Runs the kept-map v17 profile search of the tile (v17_profile.py --maps keep must have built the maps). Every
call of the v17 anchor kernel is repeated, with the same inputs, by a separate Metal library holding each
variant of score_pruned_u8_k. Exact variants must return `high` and `hi` bit for bit; the GPU time of the
scoring pass is summed for each library. Variants:

    v17     the v17 kernel again (timing noise)
    count   pruning counts per pixel and per SIMD group (no outputs compared)
    v23     scripts/decam_multi_season/v23_metal.metal with its host v23_metal.m
    FILE[@HOST]  any .metal file holding the whole library, with v17_metal.m or the named host
"""
from __future__ import annotations

import argparse
import ctypes as ct
import json
import os
import re
import subprocess
import sys
import tempfile
import threading
import time
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import v17_profile  # noqa: E402
from decam_multi_season import v17_gpu  # noqa: E402

OUT = v17_profile.OUT.parent / "v23_anchor"
V17_METAL = HERE / "v17_metal.metal"


def kernel_span(src: str) -> tuple[int, int]:
    a = src.index("kernel void score_pruned_u8_k(")
    a = src.rindex("/*", 0, a)
    return a, src.index("/* 13-tap", a)


def count_source(mode: int) -> str:
    """The v17 kernel, counting work instead of scoring. mode 0: lanes; mode 1: SIMD groups."""
    src = V17_METAL.read_text()
    a, b = kernel_span(src)
    k = src[a:b]
    k = k.replace("float thr = least;", "float thr = least;\n    uint nc = 0u, nf = 0u, nt = 0u, sc = 0u, sf = 0u, st = 0u;")
    k = k.replace("""                if (dp <= 0.0f || dp * dp < thr_k * float(sf_q)) continue;
""", """                bool pc = active && !(dp <= 0.0f || dp * dp < thr_k * float(sf_q));
                if (simd_any(pc)) sc++;
                if (!pc) continue;
                nc++;
""")
    k = k.replace("""                    if (dfp <= 0.0f || dfp * dfp < thr_k * float(ff_q)) continue;
""", """                    bool pf_ = active && !(dfp <= 0.0f || dfp * dfp < thr_k * float(ff_q));
                    if (simd_any(pf_)) { sf++; st += begin[c + 1u] - begin[c]; }
                    if (!pf_) continue;
                    nf++; nt += begin[c + 1u] - begin[c];
""")
    if mode == 0:
        k = k.replace("if (active) { high[out_i] = bh; hi[out_i] = wh; }",
                      "if (active) { high[out_i] = float(nc) + float(nf) / 65536.0f; hi[out_i] = int(nt); }")
    else:
        k = k.replace("if (active) { high[out_i] = bh; hi[out_i] = wh; }",
                      "if (active) { high[out_i] = float(sc) + float(sf) / 65536.0f; hi[out_i] = int(st); }")
    # simd_any must see every lane: inactive lanes run the loops too (they would otherwise skip all groups)
    k = k.replace("        if (active) {\n            for (uint lg", "        {\n            for (uint lg")
    return src[:a] + k + src[b:]


def load(source: str, host: str = "v17_metal.m"):
    """A private copy of a host library (v17_metal.m or one with the same C interface), set up with this Metal source."""
    with tempfile.TemporaryDirectory() as tmp:
        lib_path = Path(tmp) / "variant.dylib"
        subprocess.run(["cc", "-O3", "-fobjc-arc", "-dynamiclib", "-framework", "Metal", "-framework", "Foundation",
                        str(HERE / host), "-o", str(lib_path)], check=True, capture_output=True)
        lib = ct.CDLL(str(lib_path))
    ref = v17_gpu._load_metal()
    lib.v17_scan_anchor_u8.argtypes = ref.v17_scan_anchor_u8.argtypes
    lib.v17_scan_anchor_u8.restype = ct.c_int
    lib.v17_setup.argtypes = [ct.c_char_p]
    lib.v17_stage_times.argtypes = [ct.POINTER(ct.c_double)]
    if lib.v17_setup(source.encode()) != 0:
        raise RuntimeError("variant Metal library failed to build")
    return lib


def score_ms(lib) -> float:
    out = (ct.c_double * 7)()
    lib.v17_stage_times(out)
    return out[6]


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
            libs[v] = load(V17_METAL.read_text())
        elif v == "count":
            libs["count0"], libs["count1"] = load(count_source(0)), load(count_source(1))
        elif v == "v23":
            libs[v] = load((HERE / "v23_metal.metal").read_text(), "v23_metal.m")
        else:
            path, _, host = v.partition("@")
            libs[Path(path).stem] = load(Path(path).read_text(), host or "v17_metal.m")

    orig = ref.v17_scan_anchor_u8
    lock = threading.Lock()
    calls = []

    def scan(*args):
        with lock:
            before = score_ms(ref)
            code = orig(*args)
            row = dict(code=code, ms={"ref": score_ms(ref) - before}, nights=int(args[4]), tracks=int(args[14]),
                       width=int(args[15]), height=int(args[16]), n_coarse=int(args[19]),
                       n_fine=int(args[21][1]) // 4 // int(args[4]))
            if code != 0 or (a.calls and len(calls) >= a.calls):
                calls.append(row)
                return code
            high, hi = args[-2], args[-1]
            for name, lib in libs.items():
                h2, i2 = np.empty_like(high), np.empty_like(hi)
                t = score_ms(lib)
                if name.endswith("_twice"):  # timing only: the second call may read the first call's outputs
                    lib.v17_scan_anchor_u8(*args[:-2], h2, i2)
                    t = score_ms(lib)
                c2 = lib.v17_scan_anchor_u8(*args[:-2], h2, i2)
                row["ms"][name] = score_ms(lib) - t
                if c2 != 0:
                    raise RuntimeError(f"{name} failed with code {c2}")
                if name.startswith("count"):
                    coarse = np.floor(h2).astype(np.int64)
                    fine = np.rint((h2 - coarse) * 65536).astype(np.int64)
                    row[name] = dict(coarse=int(coarse.sum()), fine=int(fine.sum()), tracks=int(i2.astype(np.int64).sum()),
                                     pixels=int(high.size))
                else:
                    same = (high.view(np.uint32) == h2.view(np.uint32)) & (hi == i2)
                    row[name + "_diff"] = int((~same).sum())
                    if not same.all():
                        bad = np.flatnonzero(~same)[:5]
                        row[name + "_examples"] = [(int(j), float(high.flat[j]), int(hi.flat[j]), float(h2.flat[j]),
                                                    int(i2.flat[j])) for j in bad]
            row["above_floor"] = int(np.isfinite(high).sum())
            calls.append(row)
            print(json.dumps({k: v for k, v in row.items() if not k.endswith("_examples")}), flush=True)
            return code

    ref.v17_scan_anchor_u8 = scan
    T, per_search, layers_out = v17_profile.Timers(), [], []
    tile = v17_profile.profile_tile(a.tile, None, 0, T, per_search, layers_out, None, keep_maps=True)
    names = ["ref", *libs]
    total = {n: round(sum(c["ms"].get(n, 0.0) for c in calls), 1) for n in names}
    diffs = {n: sum(c.get(n + "_diff", 0) for c in calls) for n in libs if not n.startswith("count")}
    report = dict(tile=a.tile, variants=a.variant, calls=calls, total_ms=total, diff_pixels=diffs,
                  controls_run=tile["controls_run"], detections=tile["detections"],
                  when=time.strftime("%Y-%m-%dT%H:%M:%S"))
    OUT.mkdir(parents=True, exist_ok=True)
    path = OUT / f"{a.tile}_{a.label or '_'.join(libs) or 'ref'}_{time.strftime('%H%M%S')}.json"
    path.write_text(json.dumps(report, indent=1) + "\n")
    print("total GPU ms", total, "differing pixels", diffs)
    print("saved", path)


if __name__ == "__main__":
    main()
