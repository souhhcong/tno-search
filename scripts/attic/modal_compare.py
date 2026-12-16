"""Compare a Modal patch run with the local run it reproduces. Usage: modal_compare.py <modal dir> <local seed dir>"""
import json
from pathlib import Path
import sys

import numpy as np

a, b = map(Path, sys.argv[1:])
tag = next(p.name for p in b.glob("candidates_wide_*.json"))[len("candidates_wide_"):-5]
read = lambda d, n: json.loads((d/n).read_text())
A, B = read(a, f"candidates_wide_{tag}.json"), read(b, f"candidates_wide_{tag}.json")
print("thresholds", A["threshold"], B["threshold"], "paths", A["trajectories"], B["trajectories"])
print("fakes identical", (a/"fakes.json").read_bytes() == (b/"fakes.json").read_bytes())
for s in ("pos", "neg"):
    x, y = np.load(a/f"best_snr_{s}_wide_{tag}.npy"), np.load(b/f"best_snr_{s}_wide_{tag}.npy")
    ok = np.isfinite(x) & np.isfinite(y)
    print(s, "map max |diff|", float(np.abs(x-y)[ok].max()), "same coverage", bool((np.isfinite(x) == np.isfinite(y)).all()))
above = lambda c: [p for p in c["candidates"] if p["score"] > c["threshold"]]
pa, pb = above(A), above(B)
print("above cutoff", len(pa), len(pb), "all peaks", len(A["candidates"]), len(B["candidates"]))
d = lambda p, q: 3600*np.hypot((p["ra"]-q["ra"])*np.cos(np.radians(p["dec"])), p["dec"]-q["dec"])
free, pairs = list(pa), []
for q in pb:
    if free:
        i = min(range(len(free)), key=lambda i: d(free[i], q))
        if d(free[i], q) < .5:
            pairs.append((free.pop(i), q))
print("paired", len(pairs), "unpaired", len(free), len(pb)-len(pairs))
if pairs:
    print("max score diff", max(abs(p["score"]-q["score"]) for p, q in pairs), "max position diff arcsec", max(d(p, q) for p, q in pairs))
ra, rb = [read(x, f"evaluation_wide_{tag}.json")["recovery"] for x in (a, b)]
for key in ("recovered", "track_recovered"):
    print(key, sum(r[key] for r in ra), sum(r[key] for r in rb), "same fakes", [bool(r[key]) for r in ra] == [bool(r[key]) for r in rb])
