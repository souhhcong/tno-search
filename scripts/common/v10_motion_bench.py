"""Compare trajectory generation and fitting on paired E1 tiles."""

from time import monotonic

import numpy as np
import sys
from pathlib import Path
sys.path.insert(0, str(next(p for p in Path(__file__).resolve().parents if p.name == "scripts")))
import codepaths; codepaths.add()  # noqa: E401,E402
from cross_archive import read, save
from v10_gpu import Metal
from v10_joint import FIELDS, OUT, discovery, fit, load, score_batch, start
from v10_refit import refit


def benchmark(tile, seed):
    groups, data = load(tile, seed)
    folder = discovery(tile, seed)
    m, p, f, _, pix = groups[0]
    ref = read(folder / "joint.json")["rows"]
    t = monotonic()
    seeds = []
    raw = []
    for sign, key in [(1, "candidates"), (-1, "controls")]:
        signed = p if sign == 1 else -p
        for c in data[key]:
            q = start({k: v for k, v in c.items() if k != "astrometry"}, m.w)
            raw.append((q, sign))
            seeds.append((fit(m, signed, f, pix, q)[0], sign))
    report = dict(fit=monotonic() - t, seeds=len(seeds))
    t = monotonic()
    gpu = Metal(groups, generate=True)
    report["setup"] = monotonic() - t
    t = monotonic()
    experimental = refit(groups[0], raw, gpu)
    report["gpu_fit"] = monotonic() - t
    for mode in ("generated", "gpu_fit_generated", "packed"):
        gpu.generate = mode != "packed"
        active = experimental if mode == "gpu_fit_generated" else seeds
        t = monotonic()
        rows = []
        for k in range(0, len(seeds), 16):
            rows.extend(score_batch(groups, active[k : k + 16], gpu))
        delta = monotonic() - t
        diff = []
        for i, (old, new) in enumerate(zip(ref, rows, strict=True)):
            for key in ("3", "5"):
                a, b = old.get(key), new.get(key)
                if a == b:
                    continue
                if (
                    not a
                    or not b
                    or a["score"] != b["score"]
                    or a["n"] != b["n"]
                    or not np.allclose(a["q"], b["q"], rtol=0, atol=1.0e-12)
                ):
                    diff.append([i, key])
        cuts = {
            k: max(7.1, max(r[k]["score"] for r in ref if k in r and r["sign"] == -1))
            for k in ("3", "5")
        }

        def passed(r, k):
            return r.get(k, {}).get("score", 0) > cuts[k]

        changes = sum(
            passed(a, k) != passed(b, k)
            for a, b in zip(rows, ref, strict=True)
            if b["sign"] == 1
            for k in cuts
        )
        report[mode] = dict(
            seconds=delta, mismatches=len(diff), changed_decisions=changes
        )
        print(tile, mode, report[mode], flush=True)
    save(OUT / (tile + "_motion.json"), report)


if __name__ == "__main__":
    for t, s in FIELDS.items():
        benchmark(t, s)
