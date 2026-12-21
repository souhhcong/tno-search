"""Time CPU and Metal joint scans on identical fitted E1 seeds, one at a time."""

import sys
from time import monotonic
from pathlib import Path
sys.path.insert(0, str(next(p for p in Path(__file__).resolve().parents if p.name == "scripts")))
import codepaths; codepaths.add()  # noqa: E401,E402

from cross_archive import save
from v10_gpu import Metal
from v10_joint import FIELDS, batch_size, fit, load, optimize, score_batch, start
from v10_prepare import OUT


def bench(tile, seed):
    groups, data = load(tile, seed)
    m, p, f, _, pix = groups[0]
    start_time = monotonic()
    seeds = []
    for sign, key in ((1, "candidates"), (-1, "controls")):
        signed = p if sign == 1 else -p
        for c in data[key]:
            raw = start({k: v for k, v in c.items() if k != "astrometry"}, m.w)
            q, _ = fit(m, signed, f, pix, raw)
            seeds.append((q, sign))
    profile = dict(seeds=len(seeds), fit=monotonic() - start_time)

    if "--sweep" in sys.argv:
        # Run each size twice in reverse order to reduce order effects.
        subset = seeds[:: max(1, len(seeds) // 360)]
        ref = [optimize(groups, q, sign) for q, sign in subset]
        t = monotonic()
        gpu = Metal(groups)
        setup = monotonic() - t
        timings = {}
        baseline = None
        for size in (1, 4, 16, 64, 64, 16, 4, 1):
            t = monotonic()
            rows = []
            for i in range(0, len(subset), size):
                rows.extend(score_batch(groups, subset[i : i + size], gpu))
            dt = monotonic() - t
            timings.setdefault(size, []).append(dt)
            print(tile, len(rows), size, round(dt, 3), flush=True)
            if baseline is None:
                baseline = rows
            if rows != baseline:
                raise RuntimeError("batch size affected output")
        for r in baseline + ref:
            for v in r.values():
                v.pop("trials")
        if ref != baseline:
            raise RuntimeError("CPU disagreement")
        save(
            OUT / (tile + "_v3_batches.json"),
            dict(seeds=len(subset), setup=setup, timings=timings),
        )
        return

    def measure(use_gpu):
        t = monotonic()
        gpu = Metal(groups) if use_gpu else None
        setup = monotonic() - t
        batch = batch_size(tile) if use_gpu else 1
        rows = []
        for i in range(0, len(seeds), batch):
            rows.extend(score_batch(groups, seeds[i : i + batch], gpu))
        elapsed = monotonic() - t
        profile["metal" if use_gpu else "cpu"] = dict(
            setup=setup, total=elapsed, batch=batch
        )
        return rows

    cpu = measure(False)
    metal = measure(True)
    profile["differing_rows"] = sum(a != b for a, b in zip(cpu, metal, strict=True))
    for r in cpu + metal:
        for v in r.values():
            v.pop("trials")
    if cpu != metal:
        cases = [
            (i, a, b) for i, (a, b) in enumerate(zip(cpu, metal, strict=True)) if a != b
        ]
        print(len(cases), cases[:2], flush=True)
        raise RuntimeError("score or trajectory mismatch")
    print(tile, profile, flush=True)
    save(OUT / (tile + "_v3_benchmark.json"), profile)


if __name__ == "__main__":
    for t, s in FIELDS.items():
        bench(t, s)
