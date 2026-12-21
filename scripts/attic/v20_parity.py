"""Byte parity and build time of the v20 streaming worker against the v17_fast worker on registered tiles.

    V10_DEVICE=metal .venv/bin/python -B scripts/decam_multi_season/v20_parity.py e1_t-03+02 --seeds 0 20292115

Each (tile, seed) is built by both workers into fresh temporary folders, the reference first on odd pairs, and every
NPY member of every layer is compared by SHA-256. A nonzero seed injects 150 raw-image fakes as the sweeps do.
Writes bench/v20_parity/<timestamp>.json. Local images only, no night-result writes.
"""
import argparse
import json
import os
from pathlib import Path
import shutil
import tempfile
import time

import multiseason_search_v17 as night
from v19_bench_maps import digests
from v20_builder import Builder as Stream


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("tiles", nargs="+")
    ap.add_argument("--seeds", nargs="+", type=int, default=[0])
    args = ap.parse_args()
    if os.environ.get("V10_DEVICE") != "metal":
        raise SystemExit("V10_DEVICE=metal required")
    import dev_tiles
    register = dev_tiles.load()
    rows = {f"{r['field']}_{r['tile']}": r for r in json.loads((night.HOME / "tiles.json").read_text())}
    for name in args.tiles:
        if name not in register:
            raise SystemExit(f"{name} is not a registered development tile")
    bench = night.t5.BENCH
    out = bench / "v20_parity" / f"{time.strftime('%Y%m%d_%H%M%S')}.json"
    out.parent.mkdir(parents=True, exist_ok=True)
    workers = {"reference": night.Builder(keep=True), "stream": Stream(keep=True)}
    records, failures = [], []
    try:
        i = 0
        for name in args.tiles:
            for seed in args.seeds:
                order = ["reference", "stream"] if i % 2 == 0 else ["stream", "reference"]
                i += 1
                found = {}
                for label in order:
                    with tempfile.TemporaryDirectory(dir=bench) as tmp:
                        night.use(rows[name], folder=str(Path(tmp) / name))
                        start = time.perf_counter()
                        paths = night.build_maps(rows[name], fixture_seed=seed, builder=workers[label])
                        seconds = time.perf_counter() - start
                        if workers[label].fallbacks:
                            raise RuntimeError(f"{label} worker restarted")
                        found[label] = digests(paths)
                        records.append(dict(tile=name, seed=seed, worker=label, seconds=round(seconds, 3),
                                            members=len(found[label])))
                        print(name, seed, label, round(seconds, 1), "s", len(found[label]), "members", flush=True)
                        night.v17_maps.unlink_maps(paths)
                ref, new = found["reference"], found["stream"]
                bad = sorted(f"{k[0]}/{k[1]}" for k in ref.keys() | new.keys() if ref.get(k) != new.get(k))
                failures += [dict(tile=name, seed=seed, member=b) for b in bad]
                print(name, seed, "identical" if not bad else f"DIFFERENT: {bad[:5]}", flush=True)
    finally:
        for w in workers.values():
            w.close()
    out.write_text(json.dumps(dict(records=records, failures=failures, passed=not failures), indent=1) + "\n")
    print("PASS" if not failures else "FAIL", out)
    if failures:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
