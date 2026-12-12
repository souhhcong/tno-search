"""Build S1 stamps with the existing photometric pipeline, caching CCDs per exposure."""
from concurrent.futures import ProcessPoolExecutor
from functools import lru_cache
from pathlib import Path
import sys
import time

import numpy as np
from astropy.table import Table

sys.path.insert(0, str(Path(__file__).resolve().parent))
import known_stamps as stamps
from known_score import MIN_NIGHTS
from validation_data import RAW, ROOT
from validation_download import jobs

stamps.RAW = str(RAW)
stamps.OUT = str(ROOT)
CACHE = ROOT/"projections"


def project(ex, targets):
    load = lru_cache(4)(stamps.calibrated_ccd)
    data = {}
    for key, ra, dec, bands in targets:
        if ex["band"] not in bands:
            continue
        frame = stamps.stamp(ex, stamps.make_grid(ra, dec), ra, dec, load)
        if frame is not None:
            data[key] = frame
    path = CACHE/(ex["key"]+".npz")
    tmp = path.with_suffix(".tmp.npz")
    np.savez(tmp, **data)
    tmp.replace(path)
    return ex["key"]


def label(name, night):
    return name.replace(" ", "_")+f"_{night}"


def combine(task):
    name, night, rows, exs = task
    key = label(name, night)

    def read(ex, *args):
        with np.load(CACHE/(ex["key"]+".npz")) as z:
            return z[key] if key in z else None

    return stamps.object_night(task, read)


def main():
    CACHE.mkdir(exist_ok=True)
    (ROOT/"stamps").mkdir(exist_ok=True)
    hits = Table.read(ROOT/"hits.ecsv")
    nights = np.array([stamps.NIGHT(t) for t in hits["mjd"]])
    work, targets = [], []
    for name in sorted(set(hits["name"])):
        days = sorted(set(nights[hits["name"] == name]))
        if len(days) < MIN_NIGHTS:
            continue
        for day in days:
            rows = hits[(hits["name"] == name) & (nights == day)]
            targets.append((label(name, day), np.mean(rows["ra"]), np.mean(rows["dec"]), set(rows["band"])))
            work.append((str(name), int(day), rows))
    exposures = stamps.exposures()
    pending = {ex["key"]: ex for ex in exposures if not (CACHE/(ex["key"]+".npz")).exists()}
    missing = {}
    for key, kind, _, want in jobs():
        missing.setdefault(key, []).extend(RAW/f"{key}_{ext}_{kind}.fits" for ext in want.values())
    deadline = time.monotonic() + (1800 if "--wait" in sys.argv else 0)
    with ProcessPoolExecutor(5) as pool:
        futures = []
        while pending:
            for key in list(pending):
                if all(path.exists() for path in missing.get(key, [])):
                    futures.append(pool.submit(project, pending.pop(key), targets))
            if pending:
                if time.monotonic() > deadline:
                    raise RuntimeError(f"Incomplete downloads for {list(pending)}")
                time.sleep(5)
        for future in futures:
            print("projected", future.result(), flush=True)
        meta = [{k: v for k, v in ex.items() if k != "ccds"} for ex in exposures]
        results = {}
        for name, n, result in pool.map(combine, [(*task, meta) for task in work]):
            if result is not None:
                results.setdefault(name, {})[n] = result
    for name, d in results.items():
        ordered = [d[n] for n in sorted(d)]
        arrays = {k: np.stack([r[k] for r in ordered]) for k in ("psi", "phi", "mjd", "n_exp", "bands")}
        np.savez_compressed(ROOT/"stamps"/(name.replace(" ", "_")+".npz"), pix=stamps.PIX, **arrays)
        print(name, len(ordered), arrays["bands"])


if __name__ == "__main__":
    main()
