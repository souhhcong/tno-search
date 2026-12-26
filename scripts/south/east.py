"""Downloads bright one-night detections of the sparse, non-DES far-southern East sky. It links and shows nothing.

    .venv/bin/python -B -m scripts.south.east fetch      # tiles into data/south_dwarf/east_tiles/ plus east/stars.parquet

east_tiles.csv lists non-overlapping ~1 deg2 tiles in RA 270-350, Dec -50 to -30 with |b| >= 10 deg, outside DES,
outside milky_way_both, > 15 deg from E2, median nmeas < 180,000, and >= 5 deep (V >= 22.0) linkable nights.
Finished files are kept, so a stopped download continues where it left off.
"""
from __future__ import annotations

import json
import shutil
import sys
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import pandas as pd
import pyarrow.parquet as pq

from scripts.south import catalogue as C
from scripts.south import plane as P

FOLDER = C.OUT / "east_tiles"        # downloads only; the joined area is "east"
TILES = Path(__file__).with_name("east_tiles.csv")
MOST_BYTES = 1.5e9                   # well inside the 2.2 GB approved East scope
ROW_BYTES = 98
FAINTEST = 99.0                      # full west depth (V < 22.7 from C.BRIGHT)
NOISY = 60.0                         # detections per CCD above which an exposure is left out
CENTRES = (284.0, -40.0), (296.0, -36.0), (312.0, -35.0), (328.0, -35.0), (344.0, -35.0)
BRIGHT = C.BRIGHT
LEAST_FREE = 20e9                    # bytes, the project's minimum (docs/data.md)
MEASURED = P.MEASURED


def tiles() -> pd.DataFrame:
    t = pd.read_csv(TILES)
    t["path"] = [FOLDER / f"tile_{a:.0f}_{b:.0f}.parquet" for a, b in zip(t.ra0 * 100, -t.dec0)]
    return t


def detections(box: tuple[float, float, float, float]) -> pd.DataFrame:
    return C.query(
        f"select {MEASURED} from nsc_dr2.object o join nsc_dr2.meas m on m.objectid=o.id "
        f"where {C.inside(box, 'o')} and {C.ONE_NIGHT} and {BRIGHT}"
    )


def fetch_tiles(t: pd.DataFrame, most_bytes: float, streams: int = C.STREAMS) -> dict:
    """Downloads the tiles in the order given, `streams` at once. Stops asking at the byte limit or when the disk is nearly full."""
    spent, start = [sum(pq.read_metadata(p).num_rows for p in t.path if p.is_file()) * ROW_BYTES], time.monotonic()

    def one(tile) -> str:
        if tile.path.is_file():
            return "kept"
        if spent[0] > most_bytes - streams * 40e6:
            return "over budget"
        if shutil.disk_usage(C.OUT).free < LEAST_FREE:
            return "disk nearly full"
        try:
            C.keep(tile.path, lambda: detections((tile.ra0, tile.ra1, tile.dec0, tile.dec1)))
        except Exception as error:
            print(f"{tile.path.name} FAILED: {str(error)[:150]}", flush=True)
            return "failed"
        rows = len(pd.read_parquet(tile.path, columns=["ccdnum"]))
        spent[0] += rows * ROW_BYTES
        print(f"{tile.path.name} {rows} rows, {spent[0] / 1e6:.0f} MB in all, {time.monotonic() - start:.0f} s", flush=True)
        return "fetched"

    with ThreadPoolExecutor(streams) as pool:
        ends = list(pool.map(one, t.itertuples()))
    return {k: ends.count(k) for k in sorted(set(ends))} | dict(files=len(t), est_mb=round(spent[0] / 1e6))


def fetch() -> None:
    ends = fetch_tiles(tiles().sort_values("n_exp", ascending=False), MOST_BYTES)
    print(C.keep(C.OUT / "east" / "stars.parquet", lambda: C.stars(C.Patch("east", 320.0, -35.0))), flush=True)
    print(json.dumps(ends))


if __name__ == "__main__":
    dict(fetch=fetch)[sys.argv[1]]()
