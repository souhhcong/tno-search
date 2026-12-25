"""Downloads what the patches leave out of the sky to be searched (west_cells.csv). It links and shows nothing.

    .venv/bin/python -B -m scripts.south.west size     # tiles and expected size, asks the archive nothing
    .venv/bin/python -B -m scripts.south.west fetch    # detections into data/south_dwarf/west/, the smallest tiles first

Tiles are about 1 deg on a side and never overlap each other, but some overlap a patch: drop repeated `measid`.
Finished files are kept, so a stopped download continues where it left off. CCD outlines are not fetched: coverage.layout
agrees with them to better than 98%.
"""
from __future__ import annotations

import argparse
import json
import math
import threading
from concurrent.futures import ThreadPoolExecutor

import numpy as np
import pandas as pd

from scripts.south import catalogue as C
from scripts.south import coverage as V

FOLDER = C.OUT / "west"
MOST_BYTES = 0.7e9          # approved on 25 December 2026, as sent by the archive
ROWS_PER_LOOK = 367         # detections per deg2 for each exposure over it: median of seven patches, which gave 247-675
GRID = 20                   # squares per side in which a tile is compared with the search area
Box = tuple[float, float, float, float]


def grid_box(column: int, row: int, wide: int = 1) -> Box:
    """Box of `wide` x `wide` tiles. Rows are 1 deg of declination; columns are 1 deg on the sky at Dec -40."""
    step = 1 / math.cos(math.radians(40))
    return 178 + column * step, 178 + (column + wide) * step, -52.0 + row, -52.0 + row + wide


def missing_tiles() -> dict[tuple[int, int], Box]:
    """Tiles holding sky to be searched that no downloaded patch covers, each cut down to the squares that do."""
    patches = [p for group in C.GROUPS.values() for p in group if (C.OUT / p.name / "tile00.parquet").is_file()]
    out = {}
    for column in range(72):
        for row in range(24):
            r0, r1, d0, d1 = grid_box(column, row)
            east, north = (x.ravel() for x in np.meshgrid(np.arange(GRID), np.arange(GRID)))
            ra, dec = r0 + (east + .5) / GRID * (r1 - r0), d0 + (north + .5) / GRID * (d1 - d0)
            need = V.searched(ra, dec) & ~np.any([p.holds(ra, dec) for p in patches], axis=0)
            if need.any():
                e, n = east[need], north[need]
                out[column, row] = (r0 + e.min() / GRID * (r1 - r0), r0 + (e.max() + 1) / GRID * (r1 - r0),
                                    d0 + n.min() / GRID * (d1 - d0), d0 + (n.max() + 1) / GRID * (d1 - d0))
    return out


def expected_bytes(tiles: dict[tuple[int, int], Box]) -> np.ndarray:
    e = C.west_exposures()
    looks = [(V.apart((b[0] + b[1]) / 2, (b[2] + b[3]) / 2, e.ra.values, e.dec.values) < 1).sum() for b in tiles.values()]
    return ROWS_PER_LOOK * np.array(looks) * area(tiles) * C.ROW_BYTES


def area(tiles: dict[tuple[int, int], Box]) -> np.ndarray:
    return np.array([(b[1] - b[0]) * math.cos(math.radians((b[2] + b[3]) / 2)) * (b[3] - b[2]) for b in tiles.values()])


class Budget:
    """Lets a query start only while everything fetched, plus one largest file for each query under way, stays below MOST_BYTES."""

    def __init__(self, spent: float = 0.0):
        self.spent, self.largest, self.lock = spent, 10e6, threading.Lock()

    def open(self) -> bool:
        return self.spent + C.STREAMS * self.largest < MOST_BYTES

    def add(self, size: float) -> None:
        with self.lock:
            self.spent, self.largest = self.spent + size, max(self.largest, size)


def fetch() -> None:
    FOLDER.mkdir(parents=True, exist_ok=True)
    tiles = missing_tiles()
    boxes = [list(tiles.items())[k] for k in np.argsort(expected_bytes(tiles))]
    paths = {place: FOLDER / f"tile_{place[0]:02d}_{place[1]:02d}.parquet" for place in tiles}
    size = lambda path: len(pd.read_parquet(path, columns=["measid"])) * C.ROW_BYTES
    budget = Budget(sum(size(path) for path in paths.values() if path.is_file()))

    def one(place: tuple[int, int], box: Box) -> str:
        path = paths[place]
        if path.is_file():
            return "kept"
        if not budget.open():
            return "over budget"
        try:
            note = C.keep(path, lambda: C.tile_detections(box))
        except Exception as error:
            print(f"{path.name} FAILED: {error}", flush=True)
            return "failed"
        budget.add(size(path))
        print(f"{note}, {budget.spent / 1e6:.0f} MB in all", flush=True)
        return "fetched"

    with ThreadPoolExecutor(C.STREAMS) as pool:
        ends = list(pool.map(one, *zip(*boxes)))
    print(json.dumps({k: ends.count(k) for k in sorted(set(ends))} | dict(files=len(tiles), megabytes=round(budget.spent / 1e6))))


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("step", choices=("size", "fetch"))
    if ap.parse_args().step == "fetch":
        return fetch()
    tiles = missing_tiles()
    print(f"{len(tiles)} tiles of {area(tiles).sum():.0f} deg2, about {expected_bytes(tiles).sum() / 1e6:.0f} MB")


if __name__ == "__main__":
    main()
