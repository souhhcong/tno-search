"""Downloads one-night detections of the sparse southern fields not searched yet. It links and shows nothing.

    .venv/bin/python -B -m scripts.south.sparse_south fetch      # tiles into data/south_dwarf/sparse_south_tiles/

sparse_south_tiles.csv lists non-overlapping 1 deg2 tiles south of Dec -20, outside the Dark Energy Survey and the searched
areas, with a median exposure under 180,000 sources and enough nights at V 22 for the linker to start (five, or six within
15 deg of the Galactic plane; docs/south-dwarf-plan.md, "The sparse southern fields"). Most nights come first.
Finished files are kept, so a stopped download continues where it left off.
"""
from __future__ import annotations

import json
import sys
from dataclasses import dataclass
from pathlib import Path

import pandas as pd

from scripts.south import catalogue as C
from scripts.south import east as E

FOLDER = C.OUT / "sparse_south_tiles"
TILES = Path(__file__).with_name("sparse_south_tiles.csv")
MOST_BYTES = 4.0e9          # as CSV over the network; about half of that on disk
STREAMS = 12                # one tile takes the server about a minute


@dataclass(frozen=True)
class Field:
    """A part of the tiles searched on its own."""
    sky: tuple[float, float, float, float]          # deg, RA and Dec from and to
    centres: tuple[tuple[float, float], ...]        # of its tangent planes


FIELDS = dict(ra80=Field((50.0, 135.0, -64.0, -20.0), ((67.0, -30.0), (77.0, -30.0), (87.0, -30.0), (98.0, -40.0), (99.0, -55.0), (128.0, -42.0))),
              west_fields=Field((135.0, 250.0, -64.0, -20.0),
                                ((147.0, -36.0), (153.0, -26.0), (167.0, -32.0), (179.0, -40.0), (192.0, -25.0), (212.0, -26.0), (231.0, -25.0))))


def tiles() -> pd.DataFrame:
    t = pd.read_csv(TILES)
    t["path"] = [FOLDER / f"tile_{a * 100:.0f}_{-b:.0f}.parquet" for a, b in zip(t.ra0, t.dec0)]
    return t


def tiles_of(field: str) -> pd.DataFrame:
    t, (r0, r1, d0, d1) = tiles(), FIELDS[field].sky
    return t[t.ra.between(r0, r1) & t.dec.between(d0, d1)]


def fetch() -> None:
    print(json.dumps(E.fetch_tiles(tiles(), MOST_BYTES, STREAMS)))


if __name__ == "__main__":
    dict(fetch=fetch)[sys.argv[1]]()
