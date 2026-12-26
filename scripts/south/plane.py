"""Downloads detections of bright one-night sources around the Milky Way. It links and shows nothing.

    .venv/bin/python -B -m scripts.south.plane fetch      # development tiles first, then the most promising ones

plane_tiles.csv lists the 300 most promising square degrees of RA 222-290, Dec -52 to -28 outside the searched west
(docs/south-dwarf-plan.md, "Around the Milky Way"). They never overlap. Finished files are kept.
"""
from __future__ import annotations

import json
import sys
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import pandas as pd

from scripts.south import catalogue as C

FOLDER = C.OUT / "plane"             # downloads only; the area made of them is "milky_way"
TILES = Path(__file__).with_name("plane_tiles.csv")
MOST_BYTES = 3.0e9
ROW_BYTES = 98
FAINTEST = 22.0             # V, of a detection used for linking
NOISY = 60.0                # detections per CCD above which an exposure is left out
CENTRES = (232.0, -35.0), (246.0, -35.0), (258.0, -36.0), (270.0, -34.0)      # of the tangent planes
MORE_CENTRES = (228.0, -47.0), (244.0, -49.0), (260.0, -46.0), (308.0, -35.0)     # with the second tiles
BRIGHT = "(o.gmag<22.5 or o.rmag<21.9 or o.imag<21.6 or o.zmag<21.5 or o.vrmag<22.0)"     # V 22.1 with TNO colours
MEASURED = "m.exposure,m.ccdnum,m.ra,m.dec,m.mag_auto,m.magerr_auto,m.fwhm,m.flags,m.class_star,m.asemi,m.bsemi,m.kron_radius"


def tiles() -> pd.DataFrame:
    t = pd.read_csv(TILES)
    t["path"] = [FOLDER / f"tile_{a:.0f}_{b:.0f}.parquet" for a, b in zip(t.ra0 * 100, -t.dec0)]
    return t


def exposures() -> pd.DataFrame:
    """Every exposure south of Dec -20, without those near E2."""
    e = pd.read_parquet(C.OUT / "south_exposures.parquet")
    return e.rename(columns=dict(fwhm_exposure="fwhm"))[["exposure", "ra", "dec", "mjd", "filter", "exptime", "fwhm", "depth95", "nmeas"]]


def detections(box: tuple[float, float, float, float]) -> pd.DataFrame:
    return C.query(f"select {MEASURED} from nsc_dr2.object o join nsc_dr2.meas m on m.objectid=o.id "
                   f"where {C.inside(box, 'o')} and {C.ONE_NIGHT} and {BRIGHT}")


def fetch() -> None:
    t = tiles().sort_values(["role", "expected"], ascending=[True, False])
    spent, start = [sum(p.stat().st_size for p in t.path if p.is_file()) * 2.5], time.monotonic()

    def one(tile) -> str:
        if tile.path.is_file():
            return "kept"
        if spent[0] > MOST_BYTES - C.STREAMS * 40e6:
            return "over budget"
        try:
            C.keep(tile.path, lambda: detections((tile.ra0, tile.ra1, tile.dec0, tile.dec1)))
        except Exception as error:
            print(f"{tile.path.name} FAILED: {str(error)[:150]}", flush=True)
            return "failed"
        rows = len(pd.read_parquet(tile.path, columns=["ccdnum"]))
        spent[0] += rows * ROW_BYTES
        print(f"{tile.path.name} {tile.role} {rows} rows, {spent[0] / 1e6:.0f} MB in all, {time.monotonic() - start:.0f} s", flush=True)
        return "fetched"

    with ThreadPoolExecutor(C.STREAMS) as pool:
        ends = list(pool.map(one, t.itertuples()))
    print(json.dumps({k: ends.count(k) for k in sorted(set(ends))}))


if __name__ == "__main__":
    dict(fetch=fetch)[sys.argv[1]]()
