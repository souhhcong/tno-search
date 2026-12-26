"""Detections of the NOIRLab Source Catalog DR2 for the far-southern search (docs/south-dwarf-plan.md).

    .venv/bin/python -B -m scripts.south.catalogue count sparse    # rows and size of the patches, nothing else kept
    .venv/bin/python -B -m scripts.south.catalogue fetch sparse    # detections, CCD outlines, exposures and a star sample

Only the patches of the pilot and of the tests in the plan are listed. Queries carry plain sky boxes and need no account. Finished tiles are kept, so a
stopped download continues where it left off. Output: data/south_dwarf/ (local only).

A detection is taken when its catalogue object was seen on one night only (deltamjd < 0.6 days) and is bright enough.
Do not select on ndet: a body at 45 AU moves 0.3 arcsec in 6 minutes, so one night can give one object many detections.
"""
from __future__ import annotations

import argparse
import io
import json
import math
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd
import requests

ROOT = Path(__file__).resolve().parents[2]
OUT = ROOT / "data" / "south_dwarf"
URL = "https://datalab.noirlab.edu/query/query"
ANONYMOUS = {"X-DL-AuthToken": "anonymous.0.0.anon_access"}  # the service's public login
STREAMS = 6                 # queries at once
TILE = 1.0                  # deg, about the side of one query
STAR_BOX = 0.2              # deg
ROW_BYTES = 170             # one detection as CSV
MOST_BYTES = 150e6          # one group of patches; each approval was for about 0.1 GB
ONE_NIGHT = "o.deltamjd<0.6"
BRIGHT = "(o.gmag<23.1 or o.rmag<22.5 or o.imag<22.2 or o.zmag<22.1 or o.vrmag<22.6)"  # V 22.7 with TNO colours
GOOD = "exptime>=30 and instrument='c4d' and filter in ('g','r','i','z','VR')"
WEST = 178.0, 272.0, -52.0, -28.0      # deg, with a margin around RA 180-270, Dec -50 to -30
MEASURED = "m.measid,m.objectid,m.exposure,m.ccdnum,m.mjd,m.ra,m.dec,m.raerr,m.decerr,m.mag_auto,m.magerr_auto,m.fwhm,m.class_star,m.flags,m.asemi,m.bsemi,m.kron_radius"


@dataclass(frozen=True)
class Patch:
    name: str
    ra: float
    dec: float
    size: float = 4.0       # deg on the sky
    faintest: float = 99.0  # V, of a detection used for linking
    noisy: float = 60.0     # one-night detections per CCD above which an exposure is left out: 11 of 2,117 in sparse patches
    marks = False           # only an Area can have them

    def box(self, pad: float = 0.0) -> tuple[float, float, float, float]:
        half = self.size / 2 + pad
        wide = half / math.cos(math.radians(self.dec))
        return self.ra - wide, self.ra + wide, self.dec - half, self.dec + half

    def holds(self, ra: np.ndarray, dec: np.ndarray) -> np.ndarray:
        r0, r1, d0, d1 = self.box()
        return (ra >= r0) & (ra < r1) & (dec >= d0) & (dec < d1)

    @property
    def goes_on(self) -> bool:
        """Whether simulated bodies that leave the patch are followed through the rest of the searched west."""
        return True

    @property
    def stars_from(self) -> "Patch":
        """The patch whose star table tells how often the catalogue misses a star."""
        return self

    def tiles(self) -> list[tuple[float, float, float, float]]:
        r0, r1, d0, d1 = self.box()
        n = max(1, round(self.size / TILE))
        dr, dd = (r1 - r0) / n, (d1 - d0) / n
        return [(r0 + i * dr, r0 + (i + 1) * dr, d0 + j * dd, d0 + (j + 1) * dd) for i in range(n) for j in range(n)]


PILOT = Patch("ordinary", 212.46, -38.0), Patch("crowded", 238.86, -36.0)
SPARSE = Patch("sparse_a", 189.61, -38.0), Patch("sparse_b", 182.0, -36.0), Patch("sparse_c", 195.05, -40.0)
BUSY = Patch("sparse_d", 203.53, -42.0),
FRESH = Patch("fresh_a", 184.78, -44.0), Patch("fresh_b", 219.08, -36.0)      # for the 200-day test, 66 MB, needs its own approval
JOINED = Patch("joined", 204.12, -34.0, 8.0),       # four neighbouring patches as one, for the five-night test; needs its own approval
GROUPS = dict(pilot=PILOT, sparse=SPARSE, busy=BUSY, fresh=FRESH, joined=JOINED)


def query(sql: str, tries: int = 3) -> pd.DataFrame:
    for attempt in range(tries):
        try:
            got = requests.get(URL, params=dict(sql=sql, ofmt="csv", **{"async": "False"}), headers=ANONYMOUS, timeout=280)
            if got.ok and not got.text.startswith("Error"):
                return pd.read_csv(io.StringIO(got.text))
            problem = got.text[:200]
        except requests.RequestException as error:
            problem = str(error)
        time.sleep(5 * (attempt + 1))
    raise RuntimeError(f"query failed: {problem}")


def inside(box, table: str) -> str:
    r0, r1, d0, d1 = box
    return f"{table}.ra>={r0:.6f} and {table}.ra<{r1:.6f} and {table}.dec>={d0:.6f} and {table}.dec<{d1:.6f}"


def tile_count(box) -> int:
    return int(query(f"select coalesce(sum(o.ndet),0) n from nsc_dr2.object o where {inside(box, 'o')} and {ONE_NIGHT} and {BRIGHT}").n[0])


def tile_detections(box) -> pd.DataFrame:
    return query(f"select {MEASURED} from nsc_dr2.object o join nsc_dr2.meas m on m.objectid=o.id "
                 f"where {inside(box, 'o')} and {ONE_NIGHT} and {BRIGHT}")


def counts(group: str) -> dict:
    """Detections of each patch, asked once."""
    path = OUT / f"counts_{group}.json"
    if not path.is_file():
        with ThreadPoolExecutor(STREAMS) as pool:
            jobs = {p.name: [pool.submit(tile_count, box) for box in p.tiles()] for p in GROUPS[group]}
            path.write_text(json.dumps({name: sum(j.result() for j in js) for name, js in jobs.items()}))
    return json.loads(path.read_text())


def keep(path: Path, sql_result) -> str:
    """Runs one query unless its file is already here."""
    start = time.monotonic()
    if not path.is_file():
        path.parent.mkdir(parents=True, exist_ok=True)
        part = path.with_suffix(".part")
        sql_result().to_parquet(part)
        part.rename(path)
    return f"{path.parent.name}/{path.name} {path.stat().st_size / 1e6:.2f} MB {time.monotonic() - start:.0f} s"


def exposures(patch: Patch) -> pd.DataFrame:
    around = patch.box(pad=1.3)     # an exposure reaches 1.1 deg from its centre
    return query(f"select exposure,ra,dec,mjd,filter,exptime,fwhm,depth95,depth10sig,zpterm,nmeas from nsc_dr2.exposure e "
                 f"where {inside(around, 'e')} and {GOOD}")


def west_exposures() -> pd.DataFrame:
    """Every exposure over the western area, about 2 MB, asked once. Simulated bodies meet them beyond their patch."""
    path = OUT / "west_exposures.parquet"
    keep(path, lambda: query(f"select exposure,ra,dec,mjd,filter,exptime,fwhm,depth95,nmeas from nsc_dr2.exposure e where {inside(WEST, 'e')} and {GOOD}"))
    return pd.read_parquet(path)


def chips(patch: Patch) -> pd.DataFrame:
    corners = ",".join(f"vertex_{x}{k}" for x in ("ra", "dec") for k in range(1, 5))
    return query(f"select exposure,ccdnum,ra,dec,mjd,filter,depth95,depth10sig,{corners} from nsc_dr2.chip h "
                 f"where {inside(patch.box(pad=0.3), 'h')} and {GOOD}")


def stars(patch: Patch, side: float = STAR_BOX) -> pd.DataFrame:
    """Every detection of the fixed sources in a small box at the patch's centre: how the catalogue treats real stars."""
    d = side / 2
    wide = d / math.cos(math.radians(patch.dec))
    box = patch.ra - wide, patch.ra + wide, patch.dec - d, patch.dec + d
    return query(f"select {MEASURED},o.ra as ora,o.dec as odec,o.ndet,o.deltamjd,o.gmag,o.rmag,o.imag,o.zmag,o.vrmag "
                 f"from nsc_dr2.object o join nsc_dr2.meas m on m.objectid=o.id "
                 f"where {inside(box, 'o')} and o.deltamjd>100 and o.ndet>=3")


def fetch(group: str) -> None:
    with ThreadPoolExecutor(STREAMS) as pool:
        jobs = []
        for p in GROUPS[group]:
            folder = OUT / p.name
            jobs += [pool.submit(keep, folder / "exposures.parquet", lambda p=p: exposures(p)),
                     pool.submit(keep, folder / "chips.parquet", lambda p=p: chips(p))]
            jobs.append(pool.submit(keep, folder / "stars.parquet", lambda p=p: stars(p)))
            jobs += [pool.submit(keep, folder / f"tile{k:02d}.parquet", lambda box=box: tile_detections(box))
                     for k, box in enumerate(p.tiles())]
        for j in as_completed(jobs):
            print(j.result(), flush=True)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("step", choices=("count", "fetch"))
    ap.add_argument("group", choices=tuple(GROUPS))
    a = ap.parse_args()
    rows = counts(a.group)
    size = sum(rows.values()) * ROW_BYTES
    print(rows, f"about {size / 1e6:.0f} MB")
    if a.step == "fetch":
        if size > MOST_BYTES:
            raise SystemExit(f"more than {MOST_BYTES / 1e6:.0f} MB: ask before downloading")
        fetch(a.group)


if __name__ == "__main__":
    main()
