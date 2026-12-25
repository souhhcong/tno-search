"""Which known asteroids did the catalogue keep, and which do the archive's masks mark instead?

    PYTHONPATH=scripts/common .venv/bin/python -B -m scripts.south.kept_asteroids AREA EXPOSURES

Takes random exposures of an area of run.py. SkyBoT (IMCCE) says which known asteroids each shows; the masks come from
the NOIRLab archive, about 10 MB each. The pipeline masks what only one exposure of a field shows (code 7), and the
catalogue skips masked pixels (docs/south-dwarf-plan.md, "The catalogue leaves moving bodies out").
"""
from __future__ import annotations

import sys
from concurrent.futures import ThreadPoolExecutor

import cross_archive
import numpy as np
import pandas as pd
import requests
from archive_pool import ArchivePool
from astropy.coordinates import Angle
from astropy.io import fits

from scripts.south import coverage as V
from scripts.south import marks as K
from scripts.south import pictures as P
from scripts.south import run as R
from scripts.south.catalogue import JOINED
from scripts.south.detections import COLOUR

SKYBOT = "https://ssp.imcce.fr/webservices/skybot/api/conesearch.php"
FOLDER = P.FOLDER / "mask_check"
SAME = 5.0                  # arcsec, an asteroid's place and its source: it moves during the exposure
BRIGHTER = 0.5              # mag above the exposure's limit
FAINTEST = 20.8             # V, well inside the catalogue's cut
LONGEST = 200.0             # s, longer exposures smear asteroids
FEWEST = 3                  # asteroids that make an exposure worth a mask
MOST_BYTES = 0.95e9


def asteroids(e) -> pd.DataFrame:
    """Numbered asteroids in one exposure."""
    middle = e.mjd + 2400000.5 + e.exptime / 172800
    q = {"-ep": f"{middle:.6f}", "-ra": f"{e.ra:.5f}", "-dec": f"{e.dec:.5f}", "-rd": "1.1", "-mime": "text", "-output": "object",
         "-loc": "W84", "-filter": "2", "-objFilter": "100"}
    lines = [x.split("|") for x in requests.get(SKYBOT, params=q, timeout=120).text.splitlines() if x and x[0] != "#"]
    rows = [(e.exposure, Angle(x[2].strip(), unit="hourangle").deg, Angle(x[3].strip(), unit="deg").deg, float(x[5]))
            for x in lines if len(x) > 5 and x[0].strip().isdigit()]
    return pd.DataFrame(rows, columns=["exposure", "ra", "dec", "V"])


def expected(area, exposures: pd.DataFrame) -> pd.DataFrame:
    """Asteroids that the exposures should show inside the area, bright enough to be measured."""
    with ThreadPoolExecutor(3) as pool:
        seen = pd.concat(pool.map(asteroids, exposures.itertuples()), ignore_index=True)
    e = exposures.set_index("exposure")
    seen["filter"] = e["filter"].reindex(seen.exposure).values
    bright = seen.V + seen["filter"].map(COLOUR).astype(float) < e.depth95.reindex(seen.exposure).values - BRIGHTER
    seen = seen[bright & (seen.V < FAINTEST) & area.holds(seen.ra.values, seen.dec.values)]
    ccds = V.layout(JOINED[0])
    return pd.concat([g[V.on_layout(ccds, np.full(len(g), e.ra[k]), np.full(len(g), e.dec[k]), g.ra.values, g.dec.values)]
                      for k, g in seen.groupby("exposure")], ignore_index=True)


def nearest(raw: pd.DataFrame, a) -> float:
    return float((3600 * V.apart(raw.ra.values, raw.dec.values, a.ra, a.dec)).min()) if len(raw) else np.inf


def marked(found: pd.DataFrame) -> pd.Series:
    """Distance (arcsec) of each asteroid from the nearest mark of its chip; NaN without a mask."""
    raw = FOLDER / "raw"
    raw.mkdir(parents=True, exist_ok=True)
    files = pd.read_parquet(P.LIST).set_index("key")
    key = found.exposure.str.extract(r"(c4d_\d{6}_\d{6})")[0]
    keys = [k for k in key.unique() if k in files.index]
    with ArchivePool(per_host=8) as pool, ThreadPoolExecutor(8) as ex:
        heads = dict(zip(keys, ex.map(lambda k: P.headers(files.md5sum[k], raw / f"{k}_hdr.json", pool), keys)))
    chips = [P.chip_at(heads[k], a.ra, a.dec) if heads.get(k) else None for k, a in zip(key, found.itertuples())]
    wanted = {}
    for k, chip in zip(key, chips):
        if chip:
            wanted.setdefault(k, set()).add(chip)
    plan = [[k, None, dict(md5sum=files.md5sum_mask[k], filesize=int(files.filesize_mask[k])), [list(c) for c in sorted(v)]] for k, v in wanted.items()]
    cross_archive.ROOT, cross_archive.RAW = FOLDER, raw
    size = cross_archive.archive_bytes(cross_archive.modal_jobs(plan, raw))
    if size > MOST_BYTES:
        raise SystemExit(f"{size / 1e9:.2f} GB of masks; take fewer exposures")
    cross_archive.fetch(plan, total_bytes=size)
    out = []
    for k, chip, a in zip(key, chips, found.itertuples()):
        if not chip:
            out.append(np.nan)
            continue
        at = K.marks(K.read_mask(raw / f"{k}_{chip[1]}_dqm.fits"))[:, :2]
        place = P.header_cards(heads[k][chip[0]]).wcs_world2pix(a.ra, a.dec, 0)
        out.append(float(np.hypot(*(at - place).T).min()) * P.PIXEL if len(at) else np.inf)
    return pd.Series(out, found.index)


def main(name: str, count: int) -> None:
    area = R.AREAS[name]()
    e = V.exposures(area)
    some = e[e.exptime <= LONGEST].sample(count, random_state=2)
    found = expected(area, some)
    raw = pd.read_parquet(R.folder(area) / "tile00.parquet", columns=["exposure", "ra", "dec"], filters=[("exposure", "in", some.exposure.tolist())])
    by = dict(list(raw.groupby("exposure")))
    found["kept"] = [nearest(by.get(a.exposure, raw[:0]), a) < SAME for a in found.itertuples()]
    print(f"{len(found)} asteroids in {found.exposure.nunique()} exposures, {found.kept.mean():.0%} in the catalogue")
    found = found[found.groupby("exposure").ra.transform("size") >= FEWEST]
    off = marked(found)
    found, off = found[off.notna()], off[off.notna()]
    print(f"with masks: {len(found)} asteroids, {found.kept.mean():.0%} in the catalogue, {(off < SAME).mean():.0%} marked, {(found.kept | (off < SAME)).mean():.0%} either")


if __name__ == "__main__":
    main(sys.argv[1], int(sys.argv[2]))
