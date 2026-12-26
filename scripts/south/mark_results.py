"""How many known asteroids do measured marks add to the catalogue, and how much junk?

    PYTHONPATH=scripts/common .venv/bin/python -B -m scripts.south.mark_results develop_a

Reads what marks_modal.py brought back for an area of mark_jobs.py. SkyBoT (IMCCE) says which known asteroids each exposure
shows; its answers are kept, and exposures it does not answer for are left out.
"""
from __future__ import annotations

import json
import sys
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np
import pandas as pd
import requests

from scripts.south import coverage as V
from scripts.south import kept_asteroids as A
from scripts.south.catalogue import JOINED, OUT
from scripts.south.detections import COLOUR
from scripts.south.mark_jobs import FOLDER, area_named

OLD_MASKS = "140801"        # night (yymmdd) before which masks have the old flags, marks.OLD_FLAG
TRIES = 6


def starlike(marks: pd.DataFrame) -> pd.Series:
    """Marks with the light of a point source. Limits chosen on 77 pictures before the pilot (docs/south-dwarf-plan.md)."""
    return (marks.snr > 6) & marks.wide.between(0.75, 1.3) & (marks.long < 1.5) & (marks.bad == 0) & (marks.moved < 2)


def brought_back(folder: Path) -> tuple[pd.DataFrame, pd.DataFrame]:
    """`chips` and marks of all exposures in a folder."""
    chips, sources = [], []
    for path in sorted(folder.glob("*_marks.npz")):
        with np.load(path) as f:
            chips.append(pd.DataFrame(f["chips"]).assign(key=path.name[:17]))
            sources.append(pd.DataFrame(f["sources"]).assign(key=path.name[:17]))
    marks = pd.concat(sources, ignore_index=True).query("not star")
    return pd.concat(chips, ignore_index=True), marks.assign(starlike=starlike(marks))


def known(exposure, folder: Path) -> pd.DataFrame | None:
    """Asteroids that SkyBoT places in an exposure, asked once."""
    path = folder / f"{exposure.key}.parquet"
    for attempt in range(TRIES):
        if path.is_file():
            return pd.read_parquet(path)
        try:
            found = A.asteroids(exposure)
            if len(found):
                found.to_parquet(path)
                continue
        except requests.RequestException:
            pass
        time.sleep(4)
    return None


def shown(found: pd.DataFrame, e, area) -> pd.DataFrame:
    """Those bright enough to be measured, on a chip and inside the area."""
    bright = (found.V + COLOUR[e.filter] < e.depth95 - A.BRIGHTER) & (found.V < A.FAINTEST)
    d = found[bright & area.holds(found.ra.values, found.dec.values)]
    n = len(d)
    return d[V.on_layout(V.layout(JOINED[0]), np.full(n, e.ra), np.full(n, e.dec), d.ra.values, d.dec.values)] if n else d


def score(area, folder: Path, marks: pd.DataFrame, keys: set[str]) -> pd.DataFrame:
    """One row per known asteroid and exposure: is it in the catalogue, and is it a starlike mark?"""
    e = V.exposures(area)
    e = e.assign(key=e.exposure.str[:17]).drop_duplicates("key")
    e = e[e.key.isin(keys)]
    (folder / "known").mkdir(exist_ok=True)
    with ThreadPoolExecutor(3) as pool:
        answers = list(pool.map(lambda x: known(x, folder / "known"), e.itertuples()))
    raw = pd.read_parquet(OUT / area.name / "tile00.parquet", columns=["exposure", "ra", "dec"])
    listed, good, rows = dict(list(raw.groupby(raw.exposure.str[:17]))), dict(list(marks[marks.starlike].groupby("key"))), []
    for x, found in zip(e.itertuples(), answers):
        if found is None:
            continue
        for a in shown(found, x, area).itertuples():
            rows.append((x.key, a.V, A.nearest(listed.get(x.key, raw[:0]), a) < A.SAME, A.nearest(good.get(x.key, marks[:0]), a) < A.SAME))
    print(f"SkyBoT answered for {sum(a is not None for a in answers)} of {len(e)} exposures")
    return pd.DataFrame(rows, columns=["key", "V", "catalogue", "marked"])


def main(name: str) -> None:
    folder = FOLDER / name
    chips, marks = brought_back(folder)
    asked = json.loads((folder / "jobs.json").read_text())
    print(f"{chips.key.nunique()} of {len(asked)} exposures, {len(chips)} chips, {(chips.marks > 0).mean():.0%} with marks")
    per = marks.groupby(["key", "chip"]).starlike.agg(["size", "sum"]).reset_index()
    found = score(area_named(name), folder, marks, set(chips.key))
    for title, part in (("new masks", lambda t: t.key.str[4:10] >= OLD_MASKS), ("old masks", lambda t: t.key.str[4:10] < OLD_MASKS)):
        p, a = per[part(per)], found[part(found)]
        print(f"{title}: {p['size'].median():.0f} marks per marked chip at the median, starlike {p['sum'].median():.0f} (mean {p['sum'].mean():.1f}); "
              f"{len(a)} asteroids: catalogue {a.catalogue.mean():.0%}, starlike mark {a.marked.mean():.0%}, either {(a.catalogue | a.marked).mean():.0%}")


if __name__ == "__main__":
    main(sys.argv[1])
