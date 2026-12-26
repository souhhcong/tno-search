"""Which exposures and chips of an area to look for marks in. Lists files; downloads and links nothing.

    PYTHONPATH=scripts/common .venv/bin/python -B -m scripts.south.mark_jobs develop_a

Writes data/south_dwarf/marks/AREA/jobs.json for marks_modal.py and prints its size.
"""
from __future__ import annotations

import json
import sys

import numpy as np
import pandas as pd

from scripts.south import coverage as V
from scripts.south import detections as D
from scripts.south import pictures as P
from scripts.south.area import Area, plane_area
from scripts.south.catalogue import JOINED, OUT
from scripts.south.marks_modal import most_read
from scripts.south.run import AREAS

FOLDER = OUT / "marks"
FIRST_CHIPS = dict(S29=1, S25=4, S20=8, S14=13, S8=19, S1=25, N1=32, N8=39, N14=45, N20=51, N25=56, N29=60)


def chip_names() -> dict[int, str]:
    """Name of each chip number: DECam counts along its rows."""
    rows, out = sorted((number, name) for name, number in FIRST_CHIPS.items()), {}
    for (first, name), end in zip(rows, [r[0] for r in rows[1:]] + [63]):
        out |= {number: f"{name[0]}{int(name[1:]) + number - first}" for number in range(first, end)}
    return out


def layout_names() -> list[str]:
    """Names of the chips in the order of coverage.layout, which an area's chip table counts by."""
    numbers = pd.read_parquet(OUT / JOINED[0].name / "chips.parquet", columns=["ccdnum"]).ccdnum.unique()
    return [chip_names()[n] for n in sorted(numbers)]


def on_boxes(chips: pd.DataFrame, area: Area) -> np.ndarray:
    """Chips that reach into a box of the area."""
    ra, dec = (chips[[f"vertex_{x}{k}" for k in V.CORNERS]].values for x in ("ra", "dec"))
    found = np.zeros(len(chips), bool)
    for r0, r1, d0, d1 in area.boxes:
        found |= (ra.max(1) > r0) & (ra.min(1) < r1) & (dec.max(1) > d0) & (dec.min(1) < d1)
    return found


def jobs(area: Area) -> list[list]:
    """The area's exposures that the search uses, with the chips over the area."""
    chips = pd.read_parquet(OUT / area.name / "chips.parquet")
    used = set(V.exposures(area).exposure) - D.noisy(area)
    chips = chips[chips.exposure.isin(used) & on_boxes(chips, area)]
    files, names = pd.read_parquet(P.LIST).set_index("key"), layout_names()
    out, missing = {}, 0
    for exposure, places in chips.groupby("exposure").ccdnum:
        key = P.key_of(exposure)
        if key not in files.index:
            missing += 1
            continue
        f = files.loc[key]
        out[key] = [key, "marks", f.md5sum, int(f.filesize), sorted(names[k] for k in places), f.md5sum_mask, int(f.filesize_mask)]
    print(f"{area.name}: {len(out)} exposures, {sum(len(j[4]) for j in out.values())} chips; {missing} exposures have no public picture")
    return list(out.values())


def area_named(name: str) -> Area:
    return AREAS[name]() if name in AREAS else plane_area(name)


def main(name: str) -> None:
    listed = jobs(area_named(name))
    path = FOLDER / name / "jobs.json"
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(listed))
    print(f"{path}: at most {sum(map(most_read, listed)) / 1e9:.1f} GB to read, {sum(j[6] for j in listed) / 1e9:.1f} GB of it masks")


if __name__ == "__main__":
    main(sys.argv[1])
