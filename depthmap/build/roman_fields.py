"""Outlines of two Roman searches from the public listing of images at MAST: roman_1054.csv and roman_1400.csv.

Usage, from the repository root: .venv/bin/python -B depthmap/build/roman_fields.py
Only the listing is read (where each detector image points), not the images. No login is needed.
"""
import csv, json, re, urllib.request
from collections import defaultdict
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np
from matplotlib.path import Path as Outline

HERE = Path(__file__).parent
SEARCH = "https://mast.stsci.edu/search/roman/api/v0.1/search"
ROW = .05           # degrees of Dec
CELL = .01          # degrees of RA


def images(program, detector):
    """F146 images of one detector: (start time, name, four corners)."""
    body = dict(limit=50000, offset=0, skip_count=True, select_cols=["fileSetName", "exposure_start_time", "s_region"],
                conditions=[{"program": program}, {"optical_element": "F146"}, {"detector": detector}, {"product_type": "l2"}])
    request = urllib.request.Request(SEARCH, json.dumps(body).encode(), {"Content-Type": "application/json"})
    with urllib.request.urlopen(request, timeout=90) as reply:
        found = json.load(reply)["results"]
    return [(x["exposure_start_time"], x["fileSetName"], np.array(re.findall(r"-?\d+\.\d+", x["s_region"]), float).reshape(4, 2)) for x in found]


def program(number):
    detectors = [f"WFI{i:02d}" for i in range(1, 19)]
    with ThreadPoolExecutor(4) as pool:
        return dict(zip(detectors, pool.map(lambda d: images(number, d), detectors)))


def bulge(listing):
    """Each detector in each of the six fields on 29-30 September 2026. The 35 exposures of a field agree within an arcsecond."""
    for detector, found in listing.items():
        fields = defaultdict(list)
        for start, _, corners in found:
            if start >= "2026-09-29":
                fields[tuple(np.round(corners.mean(0) / .1).astype(int))].append(corners)
        assert [len(v) for v in fields.values()] == [35] * 6, detector
        for corners in fields.values():
            yield [detector, *np.median(corners, 0).ravel().round(5)]


def three_passes(listing):
    """Outline of the sky seen in all three F146 passes of 23-27 December 2026: its RA range in every row of Dec."""
    seen = defaultdict(set)
    for found in listing.values():
        for start, name, corners in found:
            if start >= "2026-12-28":
                continue
            low, high = np.floor(corners.min(0) / [CELL, ROW]), np.floor(corners.max(0) / [CELL, ROW])
            cells = np.stack(np.meshgrid(np.arange(low[0], high[0] + 1), np.arange(low[1], high[1] + 1)), -1).reshape(-1, 2)
            for cell in cells[Outline(corners).contains_points((cells + .5) * [CELL, ROW])]:
                seen[tuple(cell)].add(name[8:11])
    rows = defaultdict(list)
    for (i, j), passes in seen.items():
        if len(passes) == 3:
            rows[j].append(i)
    area = sum(len(v) * CELL * ROW * np.cos(np.radians((j + .5) * ROW)) for j, v in rows.items())
    print(f"three passes: {area:.2f} deg2")
    west = [(min(rows[j]) * CELL, (j + .5) * ROW) for j in sorted(rows)]
    east = [((max(rows[j]) + 1) * CELL, (j + .5) * ROW) for j in sorted(rows, reverse=True)]
    return np.round(west + east, 3).tolist()


def write(name, header, rows):
    with (HERE / name).open("w", newline="") as stream:
        csv.writer(stream, lineterminator="\n").writerows([header, *rows])


if __name__ == "__main__":
    write("roman_1054.csv", ["detector", *(f"{k}{i}" for i in range(1, 5) for k in ("ra", "dec"))], sorted(bulge(program("1054"))))
    write("roman_1400.csv", ["ra", "dec"], three_passes(program("1400")))
