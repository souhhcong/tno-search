"""Fetch the independent-field W84 positions once per eligible object."""
from pathlib import Path
import sys

from astropy.table import Table
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
from known_horizons import fetch, compare
from known_score import MIN_NIGHTS
from validation_data import ROOT

if __name__ == "__main__":
    hits = Table.read(ROOT/"hits.ecsv")
    for name in sorted(set(hits["name"])):
        rows = hits[hits["name"] == name]
        day = np.floor(rows["mjd"]-.625)
        if len(set(day)) < MIN_NIGHTS:
            continue
        stem = name.replace(" ", "_")
        stamp = ROOT/"stamps"/(stem+".npz")
        if stamp.exists():
            with np.load(stamp) as z:
                mjd = z["mjd"]
        else:
            mjd = [np.mean(rows["mjd"][day==d]) for d in sorted(set(day))]
        path = ROOT/(stem+"_horizons.txt")
        if not path.exists():
            fetch(path, name, mjd)
        try:
            delta, error = compare(path, rows, mjd)
        except ValueError:
            fetch(path, name, mjd)
            delta, error = compare(path, rows, mjd)
        print(name, "max offset", np.linalg.norm(delta, axis=1).max(), "3sigma", error)
