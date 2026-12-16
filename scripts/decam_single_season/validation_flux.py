"""Diagnostic only: combine DES Y6 published fluxes on known tracks, without a pixel search."""
from pathlib import Path
import sys
import json

import h5py
import numpy as np
from astropy.table import Table
sys.path.insert(0, str(next(p for p in Path(__file__).resolve().parents if p.name == "scripts")))
import codepaths  # noqa: E402

codepaths.add()
from fast_stack import prepare
from validation_score import CUT, MIN_NIGHTS
from des_photometry import ROOT, DEST


def nightly(data):
    flux, err = data["FLUX_30AU"], data["FLUXERR_30AU"]
    good = ~data["CLIPPED"] & np.isfinite(flux) & np.isfinite(err) & (err > 0) & np.isfinite(data["TDB"])
    # Julian years from J2000, grouped at the same local-night boundary as the image pipeline.
    day = np.floor(51544.5 + data["TDB"][good]*365.25 - .625)
    days, index = np.unique(day, return_inverse=True)
    ivar = err[good]**-2
    p, f = prepare(np.bincount(index, flux[good]*ivar), np.bincount(index, ivar))
    return days, p, f


def score(p, f):
    return float(p.sum()/np.sqrt(f.sum())) if len(p) >= MIN_NIGHTS else None


def describe(rows, key):
    eligible = [r for r in rows if r[key] is not None]
    n = len(eligible)
    above = sum(r[key] > CUT for r in eligible)
    return dict(eligible=n, above=above, fraction=above/n if n else None)


def main():
    orbits = Table.read(ROOT/"des_orbits.fits")
    results = []
    for obj in orbits:
        name = str(obj["MPC"]).strip()
        file = DEST/(name.replace(" ", "").replace("/", "")+".hdf5")
        with h5py.File(file) as h:
            data = h["data"][:]
        if any(row.decode().strip() != name for row in data["MPC"]):
            raise ValueError(f"Unexpected designation in {file}")
        days, p, f = nightly(data)
        # Select by date only, never by measured flux. An empty window is not a miss.
        span = MIN_NIGHTS-1
        starts = np.flatnonzero(days[span:] - days[:-span] <= 60)
        i = int(starts[0]) if len(starts) else None
        results.append(dict(name=name, classification=str(obj["Class"]), mag_r=float(obj["m_r"]),
                            exposures=len(data), nights=len(days), all_nights=score(p, f),
                            first_five=score(p[:MIN_NIGHTS], f[:MIN_NIGHTS]),
                            five_in_60=None if i is None else score(p[i:i+MIN_NIGHTS], f[i:i+MIN_NIGHTS])))
    if len({r["name"] for r in results}) != len(results):
        raise ValueError("duplicate objects")
    tnos = [r for r in results if r["classification"] not in ("Centaur", "Oort cloud")]
    keys = ("first_five", "five_in_60", "all_nights")
    report = dict(catalog=len(results), exposures=sum(r["exposures"] for r in results),
                  tnos=len(tnos), threshold=CUT, **{key:describe(tnos, key) for key in keys})
    report["by_r"] = {}
    for lo, hi in [(0, 23), (23, 23.5), (23.5, 24), (24, 24.5), (24.5, 99)]:
        subset = [r for r in tnos if lo <= r["mag_r"] < hi]
        report["by_r"][f"{lo}-{hi}"] = {key:describe(subset, key) for key in keys}
    print(report)
    (ROOT/"photometry.json").write_text(json.dumps(dict(summary=report, rows=results), indent=2, allow_nan=False))


if __name__ == "__main__":
    main()
