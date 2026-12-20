"""Inventory published DES Y6 forced photometry by object, exposure and season. Offline only."""

import argparse
import hashlib
import json
import math
from collections import Counter, defaultdict
from pathlib import Path

import h5py
from astropy.io import fits


def outside_seal(ra, dec):
    # Exclude a conservative circle around the entire E2 pointing, including dithers.
    a, d, d0 = map(math.radians, (ra - 9.5, dec, -43.998))
    return math.sin(d)*math.sin(d0) + math.cos(d)*math.cos(d0)*math.cos(a) < math.cos(math.radians(1.3))


def summarize(rows):
    seasons = defaultdict(list)
    seen = set()
    for row in rows:
        if row["exp"] in seen:
            raise ValueError(f"duplicate exposure {row['exp']}")
        seen.add(row["exp"])
        seasons[row["season"]].append(row)
    counts = {}
    for year, group in sorted(seasons.items()):
        counts[year] = dict(exposures=len(group), nights=len({r["night"] for r in group}),
                            usable=sum(r["snr"] is not None for r in group),
                            strong_nights=len({r["night"] for r in group if r["snr"] is not None and r["snr"] >= 5}))
    return dict(exposures=len(rows), seasons=len(counts),
                repeat_seasons=sum(v["exposures"] >= 2 for v in counts.values()),
                repeat_night_seasons=sum(v["nights"] >= 2 for v in counts.values()),
                strong_seasons=sum(v["strong_nights"] > 0 for v in counts.values()), by_season=counts)


def read_catalogue(root):
    orbit = root / "des_orbits.fits"
    if hashlib.sha256(orbit.read_bytes()).hexdigest() != "4f2153f8726485bb661cbf9027a840c69e11c6d87c925d386055b3fdff4ea6e8":
        raise ValueError("unexpected DES orbit release")
    index = {r["name"]: r["sha"] for r in json.loads((root / "des_fluxes.json").read_text())}
    objects = {}
    for c in fits.getdata(orbit, 1):
        name = c["MPC"].strip()
        filename = name.replace(" ", "").replace("/", "") + ".hdf5"
        path = root / "des_y6" / filename
        data = path.read_bytes()
        if hashlib.sha1(f"blob {len(data)}\0".encode() + data).hexdigest() != index[filename]:
            raise ValueError(f"checksum failed for {filename}")
        with h5py.File(path) as f:
            phot = f["data"][:]
        rows = []
        for p in phot:
            ra, dec = float(p["RA"]), float(p["DEC"])
            if not outside_seal(ra, dec):
                continue
            mjd = 51544.5 + 365.25 * float(p["TDB"]) - 68.2 / 86400
            flux, err = float(p["FLUX_30AU"]), float(p["FLUXERR_30AU"])
            valid = not p["CLIPPED"] and math.isfinite(flux) and math.isfinite(err) and err > 0
            rows.append(dict(exp=int(p["EXPNUM"]), band=p["BAND"].decode(), mjd=mjd, ra=ra, dec=dec,
                             night=math.floor(mjd - 0.625), season=2014 + math.floor((mjd - 56800) / 365.25),
                             clipped=bool(p["CLIPPED"]), snr=flux/err if valid else None))
        if name in objects:
            raise ValueError(f"duplicate object {name}")
        objects[name] = dict(classification=c["Class"].strip(), distance_au=float(c["d"]),
                             mag_r=float(c["m_r"]) if math.isfinite(c["m_r"]) else None,
                             **summarize(rows), rows=sorted(rows, key=lambda r: r["mjd"]))
    return objects


def report(objects):
    print("Objects", len(objects), "object-exposures", sum(o["exposures"] for o in objects.values()))
    for key in ("seasons", "repeat_seasons", "repeat_night_seasons", "strong_seasons"):
        counts = Counter(o[key] for o in objects.values())
        print(key, dict(sorted(counts.items())), "at least two", sum(n for i, n in counts.items() if i >= 2))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("catalogue", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    objects = read_catalogue(args.catalogue)
    payload = json.dumps(objects, allow_nan=False, indent=1)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with args.output.open("x") as f:
        f.write(payload)
    report(objects)


if __name__ == "__main__":
    main()
