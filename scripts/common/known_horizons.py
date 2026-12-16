"""Cross-check SkyBoT against cached DECam topocentric JPL Horizons predictions."""
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
from astropy.table import Table
from astropy.time import Time


def fetch(path, name, mjd):
    import requests

    times = " ".join(f"{t+2400000.5:.8f}" for t in mjd)
    params = dict(format="text", COMMAND=f"'DES={name};'", CENTER="'W84'",
                  TLIST=f"'{times}'", QUANTITIES="'1,36'", CSV_FORMAT="'YES'",
                  ANG_FORMAT="'DEG'", EXTRA_PREC="'YES'")
    response = requests.get("https://ssd.jpl.nasa.gov/api/horizons.api", params=params, timeout=20)
    response.raise_for_status()
    if "$$SOE" not in response.text or "$$EOE" not in response.text:
        raise ValueError(f"No ephemeris returned for {name}")
    path.write_text(response.text)


def compare(path, hits, mjd):
    """Return nightly east/north prediction differences and largest available 3σ."""
    text = path.read_text()
    lines = text.split("$$SOE")[1].split("$$EOE")[0].strip().splitlines()
    delta, errors = [], []
    for t, line in zip(mjd, lines, strict=True):
        fields = [v.strip() for v in line.split(",")]
        stamp = datetime.strptime(fields[0], "%Y-%b-%d %H:%M:%S.%f").replace(tzinfo=timezone.utc)
        if abs(Time(stamp).mjd-t)*86400 > 0.1:
            raise ValueError(f"Stale Horizons cache at {path}")
        ra, dec = map(float, fields[3:5])
        errors.extend(float(v) for v in fields[5:7] if v != "n.a.")
        night = hits[abs(hits["mjd"]-t) < 0.3]
        if not len(night):
            raise ValueError(f"No SkyBoT rows for {t}")
        dt = (t-night["mjd"])*24
        east = (ra-night["ra"])*3600*np.cos(np.deg2rad(dec)) - dt*night["dra"]
        north = (dec-night["dec"])*3600 - dt*night["ddec"]
        delta.append((np.mean(east), np.mean(north)))
    return np.asarray(delta), max(errors, default=None)


if __name__ == "__main__":
    root = Path("data/decam_single_season/known_bench")
    hits = Table.read(root/"hits.ecsv")
    for stamp in sorted((root/"stamps").glob("*.npz")):
        name = stamp.stem.replace("_", " ")
        with np.load(stamp) as z:
            mjd = z["mjd"]
        path = root/f"{stamp.stem}_horizons.txt"
        if not path.exists():
            fetch(path, name, mjd)
        delta, error = compare(path, hits[hits["name"] == name], mjd)
        print(name, "max separation (arcsec)", round(np.linalg.norm(delta, axis=1).max(), 3),
              "max reported 3 sigma", error)
