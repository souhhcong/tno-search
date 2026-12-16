"""JPL Horizons astrometric RA/Dec from Mauna Kea (568) at each HSC frame time of the chosen known objects.

python -B scripts/planet_x2/known_eph.py NAME [NAME ...] -> data/planet_x2/hsc/ssp/known/eph/{name}.csv
"""
import json, sys, time, urllib.parse, urllib.request
from pathlib import Path
import pandas as pd

HOME = Path(__file__).resolve().parents[2] / "data/planet_x2/hsc/ssp/known"


def horizons(cmd, jds):
    q = {"format": "json", "COMMAND": f"'{cmd}'", "OBJ_DATA": "NO", "MAKE_EPHEM": "YES", "EPHEM_TYPE": "OBSERVER",
         "CENTER": "'568'", "TLIST": "'" + " ".join(f"{j:.6f}" for j in jds) + "'", "TLIST_TYPE": "JD", "TIME_TYPE": "UT",
         "QUANTITIES": "'1,3,20'", "ANG_FORMAT": "DEG", "CSV_FORMAT": "YES", "EXTRA_PREC": "YES"}
    url = "https://ssd.jpl.nasa.gov/api/horizons.api?" + urllib.parse.urlencode(q)
    import subprocess   # curl, not urllib: Python's certificate store fails on ssd.jpl.nasa.gov here; curl verifies it
    txt = json.loads(subprocess.run(["curl", "-s", "-m", "300", url], capture_output=True, check=True).stdout)["result"]
    if "$$SOE" not in txt:
        raise RuntimeError(txt[-600:])
    rows = []
    for l in txt.split("$$SOE")[1].split("$$EOE")[0].strip().splitlines():
        p = [x.strip() for x in l.split(",")]
        rows.append(dict(ra=float(p[3]), dec=float(p[4]), dra=float(p[5]), ddec=float(p[6]), delta=float(p[7])))
    return rows


def main():
    of = pd.read_csv(HOME / "on_frames.csv")
    (HOME / "eph").mkdir(exist_ok=True)
    for name in sys.argv[1:]:
        g = of[of.name == name].sort_values("mjd").reset_index(drop=True)
        desig = name.split(")")[0].strip("(") if name.startswith("(") else name
        cmd = f"{desig};" if desig.isdigit() else f"DES={desig};"
        mjds = sorted(g.mjd.unique())
        eph = []
        for k in range(0, len(mjds), 60):
            eph += horizons(cmd, [m + 2400000.5 for m in mjds[k:k + 60]])
            time.sleep(1)
        e = pd.DataFrame(eph); e["mjd"] = mjds
        g = g.merge(e, on="mjd")
        g.to_csv(HOME / "eph" / f"{desig.replace(' ', '_')}.csv", index=False)
        print(name, len(g), "frames; rate (\"/h) median", round(float((g.dra ** 2 + g.ddec ** 2).pow(0.5).median()), 2), flush=True)


if __name__ == "__main__":
    main()
