"""JPL Horizons positions of known objects at the test exposures. Used for scoring only."""

import json
import os
import re
import sys
from pathlib import Path

import requests

ROOT = Path(os.environ.get("PLANE_ROOT", "data/plane_test"))
TARGET = sys.argv[1] if len(sys.argv) > 1 else "2026 ED138"


def horizons(name, mjds):
    r = requests.get("https://ssd.jpl.nasa.gov/api/horizons.api", timeout=120, params=dict(
        format="text", COMMAND=f"'{name};'" if name.isdigit() else f"'DES={name};'", OBJ_DATA="'NO'", MAKE_EPHEM="'YES'", EPHEM_TYPE="'OBSERVER'", CENTER="'W84'",
        TLIST=" ".join(f"'{m + 2400000.5:.6f}'" for m in mjds), QUANTITIES="'1,3,9,20,36'", ANG_FORMAT="'DEG'", CSV_FORMAT="'YES'", EXTRA_PREC="'YES'"))  # fmt: skip
    r.raise_for_status()
    body = re.search(r"\$\$SOE\n(.*?)\$\$EOE", r.text, re.S)
    if not body:
        raise RuntimeError(r.text[-600:])
    return [[c.strip() for c in line.split(",")] for line in body[1].strip().splitlines()]


if __name__ == "__main__":
    plan = json.loads((ROOT / "plan.json").read_text())
    rows = sorted((r[1]["mjd_obs"], r[0], r[1]["ifilter"][0]) for r in plan)
    eph = [e for i in range(0, len(rows), 30) for e in horizons(TARGET, [r[0] for r in rows[i : i + 30]])]  # longer queries are refused
    out = [dict(key=k, mjd=m, band=b, ra=float(e[3]), dec=float(e[4]), raw=e[5:]) for (m, k, b), e in zip(rows, eph, strict=True)]
    (ROOT / "truth.json").write_text(json.dumps(out, indent=1))
    print(len(out), "positions saved")
