"""Public survey coverage of Planet X2's band (|ecliptic latitude| < 15.5 deg): DECam exposure records 2012-2023
from the NOIRLab archive (2024-2025 come from data/common/decam_recent), no images.

    .venv/bin/python -B scripts/planet_x2/band_coverage.py fetch    # one request per month
"""
import json, sys, time
from datetime import date
from pathlib import Path
import pandas as pd
sys.path.insert(0, str(next(p for p in Path(__file__).resolve().parents if p.name == "scripts")))
import codepaths  # noqa: E402
codepaths.add()
from decam_recent import post, FIELDS

OUT = Path(__file__).resolve().parents[2] / "data" / "planet_x2" / "band_coverage"


def fetch():
    OUT.mkdir(parents=True, exist_ok=True)
    done = OUT / "decam_2012_2023.csv"
    rows = []
    for y in range(2012, 2024):
        for m in range(1, 13):
            end = date(y + (m == 12), m % 12 + 1, 1)
            lo, hi = f"{y}-{m:02d}-01", end.fromordinal(end.toordinal() - 1).isoformat()
            r = post({"outfields": FIELDS, "search": [["instrument", "decam"], ["proc_type", "instcal"], ["prod_type", "image"],
                                                       ["caldat", lo, hi], ["exposure", 30, 2000]]})
            part = r[1:]
            if len(part) >= 50000:
                raise SystemExit(f"{lo}: hit the row limit")
            rows += part
            print(f"{lo[:7]}: {len(part)}", flush=True)
    df = pd.DataFrame(rows).drop_duplicates("md5sum")
    df.to_csv(done, index=False)
    print(len(df), "records ->", done, flush=True)


if __name__ == "__main__":
    fetch()
