"""Where did DECam image the sky in 2024-2025, and how much of it is public? Exposure records only, no images.

    .venv/bin/python -B scripts/common/decam_recent.py fetch     # one request per month to the NOIRLab archive
    .venv/bin/python -B scripts/common/decam_recent.py report

Answers whether a Rubin object can be looked for first in recent DECam images (docs/data.md, "Recent DECam
images first"). Keeps calibrated images (instcal) of at least 30 s in g, r, i or z. Coverage is counted
on an equal-area grid of points over the sky, taking each exposure as a disc of 3 deg2.
"""
from __future__ import annotations

import json
import sys
import time
import urllib.request
from datetime import date
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.spatial import cKDTree

API = "https://astroarchive.noirlab.edu/api"
OUT = Path(__file__).resolve().parents[2] / "data" / "common" / "decam_recent"
FIELDS = ["md5sum", "archive_filename", "proposal", "ifilter", "exposure", "dateobs_center", "caldat",
          "ra_center", "dec_center", "seeing", "depth", "release_date"]
FOV_RADIUS = np.degrees(np.sqrt(3.0 / np.pi * np.radians(1) ** 2))  # disc of 3 deg2, about 0.98 deg
TODAY = date(2026, 12, 15)


def post(payload: dict) -> list:
    req = urllib.request.Request(f"{API}/adv_search/find/?limit=50000", json.dumps(payload).encode(),
                                 {"Content-Type": "application/json"})
    for attempt in range(4):
        try:
            return json.load(urllib.request.urlopen(req, timeout=600))
        except Exception as ex:  # noqa: BLE001
            print("retry", ex, flush=True)
            time.sleep(15 * (attempt + 1))
    raise RuntimeError("archive query failed")


def months() -> list[tuple[str, str]]:
    out = []
    for y in (2024, 2025):
        for m in range(1, 13):
            end = date(y + (m == 12), m % 12 + 1, 1)
            out.append((f"{y}-{m:02d}-01", (end.fromordinal(end.toordinal() - 1)).isoformat()))
    return out


def fetch() -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    rows = []
    for lo, hi in months():
        r = post({"outfields": FIELDS,
                  "search": [["instrument", "decam"], ["proc_type", "instcal"], ["prod_type", "image"],
                             ["caldat", lo, hi], ["exposure", 30, 2000]]})
        meta, part = r[0], r[1:]
        if len(part) >= 50000:
            raise SystemExit(f"{lo}: hit the 50000 row limit; split the month")
        rows += part
        print(f"{lo[:7]}: {len(part)} records", flush=True)
    df = pd.DataFrame(rows).drop_duplicates("md5sum")
    df.to_csv(OUT / "exposures.csv", index=False)
    (OUT / "query.json").write_text(json.dumps(dict(fields=FIELDS, fetched=time.strftime("%Y-%m-%d %H:%M"),
                                                    rows=len(df)), indent=1))
    print(len(df), "records ->", OUT / "exposures.csv")


def unit(ra: np.ndarray, dec: np.ndarray) -> np.ndarray:
    a, d = np.radians(ra), np.radians(dec)
    return np.c_[np.cos(d) * np.cos(a), np.cos(d) * np.sin(a), np.sin(d)]


def grid(n: int = 400_000) -> tuple[np.ndarray, np.ndarray]:
    """Fibonacci lattice: n points, each standing for the same area (about 0.1 deg2)."""
    k = np.arange(n) + 0.5
    dec = np.degrees(np.arcsin(1 - 2 * k / n))
    ra = (np.degrees(np.pi * (1 + 5 ** 0.5) * k)) % 360
    return ra, dec


def report() -> dict:
    df = pd.read_csv(OUT / "exposures.csv")
    df = df[df.ra_center.notna() & df.dec_center.notna()].copy()
    df["band"] = df.ifilter.fillna("?").astype(str).str[0]
    df = df[df.band.isin(list("griz"))]
    # one row per exposure: keep the latest processing
    df["key"] = df.archive_filename.map(lambda s: Path(s).name.split("_ooi_")[0])
    df = df.sort_values("archive_filename").drop_duplicates("key", keep="last")
    df["public"] = pd.to_datetime(df.release_date.str[:10]) <= pd.Timestamp(TODAY)
    df["season"] = df.caldat.str[:4]
    ra, dec = grid()
    pts = unit(ra, dec)
    deg2 = 41252.96 / len(ra)
    tree = cKDTree(pts)
    chord = 2 * np.sin(np.radians(FOV_RADIUS) / 2)
    south = dec < 5.0  # roughly the sky Rubin's main survey covers (-70 < Dec < +5), with the far south
    wfd = (dec > -70.0) & (dec < 5.0)
    out = dict(exposures=int(len(df)), public=int(df.public.sum()),
               public_by_year={y: [int(g.public.sum()), int(len(g))] for y, g in df.groupby("season")},
               release_lag_days=float(np.median((pd.to_datetime(df.release_date.str[:10]) - pd.to_datetime(df.caldat)).dt.days)),
               grid_deg2=deg2, rubin_area_deg2=float(wfd.sum() * deg2))
    print(f"{len(df)} g/r/i/z exposures of 30 s or more in 2024-2025; public now: {df.public.sum()}")
    for y, (p, n) in out["public_by_year"].items():
        print(f"  {y}: {p} of {n} public")
    print(f"  median time from exposure to public release: {out['release_lag_days']:.0f} days")
    print(f"Rubin's main survey area here: {out['rubin_area_deg2']:.0f} deg2")
    cover = {}
    for label, sel in (("all", np.ones(len(df), bool)), ("public", df.public.values)):
        d = df[sel]
        nights = [set() for _ in range(len(ra))]
        exps = np.zeros(len(ra), int)
        for (ra0, dec0, night) in zip(d.ra_center.values, d.dec_center.values, d.caldat.values):
            for i in tree.query_ball_point(unit(np.array([ra0]), np.array([dec0]))[0], chord):
                exps[i] += 1
                nights[i].add(night)
        nn = np.array([len(s) for s in nights])
        row = {}
        for k in (1, 2, 3, 5):
            row[f">={k}_nights_deg2"] = float(((nn >= k) & wfd).sum() * deg2)
        row[">=4_exposures_deg2"] = float(((exps >= 4) & wfd).sum() * deg2)
        cover[label] = row
        print(f"  {label:6s}: area of Rubin's survey seen on >=1 night {row['>=1_nights_deg2']:7.0f} deg2, >=2 nights "
              f"{row['>=2_nights_deg2']:7.0f}, >=3 {row['>=3_nights_deg2']:7.0f}, >=5 {row['>=5_nights_deg2']:7.0f}; "
              f">=4 exposures {row['>=4_exposures_deg2']:7.0f}")
    out["coverage"] = cover
    depth = pd.to_numeric(df.depth, errors="coerce")
    out["depth_by_band"] = {b: (None if g.isna().all() else float(g.median())) for b, g in depth.groupby(df.band)}
    print("  median listed depth by band:", {b: (round(v, 2) if v else v) for b, v in out["depth_by_band"].items()})
    out["top_proposals"] = df.proposal.value_counts().head(12).to_dict()
    print("  most exposures by programme:", out["top_proposals"])
    (OUT / "report.json").write_text(json.dumps(out, indent=1))
    return out


if __name__ == "__main__":
    what = sys.argv[1] if len(sys.argv) > 1 else ""
    if what == "fetch":
        fetch()
    elif what == "report":
        report()
    else:
        raise SystemExit(__doc__)
