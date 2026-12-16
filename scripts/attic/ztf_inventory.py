"""Inventory long single-night ZTF stares in a sky box (one row per exposure via a reference quadrant).

Usage: .venv/bin/python scripts/ztf_inventory.py --ra 70 117 --dec 5 40 --out data/ztf_inventory/anticenter
"""
import argparse, io, time
import numpy as np, pandas as pd, requests
from astropy.coordinates import SkyCoord, GeocentricTrueEcliptic
import astropy.units as u

BASE = "https://irsa.ipac.caltech.edu/ibe/search/ztf/products/sci"
COLS = "field,ccdid,qid,ra,dec,obsdate,obsjd,filtercode,maglimit,seeing,infobits"


def query(ra_lo, ra_hi, dec_lo, dec_hi, filt, ref_ccd, ref_q, session):
    where = (f"ra>{ra_lo}+AND+ra<{ra_hi}+AND+dec>{dec_lo}+AND+dec<{dec_hi}"
             f"+AND+ccdid={ref_ccd}+AND+qid={ref_q}+AND+filtercode=%27{filt}%27")
    url = f"{BASE}?WHERE={where}&COLUMNS={COLS}&ct=csv"
    for attempt in range(4):
        r = session.get(url, timeout=300)
        if r.status_code == 200:
            return pd.read_csv(io.StringIO(r.text))
        time.sleep(5 * (attempt + 1))
    raise RuntimeError(f"HTTP {r.status_code}")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ra", type=float, nargs=2, default=[70.0, 117.0])
    ap.add_argument("--dec", type=float, nargs=2, default=[5.0, 40.0])
    ap.add_argument("--filters", default="zr,zg")
    ap.add_argument("--ref", default="8:1", help="reference ccd:qid used as one row per exposure")
    ap.add_argument("--min-n", type=int, default=40)
    ap.add_argument("--min-span", type=float, default=3.0, help="hours")
    ap.add_argument("--out", default="data/ztf_inventory/anticenter")
    a = ap.parse_args()
    rc, rq = map(int, a.ref.split(":"))
    s = requests.Session()
    frames = []
    # Split RA into strips to keep each response small.
    edges = np.arange(a.ra[0], a.ra[1] + 0.01, 8.0)
    for f in a.filters.split(","):
        for lo, hi in zip(edges[:-1], np.append(edges[1:-1], a.ra[1])):
            t = time.time()
            df = query(lo, hi, a.dec[0], a.dec[1], f, rc, rq, s)
            print(f"{f} RA {lo:.0f}-{hi:.0f}: {len(df)} rows ({time.time()-t:.0f}s)", flush=True)
            frames.append(df)
    df = pd.concat(frames, ignore_index=True)
    df.to_csv(a.out + "_exposures.csv", index=False)
    df["night"] = (df["obsjd"] - 0.5).astype(int)  # local-night grouping (Palomar ~UTC-8)
    g = df.groupby(["field", "night", "filtercode"]).agg(
        n=("obsjd", "size"), jd0=("obsjd", "min"), jd1=("obsjd", "max"),
        lim=("maglimit", "median"), see=("seeing", "median"),
        ra=("ra", "median"), dec=("dec", "median"), date=("obsdate", "first"),
    ).reset_index()
    g["span_hr"] = (g["jd1"] - g["jd0"]) * 24.0
    c = SkyCoord(g["ra"].values * u.deg, g["dec"].values * u.deg)
    g["b"] = c.galactic.b.deg
    g["beta"] = c.transform_to(GeocentricTrueEcliptic()).lat.deg
    # Stacked depth proxy: single-frame limit + 1.25 log10(n)
    g["lim_stack"] = g["lim"] + 1.25 * np.log10(g["n"])
    g.to_csv(a.out + "_nights.csv", index=False)
    long = g[(g["n"] >= a.min_n) & (g["span_hr"] >= a.min_span)].sort_values("lim_stack", ascending=False)
    long.to_csv(a.out + "_long_stares.csv", index=False)
    print(f"\n{len(df)} exposures, {len(g)} field-nights; {len(long)} long stares (n>={a.min_n}, span>={a.min_span}h)")
    pd.set_option("display.width", 220)
    print(long[["field", "date", "filtercode", "n", "span_hr", "lim", "lim_stack", "see", "ra", "dec", "b", "beta"]]
          .head(40).round(2).to_string(index=False))


if __name__ == "__main__":
    main()
