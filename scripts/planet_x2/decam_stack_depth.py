"""Expected search depth of public DECam data across Planet X2's band, field by field.

    .venv/bin/python -B scripts/planet_x2/decam_stack_depth.py
        -> data/planet_x2/band_coverage/decam_stack_depth.json, decam_stack_depth.png, decam_stack_depth_points.csv

Depth model, calibrated on the 8 Evaluation 3 tiles (v17_tier1_v2, new-fake 50% depth = old - 0.1):
  per exposure, 5-sigma depth = the archive's listed `depth`, or (when missing, ~70%) the median listed depth of
  that filter scaled to the exposure time with 1.25 log10(t / 90 s); converted to V with the known-KBO
  colour offsets measured on HSC (object mag in band minus V: g +0.68, r +0.04, i -0.48, z -0.57, Y -0.67).
  A night's stack adds signal-to-noise in quadrature over that night's exposures. The measured detector depth
  on the 8 tiles equals the MEDIAN NIGHT's stack depth to within 0.01 +- 0.25 mag (tiles with 9-27 nights and
  1-5 seasons); this script prints that check again. The rule is calibrated only for fields with >= 9 nights;
  for thinner fields it is an extrapolation.
A field is the 3 deg^2 disc (radius 0.98 deg) around each grid point; chip gaps are ignored.
"""
import json
import re
import os
import sys

import numpy as np
import pandas as pd
from scipy.spatial import cKDTree
import matplotlib
from pathlib import Path
sys.path.insert(0, str(next(p for p in Path(__file__).resolve().parents if p.name == "scripts")))
import codepaths  # noqa: E402
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from astropy.coordinates import SkyCoord
import astropy.units as u

codepaths.add()
import band_map as B  # noqa: E402

OFF = dict(g=0.68, r=0.04, i=-0.48, z=-0.57, Y=-0.67,
           V=0.04)                # VR: not measured on HSC; assumed equal to r (VR spans g to i, centred on r)
RADIUS = 0.98                     # deg, a 3 deg^2 disc
EVAL_PLAN = B.ROOT / "scripts/decam_multi_season/plans/evaluation_3.json"
MEASURED = {"x1 t+01+01": 24.682, "x1 t+01+02": 24.445, "x2 t-03+01": 24.630, "x2 t-02+01": 24.667,
            "c3 t+03-03": 25.165, "s1 t+01+02": 24.755, "e1 t+01+02": 25.036, "e1 t+04+00": 25.237}
NEW_FAKES = -0.1                  # old fakes were 0.04-0.17 mag too deep (docs/fakes.md)


def stack(m):
    m = np.asarray(m, float)
    return 1.25 * np.log10(np.sum(10 ** (0.8 * m))) if len(m) else np.nan


def exposures(bands="grizY"):
    df = B.decam(bands)
    df["t"] = df.exposure.clip(1)
    have = df.depth.notna()
    med90 = {b: float((df.depth - 1.25 * np.log10(df.t / 90))[have & (df.band == b)].median()) for b in bands}
    df["m5"] = df.depth.where(have, df.band.map(med90) + 1.25 * np.log10(df.t / 90))
    df["m5V"] = df.m5 - df.band.map(OFF)
    df["night"] = df.caldat.astype(str).str[:10]
    df["season"] = (pd.to_datetime(df.night, errors="coerce") - pd.DateOffset(months=6)).dt.year
    df["k"] = df.key.str.extract(r"(c4d_\d{6}_\d{6})")[0]
    return df, med90


def depth_of(sub):
    if len(sub) == 0:
        return dict(nights=0, seasons=0, exposures=0, night_median=np.nan, night_best=np.nan, all_stack=np.nan, pair_epochs=0)
    pn = sub.groupby("night").m5V.apply(stack)
    cnt = sub.groupby("night").size()
    pair_nights = pd.to_datetime(cnt[cnt >= 2].index, errors="coerce").dropna().sort_values()
    ep, last = 0, None
    for d in pair_nights:                      # epochs: nights with a pair, >= 7 days apart
        if last is None or (d - last).days >= 7:
            ep, last = ep + 1, d
    return dict(nights=int(sub.night.nunique()), seasons=int(sub.season.nunique()), exposures=len(sub),
                night_median=float(pn.median()), night_best=float(pn.max()), all_stack=float(stack(sub.m5V)), pair_epochs=ep)


def calibrate(df):
    by = df.dropna(subset=["k"]).drop_duplicates("k").set_index("k")
    plan = json.loads(EVAL_PLAN.read_text())
    rows = []
    for t in plan["tiles"]:
        keys = set(re.findall(r"c4d_\d{6}_\d{6}", " ".join(os.listdir(B.ROOT / "data" / t["raw_2016"]))))
        for o in t["others"]:
            js = B.ROOT / "data" / o[1]
            if js.exists():
                keys |= set(re.findall(r"c4d_\d{6}_\d{6}", js.read_text()))
        sub = by.loc[sorted(k for k in keys if k in by.index)]
        name = f"{t['field']} {t['name']}"
        d = depth_of(sub)
        rows.append(dict(tile=name, exposures=len(sub), nights=d["nights"], seasons=d["seasons"], night_median=d["night_median"],
                         all_stack=d["all_stack"], measured=MEASURED[name] + NEW_FAKES))
    c = pd.DataFrame(rows)
    c["pred_minus_measured"] = c.night_median - c.measured
    return c


def x2_samples(n=400_000, seed=1):
    rng = np.random.default_rng(seed)
    a = rng.uniform(350, 500, n); e = 1 - 200 / a; M = rng.uniform(0, 2 * np.pi, n); E = M.copy()
    for _ in range(40):
        E = E - (E - e * np.sin(E) - M) / (1 - e * np.cos(E))
    r = a * (1 - e * np.cos(E)); D = 2 * 6371 * rng.uniform(1.2, 1.8, n); pv = rng.uniform(0.1, 0.5, n)
    return np.sort(5 * np.log10(1329 / (np.sqrt(pv) * D)) + 5 * np.log10(r * (r - 1)))


def main():
    df, med90 = exposures()
    cal = calibrate(df)
    print(cal.round(2).to_string())
    print("pred - measured: mean %.2f, sd %.2f" % (cal.pred_minus_measured.mean(), cal.pred_minus_measured.std()))

    edges, per = B.density()
    ra, dec, cell = B.grid(n=60_000)
    lon, lat = B.to_ecl(ra, dec)
    m = np.abs(lat) < B.BAND
    ra, dec, lon, lat = ra[m], dec[m], lon[m], lat[m]
    w = B.per_deg2(lat, edges, per) * cell / 100
    w = w / w.sum()
    ex = df[np.abs(B.to_ecl(df.ra_center.values, df.dec_center.values)[1]) < B.BAND + 2].reset_index(drop=True)
    tree = cKDTree(B.unit(ex.ra_center.values, ex.dec_center.values))
    chord = 2 * np.sin(np.radians(RADIUS) / 2)
    res = []
    for p, idx in zip(B.unit(ra, dec), tree.query_ball_point(B.unit(ra, dec), chord)):
        res.append(depth_of(ex.iloc[idx]))
    pts = pd.DataFrame(res)
    pts["ra"], pts["dec"], pts["lon"], pts["lat"], pts["w"] = ra, dec, lon, lat, w

    # earlier optical searches (scripts/planet_x2/x2_exclusion.py): Planet Nine swath +-12 deg, Dec > -30, not the southern plane
    b = SkyCoord(ra=ra * u.deg, dec=dec * u.deg).galactic.b.deg
    beta9 = np.degrees(np.arcsin(np.sin(np.radians(16)) * np.sin(np.radians(lon - 97))))
    pts["prior_V"] = np.where((np.abs(lat - beta9) < 12) & (dec > -30) & ~((np.abs(b) < 15) & (dec < 0)), 21.0, -99)

    V = x2_samples()
    cdf = lambda x: np.searchsorted(V, np.nan_to_num(x, nan=-99)) / len(V)
    out = dict(calibration=cal.round(3).to_dict("records"), med90_listed=med90, radius_deg=RADIUS, grid_points=len(pts),
               x2_V_percentiles=[round(float(v), 2) for v in np.percentile(V, [5, 25, 50, 75, 95])])
    for label, sel in [("any >= 3 nights", pts.nights >= 3), ("usable: >= 3 pair epochs", pts.pair_epochs >= 3),
                       ("calibrated regime: >= 9 nights", pts.nights >= 9)]:
        s = pts[sel]
        gross = float((s.w * cdf(s.night_median)).sum())
        net = float((s.w * np.clip(cdf(s.night_median) - cdf(s.prior_V), 0, None)).sum())
        out[label] = dict(area_deg2=float(sel.sum() * cell), x2_chance_in=float(s.w.sum()), depth_median=float(s.night_median.median()),
                          depth_p10_p90=[float(s.night_median.quantile(.1)), float(s.night_median.quantile(.9))],
                          nights_median=float(s.nights.median()), x2_found_share=gross, x2_new_share=net)
    # depth bins of the usable fields
    s = pts[pts.pair_epochs >= 3]
    bins = [-99, 22.5, 23.0, 23.5, 24.0, 24.5, 99]
    out["usable_by_depth"] = [dict(depth=f"{lo}-{hi}", area_deg2=float(((s.night_median >= lo) & (s.night_median < hi)).sum() * cell),
                                   x2_chance_in=float(s.w[(s.night_median >= lo) & (s.night_median < hi)].sum()))
                              for lo, hi in zip(bins[:-1], bins[1:])]
    B.OUT.mkdir(exist_ok=True)
    (B.OUT / "decam_stack_depth.json").write_text(json.dumps(out, indent=1))
    pts.to_csv(B.OUT / "decam_stack_depth_points.csv", index=False)
    print(json.dumps({k: v for k, v in out.items() if k not in ("calibration",)}, indent=1))

    fig, ax = plt.subplots(figsize=(15, 6.2))
    th = pts[(pts.nights >= 1) & (pts.pair_epochs < 3)]
    ax.scatter(th.lon, th.lat, s=3, c="0.82", label="DECam public, fewer than 3 epochs with same-night pairs")
    us = pts[pts.pair_epochs >= 3]
    sc = ax.scatter(us.lon, us.lat, s=4, c=us.night_median, cmap="viridis", vmin=22.5, vmax=25.0,
                    label="≥ 3 epochs with same-night pairs (colour: expected 50% depth, V)")
    cb = fig.colorbar(sc, ax=ax, pad=0.01); cb.set_label("expected search depth, V (median night's stack)")
    ax.set_xlim(360, 0); ax.set_ylim(-16.5, 16.5)
    ax.set_xlabel("ecliptic longitude (°)"); ax.set_ylabel("ecliptic latitude (°)")
    u3 = out["usable: >= 3 pair epochs"]
    ax.set_title(f"Expected search depth of public DECam data in Planet X2's band: usable {u3['area_deg2']:,.0f} deg², median V {u3['depth_median']:.2f}; "
                 f"Planet X2 findable {u3['x2_found_share'] * 100:.0f}%, new beyond earlier searches {u3['x2_new_share'] * 100:.0f}%", fontsize=10)
    ax.legend(loc="lower left", fontsize=8, markerscale=3)
    fig.text(0.01, 0.01, "Depth rule calibrated on 8 tiles with 9–27 nights (prediction − measured 0.01 ± 0.25 mag); thinner fields are an extrapolation. "
             "Listed depth used where present (30%), else the filter median scaled by exposure time.", fontsize=8)
    fig.tight_layout(rect=(0, 0.03, 1, 1))
    fig.savefig(B.OUT / "decam_stack_depth.png", dpi=110)


if __name__ == "__main__":
    main()
