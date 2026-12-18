"""Rank the next DECam fields to search for Planet X2, from public exposure records only (no images are read).

    .venv/bin/python -B scripts/planet_x2/next_fields.py            -> data/planet_x2/band_coverage/next_fields.{csv,json,png}
    .venv/bin/python -B scripts/planet_x2/next_fields.py --check    re-derive decam_stack_depth_points.csv (grizY, n=60000)

Planet X2 is the planet of Lykawka, Bernardinelli & Horner (2026, arXiv:2611.39197). The band, its density and the
brightness model are our own (band_map.py, decam_stack_depth.py); the paper gives no sky position.

What changes from decam_stack_depth.py:
  - the wide VR filter is included (34k public exposures in the band, the filter of most deep distant-object
    programmes). Its colour offset to V is assumed equal to r's; it has not been measured.
  - a point counts only nights in seasons with >= 3 nights (seasons are split at gaps > 120 days), since the
    detector stacks within a season. Its depth is the calibrated rule, the median night's stack over those nights.
  - DES's own distant-object search (Bernardinelli et al. 2022; Belyakov et al. 2022) is removed as well as the
    Pan-STARRS1/ZTF swath: where DES (2012B-0001) has >= 7 nights, V < 23.76 (r 23.8) counts as already searched.
A field is a 3 deg^2 disc. Its value is the new findable chance on points in the calibrated regime (>= 9 such
nights, median >= 2 exposures a night); its cost is the GB of overlapping exposures. Fields are picked greedily by value per GB, away from the
galactic plane (|b| >= 15), holding >= 60% of the best field's value, overlapping earlier picks by <= 10%. Nothing here is a detection limit
measured on these fields: depth outside the calibration (thin or very deep nights) is an extrapolation.
"""
import argparse
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import sparse
from scipy.spatial import cKDTree
import matplotlib
sys.path.insert(0, str(next(p for p in Path(__file__).resolve().parents if p.name == "scripts")))
import codepaths  # noqa: E402
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
from astropy.coordinates import SkyCoord  # noqa: E402
import astropy.units as u  # noqa: E402

codepaths.add()
import band_map as B  # noqa: E402
import decam_stack_depth as DS  # noqa: E402

N_GRID = 240_000                  # 0.17 deg^2 per point
SEASON_GAP = 120                  # days
MIN_SEASON_NIGHTS = 3
MIN_NIGHTS = 9                    # calibrated regime of the depth rule: 9-27 nights ...
MIN_EXP_PER_NIGHT = 2             # ... of 3-4 exposures; one exposure a night is outside it
DES, DES_NIGHTS, DES_V = "2012B-0001", 7, 23.8 - DS.OFF["r"]
GB_PER_EXPOSURE = 62 * 5.5e-3     # img + dqm per CCD as stored here (data/common/field_runs), 62 CCDs
N_FIELDS = 300
MIN_B = 15                        # deg; the detector was tuned and calibrated only at |b| > 40
MIN_GAIN = 0.6                    # a field must hold >= 60% of the best field's new chance
MAX_OVERLAP = 0.1
NAMES = {"2012B-0001": "DES", "2014B-0404": "DECaLS", "2019A-0305": "DELVE", "2019A-0337": "DEEP"}
RUBIN_LINK0 = (293.11, -20.54)    # DECam images around it were examined (data/rubin/rubin_check/link0)


def load(bands):
    df, _ = DS.exposures(bands)
    df = df[np.abs(B.to_ecl(df.ra_center.values, df.dec_center.values)[1]) < B.BAND + 2].reset_index(drop=True)
    df["day"] = (pd.to_datetime(df.night, errors="coerce") - pd.Timestamp("2012-01-01")).dt.days
    return df[df.day.notna()].reset_index(drop=True)


def point_stats(ex, ra, dec, seasons=True):
    """Per grid point: the nights of exposures whose centre is within RADIUS, each night's stacked V depth, and the
    calibrated depth (median night). With seasons=False every night counts, as in decam_stack_depth.depth_of."""
    tree = cKDTree(B.unit(ra, dec))
    hits = tree.query_ball_point(B.unit(ex.ra_center.values, ex.dec_center.values), 2 * np.sin(np.radians(DS.RADIUS) / 2))
    n = np.fromiter((len(h) for h in hits), int, len(hits))
    e = np.repeat(np.arange(len(ex)), n)
    p = np.fromiter((i for h in hits for i in h), int, n.sum())
    g = pd.DataFrame(dict(p=p, day=ex.day.values[e].astype(int), f=10 ** (0.8 * ex.m5V.values[e]),
                          des=(ex.proposal.values[e] == DES)))
    pn = g.groupby(["p", "day"]).agg(f=("f", "sum"), n=("f", "size"), des=("des", "max")).reset_index()
    pn["m"] = 1.25 * np.log10(pn.f)
    cols = dict(nights_all=0, nights=0, seasons=0, best_season=0, exposures=0, depth=np.nan, depth_all=np.nan,
                night_best=np.nan, pair_epochs=0, des_nights=0, exp_per_night=np.nan)
    out = {k: np.full(len(ra), v, float) for k, v in cols.items()}
    pv, start = pn.p.values, np.r_[0, np.flatnonzero(np.diff(pn.p.values)) + 1]
    days, cnt, m, des = pn.day.values, pn.n.values, pn.m.values, pn.des.values
    for s, t in zip(start, np.r_[start[1:], len(pn)]):
        i, d, c = pv[s], days[s:t], cnt[s:t]
        sid = np.r_[0, np.cumsum(np.diff(d) > SEASON_GAP)]
        size = np.bincount(sid)
        use = size[sid] >= MIN_SEASON_NIGHTS if seasons else np.ones(len(d), bool)
        ep, last = 0, None
        for day in d[c >= 2]:                       # nights with a pair, >= 7 days apart (as depth_of)
            if last is None or day - last >= 7:
                ep, last = ep + 1, day
        out["nights_all"][i], out["nights"][i] = len(d), use.sum()
        out["seasons"][i], out["best_season"][i] = (size >= MIN_SEASON_NIGHTS).sum(), size.max()
        out["exposures"][i], out["pair_epochs"][i], out["des_nights"][i] = c[use].sum(), ep, des[s:t].sum()
        out["depth_all"][i], out["night_best"][i] = np.median(m[s:t]), m[s:t].max()
        if use.any():
            out["depth"][i], out["exp_per_night"][i] = np.median(m[s:t][use]), np.median(c[use])
    return pd.DataFrame(out)


def check():
    """The per-point nights, depth and pair epochs must equal decam_stack_depth_points.csv (same grid, grizY)."""
    ref = pd.read_csv(B.OUT / "decam_stack_depth_points.csv")
    ra, dec, _ = B.grid(n=60_000)
    m = np.abs(B.to_ecl(ra, dec)[1]) < B.BAND
    st = point_stats(load("grizY"), ra[m], dec[m], seasons=False)
    assert np.allclose(st.nights_all, ref.nights) and np.allclose(st.pair_epochs, ref.pair_epochs)
    d = (st.depth_all - ref.night_median).abs()
    print(f"points {len(st)}: nights and pair epochs equal; depth max |diff| {np.nanmax(d.values):.2e}")
    assert np.nanmax(d.values) < 1e-6 and (st.depth_all.isna() == ref.night_median.isna()).all()


def main():
    ex = load("grizYV")
    ra, dec, cell = B.grid(n=N_GRID)
    lon, lat = B.to_ecl(ra, dec)
    m = np.abs(lat) < B.BAND
    ra, dec, lon, lat = ra[m], dec[m], lon[m], lat[m]
    edges, per = B.density()
    w = B.per_deg2(lat, edges, per) * cell / 100
    w = w / w.sum()
    pts = point_stats(ex, ra, dec)
    pts_g = point_stats(ex[ex.band != "V"].reset_index(drop=True), ra, dec)   # the same without VR, for comparison
    pts["ra"], pts["dec"], pts["lon"], pts["lat"], pts["w"] = ra, dec, lon, lat, w
    pts["b"] = SkyCoord(ra=ra * u.deg, dec=dec * u.deg).galactic.b.deg
    beta9 = np.degrees(np.arcsin(np.sin(np.radians(16)) * np.sin(np.radians(lon - 97))))
    swath = (np.abs(lat - beta9) < 12) & (dec > -30) & ~((np.abs(pts.b) < 15) & (dec < 0))
    pts["prior_V"] = np.where(swath, 21.0, -99.0)
    pts.loc[pts.des_nights >= DES_NIGHTS, "prior_V"] = DES_V

    V = DS.x2_samples()
    F = lambda x: np.searchsorted(V, np.nan_to_num(np.asarray(x, float), nan=-99)) / len(V)
    ok = (pts.nights >= MIN_NIGHTS) & (pts.exp_per_night >= MIN_EXP_PER_NIGHT)
    pts["found"] = np.where(ok, w * F(pts.depth), 0)
    pts["new"] = np.where(ok, w * np.clip(F(pts.depth) - F(pts.prior_V), 0, None), 0)

    # fields: 3 deg^2 discs centred on band points. Value = new chance inside; cost = GB of the exposures (in seasons
    # of >= 3 nights) that overlap it, from each point's exposure count. Greedy on value per GB among fields at
    # |b| >= MIN_B that hold >= MIN_GAIN of the best field's value and overlap earlier picks by <= MAX_OVERLAP.
    chord = 2 * np.sin(np.radians(DS.RADIUS) / 2)
    tree = cKDTree(B.unit(ra, dec))
    nb = tree.query_ball_point(B.unit(ra, dec), chord)
    rows = np.repeat(np.arange(len(nb)), [len(x) for x in nb])
    A = sparse.csr_matrix((np.ones(len(rows)), (rows, np.concatenate(nb))), shape=(len(ra), len(ra)))
    pts["gb"] = pts.exposures * cell / (np.pi * DS.RADIUS ** 2) * GB_PER_EXPOSURE
    value, cost, size = A @ pts.new.values, A @ pts.gb.values, A @ np.ones(len(ra))
    allowed = (np.abs(pts.b.values) >= MIN_B) & (value >= MIN_GAIN * value.max())
    covered, fields = np.zeros(len(ra), bool), []
    for k in range(N_FIELDS):
        free = (A @ (~covered).astype(float)) >= (1 - MAX_OVERLAP) * size
        score = np.where(allowed & free, value / np.maximum(cost, 1e-9), -1)
        c = int(np.argmax(score))
        if score[c] < 0:
            break
        inside = np.array(nb[c])
        newpts = inside[~covered[inside]]
        f = pts.iloc[newpts]
        fields.append(dict(rank=k + 1, ra=ra[c], dec=dec[c], lon=lon[c], lat=lat[c], b=pts.b[c],
                           chance=f.w.sum(), found=f.found.sum(), new=f.new.sum(),
                           depth=np.nanmedian(pts.depth.values[inside]), depth_no_vr=np.nanmedian(pts_g.depth.values[inside]),
                           nights=np.median(pts.nights.values[inside]), seasons=np.median(pts.seasons.values[inside]),
                           best_season=np.median(pts.best_season.values[inside]), exp_per_night=np.nanmedian(pts.exp_per_night.values[inside]),
                           des_share=float((pts.des_nights.values[inside] >= DES_NIGHTS).mean())))
        covered[inside] = True
    fl = pd.DataFrame(fields)
    fl["new_cum"] = fl.new.cumsum()
    fl["name"] = [f"f{lo:03.0f}{la:+03.0f}" for lo, la in zip(fl.lon, fl.lat)]

    # per field: programmes and data volume (exposures overlapping the disc, in seasons with >= 3 nights)
    etree = cKDTree(B.unit(ex.ra_center.values, ex.dec_center.values))
    progs, gbs, nexp, vr = [], [], [], []
    for r in fl.itertuples():
        idx = etree.query_ball_point(B.unit([r.ra], [r.dec])[0], 2 * chord)
        s = ex.iloc[idx]
        dd = np.degrees(2 * np.arcsin(np.linalg.norm(B.unit(s.ra_center.values, s.dec_center.values) - B.unit([r.ra], [r.dec]), axis=1) / 2))
        x = np.clip(dd / (2 * DS.RADIUS), 0, 1)
        overlap = 2 / np.pi * (np.arccos(x) - x * np.sqrt(1 - x ** 2))       # shared area of two equal discs
        d = np.sort(s.day.unique())
        sid = np.r_[0, np.cumsum(np.diff(d) > SEASON_GAP)]
        good = set(d[np.bincount(sid)[sid] >= MIN_SEASON_NIGHTS])
        use = s.day.isin(good).values
        gbs.append(float((overlap * use).sum() * GB_PER_EXPOSURE))
        nexp.append(int(((overlap > 0.5) & use).sum()))
        vr.append(float((s.band[use] == "V").mean()) if use.any() else 0.0)
        top = s[use].proposal.value_counts().head(3)
        progs.append(", ".join(f"{NAMES.get(p, p)} {n}" for p, n in top.items()))
    fl["programmes"], fl["gb"], fl["exposures_half_overlap"], fl["vr_share"] = progs, gbs, nexp, vr
    fl["gb_cum"] = fl.gb.cumsum()
    rub = B.unit(*RUBIN_LINK0)
    fl["rubin_link0"] = [bool(np.linalg.norm(B.unit([r.ra], [r.dec])[0] - rub[0]) < chord) for r in fl.itertuples()]
    fl["new_per_100gb"] = fl.new / fl.gb * 100
    fl["deep_nights"] = fl.exp_per_night > 10
    B.OUT.mkdir(exist_ok=True)
    fl.round(6).to_csv(B.OUT / "next_fields.csv", index=False)

    ok_g = (pts_g.nights >= MIN_NIGHTS) & (pts_g.exp_per_night >= MIN_EXP_PER_NIGHT)
    summary = dict(
        grid_points=len(pts), cell_deg2=cell, vr_exposures=int((ex.band == "V").sum()), exposures=len(ex),
        calibrated_area_deg2=float(ok.sum() * cell), calibrated_area_deg2_no_vr=float(ok_g.sum() * cell),
        x2_chance_in_calibrated=float(pts.w[ok].sum()), x2_found=float(pts.found.sum()), x2_new=float(pts.new.sum()),
        x2_found_no_vr=float((w * np.where(ok_g, F(pts_g.depth), 0)).sum()),
        des_excluded_chance=float(pts.w[pts.des_nights >= DES_NIGHTS].sum()),
        x2_new_outside_plane=float(pts.new[np.abs(pts.b) >= MIN_B].sum()),
        gb_all_outside_plane=float(pts.gb[ok & (np.abs(pts.b) >= MIN_B)].sum()),
        fields=len(fl),
        top={str(k): dict(new=float(fl.new_cum.iloc[k - 1]), gb=float(fl.gb_cum.iloc[k - 1]))
             for k in (5, 10, 25, 50, 100, 200, 300) if k <= len(fl)},
        settings=dict(n_grid=N_GRID, season_gap_days=SEASON_GAP, min_season_nights=MIN_SEASON_NIGHTS, min_nights=MIN_NIGHTS, min_exp_per_night=MIN_EXP_PER_NIGHT,
                      des_nights=DES_NIGHTS, des_V=DES_V, vr_offset=DS.OFF["V"], gb_per_exposure=GB_PER_EXPOSURE,
                      min_abs_b=MIN_B, min_gain=MIN_GAIN, max_overlap=MAX_OVERLAP))
    (B.OUT / "next_fields.json").write_text(json.dumps(summary, indent=1))
    print(json.dumps(summary, indent=1))
    show = ["rank", "name", "ra", "dec", "lat", "b", "new", "new_cum", "gb", "gb_cum", "depth", "depth_no_vr", "nights",
            "seasons", "exp_per_night", "des_share", "rubin_link0", "programmes"]
    with pd.option_context("display.width", 250, "display.max_colwidth", 60):
        print(fl[show].head(40).round(4).to_string(index=False))

    fig, ax = plt.subplots(figsize=(15, 6.4))
    th = pts[(pts.nights_all >= 1) & ~ok]
    ax.scatter(th.lon, th.lat, s=1, c="0.85", label="DECam public, outside the calibrated regime (< 9 nights in seasons of ≥ 3, or < 2 exposures a night)")
    us = pts[ok]
    sc = ax.scatter(us.lon, us.lat, s=1.5, c=us.depth, cmap="viridis", vmin=22.5, vmax=25.5,
                    label="calibrated regime (colour: expected 50% depth, V)")
    cb = fig.colorbar(sc, ax=ax, pad=0.01)
    cb.set_label("expected search depth, V (median night's stack)")
    plane = pts[np.abs(pts.b) < MIN_B]
    ax.scatter(plane.lon, plane.lat, s=1, c="mistyrose", alpha=0.5, label=f"|b| < {MIN_B}°: no fields proposed")
    ax.scatter(fl.lon, fl.lat, s=40, facecolors="none", edgecolors="crimson", lw=1.1, label="proposed fields (3 deg²)")
    for r in fl.head(10).itertuples():
        ax.annotate(str(r.rank), (r.lon, r.lat), xytext=(0, 7), textcoords="offset points", ha="center", fontsize=8,
                    color="crimson", weight="bold")
    ax.set_xlim(360, 0)
    ax.set_ylim(-16.5, 16.5)
    ax.set_xlabel("ecliptic longitude (°)")
    ax.set_ylabel("ecliptic latitude (°)")
    ax.set_title(f"Next DECam fields for Planet X2 (our band model), best chance per GB first (top 10 numbered): the {len(fl)} fields "
                 f"hold {fl.new.sum() * 100:.1f}% of the new findable chance in {fl.gb.sum() / 1e3:.1f} TB", fontsize=10)
    leg = ax.legend(loc="lower left", fontsize=8)
    for h in leg.legend_handles[:3]:
        h.set_sizes([20])
    fig.text(0.01, 0.01, "Our calculation, not the paper's. Public records only; VR assumed r-like; DES own search and the "
             "Pan-STARRS1/ZTF swath removed. Depth outside 9–27 nights of DES-like cadence is extrapolated.", fontsize=8)
    fig.tight_layout(rect=(0, 0.03, 1, 1))
    fig.savefig(B.OUT / "next_fields.png", dpi=110)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--check", action="store_true")
    a = ap.parse_args()
    check() if a.check else main()
