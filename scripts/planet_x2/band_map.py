"""Map of Planet X2's band (our model) with public survey coverage: HSC-SSP (measured, bright-mode usable), DECam
(public exposure records, NOIRLab), CFHT/OSSOS blocks, KiDS, SDSS Stripe 82, Pan-STARRS1/ZTF and Rubin footprints.

    .venv/bin/python -B scripts/planet_x2/band_map.py      -> data/planet_x2/band_coverage/band_map.png, band_coverage.json
DECam "usable" means the same test as HSC bright mode: >= 3 epochs (nights >= 7 days apart) that each have
>= 2 exposures on one night. Footprints other than HSC and DECam are approximate outlines from the survey papers.
"""
import json
import sys
from datetime import date
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.spatial import cKDTree
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.colors import LinearSegmentedColormap
from astropy.coordinates import SkyCoord, GeocentricTrueEcliptic
import astropy.units as u

ROOT = Path(__file__).resolve().parents[2]
OUT = ROOT / "data" / "planet_x2" / "band_coverage"
TODAY = pd.Timestamp(date(2026, 12, 16))
BAND = 15.5

# OSSOS blocks: Bannister et al. 2018 (arXiv:1805.11740), Table 1: centre RA, Dec (deg), area (deg2), m_limit
OSSOS = [("13AE", 213.870, -12.541, 21.0, 24.09), ("13AO", 239.506, -12.332, 21.0, 24.40), ("13BL", 13.233, 3.730, 20.0, 24.42),
         ("14BH", 23.810, 13.474, 21.0, 24.67), ("15AP", 202.592, -7.790, 21.654, 24.80), ("15AM", 233.672, -12.202, 21.654, 24.87),
         ("15BS", 7.535, 6.003, 10.827, 25.12), ("15BT", 8.785, 4.035, 10.827, 24.93), ("15BC", 46.576, 15.532, 4.331, 24.78),
         ("15BD", 48.243, 16.268, 8.662, 25.15), ("15BC", 50.538, 17.262, 8.662, 24.78)]
# KiDS (approximate, de Jong et al. / Kuijken et al. 2019 DR4): RA range, Dec range
KIDS = [(156, 225, -5, 4), (128.5, 141.5, -2, 3), (330, 412.5, -35.6, -26.6)]
STRIPE82 = [(300, 420, -1.26, 1.26)]


def density():
    tilt = np.radians(np.linspace(1, 15, 2801))
    edges = np.linspace(-15, 15, 61)
    cdf = np.array([np.mean(.5 + np.arcsin(np.clip(np.sin(b) / np.sin(tilt), -1, 1)) / np.pi) for b in np.radians(edges)])
    per = np.diff(cdf) / (2 * np.pi * np.diff(np.sin(np.radians(edges))) * (180 / np.pi) ** 2) * 100
    return edges, per


def per_deg2(beta, edges, per):
    k = np.clip(np.floor((beta - edges[0]) / (edges[1] - edges[0])).astype(int), 0, len(per) - 1)
    return np.where(np.abs(beta) < 15, per[k], 0.0)


def x2_bright_share(limits, n=400_000, seed=1):
    """Share of Planet X2's time when V is brighter than each limit: a ~ U(350, 500) AU, q = 200 AU, random time
    along the orbit, radius U(1.2, 1.8) Earth radii, albedo U(0.1, 0.5) (the brightness model of docs/hsc-deep-plan.md),
    seen near opposition."""
    rng = np.random.default_rng(seed)
    a = rng.uniform(350, 500, n); e = 1 - 200 / a
    M = rng.uniform(0, 2 * np.pi, n); E = M.copy()
    for _ in range(40):
        E = E - (E - e * np.sin(E) - M) / (1 - e * np.cos(E))
    r = a * (1 - e * np.cos(E))
    D = 2 * 6371 * rng.uniform(1.2, 1.8, n); pv = rng.uniform(0.1, 0.5, n)
    H = 5 * np.log10(1329 / (np.sqrt(pv) * D))
    V = H + 5 * np.log10(r * (r - 1))
    return {k: float(np.mean(V < lim)) for k, lim in limits.items()}, np.percentile(V, [5, 25, 50, 75, 95])


def unit(ra, dec):
    a, d = np.radians(ra), np.radians(dec)
    return np.c_[np.cos(d) * np.cos(a), np.cos(d) * np.sin(a), np.sin(d)]


def to_ecl(ra, dec):
    c = SkyCoord(np.asarray(ra) % 360 * u.deg, np.asarray(dec) * u.deg).transform_to(GeocentricTrueEcliptic())
    return c.lon.deg, c.lat.deg


def grid(n=400_000):
    k = np.arange(n) + 0.5
    dec = np.degrees(np.arcsin(1 - 2 * k / n))
    ra = (np.degrees(np.pi * (1 + 5 ** 0.5) * k)) % 360
    return ra, dec, 41252.96 / n


def decam(bands="grizY"):
    parts = [pd.read_csv(OUT / "decam_2012_2023.csv"), pd.read_csv(ROOT / "data/common/decam_recent/exposures.csv")]
    df = pd.concat([p[[c for c in p.columns if not c.startswith("file:")]] for p in parts], ignore_index=True)
    df = df[df.ra_center.notna() & df.dec_center.notna()].copy()
    df["band"] = df.ifilter.fillna("?").astype(str).str[0]
    df = df[df.band.isin(list(bands))]          # "V" is the wide VR filter
    df["key"] = df.archive_filename.map(lambda s: Path(s).name.split("_ooi_")[0])
    df = df.sort_values("archive_filename").drop_duplicates("key", keep="last")
    df = df[pd.to_datetime(df.release_date.str[:10], errors="coerce") <= TODAY]
    return df


def boxes_ecl(boxes, n=200):
    """Outline of RA/Dec boxes as ecliptic (lon, lat) line pieces, split where longitude wraps."""
    out = []
    for r0, r1, d0, d1 in boxes:
        ra = np.r_[np.linspace(r0, r1, n), np.full(n, r1), np.linspace(r1, r0, n), np.full(n, r0)]
        de = np.r_[np.full(n, d0), np.linspace(d0, d1, n), np.full(n, d1), np.linspace(d1, d0, n)]
        lo, la = to_ecl(ra, de)
        cut = np.flatnonzero(np.abs(np.diff(lo)) > 180) + 1
        out += [(a, b) for a, b in zip(np.split(lo, cut), np.split(la, cut))]
    return out


def main():
    edges, per = density()
    ra, dec, cell = grid()
    lon, lat = to_ecl(ra, dec)
    inb = np.abs(lat) < BAND
    ra, dec, lon, lat = ra[inb], dec[inb], lon[inb], lat[inb]
    w = per_deg2(lat, edges, per) * cell / 100        # chance per grid point (fraction)
    pts = unit(ra, dec)
    tree = cKDTree(pts)
    res = {}

    # ---- DECam, public, per grid point: nights with >= 2 exposures, epochs, median depth
    df = decam()
    chord = 2 * np.sin(np.radians(0.98) / 2)
    df = df[(np.abs(to_ecl(df.ra_center.values, df.dec_center.values)[1]) < BAND + 1.5)]
    hits = tree.query_ball_point(unit(df.ra_center.values, df.dec_center.values), chord)
    pi = np.concatenate([np.asarray(h, int) for h in hits])
    ei = np.repeat(np.arange(len(df)), [len(h) for h in hits])
    night = pd.to_datetime(df.caldat.values).values.astype("datetime64[D]").astype(int)[ei]
    depth = pd.to_numeric(df.depth, errors="coerce").values[ei]
    t = pd.DataFrame(dict(p=pi, night=night, depth=depth))
    cnt = t.groupby(["p", "night"]).size().rename("n").reset_index()
    pair = cnt[cnt.n >= 2]

    def epochs(nights):
        n = np.sort(nights)
        return 1 + int(np.sum(np.diff(n) >= 7)) if len(n) else 0
    ep_pair = pair.groupby("p").night.apply(lambda s: epochs(s.values))
    ep_any = cnt.groupby("p").night.apply(lambda s: epochs(s.values))
    dmed = t.groupby("p").depth.median()
    dec_ep = np.zeros(len(ra), int); dec_ep[ep_any.index] = ep_any.values
    dec_use = np.zeros(len(ra), bool); dec_use[ep_pair.index[ep_pair.values >= 3]] = True
    dec_depth = np.full(len(ra), np.nan); dec_depth[dmed.index] = dmed.values
    res["DECam (public)"] = dict(area_any=float((dec_ep > 0).sum() * cell), area_usable=float(dec_use.sum() * cell),
                                 chance_usable=float(w[dec_use].sum()), depth_median=float(np.nanmedian(dec_depth[dec_use])),
                                 exposures=int(len(df)))

    # ---- HSC-SSP: cells usable for bright mode (measured area3p)
    P = json.load(open(ROOT / "data/planet_x2/hsc/ssp/bright/plan_pairs.json"))["cells"]
    hra = np.array([c["ra"] for c in P]); hdec = np.array([c["dec"] for c in P]); a3 = np.array([c["area3p"] for c in P])
    hlon, hlat = to_ecl(hra, hdec)
    res["HSC-SSP"] = dict(area_usable=float(a3.sum()), chance_usable=float(sum(c["chance_p"] for c in P)), depth_median=25.3)

    # ---- footprints as masks on the grid
    def inbox(boxes):
        m = np.zeros(len(ra), bool)
        for r0, r1, d0, d1 in boxes:
            rr = np.where(ra < r0, ra + 360, ra)
            m |= (rr >= r0) & (rr <= r1) & (dec >= d0) & (dec <= d1)
        return m
    ossos = np.zeros(len(ra), bool)
    for _, r0, d0, area, _ in OSSOS:
        h = np.sqrt(area) / 2
        ossos |= (np.abs(((ra - r0 + 180) % 360 - 180) * np.cos(np.radians(d0))) < h) & (np.abs(dec - d0) < h)
    masks = {"CFHT OSSOS": (ossos, 24.6), "KiDS": (inbox(KIDS), 24.9), "SDSS Stripe 82": (inbox(STRIPE82), 22.2),
             "Pan-STARRS1 3pi": (dec > -30, 22.0), "ZTF": (dec > -30, 20.5),
             "Rubin LSST (not public)": ((dec < 3) & (dec > -65) | ((np.abs(lat) < 10) & (dec >= 3)), 24.5)}
    for k, (m, d) in masks.items():
        res[k] = dict(area_any=float(m.sum() * cell), chance_any=float(w[m].sum()), depth_single=d)
    res["band_total_chance"] = float(w.sum())
    lims = {"HSC-SSP": 25.3, "DECam (public)": res["DECam (public)"]["depth_median"], "CFHT OSSOS": 24.6, "KiDS": 24.9,
            "SDSS Stripe 82": 22.2, "Pan-STARRS1 3pi": 21.5, "ZTF": 20.5, "Rubin LSST (not public)": 24.5}
    share, vq = x2_bright_share(lims)
    res["x2_V_percentiles_5_25_50_75_95"] = [round(float(v), 2) for v in vq]
    for k, f in share.items():
        res[k]["bright_enough_share"] = f
    OUT.mkdir(exist_ok=True)
    (OUT / "band_coverage.json").write_text(json.dumps(res, indent=1))

    # ---- figure
    fig = plt.figure(figsize=(15, 10.5), facecolor="white")
    ax = fig.add_axes([0.05, 0.46, 0.83, 0.48])
    cm = LinearSegmentedColormap.from_list("x2", ["#ffffff", "#fbe8cc", "#f1b77c", "#d9853f"])
    L = np.linspace(0, 360, 721)
    ax.pcolormesh(L, edges, np.tile(per[:, None], (1, len(L) - 1)), cmap=cm, vmin=0, vmax=per.max(), shading="flat", zorder=0)
    # Rubin region and PS1/ZTF limit as lines
    for nm, m, col in (("Rubin LSST footprint (approx., not public yet)", masks["Rubin LSST (not public)"][0], "#999"),):
        ax.scatter(lon[m][::40], lat[m][::40], s=0.6, color=col, alpha=0.35, zorder=1, label=nm)
    bl = boxes_ecl([(0, 360, -30.0, -30.0)])
    for i, (a, b) in enumerate(bl):
        ax.plot(a, b, color="#7a4", lw=1.2, ls="--", zorder=2, label="Pan-STARRS1 / ZTF southern limit (Dec −30°; shallow, V < 21.5)" if i == 0 else None)
    ax.scatter(lon[dec_ep > 0][::3], lat[dec_ep > 0][::3], s=0.8, color="#b9c4d6", zorder=2, label="DECam public, any exposure")
    ax.scatter(lon[dec_use], lat[dec_use], s=0.9, color="#4a5f86", zorder=3,
               label="DECam public, ≥ 3 epochs with same-night pairs (median ≈ 23.1 per exposure)")
    ok = a3 > 0
    ax.scatter(hlon[ok], hlat[ok], marker="s", s=10, c=a3[ok], cmap="Blues", vmin=-0.2, vmax=1, edgecolor="#123", linewidths=0.3,
               zorder=4, label="HSC-SSP usable for bright mode (≈ 25.3 per exposure)")
    for i, (a, b) in enumerate(boxes_ecl(KIDS)):
        ax.plot(a, b, color="#8b3fa8", lw=1.3, zorder=5, label="KiDS (VST; mostly one epoch per band)" if i == 0 else None)
    for i, (a, b) in enumerate(boxes_ecl(STRIPE82)):
        ax.plot(a, b, color="#c03", lw=1.0, zorder=5, label="SDSS Stripe 82 (≈ 22.2, ~80 epochs)" if i == 0 else None)
    for i, (nm, r0, d0, area, ml) in enumerate(OSSOS):
        h = np.sqrt(area) / 2 / np.cos(np.radians(d0))
        for a, b in boxes_ecl([(r0 - h, r0 + h, d0 - np.sqrt(area) / 2, d0 + np.sqrt(area) / 2)]):
            ax.plot(a, b, color="#0a7", lw=1.6, zorder=6, label="CFHT OSSOS blocks (≈ 24.4–25.2, built for moving objects)" if i == 0 else None)
    ax.set_xlim(360, 0); ax.set_ylim(-17, 17); ax.axhline(0, color="#d9853f", lw=0.5, ls=":")
    ax.set_xlabel("ecliptic longitude (°)"); ax.set_ylabel("ecliptic latitude (°)")
    ax.set_title("Planet X2's band (orange, our model from Lykawka, Bernardinelli & Horner 2026) and public survey data in it", fontsize=11)
    leg = ax.legend(loc="upper center", bbox_to_anchor=(0.5, -0.08), ncol=3, fontsize=8, markerscale=6, frameon=False)
    cax = fig.add_axes([0.90, 0.46, 0.012, 0.48])
    cb = fig.colorbar(plt.cm.ScalarMappable(cmap=cm, norm=plt.Normalize(0, per.max())), cax=cax)
    cb.set_label("chance Planet X2 is in a deg² (%)", fontsize=8)

    ax2 = fig.add_axes([0.05, 0.05, 0.9, 0.25]); ax2.axis("off")
    R = lambda k: res[k]
    rows = [("HSC-SSP (bright mode, usable)", R("HSC-SSP")["area_usable"], R("HSC-SSP")["chance_usable"], "≈ 25.3", R("HSC-SSP")["bright_enough_share"], "measured; 3 epochs with same-night pairs"),
            ("DECam public (same rule)", R("DECam (public)")["area_usable"], R("DECam (public)")["chance_usable"],
             f"≈ {R('DECam (public)')['depth_median']:.1f}", R("DECam (public)")["bright_enough_share"], f"{R('DECam (public)')['exposures']:,} exposures in or near the band; stacking goes deeper"),
            ("CFHT OSSOS", R("CFHT OSSOS")["area_any"], R("CFHT OSSOS")["chance_any"], "24.1–25.2", R("CFHT OSSOS")["bright_enough_share"], "8 blocks, cadence designed for TNOs"),
            ("KiDS", R("KiDS")["area_any"], R("KiDS")["chance_any"], "≈ 24.9", R("KiDS")["bright_enough_share"], "outline approx.; too few epochs to link"),
            ("SDSS Stripe 82", R("SDSS Stripe 82")["area_any"], R("SDSS Stripe 82")["chance_any"], "≈ 22.2", R("SDSS Stripe 82")["bright_enough_share"], "shallow"),
            ("Pan-STARRS1 3π", R("Pan-STARRS1 3pi")["area_any"], R("Pan-STARRS1 3pi")["chance_any"], "21.5 (search)", R("Pan-STARRS1 3pi")["bright_enough_share"], "already searched for Planet Nine to V 21.5"),
            ("ZTF", R("ZTF")["area_any"], R("ZTF")["chance_any"], "≈ 20.5", R("ZTF")["bright_enough_share"], "already searched for Planet Nine"),
            ("Rubin LSST", R("Rubin LSST (not public)")["area_any"], R("Rubin LSST (not public)")["chance_any"], "≈ 24.5", R("Rubin LSST (not public)")["bright_enough_share"], "footprint approx.; images not public yet")]
    tab = ax2.table(cellText=[[a, f"{b:,.0f}", f"{c * 100:.1f}%", d, f"{f * 100:.0f}%", f"{c * f * 100:.1f}%", e] for a, b, c, d, f, e in rows],
                    colLabels=["data", "area (deg²)", "chance it is there", "depth per exposure (5σ)", "chance bright enough",
                               "both", "note"],
                    loc="upper center", cellLoc="left", colLoc="left", colWidths=[0.17, 0.1, 0.1, 0.12, 0.11, 0.06, 0.34])
    tab.auto_set_font_size(False); tab.set_fontsize(8.5); tab.scale(1, 1.35)
    vq = res["x2_V_percentiles_5_25_50_75_95"]
    ax2.text(0, -0.05, "Chances use our band model (q = 200 AU, a = 350–500 AU, tilt 1–15°, any orientation); the paper gives no position. "
             f"'Bright enough': share of Planet X2's time with V below the single-exposure limit (radius 1.2–1.8 Earth radii,\nalbedo 0.1–0.5, "
             f"near opposition): its V is {vq[1]:.1f}–{vq[3]:.1f} half the time (median {vq[2]:.1f}). 'Both' multiplies the two, ignoring that a "
             "survey's own completeness is below 100%.", fontsize=8, transform=ax2.transAxes)
    fig.savefig(OUT / "band_map.png", dpi=105)
    print(json.dumps(res, indent=1))


if __name__ == "__main__":
    main()
