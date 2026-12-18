"""How known TNOs' Rubin detections change with distance, extrapolated to 180-2000 AU (exploratory, docs/rubin.md).

    .venv/bin/python -B -m scripts.rubin.known_trends

Reads the known-TNO detections that survey_merge put back (merge_dev/known.json: development plus retired
validation sky) and H from known_bodies_recall.csv. No network. For each object with at least 3 nights, the
detections of its best 20-day window are fitted with rubin_link's model (position, velocity, inverse distance g;
no prior, no cuts), giving its distance and the model's rms miss. Then per object: sky rate, the share of its
detection pairs on different nights within 1" (what Rubin's association would join), the scatter of its
r-equivalent magnitudes beyond their errors, and r-i where both bands exist (the export has no g for these). Trends against distance are fitted
in log space and extended to 180-2000 AU. Writes merge_dev/known_trends.json and figures/known_trends.png.
"""
from __future__ import annotations

import csv
import json
import math

import numpy as np

from scripts.rubin import survey_link as S
from scripts.rubin.rubin_link import AS

OUT = S.OUT / "merge_dev"
FAR = (180, 250, 500, 1000, 2000)


def lsq(points):
    """rubin_link.fit's least squares without prior or cuts: state (x, y, u, v, g) and residuals (arcsec)."""
    xy = np.array([p[0] for p in points]); t = np.array([p[1] for p in points]); e = np.array([p[2] for p in points])
    par = xy * e[:, 2:] - AS * e[:, :2]
    a = np.column_stack((np.kron(np.c_[np.ones(len(t)), t], np.eye(2)), par.ravel()))
    state = np.linalg.lstsq(a, xy.ravel(), rcond=None)[0]
    return state, (xy.ravel() - a @ state).reshape(-1, 2), len(t)


def objects() -> list[dict]:
    kn = json.loads((OUT / "known.json").read_text())
    r = {k: np.asarray(v) for k, v in kn["rows"].items()}
    h = {row["designation"]: float(row["H"]) for row in csv.DictReader(open(S.RECALL)) if row["H"]}
    out = []
    for o in kn["truth"]:
        m = r["fake"] == o["obj"]
        if len(set(r["day"][m].tolist())) < 3:
            continue
        ra, dec, mjd, day = r["ra"][m], r["dec"][m], r["midpointMjdTai"][m], r["day"][m]
        # Best 20-day window: the most nights, then the most detections.
        days = np.unique(day)
        start = max(days, key=lambda d: (len(days[(days >= d) & (days <= d + 20)]), np.sum((day >= d) & (day <= d + 20))))
        w = (day >= start) & (day <= start + 20)
        if len(np.unique(day[w])) < 3:
            continue
        r0, d0 = float(np.median(ra[w])), float(np.median(dec[w]))
        nights, _ = S.build_nights(ra[w], dec[w], mjd[w], day[w], np.flatnonzero(m)[w], r0, d0)
        pts = sorted([(n.xy[j], n.t[j], n.earth[j], n.ids[j]) for n in nights for j in range(len(n.t))], key=lambda p: p[1])
        state, res, npt = lsq(pts)
        if state[4] <= 0:
            continue
        dist = 1 / state[4]
        tt = np.array([p[1] for p in pts]); xy = np.array([p[0] for p in pts])
        rate = np.linalg.norm(xy[-1] - xy[0]) / max(tt[-1] - tt[0], 1e-6)  # arcsec/day, end to end
        # Pairs on different nights within 1": Rubin would join them into one multi-night diaObject.
        dd = np.array([p[1] for p in pts]); nd = np.floor(dd + 0.5)
        close = pairs = 0
        for i in range(len(pts)):
            for j in range(i + 1, len(pts)):
                if nd[i] != nd[j]:
                    pairs += 1
                    close += np.linalg.norm(xy[i] - xy[j]) < 1.0
        mag, err = S.r_equivalent(r["psfFlux"][m], r["psfFluxErr"][m], r["band"][m])
        ok = np.isfinite(mag)
        phot = 1.0857 * r["psfFluxErr"][m] / np.abs(r["psfFlux"][m])
        excess = math.sqrt(max(0.0, float(np.var(mag[ok]) - np.mean(phot[ok] ** 2)))) if ok.sum() > 2 else float("nan")
        gr = float("nan")
        bands = r["band"][m]
        if (bands == "r").sum() and (bands == "i").sum():
            mr = 31.4 - 2.5 * np.log10(np.median(r["psfFlux"][m][bands == "r"]))
            mi = 31.4 - 2.5 * np.log10(np.median(r["psfFlux"][m][bands == "i"]))
            gr = float(mr - mi)
        out.append(dict(designation=o["designation"], a_au=o["a_au"], H=h.get(o["designation"]), distance_au=round(dist, 2),
                        detections=int(m.sum()), window_detections=len(pts), rate_arcsec_day=round(float(rate), 2),
                        fit_rms_arcsec=round(float(np.sqrt(np.sum(res ** 2) / max(1, 2 * npt - 5))), 3), snr_median=round(float(np.median(r["snr"][m])), 1),
                        mag_r=round(float(np.nanmedian(mag)), 2), mag_excess_scatter=round(excess, 3), r_i=round(gr, 2),
                        cross_night_within_1arcsec=round(close / max(1, pairs), 4)))
    return out


def trend(x, y):
    """Least squares of log y on log x: (slope, intercept)."""
    k = np.isfinite(x) & np.isfinite(y) & (x > 0) & (y > 0)
    return np.polyfit(np.log10(x[k]), np.log10(y[k]), 1)


def main() -> None:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    obs = objects()
    d = np.array([o["distance_au"] for o in obs])
    H = np.array([np.nan if o["H"] is None else o["H"] for o in obs])
    rate = np.array([o["rate_arcsec_day"] for o in obs])
    rms = np.array([o["fit_rms_arcsec"] for o in obs])
    snr = np.array([o["snr_median"] for o in obs])
    scat = np.array([o["mag_excess_scatter"] for o in obs])
    mag = np.array([o["mag_r"] for o in obs])
    rep = dict(objects=len(obs), distance_range_au=[float(d.min()), float(d.max())])
    s_rate = trend(d, rate)
    # Beyond the planets the motion is Earth's reflex, about k/distance, with k set by elongation; the free slope
    # over 35-90 AU also carries orbital motion. Extend with k's spread, not the free slope.
    k = rate * d
    q = np.percentile(k, [10, 50, 90])
    rep["rate"] = dict(free_slope=round(float(s_rate[0]), 2), k_arcsec_day_au=[round(float(x)) for x in q],
                       at={str(r): [round(float(x / r), 2) for x in q] for r in FAR},
                       share_below_1arcsec_day={str(r): round(float(np.mean(k / r < 1)), 3) for r in FAR},
                       note="arcsec/day over each object's best 20-day window: 10th, 50th, 90th percentile")
    # Model miss: subtract the measured scatter at each object's S/N (static sources, docs) to leave model error.
    noise = np.interp(snr, [5.5, 7, 10, 16, 30, 70], [0.198, 0.143, 0.091, 0.068, 0.057, 0.051])
    model = np.sqrt(np.clip(rms ** 2 - noise ** 2, 0, None))
    rep["fit_rms"] = dict(median=float(np.median(rms)), median_expected_noise=float(np.median(noise)),
                          spearman_with_distance=None)
    from scipy.stats import spearmanr
    rep["fit_rms"]["spearman_with_distance"] = [round(float(v), 3) for v in spearmanr(d, rms)]
    rep["fit_rms"]["model_part_median"] = float(np.median(model))
    # Size needed: H that reaches r = 24.5 (Rubin single-visit depth used by the injections) at opposition.
    rep["H_at_r24_5"] = {str(r): round(24.5 - 5 * math.log10(r * (r - 1)), 1) for r in FAR}
    rep["diameter_km_at_r24_5"] = {str(r): {f"albedo {p}": round(1329 / math.sqrt(p) * 10 ** (-(24.5 - 5 * math.log10(r * (r - 1))) / 5))
                                            for p in (0.1, 0.5)} for r in FAR}
    hk = np.isfinite(H) & np.isfinite(scat)
    rep["mag_scatter"] = dict(spearman_with_H=[round(float(v), 3) for v in spearmanr(H[hk], scat[hk])],
                              median_bright_half=float(np.median(scat[hk][H[hk] <= np.median(H[hk])])),
                              median_faint_half=float(np.median(scat[hk][H[hk] > np.median(H[hk])])),
                              brightness_rule_spread=S.SPREAD)
    gr = np.array([o["r_i"] for o in obs])
    rep["r_i"] = dict(n=int(np.isfinite(gr).sum()), p10_50_90=[round(float(x), 2) for x in np.nanpercentile(gr, [10, 50, 90])],
                      assumed=-S.COLOUR["i"], note="median flux per band, mixed epochs: rotation adds scatter")
    cn = np.array([o["cross_night_within_1arcsec"] for o in obs])
    rep["cross_night_within_1arcsec"] = dict(any=int((cn > 0).sum()),
                                             note="known TNOs move tens of arcsec a day; slow movers only far out")
    (OUT / "known_trends.json").write_text(json.dumps(dict(summary=rep, objects=obs), indent=1))

    B, O, ink, grid = "#257de0", "#f47230", "#666666", "#e7e7e7"
    fig, ax = plt.subplots(2, 2, figsize=(12, 9), dpi=140)
    xs = np.logspace(math.log10(25), math.log10(2500), 50)
    a0 = ax[0, 0]
    a0.scatter(d, rate, s=18, color=B, label="Known TNOs (fitted distance)")
    for qq, lab in zip(q, ("10th", "50th", "90th")):
        a0.plot(xs, qq / xs, color=ink, ls=(0, (2, 3)) if lab != "50th" else "-", lw=1.2, label=f"k / distance, {lab} percentile of k")
    a0.axhline(1, color=O, lw=1.5, ls=(0, (6, 4))); a0.text(30, 1.1, "1″ a day: Rubin joins nights", color=O, fontsize=8)
    a0.set(xscale="log", yscale="log", xlabel="Distance (AU)", ylabel="Sky motion (″ per day)", title="Motion")
    a1 = ax[0, 1]
    a1.scatter(snr, rms, s=18, color=B, label="Known TNO: model rms miss, 20-day window")
    sn = np.array([5.5, 7, 10, 16, 30, 70]); a1.plot(sn, [0.198, 0.143, 0.091, 0.068, 0.057, 0.051], color=ink, ls=(0, (2, 3)),
                                                     lw=1.5, label="Scatter of static sources (variables, blends)")
    sx = np.linspace(5, 90, 100); a1.plot(sx, 0.66 / sx, color=O, lw=1.5, label="Injected noise, 0.66″ / S/N")
    a1.axhline(0.14, color=ink, lw=1, ls=(0, (6, 4))); a1.text(88, 0.143, "fit sigma 0.14″", ha="right", fontsize=8, color=ink)
    a1.set(xscale="log", xlabel="Median S/N", ylabel="rms per axis (″)", title="Astrometric miss (20-day window, dof-corrected)")
    a1.set_xticks([5, 10, 20, 50]); a1.set_xticklabels(["5", "10", "20", "50"])
    a2 = ax[1, 0]
    a2.scatter(H[hk], scat[hk], s=18, color=B, label="Known TNO: magnitude scatter beyond errors")
    a2.axhline(S.SPREAD, color=ink, lw=1.5, ls=(0, (6, 4))); a2.text(-8.5, S.SPREAD + .01, "brightness rule spread 0.15", ha="right", fontsize=8, color=ink)
    for r in (180, 500, 2000):
        hh = 24.5 - 5 * math.log10(r * (r - 1)); a2.axvline(hh, color=O, lw=1, ls=(0, (2, 3)))
        a2.text(hh - .15, 0.3, f"faintest seen at {r} AU", color=O, fontsize=8, rotation=90, va="top", ha="left")
    a2.set(xlabel="H (absolute magnitude; smaller is bigger)", ylabel="mag scatter (rotation, colour)", title="Brightness")
    a2.invert_xaxis()
    a3 = ax[1, 1]
    a3.scatter(d, mag, s=18, color=B, label="Known TNOs")
    a3.plot(xs, 24.5 + 0 * xs, color=O, lw=1.5, ls=(0, (6, 4))); a3.text(27, 24.35, "Rubin single-visit limit, r 24.5", color=O, fontsize=8, va="bottom")
    for Dkm, name in ((1000, "1,000 km"), (2400, "Pluto 2,400 km"), (12700, "Earth 12,700 km"), (49000, "Neptune 49,000 km")):
        hh = 5 * math.log10(1329 / math.sqrt(0.3) / Dkm)
        a3.plot(xs, hh + 5 * np.log10(xs * (xs - 1)), color=ink, lw=1)
        cross = 10 ** ((24.5 - hh) / 10)  # r where it reaches 24.5 (r^2 approximation)
        a3.plot([cross], [24.5], "o", color=O, ms=5)
        lift = {1000: .3, 2400: 1.0, 12700: 1.7, 49000: 2.4}[Dkm]
        a3.text(cross * 1.08, 24.5 - lift, f"{name}: {cross:,.0f} AU", fontsize=7.5, color=ink, ha="left", va="bottom")
    a3.set(xscale="log", xlabel="Distance (AU)", ylabel="r magnitude (albedo 0.3, opposition)", title="Size needed to be seen", ylim=(29, 18))
    for a in ax.ravel():
        a.grid(color=grid, lw=.7); a.set_axisbelow(True); a.spines[["top", "right"]].set_visible(False)
        a.legend(frameon=False, fontsize=8, loc="best"); a.title.set_fontsize(11)
    fig.suptitle(f"Known TNOs in Rubin alerts ({len(obs)} objects, {d.min():.0f}–{d.max():.0f} AU) and what changes farther out", x=.01, ha="left")
    fig.tight_layout()
    (OUT / "figures").mkdir(exist_ok=True)
    fig.savefig(OUT / "figures" / "known_trends.png")
    print(json.dumps(rep, indent=1))


if __name__ == "__main__":
    main()
