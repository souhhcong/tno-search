"""Frozen S2 targeted detector on the separate S1 field. No local threshold selection."""
import json
from pathlib import Path
import sys

import numpy as np
from astropy.table import Table
from scipy.stats import binomtest
sys.path.insert(0, str(next(p for p in Path(__file__).resolve().parents if p.name == "scripts")))
import codepaths  # noqa: E402

codepaths.add()
from fast_stack import prepare
from known_fast import family
from known_horizons import compare
from known_score import MIN_NIGHTS, A_MAX, OFFS
from s2_common import TARGET_FWHM
from validation_data import ROOT

# Original S2 decision boundary. Do not derive this from validation scores.
CUT = 4.972386236734271
MATCH = 2.0


def crossing_stars(rows, mjd, stars):
    """One offset per Gaia source on this track. No image scores used to pick offsets."""
    selected = {}
    for t in mjd:
        night = rows[np.abs(rows["mjd"] - t) < .3]
        dec = float(np.mean(night["dec"]))
        years = (t-57388.5)/365.25
        east = (stars["ra"]-np.mean(night["ra"]))*3600*np.cos(np.deg2rad(dec)) + stars["pmra"]*years/1000
        north = (stars["dec"]-dec)*3600 + stars["pmdec"]*years/1000
        r = np.hypot(east, north)
        for i in np.flatnonzero((r >= 40) & (r <= 85)):
            source = str(stars["source_id"][i])
            selected.setdefault(source, dict(source=source, g=float(stars["phot_g_mean_mag"][i]),
                                              mjd=float(t), east=float(east[i]), north=float(north[i])))
    return selected.values()


def passes(peak):
    return peak["score"] is not None and peak["score"] > CUT


def evaluate(rows, stars):
    name = str(rows["name"][0])
    stem = name.replace(" ", "_")
    days = np.unique(np.floor(rows["mjd"]-.625))
    record = dict(name=name, classification=str(rows["cls"][0]), V=float(min(rows["mv"])),
                  on_silicon_nights=len(days))
    if len(days) < MIN_NIGHTS:
        return dict(record, status="insufficient nights")
    with np.load(ROOT/"stamps"/f"{stem}.npz") as z:
        p, f = prepare(z["psi"], z["phi"])
        mjd, pix = z["mjd"], float(z["pix"])
    record["nights"] = len(mjd)
    if len(mjd) < MIN_NIGHTS:
        return dict(record, status="insufficient nights")
    delta, uncertainty = compare(ROOT/f"{stem}_horizons.txt", rows, mjd)
    offset = float(np.linalg.norm(delta, axis=1).max())
    sigma = max(TARGET_FWHM, float(max(rows["err"])) if uncertainty is None else offset+uncertainty)
    drift_sigma = TARGET_FWHM/np.ptp(mjd)
    c = (p.shape[1]-1)/2

    def scan(e, n):
        return family(p, f, mjd, pix, c-e/pix, c+n/pix, sigma, drift_sigma)

    peak, neg = scan(0, 0)
    record.update(peak=peak, max_catalog_offset=offset, jpl_error=uncertainty, sigma=sigma)
    if offset > A_MAX or (uncertainty is not None and uncertainty > A_MAX):
        return dict(record, status="unreliable ephemeris")
    if not record["classification"].startswith("KBO"):
        return dict(record, status="non-TNO", above_threshold=passes(peak))
    dt = mjd - (mjd.max()+mjd.min())/2
    rms = None
    if peak["score"] is not None:
        pred = np.array([peak["east"], peak["north"]]) + dt[:, None]*[peak["ve"], peak["vn"]]
        rms = float(np.sqrt(np.mean(np.sum((pred-delta)**2, axis=1))))
    # A correct location is required as well as passing the threshold.
    recovered = passes(peak) and rms < MATCH
    controls = [dict(offset=[0, 0], sign=-1, **neg)]
    outer = [(x, y) for x in range(-90, 91, 30) for y in range(-90, 91, 30)
             if max(abs(x), abs(y)) == 90]
    for e, n in OFFS+outer:
        for sign, v in zip((1, -1), scan(e, n)):
            controls.append(dict(offset=[e, n], sign=sign, **v))
    gaia = []
    for star in crossing_stars(rows, mjd, stars):
        g, _ = scan(star["east"], star["north"])
        gaia.append(dict(star, peak=g))
    return dict(record, status="eligible", recovered=recovered, rms_arcsec=rms,
                controls=controls, gaia=gaia)


def main():
    hits = Table.read(ROOT/"hits.ecsv")
    stars = Table.read(ROOT/"gaia.ecsv")
    objects = [evaluate(hits[hits["name"]==name], stars) for name in sorted(set(hits["name"]))]
    valid = [o for o in objects if o["status"]=="eligible"]
    if not valid:
        raise ValueError("No eligible objects")
    count = sum(o["recovered"] for o in valid)
    def summarize(peaks):
        scores = [p["score"] for p in peaks if p["score"] is not None]
        return dict(trials=len(peaks), usable=len(scores), above=sum(s>CUT for s in scores),
                    maximum=max(scores, default=None))
    gaia = [g for o in valid for g in o["gaia"]]
    interval = binomtest(count, len(valid)).proportion_ci(method="exact")
    uncertain = [o for o in objects if o["status"]=="unreliable ephemeris"]
    summary = dict(exact_binomial_95=list(interval),
                   recall_if_uncertain_count_as_misses=count/(len(valid)+len(uncertain)),
                   non_tno_triggers=[o["name"] for o in objects if o.get("above_threshold")],
                   threshold=CUT, match_arcsec=MATCH, tp=count, fn=len(valid)-count, recall=count/len(valid),
                   controls=summarize([v for o in valid for v in o["controls"]]),
                   gaia=summarize([v["peak"] for v in gaia]), gaia_distinct=len({v["source"] for v in gaia}))
    for o in objects:
        print(o["name"], o["status"], o.get("peak"), o.get("rms_arcsec"))
    print(summary)
    (ROOT/"scores.json").write_text(json.dumps(dict(summary=summary, objects=objects), indent=2, allow_nan=False))


if __name__ == "__main__":
    main()
