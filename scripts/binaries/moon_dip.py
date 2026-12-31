"""Was Makemake fainter while its moon crossed in front? Pan-STARRS catalogue brightnesses, no images (docs/makemake-moon.md).

    .venv/bin/python -B scripts/binaries/moon_dip.py fetch     # about 2 minutes, a few MB of tables
    .venv/bin/python -B scripts/binaries/moon_dip.py           # the test, 3 seconds

Needs data/binaries/makemake/images.tsv (Canadian moving-object image search for Makemake, 2009-2017) and gaia.csv (gaiadr4.sso_observation,
source_id -4283602576). Each exposure is calibrated on its own field stars. Filters, phase angle and Makemake's spin are fitted to all
nights except the crossing, together with Gaia.
"""

from __future__ import annotations

import csv
import json
import subprocess
import sys
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from scripts.binaries import moon_events as me  # noqa: E402
from scripts.binaries import moon_orbit as mo  # noqa: E402

DATA = mo.ROOT/"data/binaries/makemake"
CATALOGUE = "https://catalogs.mast.stsci.edu/api/v0.1/panstarrs/dr2/"
CROSSING = 56015                             # 29 March 2012, i band
GAIA_FAINT = 57152.24                        # an unexplained faint Gaia pass, left out
SPIN = {1: (11.409, 11.4175), 2: (22.818, 22.835)}   # hours: one wave, or two waves in the double period
FLOOR = {"gaia": .004, "ps1": .012}          # mag, added to the catalogue errors
KINDS = ("psf", "ap")


def magnitude(jansky):
    return -2.5*np.log10(jansky/3631)


def catalogue(kind, **fields):
    command = ["curl", "-s", "-m", "45", "-G", CATALOGUE+kind, *(x for k, v in fields.items() for x in ("--data-urlencode", f"{k}={v}"))]
    for _ in range(3):
        try:
            answer = json.loads(subprocess.run(command, capture_output=True, text=True).stdout)
            return [dict(zip([c["name"] for c in answer["info"]], row)) for row in answer["data"]]
        except (ValueError, KeyError):
            time.sleep(1)
    return []


def makemake_in(image):
    """Makemake's own detections in one exposure."""
    rows = catalogue("detection.json", ra=image["Object_RA"], dec=image["Object_Dec"], radius=.0012,
                     columns="[obsTime,psfFlux,psfFluxErr,apFlux,psfQfPerfect,ra,dec]")
    return [dict(r, band=image["Filter"]) for r in rows if abs(r["obsTime"]-float(image["MJD"])) < .002]


def star_offsets(seen):
    """How much too faint the field stars are in this exposure, against their Pan-STARRS means."""
    b, t = seen["band"], seen["obsTime"]
    place = dict(ra=seen["ra"], dec=seen["dec"], radius=.16, pagesize=4000)
    found = catalogue("detection.json", **place, columns="[objID,psfFlux,apFlux,psfQfPerfect]", **{"obsTime.min": t-2e-4, "obsTime.max": t+2e-4})
    means = catalogue("mean.json", **place, columns=f"[objID,{b}MeanPSFMag,{b}MeanApMag,{b}MeanPSFMagStd,{b}MeanKronMag]",
                      **{f"{b}MeanPSFMag.min": 14.8, f"{b}MeanPSFMag.max": 18.3, f"n{b}.min": 4})
    stars = {m["objID"]: m for m in means if -.15 < m[f"{b}MeanPSFMag"]-m[f"{b}MeanKronMag"] < .05 and m[f"{b}MeanPSFMagStd"] < .05}
    good = {f["objID"]: f for f in found if f["objID"] in stars and f["psfFlux"] > 0 and f["apFlux"] > 0 and f["psfQfPerfect"] > .95}
    offset = {k: [magnitude(f[k+"Flux"])-stars[i][b+("MeanPSFMag" if k == "psf" else "MeanApMag")] for i, f in good.items()] for k in KINDS}
    return dict(t=t, band=b, n=len(good), **{k: [float(np.median(v))] for k, v in offset.items() if v})


def usable(rows):
    out = {}
    for r in rows:
        if r["psfQfPerfect"] >= .95 and r["psfFlux"] > 0 and r["apFlux"] > 0:
            out.setdefault(round(r["obsTime"], 4), dict(r, band=r.get("band") or r["ssois_filter"]))
    return out


def fetch():
    with (DATA/"images.tsv").open() as f:
        images = [r for r in csv.DictReader(f, delimiter="\t") if r["Telescope/Instrument"].startswith("Pan-STARRS")]
    with ThreadPoolExecutor(6) as ex:
        rows = [r for part in ex.map(makemake_in, images) for r in part]
        (DATA/"ps1.json").write_text(json.dumps(rows))
        (DATA/"stars.json").write_text(json.dumps(list(ex.map(star_offsets, usable(rows).values()))))


def read(kind):
    """Time, band, magnitude and error of every point; Pan-STARRS ones corrected by at least eight stars."""
    stars = {round(s["t"], 4): s for s in json.loads((DATA/"stars.json").read_text()) if s.get("n", 0) >= 8}
    points = [(r["obsTime"], r["band"], magnitude(r[kind+"Flux"])-stars[k][kind][0], 1.0857*r["psfFluxErr"]/r["psfFlux"])
              for k, r in usable(json.loads((DATA/"ps1.json").read_text())).items() if k in stars]
    passes = {}
    with (DATA/"gaia.csv").open() as f:
        for r in csv.DictReader(f):
            if r["g_flux"]:
                passes[r["transit_id"]] = (float(r["epoch_utc"])+55197, "gaia", float(r["g_mag"]), 1.0857*float(r["g_flux_error"])/float(r["g_flux"]))
    points += [p for p in passes.values() if abs(p[0]-GAIA_FAINT) > .1]
    t, band, mag, err = map(np.array, zip(*sorted(points)))
    return t, band, mag, err


def geometry(t, earth, sun):
    """Distance term in magnitudes, phase angle in radians and light time in days."""
    e, s = me.at_times(earth, t), me.at_times(sun, t)
    far, out = np.linalg.norm(e, axis=1), np.linalg.norm(s, axis=1)
    return 5*np.log10(far*out), np.arccos((e*s).sum(1)/far/out), far/mo.LIGHT


def spin_fit(t, band, mag, err, phase, use, waves, limits):
    """The best spin period in hours, its chi2 and how much fainter than the model each point is."""
    floor = np.where(band == "gaia", FLOOR["gaia"], FLOOR["ps1"])
    w = 1/np.hypot(err, floor)
    best = None
    for hours in np.arange(*limits, 2e-5*waves):
        turn = 2*np.pi*t*24/hours
        A = np.column_stack([*(band == b for b in np.unique(band)), phase, *(f(k*turn) for k in range(1, waves+1) for f in (np.cos, np.sin))]).astype(float)
        c = np.linalg.lstsq(A[use]*w[use, None], mag[use]*w[use], rcond=None)[0]
        fainter = mag-A@c
        chi2 = ((fainter*w)[use]**2).sum()
        if best is None or chi2 < best[1]:
            best = hours, chi2, fainter
    return best


def main():
    if sys.argv[1:] == ["fetch"]:
        return fetch()
    earth, sun = me.makemake_from("500@399"), me.makemake_from("500@10")
    for kind in KINDS:
        t, band, mag, err = read(kind)
        distance, phase, light = geometry(t, earth, sun)
        crossing = (band == "i") & (t.astype(int) == CROSSING)
        for waves, limits in SPIN.items():
            hours, chi2, fainter = spin_fit(t-light-57000, band, mag-distance, err, phase, ~crossing, waves, limits)
            nights = {}
            for b, day, f in zip(band, t.astype(int), fainter*1000):
                if b != "gaia":
                    nights.setdefault((str(b), int(day)), []).append(f)
            nights = {k: np.mean(v) for k, v in nights.items()}
            here = nights.pop(("i", CROSSING))
            others = np.array(list(nights.values()))
            print(f"{kind:3s} {waves} wave(s): spin {hours:.4f} h, crossing {here:+.1f} mmag fainter {(fainter[crossing]*1000).round(1)}; "
                  f"{len(others)} other nights scatter {others.std():.1f}, faintest {others.max():+.1f}; ratio {here/others.std():.1f}")


if __name__ == "__main__":
    main()
