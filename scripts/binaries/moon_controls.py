"""Does Makemake look fainter when its moon passes without a crossing, after 2016? (docs/makemake-moon-controls.md)

    .venv/bin/python -B scripts/binaries/moon_controls.py

Reads data/binaries/makemake/ztf_fink.json (Fink's answer for object 136472) and gaia.csv.
"""

from __future__ import annotations

import csv
import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from scripts.binaries import moon_all as ma  # noqa: E402
from scripts.binaries import moon_dip as md  # noqa: E402
from scripts.binaries import moon_events as me  # noqa: E402
from scripts.binaries import moon_orbit as mo  # noqa: E402

WINDOW = .5                                  # days on each side of the passage
SEASON_OVER = 57700.                         # MJD; no crossing after this
REAL_DIP = .030                              # mag, the mean of the real dips
ZTF_FLOOR, GAIA_FLOOR = .02, .004            # mag, added to the catalogue errors
PLACES = np.arange(1.25, 17, .25)            # days after the passage in front; the far side is left out below


def ztf():
    rows = json.loads((md.DATA/"ztf_fink.json").read_text())
    value = lambda r, k: float(r["i:"+k]) if r.get("i:"+k) not in (None, "") else np.nan
    keep = [r for r in rows if value(r, "rb") >= .65 and value(r, "sigmapsf") < .08 and not (value(r, "distnr") < 3 and value(r, "magnr") < 20)]
    return (np.array([value(r, "jd")-2400000.5+15/86400 for r in keep]), np.array([str(r["i:fid"]) for r in keep]),
            np.array([value(r, "magpsf") for r in keep]), np.hypot([value(r, "sigmapsf") for r in keep], ZTF_FLOOR))


def gaia():
    passes = {}
    with (md.DATA/"gaia.csv").open() as f:
        for r in csv.DictReader(f):
            if r["g_flux"]:
                passes[r["transit_id"]] = float(r["epoch_utc"])+55197, float(r["g_mag"]), 1.0857*float(r["g_flux_error"])/float(r["g_flux"])
    t, mag, err = np.array([p for p in passes.values() if abs(p[0]-md.GAIA_FAINT) > .1]).T
    return t, np.full(len(t), "G"), mag, np.hypot(err, GAIA_FLOOR)


def orbit_day(t, middle, period):
    """Days since the nearest passage in front, from 0 to one period."""
    return (t-middle[np.abs(t[:, None]-middle[None]).argmin(1)]) % period


def in_window(day, place, period):
    return np.abs((day-place+period/2) % period-period/2) < WINDOW


def fainter_in(use, t, light, error, terms):
    """How much fainter the chosen points are than a fit to all others, in magnitudes."""
    w = 1/error
    c = np.linalg.lstsq(terms[~use]*w[~use, None], light[~use]*w[~use], rcond=None)[0]
    left = light-terms@c
    return np.average(left[use], weights=w[use]**2), 1/np.sqrt((w[use]**2).sum())


def control(t, band, mag, error, views, middle, period):
    distance, phase, late = md.geometry(t, *views)
    turn = 2*np.pi*(t-late-57000)*24/ma.SPIN_HOURS
    terms = np.column_stack([*(f for b in np.unique(band) for f in ((band == b)*1., (band == b)*phase)), np.cos(turn), np.sin(turn)])
    light, day, over = mag-distance, orbit_day(t, middle, period), t > SEASON_OVER
    number = lambda place: (*fainter_in(k, t, light, error, terms), int(k.sum())) if (k := in_window(day, place, period) & over).sum() >= 3 else None
    wrong = [n[0] for p in PLACES if min(abs(p-period/2), p, period-p) >= 1.25 and (n := number(p))]
    sides = [n and (n[0], max(n[1], np.std(wrong)), n[2]) for n in (number(0.), number(period/2))]
    return *sides, len(wrong)


def verdict(dip, error):
    if dip >= 3*error and dip >= .010:
        return "bad"
    return "clean" if abs(dip) < 2*error and dip+2*error < REAL_DIP else "too weak"


def main():
    views = me.makemake_from("500@399"), me.makemake_from("500@10")
    orbit = np.r_[ma.orbits()[0], 0, 0]
    middle = me.passages(orbit, *views)[0]
    for name, read in (("ZTF", ztf), ("Gaia", gaia)):
        data = read()
        near, far, places = control(*data, views, middle, orbit[0])
        for side, n in (("near side", near), ("far side", far)):
            print(f"{name}, moon on the {side}: " + (f"{n[0]*1000:+.1f} ± {n[1]*1000:.1f} mmag fainter, {n[2]} of {len(data[0])} points, {places} wrong places: {verdict(n[0], n[1])}" if n else "too few points"))


if __name__ == "__main__":
    main()
