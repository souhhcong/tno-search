"""When did Makemake's moon, or its shadow, cross Makemake's disk? (docs/makemake-moon.md)

    .venv/bin/python -B scripts/binaries/moon_events.py OUT.csv

One row per passage in front of Makemake, 2009 to 2018, in UTC at Earth. Passages behind Makemake are left out: they only hide the moon,
which gives less than 0.1% of the light. Errors come from 300 orbits drawn from the fit.
"""

from __future__ import annotations

import csv
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from scripts.binaries import moon_orbit as mo  # noqa: E402

BEST = (18.04318, 23084., np.radians(275.44), np.radians(-10.90))   # from moon_orbit.py
SMALL, LARGE = 87.5, 125.                    # km, the published range of the moon's radius
DRAWS = 300


def makemake_from(center):
    """Days (MJD UT at Earth), the vector to Makemake in au, light time included."""
    rows = mo.horizons(EPHEM_TYPE="'VECTORS'", CENTER=f"'{center}'", START_TIME="'2009-01-01'", STOP_TIME="'2027-02-01'", STEP_SIZE="'2d'",
                       VEC_TABLE="'1'", VEC_CORR="'LT'", REF_PLANE="'FRAME'", OUT_UNITS="'AU-D'")
    at = np.array([[float(x) for x in (r[0], *r[2:5])] for r in rows])
    return at[:, 0]-2400000.5, at[:, 1:]


def at_times(table, mjd):
    if np.min(mjd) < table[0][0] or np.max(mjd) > table[0][-1]:
        raise ValueError(f"times {iso(np.min(mjd))} to {iso(np.max(mjd))} leave the table, {iso(table[0][0])} to {iso(table[0][-1])}")
    return np.stack([np.interp(mjd, table[0], table[1][:, k]) for k in range(3)], -1)


def passages(q, earth, sun):
    """For each passage in front: time of closest approach and distance in km, for the disk seen from Earth and for the shadow."""
    period = q[0]
    start, stop = earth[0][5], earth[0][-5]
    out = []
    for view in (earth, sun):
        middle = np.arange(start, stop, period)
        for _ in range(8):                   # move each passage to where the moon crosses the line of sight
            far = np.linalg.norm(at_times(earth, middle), axis=1)
            sight = at_times(view, middle)
            sight /= np.linalg.norm(sight, axis=1)[:, None]
            days = middle-far/mo.LIGHT-mo.REFERENCE
            first, second = mo.orbit_plane(np.float64(q[2]), np.float64(q[3]))
            nearest = np.arctan2(-sight@second, -sight@first)   # orbit longitude closest to the observer
            now = q[4]+2*np.pi*days/period
            middle = middle+((nearest-now+np.pi) % (2*np.pi)-np.pi)*period/(2*np.pi)
        out.append((middle, q[1]*np.abs(sight@mo.pole_vector(*q[2:4]))))
    (seen, apart), (shade, shade_apart) = out
    k = np.array([np.argmin(np.abs(shade-t)) for t in seen])
    return seen, apart, shade[k], shade_apart[k]


def hours(apart, reach, q):
    """Length of a passage from first to last touch."""
    speed = 2*np.pi*q[1]/(q[0]*24)
    return 2*np.sqrt(np.clip(reach**2-apart**2, 0, None))/speed


def iso(mjd):
    return str(np.datetime64("1858-11-17T00:00")+np.timedelta64(round(mjd*1440), "m")).replace("T", " ")


def main():
    seen = mo.read_positions("li")
    best = min((mo.fit([*BEST, longitude, 0, 0], seen, True) for longitude in np.arange(0, 6.3, .5)), key=lambda o: o[0])
    print(mo.describe(best))
    q = best[1]
    earth, sun = makemake_from("500@399"), makemake_from("500@10")
    seen, apart, shade, shade_apart = passages(q, earth, sun)
    draws = np.random.default_rng(2).multivariate_normal(q[:5], best[2], DRAWS)
    many = [passages(np.r_[d, 0, 0], earth, sun) for d in draws]
    near = lambda column, when: np.array([m[column][np.argmin(np.abs(m[0]-when))] for m in many])
    rows = []
    for t, a, s, b in zip(seen, apart, shade, shade_apart):
        chance = np.mean(near(1, t) < mo.RADIUS+SMALL)
        shade_chance = np.mean(near(3, t) < mo.RADIUS+SMALL)
        if max(chance, shade_chance) < .02:
            continue
        rows.append(dict(disk_utc=iso(t), disk_mjd=round(t, 4), error_h=round(np.std(near(0, t))*24, 2), miss_km=round(a), miss_error=round(np.std(near(1, t))),
                         disk_hours=round(hours(a, mo.RADIUS+SMALL, q), 1), disk_chance=round(chance, 2), shadow_utc=iso(s), shadow_mjd=round(s, 4), shadow_miss_km=round(b),
                         shadow_hours=round(hours(b, mo.RADIUS+SMALL, q), 1), shadow_chance=round(shade_chance, 2)))
    with open(sys.argv[1], "w", newline="") as f:
        w = csv.DictWriter(f, rows[0], lineterminator="\n")
        w.writeheader()
        w.writerows(rows)
    print(len(rows), "passages; speed", round(2*np.pi*q[1]/(q[0]*24)), "km/h; longest", max(r["disk_hours"] for r in rows), "h")


if __name__ == "__main__":
    main()
