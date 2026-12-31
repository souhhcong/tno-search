"""Do all telescopes together see Makemake dimmed when its moon is in front, and not when it is behind? (docs/makemake-moon-all-plan.md)

    .venv/bin/python -B scripts/binaries/moon_all.py seen      # only the nights measured before the plan
    .venv/bin/python -B scripts/binaries/moon_all.py power     # how often the rule passes on made-up brightness at the planned times
    .venv/bin/python -B scripts/binaries/moon_all.py stars     # new Palomar frames: calibration stars only, Makemake is not measured
    .venv/bin/python -B scripts/binaries/moon_all.py           # the test

One fit to nightly brightness: an offset per telescope and band, a slope with phase angle, one wave of spin, and two numbers of interest.
`front` multiplies the loss that the orbit predicts for each night, so the moon gives 1 and no moon 0. `behind` does the same for the
passages behind Makemake as if they were in front, so it must be 0 either way.

The frozen test ran on 31 December 2026 with a distance table that ended on 1 January 2019, too early for 19 Gaia points. That code is kept in
data/binaries/makemake/frozen_code/ and its output in all_result.txt. This version has the longer table, so its numbers differ slightly.
"""

from __future__ import annotations

import csv
import json
import re
import sys
from dataclasses import dataclass, replace
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from scripts.binaries import moon_cfht as mc  # noqa: E402
from scripts.binaries import moon_dip as md  # noqa: E402
from scripts.binaries import moon_events as me  # noqa: E402
from scripts.binaries import moon_orbit as mo  # noqa: E402
from scripts.binaries import moon_ptf as mp  # noqa: E402

NEW_CATALOGUES, NEW_STARS, NEW_LIST = md.DATA/"ptf_rest", md.DATA/"ptf_rest_stars.json", md.DATA/"palomar.csv"
SPIN_HOURS = 11.4132
DETECTOR = .015                              # mag, how far one Palomar detector may lie from the others on Pan-STARRS stars
FLOOR = {"gaia": .004}                       # mag; the other telescopes' night-to-night scatter is measured from their own nights
START = {"ps1": .014, "ptf": .017, "cfht": .008}
FRAME = {"ps1": .008, "ptf": .012, "cfht": .012}   # mag, one frame against its own night; Palomar frames get more if their stars scatter more
LIKE_MAKEMAKE, FEW = (16., 18.), 8           # Pan-STARRS r of the stars that tell a Palomar frame's error, and the least number of them
APART = 10                                   # days: longer gaps split the frames of a detector that share no stars
LEAST_NIGHTS = 8                             # fewer than this and the scatter keeps its starting value
EVENT = .002                                 # a predicted loss that makes a night a passage
DRAWS = 60                                   # orbits drawn from the fit
LEAST_WRONG = 46                             # wrong moon positions that the rule asks for
SHIFTS = np.arange(.75, 17.5, .25)           # days: wrong moon positions, all clear of the true one


@dataclass(frozen=True)
class Nights:
    mjd: np.ndarray                          # mean time
    survey: np.ndarray                       # gaia, ps1, ptf or cfht
    band: np.ndarray                         # one offset each
    detector: np.ndarray                     # Palomar only, else empty
    light: np.ndarray                        # magnitude without the distance term
    noise: np.ndarray                        # mag, from the single frames
    new: np.ndarray                          # not measured before the plan


def overlap(apart, large, small):
    """Share of a disk hidden by a smaller one."""
    apart = np.clip(np.asarray(apart, float), 1e-6, None)
    out = np.where(apart <= large-small, np.pi*small**2, 0.)
    part = (apart > large-small) & (apart < large+small)
    x = apart[part]
    out[part] = (small**2*np.arccos((x*x+small**2-large**2)/(2*x*small))+large**2*np.arccos((x*x+large**2-small**2)/(2*x*large))
                 - .5*np.sqrt((small+large-x)*(x+small-large)*(x-small+large)*(x+small+large)))
    return out/(np.pi*large**2)


def orbits():
    seen = mo.read_positions("li")
    best = min((mo.fit([*me.BEST, longitude, 0, 0], seen, True) for longitude in np.arange(0, 6.3, .5)), key=lambda o: o[0])
    return np.vstack([best[1][:5], np.random.default_rng(2).multivariate_normal(best[1][:5], best[2], DRAWS)])


def losses(mjd, draws, views, shift=0.):
    """Expected magnitudes lost to the moon and its shadow, with the moon in front and as if the passages behind were in front."""
    front, behind = np.zeros(len(mjd)), np.zeros(len(mjd))
    days = mjd-np.linalg.norm(me.at_times(views[0], mjd), axis=1)/mo.LIGHT-mo.REFERENCE+shift
    radii = np.linspace(me.SMALL, me.LARGE, 7)
    for k, q in enumerate(draws):
        first, second = mo.orbit_plane(np.float64(q[2]), np.float64(q[3]))
        now = q[4]+2*np.pi*days/q[0]
        place = q[1]*(np.outer(np.cos(now), first)+np.outer(np.sin(now), second))
        for view in views:
            sight = me.at_times(view, mjd)
            sight /= np.linalg.norm(sight, axis=1)[:, None]
            depth = (place*sight).sum(1)
            lost = overlap(np.linalg.norm(place-depth[:, None]*sight, axis=1), mo.RADIUS, radii[k % 7])
            front += np.where(depth < 0, lost, 0)
            behind += np.where(depth > 0, lost, 0)
    return -2.5*np.log10(1-front/len(draws)), -2.5*np.log10(1-behind/len(draws))


def gather(rows, new):
    """Frames (mjd, survey, band, detector, light, own error) to nightly means."""
    nights = {}
    for r in rows:
        nights.setdefault((r[1], r[2], r[3], r[0] if r[1] == "gaia" else int(r[0])), []).append(r)
    out = []
    for (survey, band, detector, _), group in nights.items():
        noise = {"gaia": group[0][5], "ptf": np.linalg.norm([g[5] for g in group])/len(group)}.get(survey) or FRAME[survey]/np.sqrt(len(group))
        out.append((np.mean([g[0] for g in group]), survey, band, detector, np.mean([g[4] for g in group]), noise, new))
    return out


def as_nights(rows):
    return Nights(*(np.array(c) for c in zip(*sorted(rows, key=lambda r: r[0]))))


def zero_points(frames, stars, places):
    """Zero point and error of one Makemake-like source for every frame that can be calibrated."""
    r = np.array([s["rMeanPSFMag"] for s in stars])
    alike = (r > LIKE_MAKEMAKE[0]) & (r < LIKE_MAKEMAKE[1])
    out = {}

    def group(k):
        zero, misses = mp.calibrate([frames[i] for i in k], stars, [places[i] for i in k], mp.APERTURES[5])
        for j, z in zero.items():
            seen = np.isfinite(misses[j])
            use = seen & alike if (seen & alike).sum() >= FEW else seen
            out[k[j]] = z, max(FRAME["ptf"], np.std(misses[j][use], ddof=1))

    for season in sorted({(f.ccd, round(f.mjd/365)) for f in frames}):
        k = [i for i, f in enumerate(frames) if (f.ccd, round(f.mjd/365)) == season]
        group(k)
        left = [i for i in k if i not in out]
        for part in np.split(left, np.where(np.diff([frames[i].mjd for i in left]) > APART)[0]+1) if len(left) > 1 else []:
            group([int(i) for i in part])
    return out


def calibrated_frames(folder, stars_file):
    """Palomar frames, Makemake's places, the zero points and the catalogued sky. Makemake itself is not measured."""
    frames = sorted((mp.load(p) for p in folder.glob("*.ctlg")), key=lambda f: f.mjd)
    rows = json.loads(stars_file.read_text())
    stars, sky = mc.good_stars(rows), mp.sky_of(rows)
    mjd = np.array([f.mjd for f in frames])
    places = list(zip(*mp.makemake_at(mjd)))
    return frames, places, zero_points(frames, stars, places), sky


def palomar_rows(folder, stars_file, views):
    """Every usable Palomar frame, calibrated as in the frozen 2013 test, with the same aperture."""
    frames, places, zero, sky = calibrated_frames(folder, stars_file)
    distance = md.geometry(np.array([f.mjd for f in frames]), *views)[0]
    out = []
    for i, f in enumerate(frames):
        found = mp.find(f, *places[i], mp.APERTURES[5], 3.)
        if i in zero and found and not mp.crowded(sky, *places[i]):
            out.append((f.mjd, "ptf", "R", f"{f.ccd}", found[0]-zero[i][0]-distance[i], zero[i][1]))
    return out


def cfht_rows(views):
    """The 12-pixel values of the frozen CFHT test."""
    text = (md.DATA/"cfht_result.txt").read_text().split("aperture 8 pixels")[0]
    found = [(float(a), float(b), float(c)) for a, b, c in re.findall(r"MJD ([\d.]+): r ([\d.]+) ± ([\d.]+)", text)]
    distance = md.geometry(np.array([f[0] for f in found]), *views)[0]
    return [(t, "cfht", "r", "", r-d, e) for (t, r, e), d in zip(found, distance)]


def seen_rows(views):
    t, band, mag, err = md.read("psf")
    distance = md.geometry(t, *views)[0]
    rows = [(a, "gaia" if b == "gaia" else "ps1", str(b), "", m-d, e) for a, b, m, e, d in zip(t, band, mag, err, distance)]
    return rows+palomar_rows(mp.CATALOGUES, mp.STARS, views)+cfht_rows(views)


def design(nights, views, front, behind):
    phase, light = md.geometry(nights.mjd, *views)[1:]
    turn = 2*np.pi*(nights.mjd-light-57000)*24/SPIN_HOURS
    offsets = [(nights.band == b)*(nights.survey == s) for s, b in sorted(set(zip(nights.survey, nights.band)))]
    return np.column_stack([front, behind, phase, np.cos(turn), np.sin(turn), *offsets]).astype(float)


def solve(nights, A, scatter):
    """Generalised least squares; nights of one Palomar detector share an unknown offset."""
    sigma = np.array([FLOOR.get(s) or scatter[s] for s in nights.survey])
    V = np.diag(sigma**2+nights.noise**2)+DETECTOR**2*((nights.detector[:, None] == nights.detector[None]) & (nights.detector != "")[:, None])
    W = np.linalg.inv(V)
    cov = np.linalg.pinv(A.T@W@A)
    c = cov@(A.T@W@nights.light)
    return c, cov, W


def measured_scatter(nights, A, quiet):
    """Night-to-night scatter of each telescope, from nights without any passage."""
    scatter = dict(START)
    calm = replace(nights, **{k: getattr(nights, k)[quiet] for k in nights.__dataclass_fields__})
    B = A[quiet][:, 2:]
    for _ in range(12):
        c, cov, W = solve(calm, B, scatter)
        left = calm.light-B@c
        V = np.linalg.inv(W)
        for s in START:
            on = calm.survey == s
            if on.sum() < LEAST_NIGHTS:
                continue
            for d in set(calm.detector[on]):          # the detector's own offset, shrunk towards zero
                k = on & (calm.detector == d)
                if d:
                    own = 1/(V.diagonal()[k]-DETECTOR**2)
                    left[k] -= (left[k]*own).sum()/(own.sum()+1/DETECTOR**2)
            used = (cov*(B[on].T@W[np.ix_(on, on)]@B[on])).sum()+len(set(calm.detector[on]))-1
            free = max(on.sum()-used, 1)
            trial = np.arange(.005, .1, .0002)        # the least extra scatter that explains what is left
            fits = [(left[on]**2/(x**2+calm.noise[on]**2)).sum() <= free for x in trial]
            scatter[s] = trial[np.argmax(fits)] if any(fits) else trial[-1]
    return scatter


def measure(nights, draws, views, only=None):
    """The two numbers with their errors, the scatter used, and the significance of `front` at every wrong moon position."""
    front, behind = losses(nights.mjd, draws, views)
    A = design(nights, views, front, behind)
    scatter = measured_scatter(nights, A, (front < EVENT) & (behind < EVENT))
    keep = np.ones(len(nights.mjd), bool) if only is None else only | (front < EVENT)
    part = replace(nights, **{k: getattr(nights, k)[keep] for k in nights.__dataclass_fields__})
    c, cov, W = solve(part, A[keep], scatter)
    return dict(front=c[0], front_error=np.sqrt(cov[0, 0]), behind=c[1], behind_error=np.sqrt(cov[1, 1]), scatter=scatter,
                left=part.light-A[keep][:, 2:]@c[2:], nights=part, loss=(front[keep], behind[keep]), fit=c)


def wrong_losses(mjd, draws, views):
    """The loss that every wrong moon position would predict."""
    return {shift: losses(mjd, draws, views, shift)[0] for shift in SHIFTS}


def wrong_places(nights, design, wrong, scatter):
    """Significance of a dip at wrong moon positions, without the true passages."""
    calm = design[:, 0] < EVENT
    part = replace(nights, **{k: getattr(nights, k)[calm] for k in nights.__dataclass_fields__})
    out = []
    for shift, there in wrong.items():
        if (there[calm] > .01).any():
            c, cov, _ = solve(part, np.column_stack([there, design[:, 2:]])[calm], scatter)
            out.append((shift, c[0]/np.sqrt(cov[0, 0]), int((there[calm] > .01).sum())))
    return out


def verdict(everything, fresh, wrong):
    """The frozen rule."""
    if len(wrong) < LEAST_WRONG:
        raise ValueError(f"the rule needs {LEAST_WRONG} wrong places, not {len(wrong)}")
    z, z_new, z_behind = (r[k]/r[k+"_error"] for r, k in ((everything, "front"), (fresh, "front"), (everything, "behind")))
    if z >= 4 and z_new >= 2 and abs(z_behind) < 2 and not any(w[1] >= z for w in wrong):
        return "PASS"
    if fresh["front"]+2*fresh["front_error"] < 1 or z < 2:
        return "FAIL"
    return "inconclusive"


def report(name, r):
    print(f"{name}: front {r['front']:+.2f} ± {r['front_error']:.2f} ({r['front']/r['front_error']:+.1f} sigma), behind {r['behind']:+.2f} ± {r['behind_error']:.2f} "
          f"({r['behind']/r['behind_error']:+.1f} sigma); scatter {({k: round(float(v)*1000, 1) for k, v in r['scatter'].items()})} mmag")


def show_passages(r):
    n = r["nights"]
    for k in np.where((r["loss"][0] > EVENT) | (r["loss"][1] > EVENT))[0]:
        side = "front " if r["loss"][0][k] > EVENT else "behind"
        print(f"  {side} {me.iso(n.mjd[k])} {n.survey[k]:5s}{n.detector[k]:2s} expected loss {max(r['loss'][0][k], r['loss'][1][k])*1000:5.1f} mmag, fainter by {r['left'][k]*1000:+6.1f}{'  NEW' if n.new[k] else ''}")


def fetch_stars():
    """Pan-STARRS stars around every new Palomar place."""
    rows, done = {}, []
    with NEW_LIST.open() as f:
        for r in csv.DictReader(f):
            if r["filter"] == "R" and not 56354 <= float(r["obsmjd"]) < 56465:
                place = float(r["makemake_ra"]), float(r["makemake_dec"])
                if all(mp.apart(*place, *p) > .2 for p in done):
                    done.append(place)
    for ra, dec in done:
        part = md.catalogue("mean.json", ra=round(ra, 2), dec=round(dec, 2), radius=.52, pagesize=50000,
                            columns="[objID,raMean,decMean,gMeanPSFMag,rMeanPSFMag,iMeanPSFMag,rMeanKronMag,rMeanPSFMagErr,nr,ng]", **{"nDetections.min": 3})
        if not part:
            raise SystemExit("Pan-STARRS gave no answer; run again")
        rows |= {r["objID"]: r for r in part if min(x for x in (r["rMeanPSFMag"], r["iMeanPSFMag"], 99) if x > 0) < 22.5}
    NEW_STARS.write_text(json.dumps(list(rows.values())))


def planned_rows():
    """Times of the new Palomar R frames, brightness still unknown."""
    with NEW_LIST.open() as f:
        return [(float(r["obsmjd"])+30/86400, "ptf", "R", r["ccdid"], np.nan, FRAME["ptf"]) for r in csv.DictReader(f)
                if r["filter"] == "R" and not 56354 <= float(r["obsmjd"]) < 56465]


def power(views, draws, rows, tries=200):
    """Made-up brightness at the real times: how often does the rule pass with and without the moon?"""
    nights = as_nights(gather(rows, False)+gather(planned_rows(), True))
    base = measure(as_nights(gather(rows, False)), draws, views)
    front, behind = losses(nights.mjd, draws, views)
    A, shifted = design(nights, views, front, behind), wrong_losses(nights.mjd, draws, views)
    c = np.linalg.lstsq(A[~nights.new][:, 2:], nights.light[~nights.new], rcond=None)[0]
    sigma = np.hypot([FLOOR.get(s) or base["scatter"][s] for s in nights.survey], nights.noise)
    rng = np.random.default_rng(4)
    for true in (0., 1.):
        got = []
        for _ in range(tries):
            shift = {d: rng.normal(0, DETECTOR) for d in set(nights.detector)} | {"": 0.}
            made = replace(nights, light=A[:, 2:]@c+true*front+rng.normal(0, sigma)+np.array([shift[d] for d in nights.detector]))
            everything, fresh = measure(made, draws, views), measure(made, draws, views, nights.new)
            got.append((everything["front"]/everything["front_error"], fresh["front"]/fresh["front_error"], everything["behind"]/everything["behind_error"], verdict(everything, fresh, wrong_places(made, A, shifted, everything["scatter"])),
                        everything["front_error"], fresh["front_error"]))
        z, new, side = (np.array([g[k] for g in got], float) for k in range(3))
        print(f"moon {'crossing' if true else 'absent'}: all nights {z.mean():+.1f} sigma (spread {z.std():.1f}), new nights {new.mean():+.1f} (spread {new.std():.1f}), behind {side.mean():+.1f} (spread {side.std():.1f}); "
              f"errors {np.mean([g[4] for g in got]):.2f} and {np.mean([g[5] for g in got]):.2f}; "
              + ", ".join(f"{v} {np.mean([g[3] == v for g in got]):.0%}" for v in ("PASS", "FAIL", "inconclusive")))


def main():
    views = me.makemake_from("500@399"), me.makemake_from("500@10")
    draws, what = orbits(), "".join(sys.argv[1:])
    if what == "stars":
        if not NEW_STARS.exists():
            fetch_stars()
        frames, _, zero, _ = calibrated_frames(NEW_CATALOGUES, NEW_STARS)
        return print(f"{len(zero)} of {len(frames)} new frames calibrated")
    rows = seen_rows(views)
    if what == "power":
        return power(views, draws, rows)
    new = [] if what == "seen" else palomar_rows(NEW_CATALOGUES, NEW_STARS, views)
    nights = as_nights(gather(rows, False)+gather(new, True))
    everything = measure(nights, draws, views)
    report(f"all {len(nights.mjd)} nights", everything)
    show_passages(everything)
    wrong = wrong_places(nights, design(nights, views, *everything["loss"]), wrong_losses(nights.mjd, draws, views), everything["scatter"])
    z = everything["front"]/everything["front_error"]
    print(f"wrong moon positions: {len(wrong)} tried, highest {max(w[1] for w in wrong):+.1f} sigma, spread {np.std([w[1] for w in wrong]):.1f}, {sum(w[1] >= z for w in wrong)} as high as the true one")
    if what == "seen":
        return
    fresh = measure(nights, draws, views, nights.new)
    report("new crossing nights alone", fresh)
    print(verdict(everything, fresh, wrong))


if __name__ == "__main__":
    main()
