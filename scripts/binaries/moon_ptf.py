"""Was Makemake fainter at Palomar on 25 March 2013, while its moon was due in front? (docs/makemake-moon-ptf-plan.md)

    .venv/bin/python -B scripts/binaries/moon_ptf.py stars     # field stars only; does not measure Makemake
    .venv/bin/python -B scripts/binaries/moon_ptf.py           # the test

Catalogues: data/binaries/makemake/ptf/*.ctlg (scripts/archives/fetch_ptf.py). Star brightnesses and colours: Pan-STARRS means, saved in
ptf_stars.json.
"""

from __future__ import annotations

import json
import sys
from dataclasses import dataclass
from pathlib import Path

import numpy as np
from astropy.io import fits

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from scripts.binaries import moon_cfht as mc  # noqa: E402
from scripts.binaries import moon_dip as md  # noqa: E402
from scripts.binaries import moon_events as me  # noqa: E402

CATALOGUES, STARS = md.DATA/"ptf", md.DATA/"ptf_stars.json"
CROSSING = 56376                             # 25 March 2013
LEFT_OUT = (56412,)                          # 30 April 2013: the next crossing may have begun in its last frame
APERTURES = {5: 2, 8: 3, 10: 4}              # diameter in pixels of 1.01 arcsec: column of FLUX_APER
BAD = 1 | 64 | 128 | 256 | 512 | 1024        # mask bits: satellite, bleed, cosmic ray, saturated, dead, no data
REACH = .3                                   # degrees from Makemake to the stars that calibrate it
SPIN_HOURS = {1: 11.4132, 2: 22.8264}        # from Gaia and Pan-STARRS; how much and when it brightens is fitted here
NEIGHBOUR, NEIGHBOUR_R = 6., 22.             # arcsec, and Pan-STARRS r or i: 1% of Makemake
STAR_FLOOR = .004                            # mag, added to the noise of a star
LEAST_STARS, LEAST_SEEN = 20, 5


@dataclass(frozen=True)
class Frame:
    name: str
    mjd: float                               # middle of the exposure
    ccd: int
    ra: np.ndarray
    dec: np.ndarray
    flux: np.ndarray                         # one column per aperture in FLUX_APER
    error: np.ndarray
    clean: np.ndarray                        # neither blended, cut, saturated nor on a bad pixel


def load(path):
    with fits.open(path) as f:
        header, t = f[2].header, f[1].data
        return Frame(path.name, header["OBSMJD"]+header["AEXPTIME"]/172800, int(path.stem[-2:]), t["ALPHAWIN_J2000"].astype(float), t["DELTAWIN_J2000"].astype(float),
                     t["FLUX_APER"].astype(float), t["FLUXERR_APER"].astype(float), (t["FLAGS"] == 0) & (t["IMAFLAGS_ISO"] & BAD == 0))


def apart(ra, dec, ra0, dec0):
    return np.hypot((ra-ra0)*np.cos(np.radians(dec0)), dec-dec0)


def find(frame, ra, dec, column, reach=2.):
    """Instrumental magnitude and error of the clean source nearest to a position, or None."""
    away = 3600*apart(frame.ra, frame.dec, ra, dec)
    k = int(np.argmin(away))
    if away[k] > reach or not frame.clean[k] or frame.flux[k, column] <= 0:
        return None
    return -2.5*np.log10(frame.flux[k, column]), 1.0857*frame.error[k, column]/frame.flux[k, column]


def makemake_at(mjd):
    v = me.at_times(me.makemake_from("500@399"), np.asarray(mjd))
    return np.degrees(np.arctan2(v[:, 1], v[:, 0])) % 360, np.degrees(np.arcsin(v[:, 2]/np.linalg.norm(v, axis=1)))


def fetch_stars():
    rows = {}
    for ra in np.arange(190.1, 191.9, .3):
        part = md.catalogue("mean.json", ra=round(ra, 3), dec=27.14, radius=.45, pagesize=50000,
                            columns="[objID,raMean,decMean,gMeanPSFMag,rMeanPSFMag,iMeanPSFMag,rMeanKronMag,rMeanPSFMagErr,nr,ng]", **{"nDetections.min": 3})
        if not part:
            raise SystemExit("Pan-STARRS gave no answer; run again")
        rows |= {r["objID"]: r for r in part if min(x for x in (r["rMeanPSFMag"], r["iMeanPSFMag"], 99) if x > 0) < 22.5}
    STARS.write_text(json.dumps(list(rows.values())))


def crowded(sky, ra, dec):
    """A star or galaxy brighter than 1% of Makemake lies within reach of the aperture."""
    near = 3600*apart(sky["ra"], sky["dec"], ra, dec) < NEIGHBOUR
    return bool((near & (sky["least"] < NEIGHBOUR_R)).any())


def sky_of(rows):
    column = lambda k: np.array([r[k] for r in rows], float)
    r, i = (np.where(m > 0, m, 99.) for m in (column("rMeanPSFMag"), column("iMeanPSFMag")))
    return {"ra": column("raMean"), "dec": column("decMean"), "least": np.minimum(r, i)}


def calibrate(frames, stars, places, column, rounds=12):
    """For each frame its zero point at Makemake's place, and the miss of every star.

    A star has one brightness per detector. A frame has a zero point, a colour slope and a slope along RA and Dec. All are fitted in turns.
    """
    ra, dec, r = (np.array([s[k] for s in stars]) for k in ("raMean", "decMean", "rMeanPSFMag"))
    colour = np.array([s["gMeanPSFMag"] for s in stars])-r-mc.COLOUR
    zero, misses = {}, np.full((len(frames), len(stars)), np.nan)
    for ccd in sorted({f.ccd for f in frames}):
        group = [k for k, f in enumerate(frames) if f.ccd == ccd]
        seen, weight, design = np.full((len(group), len(stars)), np.nan), np.zeros((len(group), len(stars))), []
        for j, k in enumerate(group):
            near = apart(ra, dec, *places[k])
            design.append(np.column_stack([np.ones(len(stars)), colour, (ra-places[k][0])*np.cos(np.radians(places[k][1])), dec-places[k][1]]))
            for i in np.where(near < REACH)[0]:
                found = find(frames[k], ra[i], dec[i], column)
                if found:
                    seen[j, i], weight[j, i] = found[0], 1/np.hypot(found[1], STAR_FLOOR)
        weight[:, (weight > 0).sum(0) < min(LEAST_SEEN, len(group))] = 0
        level = r.copy()
        for n in range(rounds):
            fit = np.full((len(group), 4), np.nan)
            for j in range(len(group)):
                on = weight[j] > 0
                if on.sum() >= LEAST_STARS:
                    fit[j] = np.linalg.lstsq(design[j][on]*weight[j, on, None], (seen[j]-level)[on]*weight[j, on], rcond=None)[0]
            miss = np.array([seen[j]-level-design[j]@fit[j] for j in range(len(group))])
            if n == rounds//2:               # once: stars far off in one frame
                weight[np.abs(np.nan_to_num(miss)) > np.maximum(5/np.maximum(weight, 1e-9), .03)] = 0
            w = np.where(np.isfinite(miss), weight**2, 0)
            level = level+(np.nan_to_num(miss)*w).sum(0)/np.maximum(w.sum(0), 1e-9)
        for j, k in enumerate(group):
            if np.isfinite(fit[j, 0]):
                zero[k] = fit[j, 0]
                misses[k] = np.where(weight[j] > 0, miss[j], np.nan)
    return zero, misses


def night_table(mjd, ccd, light, *columns):
    """Means over each night with at least two frames: day, detector, brightness and the given columns."""
    day = np.floor(mjd).astype(int)
    keep = [d for d in np.unique(day) if (day == d).sum() >= 2]
    return np.array(keep), np.array([ccd[day == d][0] for d in keep]), np.array([light[day == d].mean() for d in keep]), [np.array([c[day == d].mean() for d in keep]) for c in columns]


def dip(day, ccd, light, terms):
    """How much fainter the crossing night is than a fit to all other nights, its error, and that fit's coefficients.

    The error is the scatter of the other nights around the fit, enlarged for the fit's own uncertainty on the crossing night.
    """
    here = day == CROSSING
    chips = [c for c in np.unique(ccd) if (ccd[~here] == c).sum() >= 2]
    ok = np.isin(ccd, chips)
    A = np.column_stack([*(ccd == c for c in chips), *terms]).astype(float)
    use = ok & ~here
    if not (here & ok).any() or use.sum() < A.shape[1]+5:
        return None
    c = np.linalg.lstsq(A[use], light[use], rcond=None)[0]
    rest = light-A@c
    scatter = np.sqrt((rest[use]**2).sum()/(use.sum()-A.shape[1]))
    row = A[here][0]
    error = scatter*np.sqrt(1+row@np.linalg.pinv(A[use].T@A[use])@row)
    return rest[here][0], error, rest, use, chips, c


def spin_terms(turn, waves):
    return [f(k*turn) for k in range(1, waves+1) for f in (np.cos, np.sin)]


def verdict(difference, error, frames):
    if error > .012:
        return "inconclusive: error too large"
    if difference >= 3*error and .010 <= difference <= .080 and min(frames) > 0:
        return "PASS: fainter during the predicted crossing"
    if difference < .010 and difference+2*error < .025:
        return "FAIL: no dimming"
    return "inconclusive"


def judge(mjd, ccd, light, phase, time, waves=1, model=None, only=None):
    """The dip, its error, each crossing frame's own dip and the nights. `model` replaces the fitted phase and spin; `only` keeps one detector."""
    keep = np.isfinite(light) & ~np.isin(np.floor(mjd), LEFT_OUT) & (np.ones(len(mjd), bool) if only is None else ccd == only)
    mjd, ccd, light, phase, time = (np.asarray(x)[keep] for x in (mjd, ccd, light, phase, time))
    if model is not None:
        light, terms = light-np.asarray(model)[keep], []
    else:
        terms = [phase, *spin_terms(2*np.pi*time*24/SPIN_HOURS[waves], waves)]
    day, chip, mean, terms_mean = night_table(mjd, ccd, light, *terms)
    found = dip(day, chip, mean, terms_mean)
    if found is None:
        return None
    difference, error, rest, use, chips, c = found
    here = np.floor(mjd) == CROSSING
    frames = light[here]-np.column_stack([*(ccd[here] == x for x in chips), *(t[here] for t in terms)]).astype(float)@c
    return dict(dip=difference, error=error, frames=frames, others=rest[use], days=day[use], fit=c, verdict=verdict(difference, error, frames))


def star_report(frames, stars, zero, misses, model):
    """Stars as bright as Makemake, near its path on the crossing night, treated as if each were Makemake."""
    mjd, ccd = np.array([f.mjd for f in frames]), np.array([f.ccd for f in frames])
    out = []
    for i, s in enumerate(stars):
        if 16.5 < s["rMeanPSFMag"] < 17.5:
            j = judge(mjd, ccd, misses[:, i], *model)
            if j and len(j["others"]) >= 12:
                out.append((j["dip"], j["error"], j["frames"]))
    return out


def main():
    frames = sorted((load(p) for p in CATALOGUES.glob("*.ctlg")), key=lambda f: f.mjd)
    if not STARS.exists():
        fetch_stars()
    rows = json.loads(STARS.read_text())
    stars, sky = mc.good_stars(rows), sky_of(rows)
    mjd, ccd = np.array([f.mjd for f in frames]), np.array([f.ccd for f in frames])
    places = list(zip(*makemake_at(mjd)))
    distance, phase, light_days = md.geometry(mjd, me.makemake_from("500@399"), me.makemake_from("500@10"))
    time = mjd-light_days-57000
    print(f"{len(frames)} frames, {len(stars)} calibration stars")
    calibrated = {a: calibrate(frames, stars, places, column) for a, column in APERTURES.items()}
    scatter = {}
    for a, (zero, misses) in calibrated.items():
        fake = star_report(frames, stars, zero, misses, (phase, time))
        scatter[a] = np.median([e for _, e, _ in fake])
        false = np.mean([verdict(d, e, f).startswith("PASS") for d, e, f in fake])
        caught = np.mean([verdict(d+.033, e, f+.033).startswith("PASS") for d, e, f in fake])
        print(f"aperture {a:2d}: {len(zero)} frames calibrated, median {np.median(np.isfinite(misses).sum(1)):.0f} stars; {len(fake)} stars posing as Makemake: "
              f"median error {scatter[a]*1000:.1f} mmag, spread of dips {np.std([d for d, _, _ in fake])*1000:.1f}, passes {false:.0%} without and {caught:.0%} with a 3% dip")
    chosen = min(scatter, key=scatter.get)
    print(f"the test uses aperture {chosen}")
    if sys.argv[1:] == ["stars"]:
        return
    outside = mc.expected(mjd)
    for a, column in APERTURES.items():
        zero, _ = calibrated[a]
        light = np.full(len(frames), np.nan)
        for k, f in enumerate(frames):
            found = find(f, *places[k], column, 3.)
            if k in zero and found and not crowded(sky, *places[k]):
                light[k] = found[0]-zero[k]
        print(f"\naperture {a}{' (the test)' if a == chosen else ''}: Makemake measured in {np.isfinite(light).sum()} of {len(frames)} frames, {np.isfinite(light[np.floor(mjd) == CROSSING]).sum()} of the crossing")
        for name, options in {"spin of one wave" + (" (the test)" if a == chosen else ""): {}, "spin of two waves": dict(waves=2), "spin from Gaia and Pan-STARRS": dict(model=outside-distance),
                              "detector 8 only": dict(only=8)}.items():
            j = judge(mjd, ccd, light-distance, phase, time, **options)
            if j is None:
                print(f"  {name}: too few nights")
                continue
            print(f"  {name}: {j['dip']*1000:+.1f} ± {j['error']*1000:.1f} mmag, frames {(j['frames']*1000).round(1)}, {len(j['others'])} other nights, "
                  f"{(j['others'] >= j['dip']).sum()} as faint, faintest {j['others'].max()*1000:+.1f}: {j['verdict']}")
            if a == chosen and not options:
                print("    other nights:", " ".join(f"{d}:{x*1000:+.0f}" for d, x in zip(j["days"], j["others"])))


if __name__ == "__main__":
    main()
