"""Was Makemake fainter on 1 June 2014, while its moon was due in front, than on 22 and 23 June? (docs/makemake-moon-cfht-plan.md)

    .venv/bin/python -B scripts/binaries/moon_cfht.py stars    # calibrate on field stars; does not measure Makemake
    .venv/bin/python -B scripts/binaries/moon_cfht.py          # the test

Images: data/binaries/makemake/cfht/<product>p_<chip>.fits.fz. Star brightnesses: Pan-STARRS means, saved in cfht_stars.json.
"""

from __future__ import annotations

import json
import sys
import warnings
from dataclasses import dataclass
from pathlib import Path

import numpy as np
from astropy.io import fits
from astropy.wcs import WCS

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from scripts.binaries import moon_dip as md  # noqa: E402
from scripts.binaries import moon_events as me  # noqa: E402
from scripts.binaries import moon_orbit as mo  # noqa: E402

FRAMES = {"1717083": "ccd03", "1717084": "ccd12", "1717085": "ccd12", "1721567": "ccd13", "1721568": "ccd22", "1721778": "ccd17"}
CROSSING = ("1717083", "1717084", "1717085")
IMAGES, STARS = md.DATA/"cfht", md.DATA/"cfht_stars.json"
MAUNA_KEA = "568@399"
APERTURE, SKY = 12, (20, 35)                 # pixels of 0.187 arcsec
OTHER_APERTURES = (8, 16)
SHAPE, SHAPE_LIMIT = (4, 12), .02            # light between these radii, in magnitudes, may differ this much from the frame's usual star
FULL = 55000                                 # ADU, near saturation
BRIGHT, FAINT = 15., 18.5                    # Pan-STARRS r of the calibration stars
COLOUR = .57                                 # Makemake's g-r in Pan-STARRS
MODEL_ERROR = .004                           # mag, for the change expected from spin and phase between the two dates


@dataclass(frozen=True)
class Frame:
    name: str
    mjd: float                               # middle of the exposure
    image: np.ndarray                        # only the light-sensitive part is finite
    wcs: WCS


def load(name, chip):
    with fits.open(IMAGES/f"{name}p_{chip}.fits.fz") as f, warnings.catch_warnings():
        warnings.simplefilter("ignore")
        header, image = f[1].header, f[1].data.astype(float)
        x0, x1, y0, y1 = (int(v) for part in header["DATASEC"].strip("[]").split(",") for v in part.split(":"))
        light = np.full(image.shape, np.nan)
        light[y0-1:y1, x0-1:x1] = image[y0-1:y1, x0-1:x1]
        light[light <= 0] = np.nan           # masked columns
        return Frame(name, f[0].header["MJD-OBS"]+f[0].header["EXPTIME"]/172800, light, WCS(header))


def disk(row, col, size, radius):
    """Share of each pixel inside the aperture, from 5 x 5 points per pixel."""
    fine = (np.arange(5)-2)/5
    y = (np.arange(size)[:, None]+fine).ravel()-row
    x = (np.arange(size)[:, None]+fine).ravel()-col
    inside = (y[:, None]**2+x[None]**2 < radius**2).astype(float)
    return inside.reshape(size, 5, size, 5).mean((1, 3))


def brightness(image, x, y, radii=(APERTURE,), reach=12):
    """Instrumental magnitudes and the centre, or None when the source is near an edge, a bad pixel or saturation."""
    for _ in range(4):                       # centroid in a shrinking window
        col, row, half = round(x), round(y), SKY[1]+3
        if not (half <= row < image.shape[0]-half and half <= col < image.shape[1]-half):
            return None
        box = image[row-half:row+half+1, col-half:col+half+1]
        yy, xx = np.mgrid[-half:half+1, -half:half+1]
        ring = np.hypot(yy-(y-row), xx-(x-col))
        rim = box[(ring > SKY[0]) & (ring < SKY[1])]
        if np.isnan(box[ring < SKY[0]]).any() or np.isnan(rim).mean() > .3:
            return None
        sky = clipped_mean(rim[np.isfinite(rim)])
        near = np.where(ring < reach, box-sky, 0)
        if reach == 12:
            peak = np.unravel_index(near.argmax(), near.shape)
            x, y, reach = col+peak[1]-half, row+peak[0]-half, 6
            continue
        near = near.clip(0)
        x, y = col+(near*xx).sum()/near.sum(), row+(near*yy).sum()/near.sum()
    if box[ring < 6].max() > FULL:
        return None
    flux = [((np.nan_to_num(box)-sky)*disk(y-row+half, x-col+half, 2*half+1, r)).sum() for r in radii]
    return None if min(flux) <= 0 else (-2.5*np.log10(flux), x, y)


def clipped_mean(values):
    for _ in range(6):
        middle, wide = np.median(values), 1.4826*np.median(abs(values-np.median(values)))
        values = values[abs(values-middle) < 3*max(wide, 1e-9)]
    return values.mean()


def fetch_stars():
    out = {}
    for name, chip in FRAMES.items():
        frame = load(name, chip)
        ra, dec = frame.wcs.all_pix2world([[frame.image.shape[1]/2, frame.image.shape[0]/2]], 0)[0]
        out[name] = md.catalogue("mean.json", ra=ra, dec=dec, radius=.14, pagesize=6000, columns="[raMean,decMean,gMeanPSFMag,rMeanPSFMag,rMeanKronMag,rMeanPSFMagErr,nr,ng]",
                                 **{"rMeanPSFMag.min": 13, "rMeanPSFMag.max": 22, "nr.min": 3})
    STARS.write_text(json.dumps(out))


def good_stars(rows):
    """Single point sources without a neighbour within 6 arcsec that adds more than 1% of the light."""
    rows = [r for r in rows if r["rMeanPSFMag"] > 0]
    ra, dec, r = (np.array([row[k] for row in rows]) for k in ("raMean", "decMean", "rMeanPSFMag"))
    out = []
    for k, row in enumerate(rows):
        if not (BRIGHT < r[k] < FAINT and row["ng"] >= 3 and row["gMeanPSFMag"] > 0 and -.15 < row["rMeanPSFMag"]-row["rMeanKronMag"] < .05 and row["rMeanPSFMagErr"] < .02):
            continue
        apart = 3600*np.hypot((ra-ra[k])*np.cos(np.radians(dec[k])), dec-dec[k])
        if not ((apart > .7) & (apart < 6) & (r < r[k]+5)).any() and -.1 < row["gMeanPSFMag"]-row["rMeanPSFMag"] < 1.2:
            out.append(row)
    return out


def shift_of(frame, stars):
    """Pixel error of the header position, from the densest group of star offsets."""
    offsets = []
    for s in stars:
        x, y = frame.wcs.all_world2pix([[s["raMean"], s["decMean"]]], 0)[0]
        found = brightness(frame.image, x, y)
        if found:
            offsets.append((found[1]-x, found[2]-y))
    offsets = np.array(offsets)
    crowd = [(np.hypot(*(offsets-o).T) < 2).sum() for o in offsets]
    near = np.hypot(*(offsets-offsets[np.argmax(crowd)]).T) < 2
    return np.median(offsets[near], axis=0)


def star_table(frames, catalogue, radius):
    """Instrumental minus catalogue magnitude and colour of every clean star in every frame, the header shifts and the usual shape."""
    table, shifts, shapes = {}, {}, {}
    for f in frames:
        stars = good_stars(catalogue[f.name])
        shifts[f.name] = dx, dy = shift_of(f, stars)
        rows = []
        for s in stars:
            x, y = f.wcs.all_world2pix([[s["raMean"], s["decMean"]]], 0)[0]
            found = brightness(f.image, x+dx, y+dy, (radius, *SHAPE), reach=8)
            if found and np.hypot(found[1]-x-dx, found[2]-y-dy) < 3:
                rows.append((found[0][0]-s["rMeanPSFMag"], s["gMeanPSFMag"]-s["rMeanPSFMag"], shape(found[0])))
        rows = np.array(rows)
        shapes[f.name] = np.median(rows[:, 2])
        table[f.name] = rows[abs(rows[:, 2]-shapes[f.name]) < SHAPE_LIMIT]
    return table, shifts, shapes


def shape(magnitudes):
    """Light between the two shape radii. A cosmic ray or a faint neighbour changes it."""
    return magnitudes[-2]-magnitudes[-1]


def calibrate(table):
    """One zero point per frame and one colour slope, without outliers. Returns zero points at Makemake's colour and star misses."""
    names = list(table)
    y = np.concatenate([table[n][:, 0] for n in names])
    A = np.column_stack([np.repeat(np.eye(len(names)), [len(table[n]) for n in names], axis=0), np.concatenate([table[n][:, 1] for n in names])-COLOUR])
    keep = np.ones(len(y), bool)
    for _ in range(8):
        c = np.linalg.lstsq(A[keep], y[keep], rcond=None)[0]
        miss = y-A@c
        keep = abs(miss) < 3*1.4826*np.median(abs(miss[keep]))
    of = np.repeat(np.arange(len(names)), [len(table[n]) for n in names])
    return dict(zip(names, c)), c[-1], {n: miss[(of == k) & keep] for k, n in enumerate(names)}


def frame_errors(misses):
    """Error of one source in one frame: the scatter of single stars, with the zero point's own error."""
    return {n: np.std(m, ddof=1)*np.sqrt(1+1/len(m)) for n, m in misses.items()}


def expected(mjd, waves=1):
    """Makemake's relative brightness on each date without a crossing: distance, phase angle and spin, from Gaia and Pan-STARRS."""
    earth, sun = me.makemake_from("500@399"), me.makemake_from("500@10")
    t, band, mag, err = md.read("psf")
    distance, phase, light = md.geometry(t, earth, sun)
    crossing = (band == "i") & (t.astype(int) == md.CROSSING)
    now = np.asarray(mjd)
    d2, p2, l2 = md.geometry(now, earth, sun)
    T, B = np.r_[t-light, now-l2]-57000, np.r_[band, np.full(len(now), "gaia")]
    M, E, P = np.r_[mag-distance, np.zeros(len(now))], np.r_[err, np.full(len(now), .01)], np.r_[phase, p2]
    _, _, fainter = md.spin_fit(T, B, M, E, P, np.r_[~crossing, np.zeros(len(now), bool)], waves, md.SPIN[waves])
    return d2-fainter[len(t):]


def verdict(difference, error, crossing, comparison):
    """The frozen rule. Magnitudes; positive means fainter during the crossing."""
    if error > .012:
        return "inconclusive: the measurement is too coarse"
    if difference >= 3*error and .010 <= difference <= .080 and min(crossing) > np.mean(comparison):
        return "PASS: fainter during the predicted crossing"
    if difference < .010 and difference+2*error < .025:
        return "FAIL: no dip of the expected size"
    return "inconclusive"


def makemake_position(mjd):
    rows = mo.horizons(EPHEM_TYPE="'OBSERVER'", CENTER=f"'{MAUNA_KEA}'", TLIST=",".join(f"'{t+2400000.5:.6f}'" for t in mjd), TIME_TYPE="'UT'", QUANTITIES="'1'",
                       ANG_FORMAT="'DEG'", EXTRA_PREC="'YES'", CAL_FORMAT="'JD'")
    return [(float(r[3]), float(r[4])) for r in rows]


def main():
    frames = [load(n, c) for n, c in FRAMES.items()]
    if not STARS.exists():
        fetch_stars()
    catalogue = json.loads(STARS.read_text())
    places = makemake_position([f.mjd for f in frames])
    model = {w: expected([f.mjd for f in frames], w) for w in (1, 2)}
    for radius in (APERTURE, *OTHER_APERTURES):
        table, shifts, shapes = star_table(frames, catalogue, radius)
        zero, slope, misses = calibrate(table)
        errors = frame_errors(misses)
        print(f"\naperture {radius} pixels{' (the test)' if radius == APERTURE else ''}: colour slope {slope:+.3f}")
        for f in frames:
            print(f"  {f.name} header off by {shifts[f.name].round(1)} px, {len(misses[f.name])} stars, single-star scatter {np.std(misses[f.name])*1000:.1f} mmag")
        if sys.argv[1:] == ["stars"]:
            continue
        for waves, clear in model.items():
            rest = {}
            for f, (ra, dec), m in zip(frames, places, clear):
                x, y = f.wcs.all_world2pix([[ra, dec]], 0)[0]+shifts[f.name]
                found = brightness(f.image, x, y, (radius, *SHAPE), reach=8)
                if found is None or abs(shape(found[0])-shapes[f.name]) > SHAPE_LIMIT:
                    print(f"  {f.name}: Makemake cannot be measured" if found is None else f"  {f.name}: dropped, other light in the aperture ({shape(found[0]):.3f} against {shapes[f.name]:.3f})")
                    continue
                rest[f.name] = found[0][0]-zero[f.name]-m
                if waves == 1:
                    print(f"  {f.name} MJD {f.mjd:.4f}: r {found[0][0]-zero[f.name]:.4f} ± {errors[f.name]:.4f}, {np.hypot(found[1]-x, found[2]-y)*.187:.2f} arcsec from the prediction")
            if min(sum((n in CROSSING) == side for n in rest) for side in (True, False)) < 2:
                print("  inconclusive: fewer than two frames on one side")
                continue
            dark = [rest[n] for n in rest if n in CROSSING]
            clean = [rest[n] for n in rest if n not in CROSSING]
            middle = np.mean(clean)
            error = np.linalg.norm([*(np.sqrt(sum(errors[n]**2 for n in rest if (n in CROSSING) == side))/len(group) for side, group in ((True, dark), (False, clean))), MODEL_ERROR])
            print(f"  spin with {waves} wave(s): 1 June {((np.array(dark)-middle)*1000).round(1)}, 22-23 June {((np.array(clean)-middle)*1000).round(1)} mmag; "
                  f"difference {np.mean(dark)*1000-middle*1000:+.1f} ± {error*1000:.1f} mmag: {verdict(np.mean(dark)-middle, error, dark, clean)}")


if __name__ == "__main__":
    main()
