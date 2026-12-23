"""Measure the zero point of every DES exposure from DES DR2 stars, before its maps are built.

The archive's own MAGZERO is not used. South of Pan-STARRS it is tied to Gaia or USNO-B1, and in E1 that makes i 0.4 mag and
z 0.7 mag too bright (measured 23 December 2026). An exposure with too few stars stops the run.
Stars and measurements are kept in data/common/zero_points/.
"""
from __future__ import annotations

from collections import defaultdict
from concurrent.futures import ThreadPoolExecutor
from contextlib import nullcontext
import csv
from functools import lru_cache
import hashlib
import inspect
import io
import json
import os
from pathlib import Path
from threading import Lock
import warnings

import numpy as np

STORE = Path(__file__).resolve().parents[3] / "data/common/zero_points"
VIZIER = "https://vizier.cfa.harvard.edu/viz-bin/asu-tsv"
FIELDS = dict(s1=(42.82, 0.), s2=(41.19, -.99), x1=(34.48, -4.93), x2=(35.66, -6.41), x3=(36.45, -4.6),
              c1=(54.27, -27.11), c2=(54.27, -29.09), c3=(52.65, -28.1), e1=(7.87, -43.01))
REACH, BOX = 1.3, 174  # degrees from a field centre to its outer CCDs; arcmin on a side of the star list
MOST_ROWS = 100_000

BRIGHT, FAINT = 16.8, 19.8
APERTURE, SKY = 15, (18, 24)  # radii in CCD pixels
STAMP = 24
ALONE = 30  # pixels to the next catalogue star
SATURATED = 30_000  # counts
LOW_WEIGHT = 6  # mask value that also covers the centres of good bright stars in sharp images
CHIPS, FEWEST_STARS, FEWEST_ON_CHIP = 6, 15, 5
SUSPECT = .15  # mag between header and measurement

_y, _x = np.mgrid[-STAMP:STAMP+1, -STAMP:STAMP+1]
_radius = np.hypot(_x, _y)
IN_APERTURE = _radius <= APERTURE
_loading = Lock()
IN_SKY = (_radius > SKY[0]) & (_radius <= SKY[1])


def separation(ra, dec, ra0, dec0):
    return np.hypot((np.asarray(ra) - ra0) * np.cos(np.radians(dec0)), np.asarray(dec) - dec0)


def field_of(ra, dec):
    """Name of the DES field that covers a position, or None."""
    near = min(FIELDS, key=lambda f: separation(ra, dec, *FIELDS[f]))
    return near if separation(ra, dec, *FIELDS[near]) <= REACH else None


def star_box(ra, dec, side):
    """Rows of DES DR2 stars in a square box, side in arcmin."""
    import requests

    answer = requests.get(VIZIER, timeout=300, params={
        "-source": "II/371/des_dr2", "-c": f"{ra:.4f}{dec:+.4f}", "-c.bm": f"{side}x{side}",
        "-out": "RA_ICRS,DE_ICRS,rmagPSF,imagPSF,zmagPSF", "ClCoad": "0..1", "imagPSF": "15..20.5", "-out.max": str(MOST_ROWS)})
    answer.raise_for_status()
    rows = [r for r in csv.reader(io.StringIO(answer.text), delimiter="\t") if len(r) == 5 and r[0].strip()[:1].isdigit()]
    if not 100 < len(rows) < MOST_ROWS:
        raise ValueError(f"unexpected star list at {ra:.2f} {dec:+.2f}: {len(rows)} rows")
    return [[float(v) if v.strip() else np.nan for v in row] for row in rows]


def download_stars(field):
    """The star list in nine boxes, which the server answers much faster than one large box."""
    ra, dec = FIELDS[field]
    side = BOX/3
    boxes = [((ra + i*side/60/np.cos(np.radians(dec))) % 360, dec + j*side/60, side + 2) for i in (-1, 0, 1) for j in (-1, 0, 1)]
    with ThreadPoolExecutor(3) as pool:
        rows = [row for found in pool.map(lambda box: star_box(*box), boxes) for row in found]
    return np.unique(np.array(rows), axis=0)


def stars(field):
    """ra, dec and the r, i and z magnitudes of the field's stars, downloaded once."""
    with _loading:
        return _stars(field)


@lru_cache
def _stars(field):
    path = STORE / f"stars_{field}.npy"
    if not path.is_file():
        print(f"fetching DES DR2 stars of {field}", flush=True)
        STORE.mkdir(parents=True, exist_ok=True)
        part = path.with_suffix(f".{os.getpid()}.npy")
        np.save(part, download_stars(field))
        part.replace(path)
    return np.load(path)


@lru_cache
def decoder():
    from v20_decode import Decoder

    return Decoder()


def mask_of(path):
    mask = path.with_name(path.name.replace("_img.fits", "_dqm.fits"))
    return mask if mask.is_file() else None


def pixels(path):
    """Counts of a CCD, and where its mask is set. Astropy, about ten times slower, reads what the native decoder declines."""
    from astropy.io import fits

    mask = mask_of(path)
    with _loading:
        native = decoder()
    image = native.read(path)
    flagged = native.read(path, mask) if mask else image
    if image is not None and flagged is not None:
        return image, np.isnan(flagged)
    with fits.open(path) as f:
        image = f[1].data.astype(np.float32)
    if mask is None:
        return image, np.zeros(image.shape, bool)
    with fits.open(mask) as f:
        return image, f[1].data != 0


def measure_chip(path, band):
    """Median zero point of a CCD, or None, and the number of stars behind it. A CCD without a mask file is accepted."""
    from astropy.io import fits
    from astropy.wcs import WCS

    from field_strips import headers

    image, flagged = pixels(path)
    ny, nx = image.shape
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        wcs = WCS(headers(path)[1])
        ra, dec = (float(v) for v in wcs.all_pix2world([[nx/2, ny/2]], 0)[0])
        field = field_of(ra, dec)
        if field is None:
            raise ValueError(f"{path.name} is outside the DES fields, at {ra:.2f} {dec:+.2f}")
        table = stars(field)
        table = table[separation(table[:, 0], table[:, 1], ra, dec) < .25]
        x, y = wcs.all_world2pix(table[:, 0], table[:, 1], 0, quiet=True)
    mag = table[:, 2 + "riz".index(band)]
    edge = STAMP + 2
    inside = (x > edge) & (x < nx-edge) & (y > edge) & (y < ny-edge)
    mask = mask_of(path)
    found = []
    with fits.open(mask) if mask else nullcontext() as mask_file:
        for i in np.flatnonzero(inside & (mag > BRIGHT) & (mag < FAINT)):
            if np.sum(np.hypot(x-x[i], y-y[i]) < ALONE) > 1:
                continue
            row, column = int(round(y[i])), int(round(x[i]))
            box = np.s_[row-STAMP:row+STAMP+1, column-STAMP:column+STAMP+1]
            stamp, bad = image[box], flagged[box]
            if bad.any():  # rows of the mask are slow to read, so only here
                bad = bad & (mask_file[1].section[box] != LOW_WEIGHT)
            bad = bad | (stamp > SATURATED)
            sky = IN_SKY & ~bad
            if bad[IN_APERTURE].any() or sky.sum() < IN_SKY.sum()/2:
                continue
            counts = stamp[IN_APERTURE].sum(dtype=float) - np.median(stamp[sky])*IN_APERTURE.sum()
            if counts > 0:
                found.append(mag[i] + 2.5*np.log10(counts))
    return (float(np.median(found)), len(found)) if len(found) >= FEWEST_ON_CHIP else (None, len(found))


_MEASURING = inspect.getsource(measure_chip)


def measure_chips(jobs):
    """measure_chip() of many (path, band). A CCD is measured again only if its file or the measuring rule changed."""
    store = STORE / "chips.json"
    known = json.loads(store.read_text()) if store.is_file() else {}
    settings = BRIGHT, FAINT, APERTURE, SKY, ALONE, SATURATED, LOW_WEIGHT, FEWEST_ON_CHIP
    rule = hashlib.sha1((_MEASURING + repr(settings)).encode()).hexdigest()[:12]

    def identity(path):
        real = path.resolve()
        stat = real.stat()
        return str(real), [stat.st_size, stat.st_mtime_ns, rule]

    ids = [identity(path) for path, _ in jobs]
    todo = [i for i, (name, stamp) in enumerate(ids) if known.get(name, [None])[0] != stamp]
    if todo:
        with ThreadPoolExecutor(8) as pool:
            for i, result in zip(todo, pool.map(lambda i: measure_chip(*jobs[i]), todo)):
                known[ids[i][0]] = [ids[i][1], *result]
        STORE.mkdir(parents=True, exist_ok=True)
        part = store.with_suffix(f".{os.getpid()}.part")
        part.write_text(json.dumps(known))
        part.replace(store)
    return [tuple(known[name][1:]) for name, _ in ids]


def spread_out(paths, n):
    paths = sorted(paths)
    return [paths[i] for i in sorted({round(k) for k in np.linspace(0, len(paths)-1, min(n, len(paths)))})]


def combine(chips):
    """Zero point of an exposure from its measured CCDs, or None with too few stars."""
    good = [zero for zero, _ in chips if zero is not None]
    return float(np.median(good)) if sum(n for zero, n in chips if zero is not None) >= FEWEST_STARS else None


def measure(exposures):
    """{exposure key: zero point} from {key: (band, [CCD image paths])}."""
    zeros = {}
    for chosen in (lambda paths: spread_out(paths, CHIPS), sorted):  # every CCD only where a few do not do
        jobs = [(key, path) for key, (_, paths) in exposures.items() if zeros.get(key) is None for path in chosen(paths)]
        chips = defaultdict(list)
        for (key, _), result in zip(jobs, measure_chips([(path, exposures[key][0]) for key, path in jobs])):
            chips[key].append(result)
        zeros |= {key: combine(found) for key, found in chips.items()}
    failed = sorted(key for key in exposures if zeros.get(key) is None)
    if failed:
        raise ValueError(f"too few DES stars to calibrate {len(failed)} of {len(exposures)} exposures: {', '.join(failed[:5])}")
    return zeros


def report(name, exposures, zeros):
    """Print header minus measured zero points by band. A difference is only a warning, since the measured value is used."""
    from field_strips import header_zero_point

    by_band = defaultdict(list)
    for key, (band, paths) in exposures.items():
        value = header_zero_point(paths[0])
        by_band[band].append(np.nan if value is None else float(value) - zeros[key])
    for band, differences in sorted(by_band.items()):
        d = np.array(differences)
        known = d[np.isfinite(d)]
        text = f"{name} {band}: {len(d)} exposures calibrated on DES stars"
        if len(known):
            text += f", header minus measured {np.median(known):+.2f} ({known.min():+.2f} to {known.max():+.2f})"
        if len(known) < len(d):
            text += f", {len(d)-len(known)} without a header value"
        print(("WARNING: " if len(known) and abs(np.median(known)) > SUSPECT else "") + text, flush=True)


def in_folder(plan, raw):
    """The exposures of a plan.json whose CCDs are in one folder, as measure() takes them."""
    return {key: (im["ifilter"][0], [Path(raw)/f"{key}_{chip}_img.fits" for _, chip in chips]) for key, im, _, chips in plan}


def calibrate(name, exposures):
    """Measure, report and return the zero points of a layer's exposures, as measure()."""
    zeros = measure(exposures)
    report(name, exposures, zeros)
    return zeros
