"""Measure the zero point of every exposure from catalogue stars, before its maps are built.

The archive's own MAGZERO is not used. In E1 it makes i 0.4 mag and z 0.7 mag too bright, and in Planet X2 field f209-01 it
makes VR 0.2 to 0.6 mag too bright (measured 23 December 2026). An exposure with too few stars is never used.
DES fields use DES DR2 stars, Planet X2 fields Pan-STARRS stars. Star lists and measurements are kept in
data/common/zero_points/, and star_lists_for() fetches a list while the images of its field are fetched.
"""
from __future__ import annotations

from collections import defaultdict
from concurrent.futures import ThreadPoolExecutor
from contextlib import contextmanager
import csv
from functools import lru_cache
import hashlib
import inspect
import json
import os
from pathlib import Path
from threading import Lock, Thread
from time import sleep
import warnings

import numpy as np

DATA = Path(__file__).resolve().parents[3] / "data"
STORE = DATA / "common/zero_points"
X2_FIELDS = DATA / "planet_x2/band_coverage/next_fields.csv"
VIZIER = "https://vizier.cfa.harvard.edu/viz-bin/asu-tsv"
DES_FIELDS = dict(s1=(42.82, 0.), s2=(41.19, -.99), x1=(34.48, -4.93), x2=(35.66, -6.41), x3=(36.45, -4.6),
                  c1=(54.27, -27.11), c2=(54.27, -29.09), c3=(52.65, -28.1), e1=(7.87, -43.01))
REACH, BOX = 1.5, 174  # degrees from a field centre to its outermost CCDs; arcmin on a side of the star list
MOST_ROWS = 100_000
RETRY_AFTER = 2, 4, 8, 16, 30  # seconds

BANDS = "rizgV"  # columns of a star list after ra and dec. DES lists stop at z.
BRIGHT, FAINT = 16.8, 19.8
APERTURE, SKY = 15, (18, 24)  # radii in CCD pixels
STAMP = 24
ALONE = 30  # pixels to the next catalogue star
SATURATED = 30_000  # counts
LOW_WEIGHT = 6  # mask value that also covers the centres of good bright stars in sharp images
FLAGGED = .2  # share of stars touched by the mask above which its values are read
CHIPS, FEWEST_STARS, FEWEST_ON_CHIP = 3, 15, 5
SUSPECT = .15  # mag between header and measurement

_y, _x = np.mgrid[-STAMP:STAMP+1, -STAMP:STAMP+1]
_radius = np.hypot(_x, _y)
IN_APERTURE = _radius <= APERTURE
IN_SKY = (_radius > SKY[0]) & (_radius <= SKY[1])
_loading = Lock()


def separation(ra, dec, ra0, dec0):
    return np.hypot((np.asarray(ra) - ra0) * np.cos(np.radians(dec0)), np.asarray(dec) - dec0)


@lru_cache
def fields():
    """Centre of every field that has a star list."""
    planned = csv.DictReader(X2_FIELDS.open()) if X2_FIELDS.is_file() else ()
    return DES_FIELDS | {r["name"]: (float(r["ra"]), float(r["dec"])) for r in planned}


def field_of(ra, dec):
    """Name of the field that covers a position, or None."""
    near = min(fields(), key=lambda f: separation(ra, dec, *fields()[f]))
    return near if separation(ra, dec, *fields()[near]) <= REACH else None


def bands_of(field):
    return BANDS[:3] if field in DES_FIELDS else BANDS


def vizier(ra, dec, side, columns, **limits):
    """Rows of a square box, side in arcmin. The server often has no connection for a moment, and says so in a normal answer."""
    import requests

    for wait in (*RETRY_AFTER, None):
        try:
            answer = requests.get(VIZIER, timeout=300, params={
                "-c": f"{ra:.4f}{dec:+.4f}", "-c.bm": f"{side}x{side}", "-out": ",".join(columns), "-out.max": str(MOST_ROWS), **limits})
            answer.raise_for_status()
            rows = [r for r in csv.reader(answer.text.splitlines(), delimiter="\t") if len(r) == len(columns) and r[0].strip()[:1].isdigit()]
            if not answer.text.endswith("\n\n") or not 20 < len(rows) < MOST_ROWS:
                raise ValueError(f"unexpected star list at {ra:.2f} {dec:+.2f}: {len(rows)} rows")
            return [[float(v) if v.strip() else np.nan for v in row] for row in rows]
        except (requests.RequestException, ValueError):
            if wait is None:
                raise
            sleep(wait)


def des_stars(ra, dec, side):
    return np.array(vizier(ra, dec, side, ("RA_ICRS", "DE_ICRS", "rmagPSF", "imagPSF", "zmagPSF"),
                           **{"-source": "II/371/des_dr2", "ClCoad": "0..1", "imagPSF": "15..20.5"}))


def pan_starrs_stars(ra, dec, side):
    return decam_magnitudes(np.array(vizier(ra, dec, side, ("RAJ2000", "DEJ2000", "gmag", "rmag", "imag", "zmag", "iKmag"),
                                            **{"-source": "II/349/ps1", "rmag": "14..20.5", "Nd": ">5"})))


def decam_magnitudes(table):
    """Pan-STARRS ra, dec, g, r, i, z and Kron i as a star list. Galaxies and very red or blue stars stay without magnitudes,
    so that they still count as neighbours.

    The g, r, i and z terms are fitted to DES DR2 stars in S1, with 0.01 mag scatter. VR counts follow the Pan-STARRS r
    magnitude to 0.01 mag at these colours, from 25,833 measurements of stars in f209-01."""
    ra, dec, g, r, i, z, kron = table.T
    colour = g - r
    magnitudes = np.array([r - .093*colour + .009, i - .071*colour + .024, z - .087*colour + .015, g + .049*colour + .013, r])
    magnitudes[:, ~((colour > .2) & (colour < .9) & (i - kron < .05))] = np.nan
    return np.column_stack((ra, dec, *magnitudes))


def download_stars(field):
    """The star list in small boxes, which the server answers much faster than one large box."""
    ra, dec = fields()[field]
    source, n = (des_stars, 3) if field in DES_FIELDS else (pan_starrs_stars, 6)
    side = BOX/n
    steps = np.arange(n) - (n-1)/2
    boxes = [((ra + i*side/60/np.cos(np.radians(dec))) % 360, dec + j*side/60, side + 2) for i in steps for j in steps]
    with ThreadPoolExecutor(4) as pool:
        found = list(pool.map(lambda box: source(*box), boxes))
    return np.unique(np.concatenate(found), axis=0)


def stars(field):
    """ra, dec and magnitudes in bands_of(field) of the field's stars, downloaded once."""
    with _loading:
        return _stars(field)


@lru_cache
def _stars(field):
    path = STORE / f"stars_{field}.npy"
    if not path.is_file():
        print(f"fetching the star list of {field}", flush=True)
        STORE.mkdir(parents=True, exist_ok=True)
        part = path.with_suffix(f".{os.getpid()}.npy")
        np.save(part, download_stars(field))
        part.replace(path)
    return np.load(path)


@contextmanager
def star_lists_for(paths):
    """Fetch the star lists of the fields these image paths belong to while the block fetches the images."""
    names = {part.removeprefix("des_") for path in paths for part in Path(path).parts}
    wanted = sorted(f for f in names & set(fields()) if not (STORE / f"stars_{f}.npy").is_file())

    def fetch():
        for field in wanted:
            try:
                stars(field)
            except Exception as error:  # the images are still good, and the search fetches the list again
                print(f"WARNING: no star list of {field} yet: {error}", flush=True)

    thread = Thread(target=fetch)
    thread.start()
    try:
        yield
    finally:
        thread.join()


@lru_cache
def _decoder():
    from v20_decode import Decoder

    return Decoder()


def mask_of(path):
    mask = path.with_name(path.name.replace("_img.fits", "_dqm.fits"))
    return mask if mask.is_file() else None


def pixels(path, keep=None):
    """Counts of a CCD, NaN where its mask is set to anything but keep. Reading the mask's values takes much longer."""
    from astropy.io import fits

    mask = mask_of(path)
    with _loading:
        native = _decoder()
    image = native.read(path, mask if keep is None else None)
    if image is None:
        with fits.open(path) as f:
            image = f[1].data.astype(np.float32)
    elif keep is None:
        return image
    if mask:
        with fits.open(mask) as f:
            image[(f[1].data != 0) & (f[1].data != keep)] = np.nan
    return image


def brightness(image, x, y):
    """Sky-subtracted counts of stars at whole-pixel positions. NaN where the aperture, or half the sky, has bad pixels."""
    stamps = image[y[:, None, None] + _y, x[:, None, None] + _x]
    stamps[stamps > SATURATED] = np.nan
    sky = np.sort(stamps[:, IN_SKY], axis=1)  # NaN last
    good = np.isfinite(sky).sum(1)
    n = np.maximum(good, 1)
    rows = np.arange(len(sky))
    level = (sky[rows, (n-1)//2].astype(float) + sky[rows, n//2])/2
    counts = stamps[:, IN_APERTURE].sum(1, dtype=float) - level*IN_APERTURE.sum()
    return np.where(good >= IN_SKY.sum()/2, counts, np.nan)


def centre_of(path):
    """Header, sky projection and central position of a CCD."""
    from astropy.wcs import WCS

    from field_strips import headers

    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        header = headers(path)[1]
        wcs = WCS(header)
        ra, dec = wcs.all_pix2world([[header["NAXIS1"]/2, header["NAXIS2"]/2]], 0)[0]
    return header, wcs, float(ra), float(dec)


def measure_chip(path, band, field):
    """Median zero point of a CCD, or None, and the number of stars behind it. A CCD without a mask file is accepted."""
    if band not in bands_of(field):
        raise ValueError(f"the star list of {field} has no {band} magnitudes")
    header, wcs, ra, dec = centre_of(path)
    nx, ny = header["NAXIS1"], header["NAXIS2"]
    table = stars(field)
    table = table[separation(table[:, 0], table[:, 1], ra, dec) < .25]
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        x, y = wcs.all_world2pix(table[:, 0], table[:, 1], 0, quiet=True)
    edge = STAMP + 2
    inside = (x > edge) & (x < nx-edge) & (y > edge) & (y < ny-edge)
    x, y, mag = x[inside], y[inside], table[inside, 2 + BANDS.index(band)]
    chosen = np.flatnonzero((mag > BRIGHT) & (mag < FAINT))
    chosen = chosen[(np.hypot(x[chosen, None] - x, y[chosen, None] - y) < ALONE).sum(1) == 1]
    if not len(chosen):
        return None, 0
    column, row = np.rint(x[chosen]).astype(int), np.rint(y[chosen]).astype(int)
    counts = brightness(pixels(path), column, row)
    if np.isnan(counts).mean() > FLAGGED and mask_of(path):
        counts = brightness(pixels(path, keep=LOW_WEIGHT), column, row)
    good = counts > 0
    if good.sum() < FEWEST_ON_CHIP:
        return None, int(good.sum())
    return float(np.median(mag[chosen][good] + 2.5*np.log10(counts[good]))), int(good.sum())


_RULE = hashlib.sha1("".join((
    *map(inspect.getsource, (measure_chip, centre_of, brightness, pixels, decam_magnitudes)),
    repr((BRIGHT, FAINT, APERTURE, SKY, ALONE, SATURATED, LOW_WEIGHT, FLAGGED, FEWEST_ON_CHIP)))).encode()).hexdigest()[:12]


def measure_chips(jobs, field):
    """measure_chip() of many (path, band) of a field. A CCD is measured again only if its file or the measuring rule changed."""
    store = STORE / "chips.json"
    known = json.loads(store.read_text()) if store.is_file() else {}

    def identity(path):
        real = path.resolve()
        stat = real.stat()
        return str(real), [stat.st_size, stat.st_mtime_ns, _RULE]

    ids = [identity(path) for path, _ in jobs]
    todo = [i for i, (name, stamp) in enumerate(ids) if known.get(name, [None])[0] != stamp]
    if todo:
        with ThreadPoolExecutor(8) as pool:
            for i, result in zip(todo, pool.map(lambda i: measure_chip(*jobs[i], field), todo)):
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


def field_seen_by(exposures):
    """The field these exposures point at, from the middle of some of their CCDs."""
    paths = [path for _, chips in exposures.values() for path in chips]
    ra, dec = np.median([centre_of(path)[2:] for path in spread_out(paths, 40)], axis=0)
    field = field_of(ra, dec)
    if field is None:
        raise ValueError(f"no star list covers {ra:.2f} {dec:+.2f}")
    return field


def measure(exposures, field=None, may_leave_out=0.):
    """{exposure key: zero point} from {key: (band, [CCD image paths])}. One star list serves them all.

    Exposures with too few stars are clouded out or have wrong sky positions. More than a share may_leave_out of them is an
    error. Otherwise they are missing from the result, and the maps are built without them."""
    if not exposures:
        return {}
    field = field or field_seen_by(exposures)
    zeros = {}
    for chosen in (lambda paths: spread_out(paths, CHIPS), sorted):  # every CCD only where a few do not do
        jobs = [(key, path) for key, (_, paths) in exposures.items() if zeros.get(key) is None for path in chosen(paths)]
        chips = defaultdict(list)
        for (key, _), result in zip(jobs, measure_chips([(path, exposures[key][0]) for key, path in jobs], field)):
            chips[key].append(result)
        zeros |= {key: combine(found) for key, found in chips.items()}
    failed = sorted(key for key in exposures if zeros.get(key) is None)
    if failed:
        problem = f"too few stars to calibrate {len(failed)} of {len(exposures)} exposures: {', '.join(failed[:5])}"
        if len(failed) > may_leave_out*len(exposures):
            raise ValueError(problem)
        print(f"WARNING: {problem}. The maps leave them out", flush=True)
    return {key: zero for key, zero in zeros.items() if zero is not None}


def report(name, exposures, zeros):
    """Print header minus measured zero points by band. A difference is only a warning, since the measured value is used."""
    from field_strips import header_zero_point

    by_band = defaultdict(list)
    for key, zero in zeros.items():
        band, paths = exposures[key]
        value = header_zero_point(paths[0])
        by_band[band].append(np.nan if value is None else float(value) - zero)
    for band, differences in sorted(by_band.items()):
        d = np.array(differences)
        known = d[np.isfinite(d)]
        text = f"{name} {band}: {len(d)} exposures calibrated on stars"
        if len(known):
            text += f", header minus measured {np.median(known):+.2f} ({known.min():+.2f} to {known.max():+.2f})"
        if len(known) < len(d):
            text += f", {len(d)-len(known)} without a header value"
        print(("WARNING: " if len(known) and abs(np.median(known)) > SUSPECT else "") + text, flush=True)


def in_folder(plan, raw):
    """The exposures of a plan.json whose CCDs are in one folder, as measure() takes them."""
    return {key: (im["ifilter"][0], [Path(raw)/f"{key}_{chip}_img.fits" for _, chip in chips]) for key, im, _, chips in plan}


def calibrate(name, exposures, field=None, may_leave_out=0.):
    """Measure, report and return the zero points of a layer's exposures, as measure()."""
    zeros = measure(exposures, field, may_leave_out)
    report(name, exposures, zeros)
    return zeros
