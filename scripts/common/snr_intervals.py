"""How far to trust an S/N, per telescope and depth: real sources against empty places. Uses local files only.

    .venv/bin/python -B scripts/common/snr_intervals.py measure NAME    # one of SETS or OTHERS, up to two minutes
    .venv/bin/python -B scripts/common/snr_intervals.py standard        # the S/N one image needs, per telescope and depth
    .venv/bin/python -B scripts/common/snr_intervals.py table           # everything measured

Every image gets the same matched-filter S/N, taken as the evidence files take it: the best value within 0.3 arcsec.
Noise: random places that read below S/N 3 in another image, as docs/detection-standard.md asks.
Real:  sources found in one other image, with the expected S/N from the remaining images, so the image under test
       never chooses its own sample. Known TNOs at their JPL places check this for DECam. Rubin has alerts only.
"""

from __future__ import annotations

import argparse
import json
import sys
import time
import warnings
from dataclasses import dataclass
from pathlib import Path
from typing import Callable

import numpy as np
from astropy.io import fits
from astropy.wcs import WCS
from scipy import ndimage as ndi
from scipy.spatial import cKDTree

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
COIAS = ROOT / "data/planet_x2/hsc/coias_images"
OUT = ROOT / "data/common/snr_intervals"

BOX = np.arange(-0.3, 0.31, 0.1)  # arcsec, the search box of the evidence files
PLACES = 20_000  # random places per image
ENOUGH_PLACES = 5_000  # clear places a data type needs to be judged
CHANCE = 0.01  # share of empty places that may reach the mark: RANDOM_SHARE of detection_standard.py
USABLE = 20  # a data type whose mark is higher proves nothing with one image
EXPECTED_BINS = ((4, 6), (8, 12), (16, 30), (40, 80))


@dataclass
class Image:
    """P / sqrt(Q) is the S/N of a point source, P / Q its flux."""
    name: str
    band: str
    pixel: float  # arcsec
    fwhm: float  # pixels
    P: np.ndarray
    Q: np.ndarray
    to_sky: Callable
    to_pixels: Callable
    full: float  # Q without bad pixels

    def read(self, ra, dec):
        x, y = self.to_pixels(ra, dec)
        return tuple(ndi.map_coordinates(m, [y, x], order=1, cval=0) for m in (self.P, self.Q))

    def usable(self, Q):
        return Q > 0.4 * self.full


def mad(a):
    a = a[np.isfinite(a)]
    return 1.4826 * float(np.median(np.abs(a - np.median(a))))


def subtract_sky(im, size=128):
    tiles = np.array([[np.nanmedian(t) if np.isfinite(t).mean() > 0.2 else np.nan for x in range(0, im.shape[1], size) for t in [im[y:y + size:2, x:x + size:2]]]
                      for y in range(0, im.shape[0], size)])
    tiles = ndi.median_filter(np.where(np.isfinite(tiles), tiles, np.nanmedian(tiles)), 3)
    return im - ndi.zoom(tiles, (im.shape[0] / tiles.shape[0], im.shape[1] / tiles.shape[1]), order=1, grid_mode=True, mode="nearest")


def star_width(im, sigma):
    """FWHM in pixels from the area above half the peak, of the most compact bright sources."""
    smooth = ndi.gaussian_filter(np.nan_to_num(im), 1.2)
    y, x = np.nonzero((ndi.maximum_filter(smooth, 15) == smooth) & (smooth > 12 * sigma))
    inside = (x > 12) & (y > 12) & (x < im.shape[1] - 12) & (y < im.shape[0] - 12)
    widths = []
    for i, j in list(zip(y[inside], x[inside]))[:3000]:
        cut = im[i - 10:i + 11, j - 10:j + 11]
        if np.isfinite(cut).all():
            fine = ndi.zoom(cut, 3, order=1)
            widths.append(np.sqrt((fine > fine.max() / 2).sum() / 9 * 4 / np.pi))
    return float(np.percentile(widths, 30)) if len(widths) > 10 else np.nan


def make_image(name, band, im, pixel, to_sky, to_pixels, fwhm=None):
    im = subtract_sky(im.astype(np.float64))
    sigma = mad(im[::3, ::3])
    fwhm = fwhm or star_width(im, sigma)
    n = int(np.ceil(fwhm * 1.6))
    g = np.exp(-np.arange(-n, n + 1) ** 2 * 4 * np.log(2) / fwhm ** 2)
    g /= g.sum()
    ok = np.isfinite(im)

    def blur(a, k):
        return ndi.convolve1d(ndi.convolve1d(a, k, axis=0, mode="constant"), k, axis=1, mode="constant")
    return Image(name, band, pixel, fwhm, (blur(np.where(ok, im, 0), g) / sigma ** 2).astype(np.float32),
                 (blur(ok.astype(float), g * g) / sigma ** 2).astype(np.float32), to_sky, to_pixels, float((g * g).sum() ** 2 / sigma ** 2))


def by_wcs(w):
    return (lambda x, y: w.all_pix2world(x, y, 0)), (lambda ra, dec: w.all_world2pix(ra, dec, 0, quiet=True))


# ---------------------------------------------------------------- readers, one per telescope

def decam(base: str, folder: Path) -> Image:
    with fits.open(folder / f"{base}_img.fits") as q, fits.open(folder / f"{base}_dqm.fits") as m:
        head, im = q[1].header, q[1].data.astype(float)
        im[(m[1].data != 0) & (m[1].data != 7)] = np.nan  # 7 marks whatever changed between exposures: the movers
        band = (q[0].header.get("FILTER") or head.get("FILTER") or "?").split()[0]
    return make_image(base, band, im, 0.263, *by_wcs(WCS(head)))


def subaru(path: Path, band: str | None = None) -> Image:
    with fits.open(path) as q:
        im, mask, names = q[1].data.astype(float), q[2].data, q[2].header
        for bit in ("BAD", "SAT", "CR", "EDGE", "NO_DATA", "SUSPECT"):
            if "MP_" + bit in names:
                im[(mask >> names["MP_" + bit] & 1).astype(bool)] = np.nan
        return make_image(path.stem, band or q[0].header.get("FILTER", "?"), im, 0.168, *by_wcs(WCS(q[1].header)))


def cfht(path: Path) -> Image:
    with fits.open(path) as q:
        im, head = q[1].data.astype(float), q[1].header
    im[im <= 0] = np.nan
    im[:, :32] = im[:, 2080:] = np.nan
    im[4612:] = np.nan
    return make_image(path.stem, head.get("FILTER", "?"), im, 0.187, *by_wcs(WCS(head)))


def hubble(path: Path, chip: int) -> Image:
    infrared = path.stem.endswith("flt")
    with fits.open(path) as q:
        im, dq, head = q["SCI", chip].data.astype(float), q["DQ", chip].data, q[0].header
        w = WCS(q["SCI", chip].header, q)
        # 4096 and 8192 mark cosmic rays, and movers with them, so they stay in
        im[(dq & ~(4096 | 8192 | 64 | 2048 | (0 if infrared else 32))) != 0] = np.nan
    band = head.get("FILTER") or next(f for f in (head["FILTER1"], head["FILTER2"]) if "CLEAR" not in f)
    return make_image(f"{path.stem}-{chip}", band, im, 0.13 if infrared else 0.05, *by_wcs(w), fwhm=1.35 if infrared else 2.3)


def vst_exposures(ccd: int, which) -> list[Image]:
    z = np.load(ROOT / f"data/rubin/cosmos_41au/vst/ccd_{ccd}.npz")
    cube, solutions, info = z["img"], z["fit"], json.loads(str(z["info"]))
    return [make_image(info[i]["file"], "r", cube[i], 0.2135, *vst_places(solutions[i])) for i in which]


VST_CENTRE = (141.283, 2.447)  # tangent point of the VST plate solutions


def vst_places(solution):
    """The cubic plate solution of data/rubin/cosmos_41au/vst_sky.py, and its inverse by iteration."""
    def terms(u, v):
        return np.stack([np.ones_like(u), u, v, u * u, u * v, v * v, u ** 3, u * u * v, u * v * v, v ** 3], -1)
    w = WCS(naxis=2)
    w.wcs.ctype, w.wcs.crval, w.wcs.crpix, w.wcs.cdelt = ("RA---TAN", "DEC--TAN"), VST_CENTRE, (1, 1), (1 / 3600, 1 / 3600)

    def to_pixels(ra, dec):
        xi, eta = w.all_world2pix(ra, dec, 0)
        return tuple(np.moveaxis(terms(xi / 1000, eta / 1000) @ solution, -1, 0))

    def to_sky(x, y):
        linear, plane = np.linalg.inv(solution[1:3].T), np.zeros((len(x), 2))
        for _ in range(8):
            now = terms(*plane.T) @ solution
            plane = plane + (np.c_[x, y] - now) @ linear.T
        return w.all_pix2world(*(plane * 1000).T, 0)
    return to_sky, to_pixels


# ---------------------------------------------------------------- sets of images of one field

def chips(files) -> list[dict]:
    """Band, exposure time and centre of every image, from the headers."""
    found = []
    for path in sorted(files):
        with fits.open(path) as q:
            head = q[1].header
            value = lambda key: next((h.header[key] for h in q if key in h.header), None)  # noqa: E731
            wide, high = (head.get(f"ZNAXIS{k}") or head[f"NAXIS{k}"] for k in (1, 2))
            ra, dec = WCS(head).all_pix2world(wide / 2, high / 2, 0)
            found.append({"path": path, "band": str(value("FILTER")).split()[0], "seconds": float(value("EXPTIME") or 0), "ra": float(ra), "dec": float(dec)})
    return found


def overlapping(found: list[dict], shortest: float, longest: float, groups=6, images=6, alike=2) -> list[list[Path]]:
    """Sets of three or more images of one place, band and depth, largest first. At most `alike` sets per band and exposure time."""
    left = [c for c in found if shortest <= c["seconds"] <= longest]
    sets, taken = [], {}
    while left:
        def partners(a):
            return [c for c in left if c["band"] == a["band"] and 0.6 < c["seconds"] / a["seconds"] < 1.7
                    and np.hypot((c["ra"] - a["ra"]) * np.cos(np.radians(a["dec"])), c["dec"] - a["dec"]) < 0.06]
        best = max((partners(a) for a in left), key=len)
        if len(best) < 3 or len(sets) == groups:
            break
        kind = best[0]["band"], round(best[0]["seconds"], -1)
        taken[kind] = taken.get(kind, 0) + 1
        if taken[kind] <= alike:
            sets.append([c["path"] for c in best[:images]])
        left = [c for c in left if c not in best]
    return sets


def decam_groups(shortest, longest):
    files = [*(ROOT / "data/rubin/known_decam/ccd").glob("*_img.fits"), *(COIAS / "raw").glob("c4d*_img.fits")]
    files = [f for f in files if f.with_name(f.name.replace("_img", "_dqm")).exists()]
    return [lambda g=g: [decam(f.name.removesuffix("_img.fits"), f.parent) for f in g] for g in overlapping(chips(files), shortest, longest)]


def subaru_groups(shortest, longest):
    return [lambda g=g: [subaru(f) for f in g] for g in overlapping(chips((COIAS / "hsc").glob("CORR*.fits")), shortest, longest, groups=99, alike=99)]


def subaru_coadd_groups():
    """One place in several bands. There is one coadd per band, so these give the noise only."""
    names = (("2_58814_HSC-I", "2_58814_HSC-R"), ("6_56979_HSC-G", "6_56979_HSC-R", "6_56983_HSC-I"), ("8_58821_HSC-I", "8_58821_HSC-Z"))
    return [lambda g=g: [subaru(ROOT / f"data/planet_x2/hsc/ssp/coadd/coadd_{n}.fits", n[-1]) for n in g] for g in names]


def cfht_groups(folder, pattern, shortest, longest):
    return [lambda g=g: [cfht(f) for f in g] for g in overlapping(chips(folder.glob(pattern)), shortest, longest)]


def vst_groups(*starts):
    """Four exposures of one night: galaxies then look the same in all, and do not add to the spread."""
    return [lambda c=c, k=k: vst_exposures(c, range(k, k + 4)) for c in (88, 95) for k in starts]


def hubble_optical_groups():
    names = ("jbt7a5g2q_flc", "jbt7a5g5q_flc", "jbt7b5khq_flc", "jbt7b5kkq_flc")
    return [lambda c=c: [hubble(COIAS / f"hst/{n}.fits", c) for n in names] for c in (1, 2)]


def hubble_infrared_groups():
    return [lambda: [hubble(COIAS / f"hst/{n}.fits", 1) for n in ("ibt7b6lhq_flt", "ibt7b6lkq_flt", "ibt7b6lnq_flt", "ibt7b6lqq_flt")]]


# ---------------------------------------------------------------- the measurement

def peaks(image: Image, floor: float):
    z = image.P / np.sqrt(np.maximum(image.Q, 1e-12))
    z[~image.usable(image.Q)] = 0
    size = int(2 * round(image.fwhm) + 1)
    y, x = np.nonzero((ndi.maximum_filter(z, size) == z) & (z > floor))
    ra, dec = image.to_sky(x.astype(float), y.astype(float))
    return np.asarray(ra), np.asarray(dec), z[y, x]


def flat(ra, dec, centre):
    return np.c_[(ra - centre[0]) * np.cos(np.radians(centre[1])), dec - centre[1]] * 3600


def register(images: list[Image]) -> list[Image]:
    """Move every image's sky places onto those of the first, from sources they share. Drops images that do not overlap."""
    lists = [peaks(i, 15) for i in images]
    centre = (float(np.median(lists[0][0])), float(np.median(lists[0][1])))
    base = flat(*lists[0][:2], centre)
    tree, kept = cKDTree(base), [images[0]]
    for image, (ra, dec, _) in zip(images[1:], lists[1:]):
        own = flat(ra, dec, centre)
        near = [(own[i] - base[j]) for i, js in enumerate(tree.query_ball_point(own, 12)) for j in js]
        if len(near) < 20:
            continue
        near = np.array(near)
        hist, ex, ey = np.histogram2d(*near.T, bins=48, range=[[-12, 12]] * 2)
        k = np.unravel_index(ndi.uniform_filter(hist, 2).argmax(), hist.shape)
        shift = np.array([ex[k[0]], ey[k[1]]])
        for reach in (1.0, 0.5, 0.3):
            d, j = tree.query(own - shift)
            shift = shift + np.median((own - shift - base[np.minimum(j, len(base) - 1)])[d < reach], axis=0)
        if (d < 0.3).sum() < 15:
            continue
        kept.append(moved(image, shift, centre))
    return kept


def moved(image: Image, shift, centre) -> Image:
    dra, ddec = shift[0] / 3600 / np.cos(np.radians(centre[1])), shift[1] / 3600
    sky, pixels = image.to_sky, image.to_pixels
    image.to_sky = lambda x, y: (np.asarray(sky(x, y)[0]) - dra, np.asarray(sky(x, y)[1]) - ddec)
    image.to_pixels = lambda ra, dec: pixels(np.asarray(ra) + dra, np.asarray(dec) + ddec)
    return image


def best_in_box(images: list[Image], ra, dec, shifts=None, box=BOX):
    """Best S/N of the stack within the box, and whether every image is usable there. shifts: arcsec per image."""
    shifts = np.zeros((len(images), 2)) if shifts is None else shifts
    best, ok, cos = np.full(len(ra), -99.0), np.ones(len(ra), bool), np.cos(np.radians(dec))
    for dx in box:
        for dy in box:
            P = Q = 0
            for image, (sx, sy) in zip(images, shifts):
                p, q = image.read(ra + (dx + sx) / 3600 / cos, dec + (dy + sy) / 3600)
                ok &= image.usable(q)
                P, Q = P + p, Q + q
            best = np.maximum(best, P / np.sqrt(np.maximum(Q, 1e-12)))
    return best, ok


def at_place(image: Image, ra, dec):
    p, q = image.read(ra, dec)
    ok = image.usable(q)
    return np.where(ok, p / np.sqrt(np.maximum(q, 1e-12)), np.nan), np.where(ok, p / np.maximum(q, 1e-12), np.nan), q


def noise_places(tested: list[Image], other: Image, sources, rng, shifts, separately=False):
    """S/N at random places that read empty in another image, and whether a source is near.

    shifts: the motion between the tested images. separately: the lowest S/N of the single images, not that of their stack.
    """
    first = tested[0]
    h, w = first.P.shape
    ra, dec = map(np.asarray, first.to_sky(rng.uniform(10, w - 10, PLACES), rng.uniform(10, h - 10, PLACES)))
    cos, centre = np.cos(np.radians(dec)), (ra[0], dec[0])
    tree = cKDTree(flat(sources[0], sources[1], centre))
    empty, near = np.ones(PLACES, bool), np.zeros(PLACES, bool)
    for sx, sy in shifts:
        empty &= np.abs(at_place(other, ra + sx / 3600 / cos, dec + sy / 3600)[0]) < 3
        near |= tree.query(flat(ra, dec, centre) + (sx, sy))[0] < 3 * first.fwhm * first.pixel
    if separately:
        each = [best_in_box([i], ra, dec, [s]) for i, s in zip(tested, shifts)]
        z, ok = np.min([z for z, _ in each], axis=0), np.all([ok for _, ok in each], axis=0)
    else:
        z, ok = best_in_box(tested, ra, dec, shifts)
    return z[ok & empty], near[ok & empty]


def real_sources(tested: list[Image], finder: Image, confirm: list[Image], rest: list[Image]):
    """Measured and expected S/N, and the error of the expected S/N, of sources found by `finder`.

    `confirm` must show them too (Hubble: cosmic rays never repeat). `rest` gives the expected S/N.
    """
    ra, dec, _ = peaks(finder, 6)
    for image in confirm:
        seen = best_in_box([image], ra, dec)[0] > 4
        ra, dec = ra[seen], dec[seen]
    weigh = rest
    ratio, flux, weight = [], 0, 0
    for image in weigh:
        _, f, q = at_place(image, ra, dec)
        _, g, q1 = at_place(tested[0], ra, dec)
        bright = (f * np.sqrt(q) > 25) & (g * np.sqrt(q1) > 25)
        if bright.sum() < 10:
            continue
        scale = float(np.median((g / f)[bright]))
        k = np.isfinite(f)
        flux = flux + np.where(k, f * scale * q / scale ** 2, 0)
        weight = weight + np.where(k, q / scale ** 2, 0)
        ratio.append(scale)
    if not ratio:
        return np.zeros((0, 3))
    measured, ok = best_in_box(tested, ra, dec)
    depth = 0
    for image in tested:  # the tested images may differ in zero point
        _, f, q = at_place(image, ra, dec)
        _, g, _ = at_place(tested[0], ra, dec)
        k = np.isfinite(f) & (g * np.sqrt(q) > 25)
        s = float(np.median((f / g)[k])) if image is not tested[0] else 1.0
        depth = depth + q * s
    total = sum(image.read(ra, dec)[1] for image in tested)
    gain = depth / np.sqrt(np.maximum(total, 1e-12))  # S/N of the stack per unit flux
    ok &= weight > 0
    expected = flux[ok] / weight[ok] * gain[ok]
    return np.c_[measured[ok], expected, gain[ok] / np.sqrt(weight[ok])]


def roles(images: list[Image], tested: list[Image]):
    """Finder, confirming images and the images that give the expected S/N: the last in the band of the tested ones."""
    others = [i for i in images if all(i is not t for t in tested)]
    same = [i for i in others if i.band == tested[0].band]
    different = [i for i in others if i.band != tested[0].band]
    return (different[0], different[1:], same) if different else (same[0], [], same[1:])


def measure(name: str) -> dict:
    warnings.simplefilter("ignore")
    rng, start = np.random.default_rng(1), time.time()
    noise: dict[str, list] = {}
    real: dict[str, list] = {}
    used = []
    for load in SETS[name]():
        images = register(load())
        if len(images) < 3 and len({i.band for i in images}) < 2:
            continue
        used += [i.name for i in images]
        trials = [("one image", [i]) for i in images]
        pairs = [(a, b) for a, b in zip(images, images[1:]) if a.band == b.band]
        trials += [("two images, each", list(p)) for p in pairs]
        if len(images) >= 5:
            trials += [("stack of 3", images[:3]), ("stack of 3", images[-3:])]
        for kind, tested in trials:
            finder, confirm, rest = roles(images, tested)
            motion = rng.uniform(5, 30, 2) * rng.choice([-1, 1], 2)
            shifts = np.arange(len(tested))[:, None] * motion
            noise.setdefault(kind, []).append(noise_places(tested, finder, peaks(finder, 10), rng, shifts, kind == "two images, each"))
            if rest and kind != "two images, each":
                real.setdefault(kind, []).append(real_sources(tested, finder, confirm, rest))
        print(f"{name}: {len(used)} images, {time.time() - start:.0f} s", flush=True)
        del images, pairs, trials, tested, finder, confirm, rest
    kinds = {}
    for kind, found in noise.items():
        z, near = map(np.concatenate, zip(*found))
        if (~near).sum() >= ENOUGH_PLACES:
            needed = kinds["one image"]["mark"] if kinds else None
            kinds[kind] = summary(z, near, np.concatenate(real.get(kind, [np.zeros((0, 3))])), needed)
    return {"images": len(used), "kinds": kinds}


def mark(quiet) -> float:
    """The lowest S/N, in steps of 0.5, that at most 1 in 100 empty places reach."""
    return float(np.ceil(np.percentile(quiet, 100 * (1 - CHANCE)) * 2) / 2)


def summary(noise, near, real, needed=None) -> dict:
    """needed: the mark of one image, for stacks and pairs. Left out, the mark comes from this noise."""
    quiet = noise[~near]
    needed = needed or mark(quiet)
    out = {"mark": needed, "noise_places": len(noise), "clear_places": len(quiet),
           "chance_at_mark": float((quiet >= needed).mean()), "chance_at_mark_near_sources_too": float((noise >= needed).mean()),
           "noise_middle": float(np.median(quiet)), "noise_std": half_width(quiet), "level_1_in_100": float(np.percentile(quiet, 99)),
           "real_at_mark": None, "real": []}
    def between(low, high):
        k = (real[:, 1] >= low) & (real[:, 1] < high)
        return real_bin(real[k], (low, high)) if k.sum() >= 30 else None
    out["real_at_mark"] = between(needed, needed + 2)
    out["real"] = [found for edges in EXPECTED_BINS if (found := between(*edges))]
    return out


def half_width(values) -> float:
    """The standard deviation, from the range that holds the middle 68%, so that a few wild values do not set it."""
    return float(np.diff(np.percentile(values, (15.87, 84.13)))[0] / 2)


def real_bin(rows, edges) -> dict:
    """Measured minus expected S/N of real sources: its middle, and its std with the error of the expected value taken out."""
    d = rows[:, 0] - rows[:, 1]
    return {"expected": edges, "sources": len(rows), "typical": float(np.median(rows[:, 1])), "shift": float(np.median(d)),
            "std": float(np.sqrt(max(half_width(d) ** 2 - np.median(rows[:, 2]) ** 2, 0))), "middle_95": [float(v) for v in np.percentile(d, (2.5, 97.5))]}


def marks() -> dict[str, float]:
    """The measured mark of every data type, for one image."""
    return {n: json.loads((OUT / f"{n}.json").read_text())["kinds"]["one image"]["mark"] for n in SETS}


def print_standard() -> None:
    for name, needed in marks().items():
        kinds = json.loads((OUT / f"{name}.json").read_text())["kinds"]
        real, pair = kinds["one image"]["real_at_mark"], kinds.get("two images, each")
        if needed > USABLE:
            print(f"{name}: one image proves nothing")
            continue
        print(f"{name}: S/N {needed:.1f}, std " + (f"{real['std']:.1f} ({real['sources']} real sources)" if real else "not measured")
              + (f", both of two images by chance {pair['chance_at_mark']:.3%} of {pair['clear_places']}" if pair else ""))


def known_tnos() -> dict:
    """DECam S/N of known TNOs at their JPL places. Expected from the same object in other exposures, scaled by its JPL magnitude."""
    from scripts.rubin import known_decam as K
    warnings.simplefilter("ignore")
    rows = json.loads((K.RUN / "ccds.json").read_text())
    truths = {o["key"]: K.horizons(o) or {} for o in json.loads((K.RUN / "plan.json").read_text())["objects"]}
    seen = {}
    for r in rows:
        base = f"{r['key']}_{r['ext']}"
        if (r["object"], r["key"]) in seen or not (K.OUT / "ccd" / f"{base}_img.fits").exists() or not truths.get(r["object"]):
            continue
        try:
            place = K.at(truths[r["object"]], r["jd_utc"])
        except KeyError:
            continue
        with fits.open(K.OUT / "ccd" / f"{base}_img.fits") as q:
            x, y = WCS(q[1].header).all_world2pix(place["ra"], place["dec"], 0, quiet=True)
            zero = q[0].header.get("MAGZERO") or q[1].header.get("MAGZERO")
            inside = 20 < x < q[1].header["NAXIS1"] - 20 and 20 < y < q[1].header["NAXIS2"] - 20
        if not inside or place["sigma3"] > 1 or not zero or not place["vmag"]:
            continue
        image = decam(base, K.OUT / "ccd")
        ra, dec = np.array([place["ra"]]), np.array([place["dec"]])
        z, ok = best_in_box([image], ra, dec, box=np.arange(-0.6, 0.61, 0.1))
        if ok[0]:
            depth = float(np.sqrt(image.read(ra, dec)[1][0]))
            unit = 10 ** (0.4 * (zero - place["vmag"] - K.COLOUR.get(r["band"], 0)))  # flux of a V = JPL body with colour 0
            seen[r["object"], r["key"]] = (r["object"], float(z[0]), depth * unit)
    return compare_with_itself(list(seen.values()))


def compare_with_itself(rows) -> dict:
    found = []
    for name in {r[0] for r in rows}:
        mine = np.array([r[1:] for r in rows if r[0] == name])
        for i in range(len(mine)):
            z, unit = np.delete(mine, i, 0).T
            if len(z) and np.sqrt((unit ** 2).sum()) > 0:
                brightness = (z * unit).sum() / (unit ** 2).sum()
                found.append((mine[i, 0], brightness * mine[i, 1], mine[i, 1] / np.sqrt((unit ** 2).sum())))
    found = np.array(found)
    k = found[:, 1] > 5
    ratio = found[k, 0] / found[k, 1]
    bins = [real_bin(found[j], e) for e in ((4, 8), (8, 16), (16, 40)) if (j := (found[:, 1] >= e[0]) & (found[:, 1] < e[1])).sum() >= 15]
    return {"objects": len({r[0] for r in rows}), "positions": len(rows), "compared": int(k.sum()),
            "measured_over_expected": [float(v) for v in np.percentile(ratio, (2.5, 15.87, 50, 84.13, 97.5))], "real": bins}


RUBIN_DEEP = {"COSMOS": (150.1, 2.2), "ECDFS": (53.1, -28.1), "XMM-LSS": (35.6, -4.8), "EDFS": (59.0, -48.7)}  # ELAIS-S1 holds the sealed E2


def rubin_alerts() -> dict:
    """Repeat detections of known objects within an hour, and unknown detections close to a random place.

    All of them, those in the often-imaged deep fields, the rest of the sky, and each band.
    """
    import pyarrow.parquet as pq
    path = ROOT / "data/rubin/survey_link/input.parquet"
    good = [("flagged", "==", False), ("isNegative", "==", False)]
    t = pq.read_table(path, columns=["ssObjectId", "midpointMjdTai", "band", "day", "ra", "dec", "psfFlux", "psfFluxErr", "snr"], filters=[("ssObjectId", "!=", 0), *good]).to_pandas()
    t = t.sort_values(["ssObjectId", "day", "band", "midpointMjdTai"])
    a, b = t.iloc[:-1].reset_index(drop=True), t.iloc[1:].reset_index(drop=True)
    k = (a.ssObjectId == b.ssObjectId) & (a.day == b.day) & (a.band == b.band) & (b.midpointMjdTai - a.midpointMjdTai < 1 / 24)
    a, b = a[k], b[k]
    pairs = a[["ra", "dec", "band"]].assign(pull=(b.psfFlux - a.psfFlux) / np.hypot(a.psfFluxErr, b.psfFluxErr), middle=(a.snr + b.snr) / 2)
    u = pq.read_table(path, columns=["visit", "one_night", "ra", "dec", "band"], filters=[("ssObjectId", "==", 0), *good]).to_pandas()
    visits = u.groupby("visit").agg(ra=("ra", "median"), dec=("dec", "median"), band=("band", "first"), unknown=("one_night", "sum"))
    parts = {"all": lambda f: np.ones(len(f), bool), "deep fields": in_deep_field, "wide survey": lambda f: ~in_deep_field(f)}
    parts |= {band: lambda f, band=band: (f.band == band).to_numpy() for band in "ugrizy"}
    return {name: alert_summary(pairs[inside(pairs)], visits[inside(visits)]) for name, inside in parts.items()}


def in_deep_field(f):
    return np.any([np.hypot((f.ra - ra) * np.cos(np.radians(dec)), f.dec - dec) < 1.75 for ra, dec in RUBIN_DEEP.values()], axis=0)


def alert_summary(pairs, visits) -> dict:
    bins = []
    for low, high in ((5, 7), *EXPECTED_BINS[1:]):
        pull = pairs.pull[(pairs.middle >= low) & (pairs.middle < high)]
        if len(pull) >= 100:
            q = np.percentile(pull, (2.5, 15.87, 84.13, 97.5))
            bins.append({"expected": (low, high), "sources": len(pull), "std": float((q[2] - q[1]) / 2), "middle_95": [float(q[0]), float(q[3])]})
    per_place = visits.unknown / 9.6 / 3600 ** 2 * np.pi * 0.5 ** 2  # one visit covers 9.6 square degrees; within 0.5 arcsec
    return {"pairs": len(pairs), "visits": len(visits), "chance_near_a_place": [float(v) for v in np.percentile(per_place, (16, 50, 84))], "real": bins}


MILKY_WAY = ROOT / "data/mk53_cfht/raw"
SETS = {
    "W84 short": lambda: decam_groups(25, 55),
    "W84 survey": lambda: decam_groups(60, 110),
    "W84 deep": lambda: decam_groups(150, 700),
    "T09 short": lambda: subaru_groups(30, 70),
    "T09 survey": lambda: subaru_groups(140, 210),
    "T09 coadd": subaru_coadd_groups,
    "T14 short": lambda: cfht_groups(COIAS / "raw", "*p_ext*.fits", 50, 70),
    "T14 survey": lambda: cfht_groups(COIAS / "raw", "*p_ext*.fits", 170, 190),
    "T14 Milky Way": lambda: cfht_groups(MILKY_WAY, "*.fits", 280, 320),
    "T14 Milky Way deep": lambda: cfht_groups(MILKY_WAY, "*.fits", 550, 1100),
    "X11 sharp": lambda: vst_groups(0),  # 0.7 arcsec
    "X11 blurred": lambda: vst_groups(4),  # 1.3 arcsec
    "250 optical": hubble_optical_groups,
    "250 infrared": hubble_infrared_groups,
}
OTHERS = {"W84 known TNOs": known_tnos, "X05": rubin_alerts}


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("what", choices=("measure", "standard", "table"))
    parser.add_argument("name", nargs="?", choices=[*SETS, *OTHERS])
    a = parser.parse_args()
    OUT.mkdir(parents=True, exist_ok=True)
    if a.what == "measure":
        (OUT / f"{a.name}.json").write_text(json.dumps(OTHERS[a.name]() if a.name in OTHERS else measure(a.name), indent=1))
        return
    if a.what == "standard":
        print_standard()
        return
    for path in sorted(OUT.glob("*.json")):
        found = json.loads(path.read_text())
        if "kinds" not in found:
            print(path.stem, json.dumps(found))
            continue
        for kind, s in found["kinds"].items():
            print(f"{path.stem}, {kind}: {found['images']} images | mark {s['mark']:.1f} | noise std {s['noise_std']:.2f}, middle {s['noise_middle']:.2f} | "
                  f"empty places that reach the mark: {s['chance_at_mark']:.4%} of {s['clear_places']}, near sources too {s['chance_at_mark_near_sources_too']:.2%}")
            for r in filter(None, [s["real_at_mark"], *s["real"]]):
                print(f"    expected {r['expected'][0]:.1f}-{r['expected'][1]:.1f}: {r['sources']} sources, shift {r['shift']:+.2f}, std {r['std']:.2f}, 95% {r['middle_95'][0]:+.1f}..{r['middle_95'][1]:+.1f}")


if __name__ == "__main__":
    main()
