"""Measures what the archive's masks mark as seen only once, in the pictures the masks belong to.

    python marks.py marked FOLDER KEY             # prints the chips whose mask KEY_CHIP_dqm.fits in FOLDER has marks
    python marks.py measure FOLDER KEY OUT.npz    # measures them in KEY_CHIP_img.fits, which chips without marks can lack

Slow bodies are among these marks and missing from the catalogue (docs/south-dwarf-plan.md, "The catalogue leaves moving
bodies out"). This file runs on Modal workers (marks_modal.py) as well as here, so it needs only numpy, scipy and astropy
and imports nothing of this project.

OUT.npz holds two tables. `chips` has one row per mask, without width, zero and noise where no picture was needed.
`sources` has the marks, and some stars of the same chips measured the same way, to tie places and brightnesses to the
catalogue.
"""
from __future__ import annotations

import sys
import warnings
from pathlib import Path

import numpy as np
from astropy.io import fits
from astropy.wcs import WCS
from scipy import ndimage

TRANSIENT = 7               # mask code of what only one exposure of a field shows
OLD_FLAG = 128              # the same in masks of pipeline versions before 3.5 (2013 to mid-2014), whose codes are sums of flags
SMALLEST = 12               # pixels of a mark
LONGEST = 40                # pixels, a longer mark is a trail or a spike
STARS = 60                  # per chip
STAR_PEAK = 20.0            # sigma of the sky, the faintest star's brightest pixel
ALONE = 31                  # pixels, side of the box in which a star is the brightest
HALF = 14                   # pixels, half-side of the piece of picture a source is measured in
STEPS = 8                   # rounds of centring

CHIP = np.dtype([("chip", "U3"), ("marked", "i4"), ("marks", "i4"), ("width", "f4"), ("zero", "f4"), ("noise", "f4")])
SOURCE = np.dtype([("chip", "U3"), ("star", "?"), ("x", "f4"), ("y", "f4"), ("ra", "f8"), ("dec", "f8"),
                   ("flux", "f4"), ("snr", "f4"),       # of a point source at the centre
                   ("wide", "f4"), ("long", "f4"),      # sigma of the light along its short and long axis, over that of a star
                   ("moved", "f4"),                     # pixels from the middle of the mark to the centre of the light
                   ("size", "i4"), ("side", "i2"), ("side2", "i2"),      # the mark: pixels, longer and shorter side
                   ("bad", "f4")])                      # share of the core masked for another reason


def read_mask(path: Path) -> np.ndarray:
    """A mask in today's codes: TRANSIENT where the old flag for it is set."""
    with fits.open(path) as f:
        mask, version = f[1].data, f[0].header["PLVER"]
    if tuple(map(int, version.strip("V").split(".")[:2])) >= (3, 5):
        return mask
    return np.where(mask & OLD_FLAG, TRANSIENT, np.where(mask == TRANSIENT, 1, mask))      # an old 7 is 1 + 2 + 4


def marks(mask: np.ndarray) -> np.ndarray:
    """Middle x and y, pixels, and longer and shorter side of each transient in a mask."""
    label, count = ndimage.label(mask == TRANSIENT, np.ones((3, 3)))
    if not count:
        return np.empty((0, 5))
    boxes = ndimage.find_objects(label)
    sides = np.sort([[s.stop - s.start for s in box] for box in boxes], axis=1)[:, ::-1]
    size = np.bincount(label.ravel())[1:]
    kept = np.flatnonzero((size >= SMALLEST) & (sides[:, 0] <= LONGEST))
    middle = np.array(ndimage.center_of_mass(label > 0, label, kept + 1)).reshape(-1, 2)
    return np.column_stack([middle[:, ::-1], size[kept], sides[kept]])


def stars(image: np.ndarray, mask: np.ndarray, sky: float, noise: float, ceiling: float) -> np.ndarray:
    """x and y of unmasked stars that are the brightest of their surroundings, spread evenly over brightness."""
    clean = np.where((mask == 0) & np.isfinite(image), image, sky)
    peak = (clean == ndimage.maximum_filter(clean, ALONE)) & (clean > sky + STAR_PEAK * noise) & (clean < ceiling)
    y, x = np.nonzero(peak)
    whole = ~ndimage.maximum_filter(mask != 0, 9)[y, x]
    y, x = y[whole], x[whole]
    order = np.argsort(clean[y, x])
    if len(order) > STARS:
        order = order[np.linspace(0, len(order) - 1, STARS).astype(int)]
    return np.column_stack([x[order], y[order]]).astype(float)


def pieces(image: np.ndarray, x: np.ndarray, y: np.ndarray) -> np.ndarray:
    """The square of picture around each place, NaN beyond the edge."""
    k = np.arange(-HALF, HALF + 1)
    ys, xs = (np.rint(y).astype(int)[:, None] + k)[:, :, None], (np.rint(x).astype(int)[:, None] + k)[:, None, :]
    inside = (ys >= 0) & (ys < image.shape[0]) & (xs >= 0) & (xs < image.shape[1])
    return np.where(inside, image[ys.clip(0, image.shape[0] - 1), xs.clip(0, image.shape[1] - 1)], np.nan)


def measured(image: np.ndarray, mask: np.ndarray, places: np.ndarray, width: float) -> np.ndarray:
    """Centre, brightness and shape of the light at each place. `width` is the sigma of a star in pixels."""
    out = np.zeros(len(places), SOURCE)
    if not len(places):
        return out
    x, y = places[:, 0], places[:, 1]
    k = np.arange(-HALF, HALF + 1)
    d = pieces(image, x, y).astype(float)
    dx, dy = (k - (x - np.rint(x))[:, None])[:, None, :], (k - (y - np.rint(y))[:, None])[:, :, None]    # from the place
    far = np.where(np.hypot(dx, dy) > 4 * width, d, np.nan)
    sky = np.nanmedian(far, axis=(1, 2))
    noise = 1.4826 * np.nanmedian(np.abs(far - sky[:, None, None]), axis=(1, 2))
    light = np.nan_to_num(d - sky[:, None, None])
    cx, cy = np.zeros(len(places)), np.zeros(len(places))

    def window() -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        ax, ay = dx - cx[:, None, None], dy - cy[:, None, None]
        return ax, ay, np.exp(-(ax ** 2 + ay ** 2) / 2 / width ** 2) * (np.hypot(ax, ay) < 4 * width)

    for _ in range(STEPS):
        ax, ay, w = window()
        total = np.maximum((w * light).sum((1, 2)), 1e-9)
        cx = np.clip(cx + 2 * (w * light * ax).sum((1, 2)) / total, -HALF / 2, HALF / 2)
        cy = np.clip(cy + 2 * (w * light * ay).sum((1, 2)) / total, -HALF / 2, HALF / 2)
    ax, ay, w = window()
    whole, square = w.sum((1, 2)), (w ** 2).sum((1, 2))
    out["flux"] = (w * light).sum((1, 2)) * whole / square
    out["snr"] = out["flux"] / (noise * whole / np.sqrt(square))
    total = np.maximum((w * light).sum((1, 2)), 1e-9)
    xx, yy, xy = ((w * light * p).sum((1, 2)) / total for p in (ax ** 2, ay ** 2, ax * ay))
    mean, spread = (xx + yy) / 2, np.hypot((xx - yy) / 2, xy)
    # The window halves a star's variance: sigma^2 / 2 is what a star shows.
    out["wide"], out["long"] = (np.sqrt(np.maximum(v, 0) * 2) / width for v in (mean - spread, mean + spread))
    out["x"], out["y"], out["moved"] = x + cx, y + cy, np.hypot(cx, cy)
    core = pieces(mask.astype("f4"), out["x"], out["y"])[:, HALF - 2:HALF + 3, HALF - 2:HALF + 3]
    out["bad"] = ((core != 0) & (core != TRANSIENT)).mean((1, 2))
    return out


def chip_sources(image: np.ndarray, mask: np.ndarray, head: fits.Header, name: str) -> tuple[np.ndarray, np.ndarray]:
    """The chip's row and its sources."""
    row = np.zeros(1, CHIP)
    width = float(head.get("FWHM") or np.nan) / 2.35482
    some = image[::7, ::7][mask[::7, ::7] == 0]
    sky = np.median(some) if len(some) else np.nan
    noise = 1.4826 * np.median(np.abs(some - sky)) if len(some) else np.nan
    found = marks(mask)
    row["chip"], row["marked"], row["marks"] = name, (mask == TRANSIENT).sum(), len(found)
    row["width"], row["zero"], row["noise"] = width, head.get("MAGZERO") or np.nan, noise
    if not len(found) or not np.isfinite([width, noise]).all() or width <= 0:
        return row, np.zeros(0, SOURCE)
    ceiling = 0.5 * float(head.get("SATURATE") or 40000.0)
    fixed = stars(image, mask, sky, noise, ceiling)
    out = measured(image, mask, np.concatenate([found[:, :2], fixed]), width)
    out["chip"], out["star"] = name, np.arange(len(out)) >= len(found)
    out["size"][:len(found)], out["side"][:len(found)], out["side2"][:len(found)] = found[:, 2:].T
    out["ra"], out["dec"] = WCS(head).all_pix2world(out["x"].astype(float), out["y"].astype(float), 0)
    return row, out


def masks(folder: Path, key: str) -> list[tuple[str, Path]]:
    return [(p.name.split("_")[3], p) for p in sorted(folder.glob(f"{key}_*_dqm.fits"))]


def marked(folder: Path, key: str) -> list[str]:
    """Names of the chips with marks."""
    return [name for name, path in masks(folder, key) if len(marks(read_mask(path)))]


def exposure_sources(folder: Path, key: str) -> tuple[np.ndarray, np.ndarray]:
    """`chips` and `sources` of an exposure whose files are in a folder."""
    chips, sources = [np.zeros(0, CHIP)], [np.zeros(0, SOURCE)]
    for name, path in masks(folder, key):
        mask, picture = read_mask(path), path.with_name(f"{key}_{name}_img.fits")
        if picture.is_file():
            with fits.open(picture) as f:
                head = f[1].header
                if not head.get("MAGZERO"):
                    head["MAGZERO"] = f[0].header.get("MAGZERO")
                row, found = chip_sources(f[1].data, mask, head, name)
        elif len(marks(mask)):
            raise FileNotFoundError(f"{picture.name} is missing, but its mask has marks")
        else:
            row, found = np.array([(name, (mask == TRANSIENT).sum(), 0, np.nan, np.nan, np.nan)], CHIP), sources[0]
        chips.append(row)
        sources.append(found)
    return np.concatenate(chips), np.concatenate(sources)


if __name__ == "__main__":
    warnings.simplefilter("ignore")         # odd cards of the archive's headers, and places beyond a chip's edge
    step, folder, key = sys.argv[1], Path(sys.argv[2]), sys.argv[3]
    if step == "marked":
        print(*marked(folder, key))
    else:
        chips, sources = exposure_sources(folder, key)
        np.savez_compressed(sys.argv[4], chips=chips, sources=sources)
