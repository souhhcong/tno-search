"""Turn a search (regions plus efficiency curves) into HEALPix pixels.

A search is a dict: regions [{shape, curve, fill}], curves (table per curve, see curves.py) and need, the number of
regions covering a place in which an object must be found before it counts (usually 1).
"""
import numpy as np
from . import healpix, shapes
from .curves import AU, MAGS, at_least

NSIDE = 128                 # map pixels, 0.21 deg2
FINE = 512                  # each map pixel is sampled at 16 points
NPIX = 12 * NSIDE**2


def looks(search):
    """Curve number and fill of each distinct kind of region, and the kind of every region."""
    kinds, which = np.unique([(r["curve"], r.get("fill", 1.)) for r in search["regions"]], axis=0, return_inverse=True)
    return kinds, which.ravel()


def combined(search, kinds, members):
    curves = [np.asarray(search["curves"][int(kinds[k][0])]) * kinds[k][1] for k in members]
    if search.get("depth_only") or search.get("best_visit"):
        return np.maximum.reduce(curves)
    return at_least(search.get("need", 1), curves) * search.get("linked", 1.)


def raster(search):
    """pixels, the share of each covered, the row of `eff` that applies there, and eff[row, distance, magnitude]."""
    kinds, which = looks(search)
    found = [shapes.pixels(r["shape"], FINE) for r in search["regions"]]
    missed = [i for i, f in enumerate(found) if not len(f)]
    if missed:      # a field too small to hold a sample point still gets one, unless its neighbours cover the place
        centre = np.array([shapes.around(search["regions"][i]["shape"])[:2] for i in missed])
        point = healpix.ang2pix(FINE, *centre.T)
        lonely = ~np.isin(healpix.ang2pix(NSIDE, *centre.T), healpix.ang2pix(NSIDE, *healpix.pix2ang(FINE, np.concatenate(found))))
        for i, p, alone in zip(missed, point, lonely):
            if alone:
                found[i] = np.array([p])
    sub = np.concatenate(found)
    kind = np.repeat(which, [len(f) for f in found])
    order = np.lexsort((kind, sub))
    sub, kind = sub[order], kind[order]
    # places covered by the same set of looks share one curve: label each set by a sum of random numbers
    label = np.random.default_rng(1).integers(1, 2**40, len(kinds))[kind]
    start = np.flatnonzero(np.r_[True, sub[1:] != sub[:-1]])
    place, total = sub[start], np.add.reduceat(label, start)
    size = np.diff(np.r_[start, len(sub)])
    _, first, row = np.unique(total, return_index=True, return_inverse=True)
    eff = np.array([combined(search, kinds, kind[start[i]:start[i] + size[i]]) for i in first])
    row = row.ravel()
    seen = eff.any((1, 2))[row]     # places with too few looks to find anything were not searched
    place, row = place[seen], row[seen]
    pixel = healpix.ang2pix(NSIDE, *healpix.pix2ang(FINE, place))
    # the most common curve in each map pixel
    pair, n = np.unique(pixel * len(first) + row, return_counts=True)
    p, r = pair // len(first), pair % len(first)
    covered = np.bincount(p, n, minlength=NPIX)
    order = np.lexsort((-n, p))
    keep = order[np.r_[True, np.diff(p[order]) > 0]]
    return p[keep].astype(np.int32), np.minimum(covered[p[keep]] / 16, 1).astype(np.float32), r[keep].astype(np.int32), eff.astype(np.float32)


def at(search, ra, dec, bounds=None):
    """The search's efficiency table at one place, or None when it did not look there."""
    regions = search["regions"]
    if bounds is not None:
        close = shapes.unit(ra, dec) @ bounds[0].T >= bounds[1]
        regions = [regions[i] for i in np.flatnonzero(close)]
    inside = [r for r in regions if shapes.holds(r["shape"], ra, dec)[0]]
    if not inside:
        return None
    kinds = [(r["curve"], r.get("fill", 1.)) for r in inside]
    return combined(search, kinds, range(len(kinds)))


def bounds(search):
    """Enclosing circles of the regions, so `at` can skip far ones."""
    c = [shapes.around(r["shape"]) or (0., 0., 180.) for r in search["regions"]]
    ra, dec, radius = np.array(c).T
    return shapes.unit(ra, dec), np.where(radius >= 180, -2, np.cos(np.radians(np.minimum(radius + .01, 180))))


assert MAGS[0] == 17 and AU[0] == 45
