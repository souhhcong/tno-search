"""HEALPix pixel numbers in ring order, ICRS degrees. Checked against astropy-healpix in the tests."""
import numpy as np


def ang2pix(nside, ra, dec):
    z = np.sin(np.radians(np.asarray(dec, float)))
    tt = np.mod(np.asarray(ra, float), 360) / 90
    za = np.abs(z)
    # equatorial belt
    up = np.floor(nside * (.5 + tt - z * .75)).astype(np.int64)
    down = np.floor(nside * (.5 + tt + z * .75)).astype(np.int64)
    ring = nside + 1 + up - down
    shift = 1 - (ring & 1)
    column = ((up + down - nside + shift + 1) // 2) % (4 * nside)
    belt = 2 * nside * (nside - 1) + (ring - 1) * 4 * nside + column
    # polar caps
    part = tt - np.floor(tt)
    # cos(dec)-based form keeps precision at the poles
    size = nside * np.abs(np.cos(np.radians(np.asarray(dec, float)))) * np.sqrt(3 / (1 + za))
    jp, jm = np.floor(part * size).astype(np.int64), np.floor((1 - part) * size).astype(np.int64)
    ring = jp + jm + 1
    column = np.floor(tt * ring).astype(np.int64) % (4 * ring)
    cap = np.where(z > 0, 2 * ring * (ring - 1) + column, 12 * nside**2 - 2 * ring * (ring + 1) + column)
    return np.where(za <= 2 / 3, belt, cap)


def rings(nside):
    """For each ring from the north: first pixel, number of pixels, RA of the first centre, declination."""
    i = np.arange(1, 4 * nside)
    south = 4 * nside - i
    near = np.minimum(i, south)
    cap = near < nside
    count = np.where(cap, 4 * near, 4 * nside)
    z = np.where(cap, 1 - near**2 / (3 * nside**2), 4 / 3 - 2 * near / (3 * nside))
    z = np.where(i > 2 * nside, -z, z)
    half = cap | ((i - nside) % 2 == 0)
    first = np.concatenate(([0], np.cumsum(count)[:-1]))
    return first, count, np.where(half, 180 / count, 0.), np.degrees(np.arcsin(z))


def pix2ang(nside, pix):
    first, count, ra0, dec = rings(nside)
    pix = np.asarray(pix)
    r = np.searchsorted(first, pix, "right") - 1
    return ra0[r] + (pix - first[r]) * 360 / count[r], dec[r]


def near(nside, ra, dec, radius):
    """Pixels whose centres could lie within radius of a place (a few extra are included)."""
    first, count, ra0, d = rings(nside)
    pad = 60 / nside
    r = np.flatnonzero(np.abs(d - dec) <= radius + pad)
    top = min(abs(dec) + radius + pad, 90)
    half = 180. if top >= 89.9 else np.degrees(np.arcsin(min(1, np.sin(np.radians(min(radius + pad, 90))) / np.cos(np.radians(min(abs(dec), 89.99))))))
    if top >= 89.9 or radius + pad >= 90:
        half = 180.
    step = 360 / count[r]
    low = np.floor((ra - half - ra0[r]) / step).astype(np.int64)
    n = np.minimum(np.ceil(2 * half / step).astype(np.int64) + 2, count[r])
    if not len(r):
        return np.array([], np.int64)
    offset = np.arange(n.sum()) - np.repeat(np.cumsum(n) - n, n)
    return np.repeat(first[r], n) + (np.repeat(low, n) + offset) % np.repeat(count[r], n)
