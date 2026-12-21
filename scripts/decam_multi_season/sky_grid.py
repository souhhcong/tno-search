"""Tangent-plane geometry shared by a whole field and its tiles.

A field-wide map uses one tangent plane at the field centre. Each tile is a window of it, and leads found there are
converted back to offsets from the tile centre.
"""
from __future__ import annotations

from contextlib import contextmanager

from astropy.wcs import WCS
import numpy as np

PIX = 0.5
# Full pixel dimensions in the 180 AU search. The 2016 anchor uses the 250 AU grid.
DIMS = {"2016": (2640, 1840), "15_17": (5000, 3800)}
RAD = 180 * 3600 / np.pi


def grid(centre, size):
    w = WCS(naxis=2)
    w.wcs.ctype = ["RA---TAN", "DEC--TAN"]
    w.wcs.crval = centre
    w.wcs.crpix = np.array(size) / 2 + .5
    w.wcs.cdelt = [-PIX / 3600, PIX / 3600]
    return w


def layout(centres):
    centre = np.mean(centres, axis=0)
    projected = grid(centre, (2, 2)).all_world2pix(centres, 0) - .5
    # Round outwards to a whole arcsecond in each half-size.
    pad = 2 * np.ceil((np.abs(projected).max(axis=0) + 2) / 2).astype(int)
    return tuple(map(float, centre)), pad


def window(centre, dims, local, size):
    """Slice the shared arrays, retaining the fractional origin in shared east/north."""
    xy = grid(centre, dims).all_world2pix([local], 0)[0]
    corner = xy - (np.array(size) - 1) / 2
    start = np.rint(corner).astype(int)
    stop = start + size
    if np.any(start < 0) or np.any(stop > dims):
        raise ValueError("shared grid does not cover tile")
    origin = (start - corner) * [-PIX, PIX]
    return (slice(start[1], stop[1]), slice(start[0], stop[0])), origin


def basis(centre):
    a, d = np.deg2rad(centre)
    u = np.array([np.cos(a)*np.cos(d), np.sin(a)*np.cos(d), np.sin(d)])
    e = np.array([-np.sin(a), np.cos(a), 0.0])
    return np.array([e, np.cross(u, e), u])


def transport(local, shared):
    """Convert local gnomonic offsets to shared TAN offsets from the tile centre."""
    change = basis(local) @ basis(shared).T
    zero = change[2, :2] / change[2, 2]

    def project(en):
        rays = np.asarray(en) @ change[:2] + RAD * change[2]
        return (rays[..., :2] / rays[..., 2:] - zero) * RAD

    return project


def to_local(project, en):
    """Invert transport (shared to local offsets) by Newton steps. en: (n, 2)."""
    en = np.atleast_2d(np.asarray(en, float))
    guess = en.copy()
    for _ in range(4):
        f = project(guess) - en
        jac = np.empty((len(en), 2, 2))
        for k in range(2):
            step = np.zeros(2)
            step[k] = 1e-3
            jac[:, :, k] = (project(guess + step) - project(guess - step)) / 2e-3
        guess -= np.linalg.solve(jac, f[..., None])[..., 0]
    return guess


@contextmanager
def parallax(local, shared):
    """In this isolated process, express parallax on the shared axes. Drift is fitted in those axes."""
    from decam_multi_season import v17_search as search

    s2 = search.s2_common
    original = s2.offsets
    project = transport(local, shared)

    def rotated(mjd, ref, inv, velocity=(0., 0.), ra=None, dec=None):
        if ra is None and dec is None:
            # The unchanged anchor spacing uses the default direction.
            return original(mjd, ref, inv, velocity)
        base = original(mjd, ref, inv, (0., 0.), ra, dec)
        return project(base) + np.outer(np.asarray(mjd) - ref, velocity)

    search._cached_grid_tracks.cache_clear()
    try:
        s2.offsets = rotated
        yield
    finally:
        s2.offsets = original
        search._cached_grid_tracks.cache_clear()


def localize(cands, local, centre):
    from decam_multi_season.v17_search import s2_common

    if not cands:
        return []
    project = transport(local, centre)
    xy = np.array([[c["e0"], c["n0"]] for c in cands])
    vel = np.array([[c["ve"], c["vn"]] for c in cands])
    pos = to_local(project, xy)
    speed = (to_local(project, xy+vel) - to_local(project, xy-vel))/2
    ra, dec = s2_common.tangent_sky(*local, *pos.T)
    return [dict(c, e0=float(e), n0=float(n), ve=float(ve), vn=float(vn), ra=float(a), dec=float(d))
            for c, (e, n), (ve, vn), a, d in zip(cands, pos, speed, ra, dec, strict=True)]
