"""Plain reference pipelines for the blind tests. They see only what a participant downloads."""
import csv, io

import numpy as np

from app.blindtest import GM, earth
from app.shapes import unit


def link_catalogue(text, distances):
    """Link detections by assuming a heliocentric distance, carrying each night's pair to one date and clustering."""
    rows = np.array([[float(x) for x in r] for r in list(csv.reader(io.StringIO(text)))[1:]])
    ids, visit, mjd, u = rows[:, 0].astype(int), rows[:, 1].astype(int), rows[:, 2], unit(rows[:, 3], rows[:, 4])
    e = {v: earth(mjd[visit == v][0]) for v in np.unique(visit)}
    sun = np.array([e[v] for v in visit])
    middle = np.mean([mjd[visit == v][0] for v in e])
    pairs = []
    for v in range(0, 10, 2):
        a, b = np.flatnonzero(visit == v), np.flatnonzero(visit == v + 1)
        sep = np.degrees(np.arccos(np.clip(u[a] @ u[b].T, -1, 1))) * 3600
        i, j = np.nonzero(sep < 9)
        pairs.append(np.column_stack((a[i], b[j])))
    pairs = np.concatenate(pairs)
    taken, links = set(), []
    for d in distances:
        along = (u * sun).sum(1)
        p = sun + (-along + np.sqrt(along**2 - (sun**2).sum(1) + d**2))[:, None] * u
        a, b = pairs.T
        dt = (mjd[b] - mjd[a])[:, None]
        v = (p[b] - p[a]) / dt
        slow = np.linalg.norm(v, axis=1) < 1.6 * np.sqrt(GM / d)
        a, b, v = a[slow], b[slow], v[slow]
        x, back = (p[a] + p[b]) / 2, middle - (mjd[a] + mjd[b]) / 2
        # two nights that share a body give its true velocity; test it on all detections
        close = np.linalg.norm((x + v * back[:, None])[:, None] - (x + v * back[:, None])[None], axis=-1) / d * 206265 < 150
        night = visit[a] // 2
        for i, j in zip(*np.nonzero(np.triu(close & (np.abs(night[:, None] - night[None]) >= 1), 1))):
            if a[i] in taken or a[j] in taken or abs(back[i] - back[j]) < 2:
                continue
            w = (x[j] - x[i]) / (back[i] - back[j])
            t = mjd - (middle - back[i])
            pull = -GM * x[i] / d**3
            where = x[i] + w * t[:, None] + pull * t[:, None]**2 / 2 - pull * (t * (back[i] - back[j]))[:, None] / 2 - sun
            off = np.linalg.norm(where / np.linalg.norm(where, axis=1)[:, None] - u, axis=1) * 206265
            hit = np.flatnonzero(off < 2.5)
            if len(np.unique(visit[hit] // 2)) >= 4 and len(hit) >= 6:
                links.append(ids[hit].tolist())
                taken.update(hit.tolist())
    return links


def stack_images(raw, threshold=6.8):
    """Remove what does not move, then add the frames along straight paths and keep the peaks."""
    from astropy.io import fits
    from astropy.wcs import WCS
    from numpy.fft import irfft2, rfft2
    h = fits.open(io.BytesIO(raw))[0]
    cube, head = h.data.astype(float), h.header
    n, side = len(cube), cube.shape[1]
    cube -= np.median(cube, 0)
    fy, fx = np.fft.fftfreq(side)[:, None], np.fft.rfftfreq(side)[None]
    s = head["FWHM"] / (head["CDELT2"] * 3600) / 2.3548
    beam = np.exp(-2 * np.pi**2 * s**2 * (fy**2 + fx**2))
    flat = np.array([rfft2(c) * beam for c in cube]).astype(np.complex64)
    noise = head["SKYSIG"] * np.sqrt(n) / np.sqrt(4 * np.pi) / s
    t = np.array([head[f"MJD{k:04d}"] for k in range(n)])
    t = ((t - t[0]) / (t[-1] - t[0]))[:, None, None]
    best, path = np.full((side, side), -np.inf, np.float32), np.zeros((side, side, 2), np.float32)
    for dx in np.arange(4, 62, 2.):                 # west is to the right: retrograde motion near opposition
        moved = flat * np.exp(2j * np.pi * dx * t * fx).astype(np.complex64)
        for dy in np.arange(-26, 27, 2.):
            snr = irfft2((moved * np.exp(2j * np.pi * dy * t * fy).astype(np.complex64)).sum(0), (side, side)) / noise
            better = snr > best
            best[better], path[better] = snr[better], (dx, dy)
    # brightest first; a fainter peak whose path meets an accepted one is the same body at a wrong speed
    y, x = np.nonzero(best > threshold)
    kept = []
    for i in np.argsort(-best[y, x]):
        track = np.array([x[i], y[i]]) + path[y[i], x[i]] * t[:, 0]
        if all(np.linalg.norm(track - k, axis=1).min() > 5 for k in kept):
            kept.append(track)
    wcs, out = WCS(head).celestial, []
    for k in kept:
        ra, dec = wcs.all_pix2world(k[[0, -1], 0], k[[0, -1], 1], 0)
        out.append([float(ra[0]), float(dec[0]), float(ra[1]), float(dec[1])])
    return out
