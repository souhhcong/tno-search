"""Crowded-field transient detection. Keeps sources that are absent from same-band images of other nights."""

import concurrent.futures as cf
import json
import os
import sys
import warnings
from pathlib import Path

import numpy as np
from astropy.io import fits
from known_query import ccd_wcs
from scipy import ndimage
from scipy.spatial import cKDTree

ROOT = Path(os.environ.get("PLANE_ROOT", "data/plane_test"))
RAW, OUT = ROOT / "raw", ROOT / os.environ.get("PLANE_RUN", "run")
CAT = OUT / "cat"
FAKES = json.loads((OUT / "fakes.json").read_text())["ccd"] if (OUT / "fakes.json").exists() else {}
SNR, DIFF_SNR, DIFF_FRAC = 5.0, 5.0, 0.5
STATIC, PAIR = 0.8, 0.5  # arcsec: veto radius on other nights, two-band match within a night
BOX = 128
warnings.filterwarnings("ignore")


def grid_stat(a, f):
    """Evaluate f on BOX-pixel cells and interpolate back to the full frame."""
    ny, nx = a.shape
    cells = np.array([[f(a[j : j + BOX, i : i + BOX]) for i in range(0, nx, BOX)] for j in range(0, ny, BOX)])
    bad = ~np.isfinite(cells)
    if bad.all():
        return np.full(a.shape, np.nan, np.float32)
    cells[bad] = np.nanmedian(cells)
    cells = ndimage.median_filter(cells, 3)
    y, x = np.mgrid[0:ny, 0:nx].astype(np.float32)
    return ndimage.map_coordinates(cells, [(y - BOX / 2) / BOX, (x - BOX / 2) / BOX], order=1, mode="nearest").astype(np.float32)


def flux_map(key, ext):
    """Matched-filter total flux and its local noise. Masked pixels carry no weight."""
    with fits.open(RAW / f"{key}_{ext}_img.fits") as f:
        data, hdr = f[1].data.astype(np.float32), f[1].header
    for x, y, counts in FAKES.get(f"{key}_{ext}", []):
        # Simulated objects: Moffat profile, beta 3, with photon noise left out.
        alpha = float(np.clip(hdr.get("FWHM") or 4.5, 3, 9)) / 2 / np.sqrt(2 ** (1 / 3) - 1)
        i, j = int(round(x)), int(round(y))
        a, b = max(0, j - 30), max(0, i - 30)
        yy, xx = np.mgrid[a : min(data.shape[0], j + 31), b : min(data.shape[1], i + 31)]
        data[yy, xx] += counts * 2 / (np.pi * alpha**2) * (1 + ((xx - x) ** 2 + (yy - y) ** 2) / alpha**2) ** -3
    with fits.open(RAW / f"{key}_{ext}_dqm.fits") as f:
        # 7 marks transients found by the archive pipeline, the very objects searched for here.
        ok = np.isin(f[1].data, (0, 7)) & np.isfinite(data)
    med = lambda c: np.nanmedian(c) if np.isfinite(c).mean() > 0.2 else np.nan  # noqa: E731
    d = np.where(ok, data, np.nan)
    d -= grid_stat(d, med)
    sigma = float(np.clip(hdr.get("FWHM") or 4.5, 3, 9)) / 2.355
    r = int(np.ceil(3.5 * sigma))
    g = np.exp(-0.5 * (np.arange(-r, r + 1) / sigma) ** 2)
    g /= g.sum()
    conv = lambda a, k: ndimage.convolve1d(ndimage.convolve1d(a, k, 0, mode="constant"), k, 1, mode="constant")  # noqa: E731
    w = conv(ok.astype(np.float32), g**2) / (g**2).sum() ** 2
    flux = conv(np.where(ok, np.nan_to_num(d), 0).astype(np.float32), g) / ((g**2).sum() ** 2 * np.maximum(w, 1e-3))
    flux[w < 0.75] = np.nan
    mad = lambda c: 1.4826 * np.nanmedian(np.abs(c - np.nanmedian(c))) if np.isfinite(c).mean() > 0.2 else np.nan  # noqa: E731
    return flux, grid_stat(flux, mad), hdr


def detect(job):
    key, ext, head = job
    path = CAT / f"{key}_{ext}.npy"
    if path.exists():
        return
    flux, noise, _ = flux_map(key, ext)
    s = np.nan_to_num(flux / noise, nan=-99)
    peak = (s == ndimage.maximum_filter(s, 5)) & (s >= SNR)
    peak[:3] = peak[-3:] = peak[:, :3] = peak[:, -3:] = False
    y, x = np.nonzero(peak)

    def sub(a, b, c):
        with np.errstate(all="ignore"):
            return np.nan_to_num(np.clip(0.5 * (a - c) / (a - 2 * b + c), -0.6, 0.6))

    fx = x + sub(s[y, x - 1], s[y, x], s[y, x + 1])
    fy = y + sub(s[y - 1, x], s[y, x], s[y + 1, x])
    w, *_ = ccd_wcs(head)
    ra, dec = w.all_pix2world(fx, fy, 0)
    np.save(path, np.c_[ra, dec, flux[y, x], noise[y, x], s[y, x]])


def force(job):
    """Flux of positions from other nights measured on this CCD."""
    key, ext, head, ra, dec = job
    w, nx, ny = ccd_wcs(head)
    x, y = w.all_world2pix(ra, dec, 0, quiet=True)
    q = np.flatnonzero((x > 3) & (x < nx - 4) & (y > 3) & (y < ny - 4))
    if not len(q):
        return q, None, None
    flux, noise, _ = flux_map(key, ext)
    at = [y[q], x[q]]
    return q, ndimage.map_coordinates(flux, at, order=1), ndimage.map_coordinates(noise, at, order=0)


def plane(ra, dec, c):
    return np.c_[(ra - c[0]) * np.cos(np.radians(c[1])) * 3600, (dec - c[1]) * 3600]


def xyz(ra, dec):
    a, d = np.radians(ra), np.radians(dec)
    return np.c_[np.cos(d) * np.cos(a), np.cos(d) * np.sin(a), np.sin(d)]


def arc(s):
    return np.radians(s / 3600)


def main():
    CAT.mkdir(exist_ok=True, parents=True)
    plan = json.loads((ROOT / "plan.json").read_text())
    heads = {r[0]: json.loads((RAW / f"{r[0]}_hdr.json").read_text()) for r in plan}
    ccds = [(r[0], e, heads[r[0]][i]) for r in plan for i, e in r[3]]
    with cf.ProcessPoolExecutor(max(1, (os.cpu_count() or 4) - 2)) as pool:
        list(pool.map(detect, ccds, chunksize=4))
        cat = {}
        for r in plan:
            a = [np.load(CAT / f"{r[0]}_{e}.npy") for _, e in r[3]]
            cat[r[0]] = np.concatenate(a)
        band = {r[0]: r[1]["ifilter"][0] for r in plan}
        night = {k: k[4:10] for k in band}
        tree = {k: cKDTree(xyz(*c[:, :2].T)) for k, c in cat.items()}
        # Relative zero points within a band from matched bright stars.
        zero = {}
        for b in "griz":
            keys = [k for k in cat if band[k] == b]
            todo, zero_b = set(keys), {}
            while todo:
                ref = max(todo, key=lambda k: len(cat[k]))
                zero_b[ref], front = 1.0, [ref]
                todo.discard(ref)
                while front:
                    a = front.pop()
                    for k in list(todo):
                        sel = np.flatnonzero(cat[k][:, 4] > 50)
                        d, j = tree[a].query(xyz(*cat[k][sel, :2].T), distance_upper_bound=arc(0.5))
                        ok = np.isfinite(d)
                        if ok.sum() > 100:
                            zero_b[k] = zero_b[a] * np.median(cat[a][j[ok], 2] / cat[k][sel[ok], 2])
                            todo.discard(k)
                            front.append(k)
            zero.update(zero_b)
            print(b, "relative zero points", {k[4:]: round(float(v), 3) for k, v in zero_b.items()}, flush=True)
        orphans = {}
        for k, c in cat.items():
            p = xyz(*c[:, :2].T)
            keep = np.ones(len(c), bool)
            for o in cat:
                if night[o] != night[k]:
                    keep &= ~np.isfinite(tree[o].query(p, distance_upper_bound=arc(STATIC))[0])
            orphans[k] = c[keep]
            print(k, band[k], "sources", len(c), "not seen on other nights", keep.sum(), flush=True)
        # A moving object leaves blank sky behind. Compare with every same-band image of the place from another night.
        # Without such an image a source is dropped. A blank g or r image proves nothing, because red stars show only in i and z.
        size = {k: len(c) for k, c in orphans.items()}
        worst = {k: np.full(n, np.inf) for k, n in size.items()}
        same = {k: np.zeros(n, int) for k, n in size.items()}
        order = list(orphans)
        pos = np.concatenate([orphans[k][:, :2] for k in order])
        owner = np.concatenate([np.full(size[k], i) for i, k in enumerate(order)])
        index = np.concatenate([np.arange(size[k]) for k in order])
        nights = np.array([night[k] for k in order])[owner]
        bands = np.array([band[k] for k in order])[owner]
        where = {(n, b): np.flatnonzero((nights != n) & (bands == b)) for n in set(night.values()) for b in set(band.values())}
        jobs = []
        for o, e, h in ccds:
            w, nx, ny = ccd_wcs(h)
            ra, dec = w.all_pix2world([0, nx, 0, nx], [0, 0, ny, ny], 0)
            q = where[night[o], band[o]]
            q = q[(pos[q, 0] > min(ra)) & (pos[q, 0] < max(ra)) & (pos[q, 1] > min(dec)) & (pos[q, 1] < max(dec))]
            if len(q):
                jobs.append((q, (o, e, h, pos[q, 0], pos[q, 1])))
        for (q, (o, *_)), (r, f, n) in zip(jobs, pool.map(force, [j[1] for j in jobs], chunksize=2)):
            if f is None:
                continue
            good = np.isfinite(f) & np.isfinite(n)
            r, f, n = q[r[good]], f[good], n[good]
            for i in np.unique(owner[r]):
                k, m = order[i], owner[r] == i
                at = index[r[m]]
                mine, err = orphans[k][at, 2] * zero[k], orphans[k][at, 3] * zero[k]
                ref, noise = f[m] * zero[o], n[m] * zero[o]
                diff = np.minimum((mine - ref) / np.hypot(err, noise) / DIFF_SNR, (mine - ref) / mine / DIFF_FRAC)
                np.minimum.at(worst[k], at, diff)
                np.add.at(same[k], at, 1)
    out = {}
    mjd = {r[0]: r[1]["mjd_obs"] for r in plan}
    for n in sorted(set(night.values())):
        singles = []
        for k in [k for k in cat if night[k] == n]:
            ok = (same[k] > 0) & (worst[k] >= 1)
            o = orphans[k][ok]
            singles += [(a[0], a[1], float(m), a[4], k, band[k]) for a, m in zip(o, -2.5 * np.log10(o[:, 2] * zero[k]))]
        where_s = xyz([s[0] for s in singles], [s[1] for s in singles]) if singles else np.zeros((0, 3))
        used, rows = set(), []
        pairs = cKDTree(where_s).query_pairs(arc(PAIR)) if len(singles) > 1 else []
        groups = [
            (i, j)
            for i, j in sorted(pairs, key=lambda p: np.linalg.norm(where_s[p[0]] - where_s[p[1]]))
            if singles[i][5] != singles[j][5]
        ]
        for g in groups + [(i,) for i in range(len(singles))]:
            if used & set(g):
                continue
            used |= set(g)
            m = [singles[i] for i in g]
            w = np.array([a[3] for a in m]) ** 2
            rows.append(
                dict(
                    night=n,
                    mjd=float(np.mean([mjd[a[4]] for a in m])),
                    ra=float(w @ [a[0] for a in m] / w.sum()),
                    dec=float(w @ [a[1] for a in m] / w.sum()),
                    mags={a[5]: round(a[2], 2) for a in m},
                    snr=[round(float(a[3]), 1) for a in m],
                )
            )
        out[n] = rows
        print(n, "transients", len(rows), "in two bands", sum(len(r["mags"]) == 2 for r in rows), flush=True)
    (OUT / "transients.json").write_text(json.dumps(out))


if __name__ == "__main__":
    sys.exit(main())
