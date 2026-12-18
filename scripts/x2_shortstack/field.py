"""Field-agnostic x2_shortstack inputs: tile geometry, fakes, reprojected CCDs and matched-filter maps.

Generalises full_tile.py (E1 only) to any exposures, CCD files and bands. With E1 rows,
the E1 population and E1 tile it gives the same maps; field_build_parity.py checks that.
Images are read only inside the caller's image-cache context.
"""
from dataclasses import dataclass
from pathlib import Path
import sys
from time import perf_counter
sys.path.insert(0, str(Path(__file__).resolve().parent))
sys.path.insert(1, str(Path(__file__).resolve().parents[1]))
# Last, so this folder's search.py wins over decam_single_season/search.py.
import codepaths; codepaths.add(len(sys.path))  # noqa: E401,E402

import numpy as np
from astropy.io import fits
from astropy.wcs import WCS
from scipy import ndimage as nd
from scipy.interpolate import RectBivariateSpline

import orbits
from psf_stamps import extract_star_library, render_star_stamp
from search import ASEC, K, POLE, basis, observer, templates
import field_gpu  # noqa: E402

PIX = .526
# Magnitude offset from r for the matched filter's flux unit, per band (first letter of FILTER).
# i and z are the E1 values. VR is treated like r, as in next_fields.py; it has not been measured.
SCALE = {"i": .28, "z": .43, "r": 0., "V": 0.}
SEPARATION = 4      # arcsec between fake midpoints, in units of PIX as in e1_trial


@dataclass(frozen=True)
class Tile:
    ra: float
    dec: float
    radius: int          # searched half-width in pixels
    mx: int              # margins for motion and PSF, pixels
    my: int
    pix: float = PIX

    @property
    def X(self):
        return self.radius + self.mx

    @property
    def Y(self):
        return self.radius + self.my

    @property
    def size(self):
        return 2*self.radius + 1

    @property
    def shape(self):
        return (2*self.Y + 1, 2*self.X + 1)

    def wcs(self):
        tan = WCS(naxis=2)
        tan.wcs.crval = [self.ra, self.dec]
        tan.wcs.crpix = [1, 1]
        tan.wcs.ctype = ["RA---TAN", "DEC--TAN"]
        tan.wcs.cdelt = [1/3600]*2
        return tan


def coords(w, grid, tile):
    """Smooth TAN-to-CCD mapping on a coarse mesh, checked at off-grid points (as full_tile.coords)."""
    X, Y, PIX_ = tile.X, tile.Y, tile.pix
    y, x = np.mgrid[-Y:Y:61j, -X:X:71j]
    src = w.all_world2pix(*grid.all_pix2world(x*PIX_, y*PIX_, 0), 0)
    sy, sx = np.arange(-Y, Y+1), np.arange(-X, X+1)
    xx, yy = [RectBivariateSpline(y[:, 0], x[0], z)(sy, sx) for z in src]
    k = np.s_[7::51, 9::49]
    ty, tx = np.meshgrid(sy[7::51], sx[9::49], indexing="ij")
    actual = w.all_world2pix(*grid.all_pix2world(tx*PIX_, ty*PIX_, 0), 0)
    np.testing.assert_allclose([xx[k], yy[k]], actual, rtol=0, atol=.002)
    return yy, xx


def motions(t, center, lo, hi):
    """Trial tracks (arcsec offsets from the midpoint) for one window and distance band."""
    mid = (t[0] + t[-1])/2
    obs = observer(np.r_[t, mid])
    u, axes = basis(*center)
    return mid, u, axes, list(templates(t - mid, obs, u, axes, lo, hi))


def in_band(u):
    return abs(u @ POLE) <= np.sin(np.deg2rad(16))


def population(seed, t, mid, u, axes, radius, pix=PIX, dist=(500, 800), mags=(23, 26), n=150):
    """e1_trial.population with the distance and magnitude ranges as parameters.
    Gravity and light time through orbits.integrate_gravity; q = 200 AU, prograde, i 1-15 deg,
    redrawn when i is below the ecliptic latitude of the point (no such orbit reaches it)."""
    rng = np.random.default_rng(seed)
    times = np.r_[t, mid]
    observers, _ = orbits.observer_ephemeris(times)
    sun, sv = orbits.sun_posvel(mid)
    colors = orbits.kbo_colors()
    objects = []
    while len(objects) < n:
        xy = rng.uniform(-radius+4, radius-4, 2)*pix
        if any(np.linalg.norm(xy-o["xy"]) < SEPARATION for o in objects):
            continue
        d = rng.uniform(*dist)
        a = rng.uniform((d+200)/2, 500)
        inc = np.deg2rad(rng.uniform(1, 15))
        aim = u + xy @ axes/ASEC
        aim /= np.linalg.norm(aim)
        origin = observers[-1] - sun
        rho = np.sqrt(d*d - origin @ origin + (origin @ aim)**2) - origin @ aim
        radial = (origin + rho*aim)/d
        east = np.cross(POLE, radial)
        cos_pa = np.cos(inc)/np.linalg.norm(east)
        if cos_pa > 1:
            # An orbit inclined less than the ecliptic latitude here cannot pass through this point.
            # Never true at opposition on the ecliptic, so E1 draws are unchanged.
            continue
        east /= np.linalg.norm(east)
        tang = cos_pa*east + rng.choice([-1, 1])*np.sqrt(1-cos_pa**2)*np.cross(radial, east)
        vt = np.sqrt(orbits.MU*(400-40000/a))/d
        vr = rng.choice([-1, 1])*np.sqrt(max(0, orbits.MU*(2/d-1/a)-vt**2))
        ra, dec = orbits.integrate_gravity(sun+d*radial, sv+vt*tang+vr*radial, mid, times, observers)
        dirs = np.array([basis(a0, d0)[0] for a0, d0 in zip(ra, dec)])
        track = ASEC*(dirs @ axes.T)/(dirs @ u)[:, None]
        if (np.max(abs(track[-1])) > (radius-3)*pix or
                any(np.linalg.norm(track[-1]-o["xy"]) < SEPARATION for o in objects)):
            continue
        objects.append(dict(xy=track[-1], track=track[:-1], d=d, mag=rng.uniform(*mags),
                            colors=colors[rng.integers(len(colors))]))
    return objects


def read_ccd(img, dqm):
    with fits.open(img) as z:
        h = z[1].header.copy() if len(z) > 1 else z[0].header.copy()
        zp = float(z[0].header.get("MAGZERO") or h["MAGZERO"])
        raw = (z[1] if len(z) > 1 else z[0]).data.astype(np.float32)
    with fits.open(dqm) as z:
        raw[(z[1] if len(z) > 1 else z[0]).data != 0] = np.nan
    return h, zp, raw


def project(rows, tile, truth, worlds, rngs, log=print, gpu=None):
    """Reproject every listed CCD of every exposure onto the tile, injecting each seed's fakes
    at native resolution first. rows: dicts with key, band, mjd and files {ccd: (img, dqm)}.
    Returns {seed: float32 [exposure, y, x]} in units of zero point 25, NaN where invalid.
    Seed 0 is the clean map. Sets row['stars'] and row['fwhm'].
    gpu: None for the CPU, or a field_gpu.Gpu for the star library's medians and max filter, the sky and
    frame medians and the bilinear sampling; the frames are identical either way (test_field_gpu.py)."""
    start = perf_counter()
    tan = tile.wcs()
    shape = (len(rows), *tile.shape)
    frames = {s: np.full(shape, np.nan, np.float32) for s in [0, *truth]}
    for j, row in enumerate(rows):
        widths, row["stars"] = [], {}
        for c, (img, dqm) in row["files"].items():
            h, zp, raw = read_ccd(img, dqm)
            w = WCS(h)
            yy, xx = coords(w, tan, tile)
            iy, ix = np.where((xx >= 0) & (xx < raw.shape[1]-1) & (yy >= 0) & (yy < raw.shape[0]-1))
            if not len(iy):
                continue
            widths.append(float(h["FWHM"]))
            if gpu is None:
                sky = float(np.nanmedian(raw[::4, ::4]))
                lib = extract_star_library(raw-sky, widths[-1], float(h["SATURATE"])-sky)
            else:
                sky = float(gpu.median(raw[::4, ::4]))
                lib = field_gpu.star_library(gpu, raw-sky, widths[-1], float(h["SATURATE"])-sky)
            if not lib.stars or lib.used_fallback:
                raise RuntimeError(f"{row['key']} {c}: no empirical stars")
            row["stars"][c] = len(lib.stars)
            loc = np.stack([yy[iy, ix], xx[iy, ix]])
            datas = []
            for s in frames:
                data = raw.copy() if s else raw
                if s:
                    ra, dec = worlds[s]
                    cx, cy = w.all_world2pix(ra[:, j], dec[:, j], 0)
                    for x, y, o in zip(cx, cy, truth[s]):
                        mag = orbits.band_mean_mag(o["mag"], *o["colors"], row["band"]) - orbits.KBO_BRIGHTER
                        render_star_stamp(data, x, y, 10**(.4*(zp-mag)), lib, rngs[s], 4.)
                datas.append(data)
            if gpu is None:
                sampled = [nd.map_coordinates(data, loc, order=1) for data in datas]
            else:
                sampled = gpu.bilinear(np.stack(datas), loc)
            for frame, vals in zip(frames.values(), sampled):
                med = np.nanmedian(vals) if gpu is None else gpu.median(vals)
                frame[j, iy, ix] = (vals-med)*10**(.4*(25-zp))
        if not widths:
            raise RuntimeError(f"{row['key']}: no listed CCD overlaps the tile")
        row["fwhm"] = float(np.median(widths))
        log(row["key"], row["stars"], round(perf_counter()-start, 1), flush=True)
    return frames


def stack_median(stack):
    """Per-pixel median over axis 0 of the finite values, and their count; NaN where none.
    Gives the same values, bit for bit, as np.ma.median(np.ma.masked_invalid(stack), axis=0) (the two middle
    values summed from +0, then halved, in the stack's dtype) at about a tenth of the time."""
    n = len(stack)
    ok = np.isfinite(stack)
    count = ok.sum(axis=0)
    cols = np.where(ok, stack, np.inf).reshape(n, -1).T
    cols.sort(axis=1)
    c = count.ravel()
    high = np.minimum(c//2, n-1)
    low = np.where(c % 2 == 1, high, np.maximum(high-1, 0))
    rows = np.arange(len(c))
    ref = ((0 + cols[rows, low]) + cols[rows, high])/2   # NumPy sums from +0, so -0 middles give +0
    ref[c == 0] = np.nan
    return ref.reshape(stack.shape[1:]), count


def filter_frames(rows, frames, template="band_median", min_other=3, gpu=None):
    """Per-band median template, static-source mask, Gaussian matched filter (full_tile/e1_trial).

    template "band_median" (v1, the validated and evaluated version): one median of all the band's exposures.
    A band with a single exposure gives zero noise and the scan stops.
    template "other_nights" (v2): each night's template is the median of the band's exposures from other
    nights, where at least min_other of them are valid at a pixel, else the pixel is invalid; the static mask
    comes from that same template. A slow object's own night never enters its template. Frames left with no
    valid pixels, or no template at all (the band's only night), become invalid. The template's noise is
    shared by a slow object's samples within a night and is not modelled: the cutoffs from shuffled-night
    controls absorb it. Adding it to each frame's noise (err**2 + k*err_template**2) normalised the scores but
    recovered fewer fakes at the same false-alarm rate on retired tiles (17 December), so it was dropped.
    gpu: None for the CPU, or a field_gpu.Gpu for the stack medians, max filters and noise medians. The
    Gaussian filter stays on the CPU, where SciPy rounds from double; the maps are identical either way."""
    p, f = np.full_like(frames, np.nan), np.full_like(frames, np.nan)
    for band in sorted({r["band"] for r in rows}):
        if band not in SCALE:
            raise ValueError(f"No colour scale for band {band}")
        ids = [i for i, r in enumerate(rows) if r["band"] == band]
        if template == "band_median":
            groups = [(ids, ids)]
        elif template == "other_nights":
            nights = sorted({rows[i]["night"] for i in ids})
            groups = [([i for i in ids if rows[i]["night"] == n], [i for i in ids if rows[i]["night"] != n])
                      for n in nights]
        else:
            raise ValueError(f"Unknown template {template}")
        for members, others in groups:
            if not others:
                continue
            ref, count = stack_median(frames[others]) if gpu is None else gpu.stack_median(frames[others])
            if template == "other_nights":
                ref[count < min_other] = np.nan
            if gpu is None:
                static = nd.maximum_filter(ref > 6*1.4826*np.nanmedian(abs(ref)), size=9)
            else:
                static = gpu.max_filter_bool(ref > 6*1.4826*gpu.median(abs(ref)), 9)
            for i in members:
                diff = frames[i]-ref
                invalid = ~np.isfinite(diff)
                bad = static | (nd.maximum_filter(invalid, size=5) if gpu is None else gpu.max_filter_bool(invalid, 5))
                if template == "other_nights" and not (~bad).any():
                    continue
                sig = rows[i]["fwhm"]/2.355/2
                amp = nd.gaussian_filter(np.nan_to_num(diff), sig)*4*np.pi*sig**2
                if gpu is None:
                    amp -= np.median(amp[~bad])
                    err = 1.4826*np.median(abs(amp[~bad]))
                else:
                    med, mad = gpu.median(amp, ~bad, mad=True)
                    amp -= med
                    err = 1.4826*mad
                if template == "other_nights" and not err > 0:
                    continue
                scale = 10**(.4*SCALE[band])
                p[i] = amp*scale/err**2
                f[i] = scale**2/err**2
                p[i, bad] = f[i, bad] = np.nan
    return p, f


def clip(p, f, cap):
    bound = cap*np.sqrt(f)
    np.clip(p, -bound, bound, out=p)
    return p, f


def trials(t, lo, hi):
    """The (distance, transverse branch) pairs search.templates scans for times t."""
    half = np.ptp(t)/2
    steps = max(1, int(np.ceil((1/lo-1/hi)*ASEC*K*half/0.2)))
    return [(1/inv, side) for inv in np.linspace(1/lo, 1/hi, steps+1) for side in (-1, 0, 1)]


def offsets(t_eval, mid, center, pairs):
    """Arcsec offsets from the midpoint of each trial at times t_eval (same arithmetic as search.templates).
    Controls pass shuffled times; the trial list stays that of the real times."""
    earth = observer(np.r_[t_eval, mid])
    u, axes = basis(*center)
    t = np.asarray(t_eval) - mid
    dot = earth[-1] @ u
    out = []
    for r, side in pairs:
        rho = np.sqrt(r*r-earth[-1]@earth[-1]+dot*dot)-dot
        start = earth[-1] + rho*u
        unit = start/r
        pro = np.cross(POLE, unit)
        pro /= np.linalg.norm(pro)
        north = np.cross(unit, pro)
        v = K/r*(np.sqrt(400-40000/425)*pro + side*2/3*np.sqrt(320)*np.sin(np.deg2rad(15))*north)
        ray = start + t[:, None]*v - earth[:-1]
        out.append(ASEC*(ray@axes.T)/(ray@u)[:, None])
    return np.array(out)
