"""Turn the downloaded chips into star-subtracted, matched-filtered maps along the track.

Every exposure is put on one tangent-plane grid and tied to DES DR2 stars (reference_stars.py) in position and
brightness. Header zero points are not used: they differ by up to 1.3 mag between the archive's processed copies. The fixed sky under it is the median of the other nights in that band. For each exposure we save
    psi = sum(weight * difference * psf)   and   phi = sum(weight * psf**2)
in units of the flux of an r = 25 object with solar colours, so that a stack's best flux is sum(psi) / sum(phi)
and its score is sum(psi) / sqrt(sum(phi)).

    track_maps.py            writes maps/<exposure>.npz and maps/summary.json
"""

import json
import warnings
from concurrent.futures import ProcessPoolExecutor, ThreadPoolExecutor
from pathlib import Path

import numpy as np
from astropy.io import fits
from astropy.wcs import WCS
from scipy import ndimage as ndi
from scipy.signal import fftconvolve
from scipy.spatial import cKDTree
import sys
sys.path.insert(0, str(next(p for p in Path(__file__).resolve().parents if p.name == "scripts")))
import codepaths; codepaths.add()  # noqa: E401,E402
import two_point_orbits as orbits

HOME = Path("data/precovery/iras_akari")
RAW, MAPS = HOME / "raw", HOME / "maps"
STEP = 0.25          # arcsec, working grid
THIN = 2             # saved maps keep every second pixel
WEST, SOUTH, WIDE, HIGH = -500.0, 250.0, 1350.0, 920.0  # arcsec, holds the whole track and its border
BORDER = 75.0        # arcsec around the family's track in each exposure
SOLAR = {"g": 0.44, "r": 0.0, "i": -0.11, "z": -0.14, "Y": -0.15}  # band minus r
ZERO = 25.0
MIN_TEMPLATE = 3     # other nights needed under a pixel
STAR_LIMIT = 8.0     # drop pixels where the fixed sky is brighter than this many sigma of one exposure
PSF_RADIUS = 12      # working pixels, 3 arcsec
SHAPE = (int(HIGH / STEP), int(WIDE / STEP))


def grid_wcs_pixels(wcs, rows, cols, shift):
    """Chip pixel coordinates of grid pixels, from a coarse net."""
    r, c = np.arange(rows[0], rows[1] + 40, 40), np.arange(cols[0], cols[1] + 40, 40)
    x, y = np.meshgrid(WEST + (c + shift[0]) * STEP, SOUTH + (r + shift[1]) * STEP)
    px, py = wcs.wcs_world2pix(*orbits.to_sky(x, y), 0)
    at = np.meshgrid((np.arange(*rows) - rows[0]) / 40, (np.arange(*cols) - cols[0]) / 40, indexing="ij")
    return [ndi.map_coordinates(p, at, order=1) for p in (py, px)]


def background(image, good, cell=128):
    ny, nx = image.shape[0] // cell, image.shape[1] // cell
    sky, noise = np.zeros((ny, nx)), np.zeros((ny, nx))
    for j in range(ny):
        for i in range(nx):
            s = (slice(j * cell, (j + 1) * cell), slice(i * cell, (i + 1) * cell))
            v = image[s][good[s]]
            if v.size < 500:
                sky[j, i] = noise[j, i] = np.nan
                continue
            for _ in range(4):
                m, d = np.median(v), 1.4826 * np.median(np.abs(v - np.median(v)))
                v = v[np.abs(v - m) < 3 * d]
            sky[j, i], noise[j, i] = m, d
    full = []
    for a in (sky, noise):
        a = np.where(np.isfinite(a), a, np.nanmedian(a))
        a = ndi.median_filter(a, 3)
        at = np.meshgrid((np.arange(image.shape[0]) + .5) / cell - .5, (np.arange(image.shape[1]) + .5) / cell - .5, indexing="ij")
        full.append(ndi.map_coordinates(a, at, order=1, mode="nearest"))
    return full


def warp(key, chips, shift):
    """One exposure on the grid, moved by shift pixels: sky-subtracted counts and noise, NaN where no pixel is good."""
    out, noise = np.full(SHAPE, np.nan, np.float32), np.full(SHAPE, np.nan, np.float32)
    for _, ext, _ in chips:
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            with fits.open(RAW / f"{key}_{ext}_img.fits") as f:
                image, hdr = f[1].data.astype(np.float32), f[1].header
                wcs = WCS(hdr)
            with fits.open(RAW / f"{key}_{ext}_dqm.fits") as f:
                good = (f[1].data == 0) & np.isfinite(image)
        good[:20], good[-20:], good[:, :20], good[:, -20:] = False, False, False, False
        sky, sigma = background(image, good)
        cx, cy = orbits.to_plane(*wcs.wcs_pix2world([0, 2045, 0, 2045], [0, 0, 4093, 4093], 0))
        cols = np.clip(np.array([(cx.min() - WEST) / STEP, (cx.max() - WEST) / STEP + 1]).astype(int), 0, SHAPE[1])
        rows = np.clip(np.array([(cy.min() - SOUTH) / STEP, (cy.max() - SOUTH) / STEP + 1]).astype(int), 0, SHAPE[0])
        if np.ptp(cols) == 0 or np.ptp(rows) == 0:
            continue
        at = grid_wcs_pixels(wcs, rows, cols, shift)
        value = ndi.map_coordinates(np.where(good, image - sky, 0), at, order=3, mode="constant", cval=0)
        clean = ndi.map_coordinates(good.astype(np.float32), at, order=1, mode="constant", cval=0) > 0.999
        s = (slice(*rows), slice(*cols))
        out[s] = np.where(clean, value, out[s])
        noise[s] = np.where(clean, ndi.map_coordinates(sigma, at, order=1, mode="nearest"), noise[s])
    return out, noise


def reference(name):
    """Tangent-plane positions and magnitudes of isolated reference stars, and of all of them."""
    t = np.genfromtxt(HOME / "reference_stars.csv", delimiter=",", names=True)
    x, y = orbits.to_plane(t["ra"], t["dec"])
    gap = cKDTree(np.column_stack([x, y])).query(np.column_stack([x, y]), k=2)[0][:, 1]
    return np.column_stack([x, y, t[name]])[(gap > 6) & np.isfinite(t[name])]


def stamps(image, stars, shift=(0.0, 0.0)):
    """Cuts around the stars, centred to a fraction of a pixel. Incomplete ones are dropped."""
    n = PSF_RADIUS + 3
    cuts, used = [], []
    for k, (x, y, _) in enumerate(stars):
        i, j = (x - WEST) / STEP + shift[0], (y - SOUTH) / STEP + shift[1]
        a, b = int(round(i)), int(round(j))
        if a - n < 0 or b - n < 0 or a + n >= SHAPE[1] or b + n >= SHAPE[0]:
            continue
        cut = image[b - n:b + n + 1, a - n:a + n + 1]
        if np.isfinite(cut).all():
            cuts.append(ndi.shift(cut, (b - j, a - i), order=3, mode="nearest")[3:-3, 3:-3])
            used.append(k)
    return np.array(cuts), stars[used]


def offsets(cuts):
    """Star centroids relative to where the catalogue puts them, in pixels."""
    n = PSF_RADIUS
    yy, xx = np.mgrid[-n:n + 1, -n:n + 1]
    out = np.zeros((len(cuts), 2))
    for _ in range(6):
        w = np.exp(-((xx - out[:, 0, None, None])**2 + (yy - out[:, 1, None, None])**2) / 2 / (0.5 / STEP)**2) * cuts
        total = w.sum((1, 2))
        out += 2 * np.column_stack([(w * (xx - out[:, 0, None, None])).sum((1, 2)), (w * (yy - out[:, 1, None, None])).sum((1, 2))]) / total[:, None]
    return out


def star_profile(cuts):
    """Median star, scaled to a sum of 1."""
    y, x = np.mgrid[-PSF_RADIUS:PSF_RADIUS + 1, -PSF_RADIUS:PSF_RADIUS + 1]
    core = np.hypot(x, y) * STEP < 1.0
    p = np.median(cuts / cuts[:, core].sum(1)[:, None, None], 0)
    p = np.where(np.hypot(x, y) <= PSF_RADIUS, np.maximum(p, 0), 0)
    return p / p.sum()


def calibrate(key, chips, stars):
    """One exposure tied to the reference stars, in units of an r = 25 solar-coloured object."""
    image, noise = warp(key, chips, (0.0, 0.0))
    level = np.nanmedian(noise)
    cuts, _ = stamps(image, stars)
    good = (cuts.max((1, 2)) > 25 * level) & (cuts.max((1, 2)) < 25000)
    if good.sum() < 8:
        return None
    move = offsets(cuts[good])
    shift = np.median(move, 0)
    scatter = 1.4826 * np.median(np.abs(move - shift), 0) * STEP
    image, noise = warp(key, chips, shift)
    cuts, used = stamps(image, stars)
    good = (cuts.max((1, 2)) > 25 * level) & (cuts.max((1, 2)) < 25000)
    psf = star_profile(cuts[good])
    flux = (cuts[good] * psf).sum((1, 2)) / (psf**2).sum()
    zeros = used[good][:, 2] + 2.5 * np.log10(flux)
    zero = np.median(zeros)
    spread = 1.4826 * np.median(np.abs(zeros - zero))
    return image, noise, psf, float(zero), dict(stars=int(good.sum()), shift=np.round(shift * STEP, 3).tolist(),
                                                scatter=np.round(scatter, 3).tolist(), zero=round(float(zero), 3), zero_scatter=round(float(spread), 3))


def filtered(difference, noise, p):
    """psi and phi of a difference image. NaN pixels carry no weight."""
    ok = np.isfinite(difference) & np.isfinite(noise)
    w = np.where(ok, 1 / np.where(ok, noise, 1)**2, 0)
    psi = fftconvolve(np.where(ok, difference, 0) * w, p, "same")
    phi = fftconvolve(w, p**2, "same")
    covered = fftconvolve(ok.astype(np.float32), p, "same")  # share of the PSF on good pixels
    return psi, np.where(covered > 0.8, phi, 0)


def track_box(mjd, orb):
    x, y = orbits.predict(orb, np.full(orb.shape[1], mjd))
    i0, i1 = ((np.array([x.min() - BORDER, x.max() + BORDER]) - WEST) / STEP).astype(int)
    j0, j1 = ((np.array([y.min() - BORDER, y.max() + BORDER]) - SOUTH) / STEP).astype(int)
    return max(j0, 0), min(j1, SHAPE[0]), max(i0, 0), min(i1, SHAPE[1])


def one_map(key, mjd, box, own, others, noise, psf):
    """Save psi and phi of one exposure on its part of the sky. Returns its summary."""
    j0, j1, i0, i1 = box
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        fixed = np.nanmedian(others, 0)
    fixed[np.isfinite(others).sum(0) < MIN_TEMPLATE] = np.nan
    sky_psi, sky_phi = filtered(fixed, noise, psf)
    difference = own - fixed
    difference -= background(np.nan_to_num(difference), np.isfinite(difference))[0]  # small sky offsets would add up in a stack
    psi, phi = filtered(difference, noise, psf)
    phi[sky_psi > STAR_LIMIT * np.sqrt(np.maximum(sky_phi, 1e-12))] = 0
    z = psi[phi > 0] / np.sqrt(phi[phi > 0])
    if z.size < 10000:
        return None
    spread = 1.4826 * np.median(np.abs(z - np.median(z)))
    psi, phi = np.where(phi > 0, psi, 0) / spread**2, phi / spread**2
    thin = (slice(None, None, THIN),) * 2
    np.savez(MAPS / f"{key}.npz", psi=psi[thin].astype(np.float32), phi=phi[thin].astype(np.float32), psf=psf,
             west=WEST + i0 * STEP, south=SOUTH + j0 * STEP, step=STEP * THIN, mjd=mjd)
    depth = ZERO - 2.5 * np.log10(5 / np.sqrt(np.median(phi[phi > 0])))
    return dict(spread=round(float(spread), 3), used=round(float((phi > 0).mean()), 3),
                r_depth_5sigma=round(float(depth), 2), beyond_4_sigma=float((np.abs(z / spread) > 4).mean()))


def band(args):
    """All exposures of one filter. Returns a summary row per exposure."""
    name, rows = args
    stars = reference(name)
    with ThreadPoolExecutor(4) as ex:
        tied = dict(zip([r[0] for r in rows], ex.map(lambda r: calibrate(r[0], r[3], stars), rows)))
    lost = [k for k, v in tied.items() if v is None]
    tied = {k: v for k, v in tied.items() if v is not None}
    mjds = {}
    for k, (image, noise, _, zero, _) in tied.items():
        hdr = json.loads((RAW / f"{k}_hdr.json").read_text())[0]
        mjds[k] = hdr["MJD-OBS"] + hdr["EXPTIME"] / 2 / 86400
        unit = 10**(-0.4 * (ZERO + SOLAR[name] - zero))
        image /= unit
        noise /= unit
    orb = orbits.draw(4000, np.random.default_rng(2))

    def make(k):
        box = track_box(mjds[k], orb)
        s = (slice(box[0], box[1]), slice(box[2], box[3]))
        others = np.array([tied[m][0][s] for m in tied if abs(mjds[m] - mjds[k]) > 0.5])
        made = one_map(k, mjds[k], box, tied[k][0][s], others, tied[k][1][s], tied[k][2])
        return made and dict(key=k, band=name, mjd=mjds[k], **tied[k][4], **made)

    with ThreadPoolExecutor(3) as ex:
        summary = [r for r in ex.map(make, tied) if r]
    return summary, lost


def main():
    MAPS.mkdir(exist_ok=True)
    plan = json.loads((HOME / "plan.json").read_text())
    groups = {b: [r for r in plan if r[1]["ifilter"][0] == b] for b in "grizY"}
    with ProcessPoolExecutor(2) as ex:  # one band needs up to about 3 GB
        results = list(ex.map(band, groups.items()))
    rows = [r for s, _ in results for r in s]
    (MAPS / "summary.json").write_text(json.dumps(rows, indent=1))
    for r in rows:
        print(*(f"{k}={v}" for k, v in r.items() if k != "mjd"))
    print("too few stars:", [k for _, left in results for k in left])


if __name__ == "__main__":
    main()
