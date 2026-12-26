"""Star-subtracted, matched-filtered maps over the degree or so that a body seen once could have reached.

    wide_maps.py stars j0250      DES DR2 reference stars from VizieR (about 1 MB)
    wide_maps.py tie j0250        position, brightness and star profile of every exposure -> ties.json, psf.npz
    wide_maps.py build j0250      maps/<exposure>_{snr,root}.npy and maps/summary.json, cleaned
    wide_maps.py clean j0250      only drop squares full of outliers, such as satellite trails

The steps are those of track_maps.py, in sky tiles. A map holds psi / sqrt(phi) and sqrt(phi) as bytes, 0 weight where
there is no data.
"""

import argparse
import ctypes as ct
import json
import subprocess
import tempfile
import warnings
from concurrent.futures import ProcessPoolExecutor, ThreadPoolExecutor
from functools import cache
from pathlib import Path

import numpy as np
from astropy.io import fits
from astropy.wcs import WCS
from scipy import ndimage as ndi
from scipy.spatial import cKDTree
import sys
sys.path.insert(0, str(next(p for p in Path(__file__).resolve().parents if p.name == "scripts")))
import codepaths; codepaths.add()  # noqa: E401,E402
import one_point
import reference_stars
import two_point_orbits as orbits
from track_maps import MIN_TEMPLATE, PSF_RADIUS, SOLAR, STAR_LIMIT, STEP, THIN, ZERO, background, offsets, star_profile

DATA = Path("data/precovery")
TILE, EDGE = 600.0, 40.0     # arcsec, sky tile and the border built around it
BORDER = 45.0                 # arcsec kept around the family, more than any control's displacement
SNR_STEP = 1 / 31             # of the stored signal to noise. The stack clips at 4 sigma too
FAMILY = 20000
CROWD, CROWDED = 25, 0.15     # map pixels, and the share beyond 4 sigma at which such a square is dropped
WORKERS = 2                   # a tile needs up to about 2 GB. Three workers on 1200 arcsec tiles filled 22 GB


@cache
def library():
    """wide_maps.c, built for this process."""
    with tempfile.TemporaryDirectory() as tmp:
        built = Path(tmp) / "wide_maps.dylib"
        subprocess.run(["cc", "-O3", "-mcpu=native", "-ffp-contract=fast", "-funsafe-math-optimizations", "-fhonor-nans", "-dynamiclib",
                        str(Path(__file__).with_suffix(".c")), "-o", str(built)], check=True)
        return ct.CDLL(str(built))


def pointer(a):
    return a.ctypes.data_as(ct.c_void_p)


def fixed_sky(images, use):
    """Median of the images marked in use, NaN where fewer than MIN_TEMPLATE have data."""
    out = np.empty_like(images[0])
    each = (ct.c_void_p * len(images))(*[i.ctypes.data for i in images])
    use = np.asarray(use, np.int32)
    library().sky(each, pointer(use), len(images), MIN_TEMPLATE, ct.c_long(len(out)), pointer(out))
    return out


def matched(difference, fixed, noise, psf):
    """psi, phi and the fixed sky's psi at every second pixel inside the edge. phi is 0 where data are missing."""
    size, edge = len(difference), int(EDGE / STEP)
    n = len(range(edge, size - edge, THIN))
    out = [np.empty((n, n), np.float32) for _ in range(4)]
    psf = np.ascontiguousarray(psf, np.float32)
    library().filter(pointer(difference), pointer(fixed), pointer(noise), ct.c_long(size), pointer(psf), len(psf),
                     ct.c_long(edge), ct.c_long(THIN), *map(pointer, out))
    psi, phi, sky, covered = out
    return psi, np.where(covered > 0.8, phi, 0), sky


def family(target):
    return one_point.draw(target, FAMILY, np.random.default_rng(2))


class Chip:
    """A sky-subtracted CCD that can be sampled anywhere on the tangent plane."""

    def __init__(self, raw, key, ext):
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            with fits.open(raw / f"{key}_{ext}_img.fits") as f:
                image, self.wcs = f[1].data.astype(np.float32), WCS(f[1].header)
            with fits.open(raw / f"{key}_{ext}_dqm.fits") as f:
                good = (f[1].data == 0) & np.isfinite(image)
        good[:20], good[-20:], good[:, :20], good[:, -20:] = False, False, False, False
        sky, self.sigma = background(image, good)
        self.good = good.astype(np.float32)
        self.spline = ndi.spline_filter(np.where(good, image - sky, 0), order=3, output=np.float32)
        cx, cy = orbits.to_plane(*self.wcs.wcs_pix2world([0, 2045, 0, 2045], [0, 0, 4093, 4093], 0))
        self.box = cx.min(), cx.max(), cy.min(), cy.max()

    def pixels(self, x, y):
        px, py = self.wcs.wcs_world2pix(*orbits.to_sky(x, y), 0)
        return np.stack([py, px])

    def sample(self, at):
        value = ndi.map_coordinates(self.spline, at, order=3, prefilter=False, mode="constant", cval=0)
        clean = ndi.map_coordinates(self.good, at, order=1, mode="constant", cval=0) > 0.999
        return np.where(clean, value, np.nan)


def tie_chip(args):
    """Star cuts of one chip, centred on the catalogue positions after removing the chip's own median offset."""
    raw, key, ext, stars = args
    chip = Chip(raw, key, ext)
    n = PSF_RADIUS
    yy, xx = np.mgrid[-n:n + 1, -n:n + 1] * STEP
    west, east, south, north = chip.box
    stars = stars[(stars[:, 0] > west) & (stars[:, 0] < east) & (stars[:, 1] > south) & (stars[:, 1] < north)]
    level = np.median(chip.sigma)

    def cuts(shift):
        c = np.array([chip.sample(chip.pixels(x + xx + shift[0], y + yy + shift[1])) for x, y, _ in stars]).reshape(-1, 2 * n + 1, 2 * n + 1)
        top = c.max((1, 2)) if len(c) else np.empty(0)
        ok = (top > 25 * level) & (top < 25000)
        return c[ok], stars[ok]

    c, _ = cuts((0, 0))
    if len(c) < 4:
        return ext, None, None, None
    shift = np.median(offsets(c), 0) * STEP
    c, s = cuts(shift)
    return ext, shift, c.astype(np.float32), s[:, 2]


def tie(target):
    home = DATA / target.name
    t = np.genfromtxt(home / "reference_stars.csv", delimiter=",", names=True)
    x, y = orbits.to_plane(t["ra"], t["dec"])
    alone = cKDTree(np.column_stack([x, y])).query(np.column_stack([x, y]), k=2)[0][:, 1] > 6
    ties, profiles = {}, {}
    with ProcessPoolExecutor(6, initializer=target.use) as ex:
        jobs = {}
        for key, image, _, hits in json.loads((home / "plan.json").read_text()):
            band = image["ifilter"][0]
            stars = np.column_stack([x, y, t[band]])[alone & np.isfinite(t[band])]
            jobs[key] = band, [ex.submit(tie_chip, (home / "raw", key, ext, stars)) for _, ext, _ in hits]
        for key, (band, chips) in jobs.items():
            done = [r for r in (c.result() for c in chips) if r[1] is not None]
            cuts = np.concatenate([r[2] for r in done]) if done else np.empty((0, 1, 1))
            if len(cuts) < 15:
                print("too few stars:", key, band, len(cuts), flush=True)
                continue
            psf = star_profile(cuts)
            zeros = np.concatenate([r[3] for r in done]) + 2.5 * np.log10((cuts * psf).sum((1, 2)) / (psf**2).sum())
            zero = float(np.median(zeros))
            hdr = json.loads((home / "raw" / f"{key}_hdr.json").read_text())[0]
            shifts = {r[0]: np.round(r[1], 4).tolist() for r in done}
            ties[key] = dict(band=band, mjd=hdr["MJD-OBS"] + hdr["EXPTIME"] / 2 / 86400, zero=round(zero, 4), stars=len(cuts),
                             zero_scatter=round(float(1.4826 * np.median(np.abs(zeros - zero))), 4),
                             width=round(float(2 * np.sqrt((psf > psf.max() / 2).sum() / np.pi) * STEP), 2), shifts=shifts,
                             typical_shift=np.round(np.median(list(shifts.values()), 0), 3).tolist())
            profiles[key] = psf
            print(key, *(f"{k}={ties[key][k]}" for k in ("band", "stars", "zero", "zero_scatter", "width", "typical_shift")), flush=True)
    (home / "ties.json").write_text(json.dumps(ties, indent=1))
    np.savez(home / "psf.npz", **profiles)


def warp(home, key, tied, chips, west, south, size):
    """One exposure on a sky tile, in units of an r = 25 solar-coloured object. NaN where no pixel is good."""
    out, noise = np.full((size, size), np.nan, np.float32), np.full((size, size), np.nan, np.float32)
    unit = 10**(-0.4 * (ZERO + SOLAR[tied["band"]] - tied["zero"]))
    for ext in chips:
        chip = Chip(home / "raw", key, ext)
        dx, dy = tied["shifts"].get(ext, tied["typical_shift"])
        c = np.clip([(chip.box[0] - west) / STEP, (chip.box[1] - west) / STEP + 1], 0, size).astype(int)
        r = np.clip([(chip.box[2] - south) / STEP, (chip.box[3] - south) / STEP + 1], 0, size).astype(int)
        if np.ptp(c) < 2 or np.ptp(r) < 2:
            continue
        nr, nc = np.arange(r[0], r[1] + 40, 40), np.arange(c[0], c[1] + 40, 40)
        net = chip.pixels(*np.meshgrid(west + nc * STEP + dx, south + nr * STEP + dy))
        fine = np.meshgrid((np.arange(*r) - r[0]) / 40, (np.arange(*c) - c[0]) / 40, indexing="ij")
        at = np.stack([ndi.map_coordinates(p, fine, order=1) for p in net])
        value = chip.sample(at)
        s, ok = (slice(*r), slice(*c)), np.isfinite(value)
        out[s] = np.where(ok, value / unit, out[s])
        noise[s] = np.where(ok, ndi.map_coordinates(chip.sigma, at, order=1, mode="nearest") / unit, noise[s])
    return out, noise


def frames(target, ties):
    """Corner and shape of each exposure's map: where the family was that day, on one common pixel grid."""
    orb, step, out = family(target), STEP * THIN, {}
    for key, t in ties.items():
        x, y = orbits.predict(orb, np.full(FAMILY, t["mjd"]))
        i0, i1 = (np.array([x.min() - BORDER, x.max() + BORDER]) / step).round().astype(int)
        j0, j1 = (np.array([y.min() - BORDER, y.max() + BORDER]) / step).round().astype(int)
        out[key] = [int(i0), int(j0), int(i1 - i0), int(j1 - j0)]
    return out


def chips_on(boxes, west, south, size):
    return [e for e, (w, ea, s, n) in boxes.items() if ea > west and w < west + size * STEP and n > south and s < south + size * STEP]


def build_tile(args):
    """Add one sky tile of one band to the maps on disk. Returns sums for the summary."""
    home, band, west, south, keys, ties, boxes, frame = args
    size = int((TILE + 2 * EDGE) / STEP)
    w, s = west - EDGE, south - EDGE
    use = {k: c for k in keys if (c := chips_on(boxes[k], w, s, size))}
    with ThreadPoolExecutor(4) as ex:
        images = dict(zip(use, ex.map(lambda k: warp(home, k, ties[k], use[k], w, s, size), use)))
    profiles, sums = np.load(home / "psf.npz"), []
    warped = [i for i, _ in images.values()]
    dates = np.array([ties[k]["mjd"] for k in images])
    for k, (own, noise) in images.items():
        others = np.abs(dates - ties[k]["mjd"]) > 0.5
        if others.sum() < MIN_TEMPLATE:
            continue
        fixed = fixed_sky(warped, others)
        difference = own - fixed
        if np.isfinite(difference).sum() < 20000:
            continue
        difference -= background(np.nan_to_num(difference), np.isfinite(difference))[0].astype(np.float32)
        psi, phi, sky_psi = matched(difference, fixed, noise, profiles[k])
        phi[sky_psi > STAR_LIMIT * np.sqrt(np.maximum(phi, 1e-12))] = 0
        root = np.sqrt(np.maximum(phi, 0))
        snr = np.where(root > 0, psi / np.where(root > 0, root, 1), 0)
        if (root > 0).sum() < 3000:
            continue
        spread = 1.4826 * np.median(np.abs(snr[root > 0] - np.median(snr[root > 0])))
        snr, root = snr / spread, root / spread
        scale = ties[k]["root_step"]
        i0, j0, nx, ny = frame[k]
        i, j = int(round(west / (STEP * THIN))) - i0, int(round(south / (STEP * THIN))) - j0
        n = psi.shape[0]
        a, b, c, d = max(i, 0), min(i + n, nx), max(j, 0), min(j + n, ny)
        if a >= b or c >= d:
            continue
        full = root[c - j:d - j, a - i:b - i] > 0
        if not full.any():
            continue
        rows, cols = np.nonzero(full.any(1))[0], np.nonzero(full.any(0))[0]  # untouched parts of the file take no disk
        a, b, c, d = a + cols[0], a + cols[-1] + 1, c + rows[0], c + rows[-1] + 1
        part = (slice(c - j, d - j), slice(a - i, b - i))
        for name, v, kind in (("snr", np.clip(np.rint(snr / SNR_STEP), -124, 124), np.int8), ("root", np.clip(np.rint(root / scale), 0, 255), np.uint8)):
            m = np.lib.format.open_memmap(home / "maps" / f"{k}_{name}.npy", mode="r+")
            m[c:d, a:b] = v[part].astype(kind)
            m.flush()
        seen = root[part] > 0
        sums.append((k, int(seen.sum()), seen.size, float(np.median(root[part][seen])) if seen.any() else 0.0, float(spread),
                     float((np.abs(snr[part][seen]) > 4).mean()) if seen.any() else 0.0))
    return sums


def crowded(snr, root):
    """Pixels in squares full of outliers: satellite trails, steps between a chip's two amplifiers, bright star residue.
    A planet covers under 5% of a square down to about r = 20."""
    seen = root > 0
    share = [ndi.uniform_filter(v.astype(np.float32), CROWD) for v in (seen & (np.abs(snr) > 4 / SNR_STEP - 0.5), seen)]
    return ndi.maximum_filter(share[0] > CROWDED * np.maximum(share[1], 1e-6), CROWD) & seen


def clean(target):
    """Drop the crowded pixels of every map. Repeating it changes little, and the summary keeps both numbers."""
    home = DATA / target.name / "maps"
    rows = json.loads((home / "summary.json").read_text())

    def one(r):
        snr = np.load(home / f"{r['key']}_snr.npy")
        root = np.lib.format.open_memmap(home / f"{r['key']}_root.npy", mode="r+")
        bad = crowded(snr, np.asarray(root))
        at = np.nonzero(bad)
        root[at] = 0
        root.flush()
        seen = np.asarray(root) > 0
        r["dropped"] = round(float(bad.sum() / max(bad.sum() + seen.sum(), 1)), 4)
        r["beyond_4_sigma_after"] = round(float((np.abs(snr[seen]) > 4 / SNR_STEP - 0.5).mean()), 6) if seen.any() else 0.0

    with ThreadPoolExecutor(3) as ex:
        list(ex.map(one, rows))
    (home / "summary.json").write_text(json.dumps(rows, indent=1))
    worst = sorted(rows, key=lambda r: -r["beyond_4_sigma_after"])[:6]
    print("dropped", round(float(np.mean([r["dropped"] for r in rows])), 4), "of the pixels on average. Worst left:",
          [(r["key"], r["band"], r["beyond_4_sigma_after"]) for r in worst])


def build(target):
    home = DATA / target.name
    (home / "maps").mkdir(exist_ok=True)
    ties, plan = json.loads((home / "ties.json").read_text()), json.loads((home / "plan.json").read_text())
    frame, boxes = frames(target, ties), {}
    for key, _, _, hits in plan:
        if key not in ties:
            continue
        boxes[key] = {}
        ties[key]["root_step"] = 0.012
        i0, j0, nx, ny = frame[key]
        for name, kind in (("snr", np.int8), ("root", np.uint8)):
            np.lib.format.open_memmap(home / "maps" / f"{key}_{name}.npy", mode="w+", dtype=kind, shape=(ny, nx)).flush()
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            for _, ext, _ in hits:
                wcs = WCS(fits.getheader(home / "raw" / f"{key}_{ext}_img.fits", 1))
                x, y = orbits.to_plane(*wcs.wcs_pix2world([0, 2045, 0, 2045], [0, 0, 4093, 4093], 0))
                boxes[key][ext] = x.min(), x.max(), y.min(), y.max()
    orb = family(target)
    places = {}
    for key, t in ties.items():
        x, y = orbits.predict(orb, np.full(FAMILY, t["mjd"]))
        for i, j in np.unique(np.floor(np.stack([x, y], 1) / TILE).astype(int), axis=0):
            places.setdefault((t["band"], int(i), int(j)), []).append(key)
    jobs = [(home, b, i * TILE, j * TILE, [k for k in ties if ties[k]["band"] == b], ties, boxes, frame) for b, i, j in sorted(places)]
    sums = {}
    with ProcessPoolExecutor(WORKERS, initializer=target.use) as ex:
        for n, part in enumerate(ex.map(build_tile, jobs), 1):
            for k, *v in part:
                sums.setdefault(k, []).append(v)
            print(f"{n} of {len(jobs)} tiles", flush=True)
    rows = []
    for k, v in sums.items():
        v = np.array(v)
        weight = v[:, 0]
        i0, j0, nx, ny = frame[k]
        depth = ZERO - 2.5 * np.log10(5 / max(np.average(v[:, 2], weights=weight + 1e-9), 1e-9))
        rows.append(dict(key=k, band=ties[k]["band"], mjd=ties[k]["mjd"], west=i0 * STEP * THIN, south=j0 * STEP * THIN, root_step=ties[k]["root_step"],
                         used=round(float(v[:, 0].sum() / (nx * ny)), 3), r_depth_5sigma=round(float(depth), 2),
                         spread=round(float(np.average(v[:, 3], weights=weight + 1e-9)), 3), beyond_4_sigma=round(float(np.average(v[:, 4], weights=weight + 1e-9)), 6)))
    rows.sort(key=lambda r: (r["band"], r["mjd"]))
    (home / "maps" / "summary.json").write_text(json.dumps(rows, indent=1))
    for r in rows:
        print(*(f"{k}={v}" for k, v in r.items() if k not in ("mjd", "west", "south", "root_step")))
    clean(target)


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("step", choices=["stars", "tie", "build", "clean"])
    ap.add_argument("target", choices=list(one_point.TARGETS))
    args = ap.parse_args()
    chosen = one_point.TARGETS[args.target].use()
    if args.step == "stars":
        reference_stars.save(DATA / chosen.name / "reference_stars.csv", chosen.ra, chosen.dec, 125, 125, faintest=20.5)
    else:
        {"tie": tie, "build": build, "clean": clean}[args.step](chosen)
