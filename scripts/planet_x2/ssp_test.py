"""Frozen HSC-SSP test of the four X-tile v17 detections (rule: data/planet_x2/hsc/ssp/freeze.json).

    ssp_test.py plan       write the coadd-cutout list and the static-veto SQL (no network)
    ssp_test.py fetch      download the PDR3 coadd cutouts and the veto catalogue (Keychain login "hsc-ssp")
    ssp_test.py selftest   check the scoring on synthetic images (no real pixels)
    ssp_test.py run        simulated objects and empty positions first, then the detections

Per night: each CORR frame minus the PDR3 deep coadd (same band, Gaussian PSF-matched), then a matched filter
with the frame's own star PSF along the detection's track() plus one constant shift within the night's radius
(0.25 arcsec grid). Frames are combined with the flux each should see (assumed colours, archive zero points).
If a frame is sharper than the coadd, the frame is blurred instead, and the noise of the blurred frame is
carried exactly (score stays signal / noise). Positions within 1.5 arcsec of a coadd source brighter than 26
in g, r or i are dropped, for detections, simulated objects and empty positions alike.
"""
import base64
import io
import json
import sys
import tarfile
import time
import urllib.request
from pathlib import Path

import numpy as np
sys.path.insert(0, str(next(p for p in Path(__file__).resolve().parents if p.name == "scripts")))
import codepaths  # noqa: E402

ROOT = Path(__file__).resolve().parents[2]
HOME = ROOT / "data/planet_x2/hsc/ssp"
codepaths.add()

PIX = 0.168
GRID = 0.25
VETO_ARCSEC = 1.5
VETO_MAG = 26.0
CUT_DEG = 0.1                       # coadd cutout side: empty positions reach 150" + radius from the track
BAD = ("BAD", "SAT", "CR", "EDGE", "NO_DATA", "SUSPECT", "INTRP", "UNMASKEDNAN")
# in a coadd, CR / INTRP / SUSPECT mark pixels where any one input had them (they gather on star cores); mask only real gaps
COADD_BAD = ("BAD", "SAT", "NO_DATA", "UNMASKEDNAN")
COLOR = {"HSC-G": 0.9, "HSC-R": 0.0, "HSC-I": -0.35, "HSC-Z": -0.55, "HSC-Y": -0.6,
         "NB0816": -0.35, "NB0921": -0.55, "NB1010": -0.6}       # band minus DECam r, as frozen
FAINTER = 0.25
N_FAKE, FAKE_RING = 48, (20.0, 120.0)
N_EMPTY, EMPTY_RING = 200, (15.0, 150.0)
CUTOUT_API = "https://hsc-release.mtk.nao.ac.jp/das_cutout/pdr3/cgi-bin/cutout"


# ----------------------------------------------------------------------------------------------- geometry

def tangent(ra0, dec0, ra, dec):
    """Offsets (arcsec east, north) of ra, dec about ra0, dec0 (gnomonic)."""
    a0, d0, a, d = map(np.radians, (ra0, dec0, ra, dec))
    cosc = np.sin(d0) * np.sin(d) + np.cos(d0) * np.cos(d) * np.cos(a - a0)
    x = np.cos(d) * np.sin(a - a0) / cosc
    y = (np.cos(d0) * np.sin(d) - np.sin(d0) * np.cos(d) * np.cos(a - a0)) / cosc
    return np.degrees(x) * 3600, np.degrees(y) * 3600


def untangent(ra0, dec0, e, n):
    x, y = np.radians(np.asarray(e) / 3600), np.radians(np.asarray(n) / 3600)
    a0, d0 = np.radians(ra0), np.radians(dec0)
    rho = np.hypot(x, y)
    c = np.arctan(rho)
    with np.errstate(invalid="ignore", divide="ignore"):
        dec = np.arcsin(np.cos(c) * np.sin(d0) + np.where(rho > 0, y * np.sin(c) * np.cos(d0) / rho, 0))
        ra = a0 + np.arctan2(x * np.sin(c), rho * np.cos(d0) * np.cos(c) - y * np.sin(d0) * np.sin(c))
    return np.degrees(ra) % 360, np.degrees(dec)


def poly_terms(en):
    e, n = en[..., 0] / 100.0, en[..., 1] / 100.0
    return np.stack([np.ones_like(e), e, n, e * e, e * n, n * n, e ** 3, e * e * n, e * n * n, n ** 3], -1)


def to_pix(m, en):
    """Pixel (x, y) of tangent-plane offsets en (arcsec, [..., 2]) with a local map from local_map()."""
    en = np.asarray(en, float)
    T = poly_terms(en)
    return np.stack([T @ m["cx"], T @ m["cy"]], -1) - m["origin"]


def local_map(wcs, ra0, dec0, shape, half=220.0):
    """Cubic map (e, n) -> pixel about (ra0, dec0), fitted on the chip (HSC CCD pixels change scale by ~2% across
    a chip, so a straight affine map is off by up to ~9 px over +-220"). Returns the map and its worst residual."""
    g = np.linspace(-half, half, 23)
    e, n = [a.ravel() for a in np.meshgrid(g, g)]
    ra, dec = untangent(ra0, dec0, e, n)
    x, y = wcs.all_world2pix(ra, dec, 0, quiet=True)
    rb, db = wcs.all_pix2world(x, y, 0)
    ny, nx = shape
    ok = (np.hypot((rb - ra) * np.cos(np.radians(dec0)), db - dec) * 3600 < 0.01) & (x > -60) & (x < nx + 60) & (y > -60) & (y < ny + 60)
    if ok.sum() < 30:
        raise RuntimeError("too few grid points on the chip")
    T = poly_terms(np.stack([e[ok], n[ok]], 1))
    cx = np.linalg.lstsq(T, x[ok], rcond=None)[0]
    cy = np.linalg.lstsq(T, y[ok], rcond=None)[0]
    res = float(np.hypot(T @ cx - x[ok], T @ cy - y[ok]).max())
    return dict(cx=cx, cy=cy, origin=np.zeros(2)), res


def local_affine(wcs, ra0, dec0, half=220.0):
    """Pixel = A @ (e, n) + b about (ra0, dec0), fitted on a grid; returns A, b and the worst residual (px)."""
    g = np.linspace(-half, half, 9)
    e, n = [a.ravel() for a in np.meshgrid(g, g)]
    ra, dec = untangent(ra0, dec0, e, n)
    x, y = wcs.all_world2pix(ra, dec, 0, quiet=True)
    # the distortion inverse can diverge far off the chip: keep points that map back to where they came from
    rb, db = wcs.all_pix2world(x, y, 0)
    ok = np.hypot((rb - ra) * np.cos(np.radians(dec0)), db - dec) * 3600 < 0.01
    if ok.sum() < 12:
        raise RuntimeError("too few grid points with a valid pixel position")
    e, n, x, y = e[ok], n[ok], x[ok], y[ok]
    M = np.stack([e, n, np.ones_like(e)], 1)
    cx, cy = (np.linalg.lstsq(M, v, rcond=None)[0] for v in (x, y))
    res = np.hypot(M @ cx - x, M @ cy - y).max()
    return np.array([cx[:2], cy[:2]]), np.array([cx[2], cy[2]]), float(res)


# ------------------------------------------------------------------------------------------------- images

def background(img, good, box=128):
    """Smooth background from clipped medians in boxes, bilinearly interpolated."""
    from scipy.ndimage import zoom
    ny, nx = img.shape
    gy, gx = max(1, ny // box), max(1, nx // box)
    grid = np.zeros((gy, gx))
    for j in range(gy):
        for i in range(gx):
            sl = np.s_[j * ny // gy:(j + 1) * ny // gy, i * nx // gx:(i + 1) * nx // gx]
            v = img[sl][good[sl]]
            if v.size < 50:
                grid[j, i] = np.nan
                continue
            med = np.median(v)
            mad = 1.4826 * np.median(np.abs(v - med)) + 1e-12
            grid[j, i] = np.median(v[np.abs(v - med) < 3 * mad])
    if np.isnan(grid).all():
        return np.zeros_like(img)
    grid = np.where(np.isnan(grid), np.nanmedian(grid), grid)
    return zoom(grid, (ny / gy, nx / gx), order=1, mode="nearest", grid_mode=True)[:ny, :nx]


def gaussian_kernel(sigma_px, half=None):
    if sigma_px <= 0:
        k = np.zeros((1, 1)); k[0, 0] = 1
        return k
    half = half or int(np.ceil(4 * sigma_px))
    y, x = np.mgrid[-half:half + 1, -half:half + 1]
    k = np.exp(-(x * x + y * y) / (2 * sigma_px ** 2))
    return k / k.sum()


def star_psf(img, good, var, half=15, min_stars=5):
    """Empirical PSF (sum 1) from bright, isolated, compact, unmasked stars; also its Gaussian sigma (px)."""
    from scipy.ndimage import maximum_filter, gaussian_filter, shift as nd_shift, binary_dilation
    sm = gaussian_filter(np.where(good, img, 0), 1.5)
    sn = sm / np.sqrt(np.maximum(gaussian_filter(np.where(good, var, np.median(var)), 1.5), 1e-12)) * 2.1
    peaks = (sm == maximum_filter(sm, 9)) & (sn > 40)
    near = maximum_filter(((sm == maximum_filter(sm, 5)) & (sn > 8)).astype(np.uint8), 2 * half + 1)
    bad = binary_dilation(~good, iterations=half)
    ys, xs = np.nonzero(peaks & ~bad)
    stamps, sizes = [], []
    for y, x in zip(ys, xs):
        if not (2 * half < y < img.shape[0] - 2 * half and 2 * half < x < img.shape[1] - 2 * half):
            continue
        box = sm[y - half:y + half + 1, x - half:x + half + 1]
        others = (box == maximum_filter(box, 5)) & (box > 0.05 * sm[y, x])
        oy, ox = np.mgrid[-half:half + 1, -half:half + 1]
        others &= (ox * ox + oy * oy <= 100) & (ox * ox + oy * oy > 4)   # a neighbour within 10 px spoils the stamp
        if others.any():
            continue
        s = img[y - half - 2:y + half + 3, x - half - 2:x + half + 3].astype(float)
        s = s - np.median(np.concatenate([s[:3].ravel(), s[-3:].ravel(), s[:, :3].ravel(), s[:, -3:].ravel()]))
        c = s[half - 1:half + 6, half - 1:half + 6]
        yy, xx = np.mgrid[-3:4, -3:4]
        tot = c.clip(0).sum()
        if tot <= 0:
            continue
        dy, dx = (c.clip(0) * yy).sum() / tot, (c.clip(0) * xx).sum() / tot
        s = nd_shift(s, (-dy, -dx), order=3, mode="nearest")[2:-2, 2:-2]
        yy, xx = np.mgrid[-half:half + 1, -half:half + 1]
        r2 = xx * xx + yy * yy
        flux = s[r2 <= 144].sum()
        if flux <= 0:
            continue
        s = s / flux
        sizes.append(float((s * r2)[r2 <= 36].sum() / s[r2 <= 36].sum()))
        stamps.append(s)
    if len(stamps) < min_stars:
        raise RuntimeError(f"only {len(stamps)} usable stars for the PSF")
    sizes = np.array(sizes)
    # stars are the tightest, most compact cluster of sizes; galaxies can outnumber them in a deep coadd
    srt = np.sort(sizes)
    count = np.array([np.sum((sizes >= s) & (sizes <= 1.12 * s)) for s in srt])
    need = max(min_stars, int(0.3 * count.max()))
    lo = srt[np.argmax(count >= need)]
    keep = (sizes >= lo) & (sizes <= 1.12 * lo)
    psf = np.median(np.array(stamps)[keep], 0)
    psf = np.clip(psf, 0, None)
    psf /= psf.sum()
    return psf, gauss_sigma(psf), int(keep.sum())


def gauss_sigma(psf):
    from scipy.optimize import least_squares
    h = psf.shape[0] // 2
    yy, xx = np.mgrid[-h:h + 1, -h:h + 1]
    r2 = xx * xx + yy * yy
    f = lambda p: (p[0] * np.exp(-r2 / (2 * p[1] ** 2)) - psf).ravel()  # noqa: E731
    return float(abs(least_squares(f, [psf.max(), 2.5]).x[1]))


def shifted_psf(psf, dy, dx):
    from scipy.ndimage import shift as nd_shift
    return nd_shift(psf, (dy, dx), order=3, mode="constant")


# --------------------------------------------------------------------------------------------- one frame

def prepare_frame(fr, template, fakes=()):
    """Difference image and matched-filter maps of one frame.

    fr: dict(img, good, var, wcs, zeropt, mjd, band, psf, psf_sigma). template: dict(img on the frame grid, psf_sigma)
    or None. fakes: list of (x, y, counts) added before anything else.
    Returns dict(psi, s, rho) maps where the per-position flux estimate is psi / s (counts),
    its variance rho / s, so S/N = psi / sqrt(rho * s).
    """
    from scipy.signal import fftconvolve
    from scipy.ndimage import binary_dilation
    img = fr["img"].astype(float).copy()
    for x, y, counts in fakes:
        ix, iy = int(round(x)), int(round(y))
        h = fr["psf"].shape[0] // 2
        if not (h <= iy < img.shape[0] - h and h <= ix < img.shape[1] - h):
            continue
        img[iy - h:iy + h + 1, ix - h:ix + h + 1] += counts * shifted_psf(fr["psf"], y - iy, x - ix)
    good = fr["good"]
    img -= background(img, good)
    psf = fr["psf"]
    kernel = None
    t_kernel = None
    if template is not None:
        t = template["img"].astype(float)
        tgood = np.isfinite(t)
        t = np.where(tgood, t, 0)
        t -= background(t, tgood & good)
        ds = fr["psf_sigma"] ** 2 - template["psf_sigma"] ** 2
        if ds > 0:            # frame broader: blur the template to the frame
            t_kernel = gaussian_kernel(np.sqrt(ds))
            t = fftconvolve(t, t_kernel, mode="same")
        else:                 # frame sharper: blur the frame (and its PSF) to the template
            kernel = gaussian_kernel(np.sqrt(-ds))
            img = fftconvolve(np.where(good, img, 0), kernel, mode="same")
            psf = fftconvolve(psf, kernel, mode="same")
            psf /= psf.sum()
            good = ~binary_dilation(~good, iterations=kernel.shape[0] // 2 + 1)
        good = good & ~binary_dilation(~tgood, iterations=3)
        img = img - t
        img -= background(img, good, box=64)      # the difference has no sources, so its median is unbiased
    inv =np.where(good & (fr["var"] > 0), 1.0 / np.maximum(fr["var"], 1e-12), 0.0)
    d = np.where(good, img, 0.0)
    psi = fftconvolve(d * inv, psf[::-1, ::-1], mode="same")
    s = fftconvolve(inv, (psf * psf)[::-1, ::-1], mode="same")
    if kernel is None:
        rho = 1.0
    else:                     # noise of the blurred frame: sum (P' * K)^2 / v against sum P'^2 / v
        pk = fftconvolve(psf, kernel, mode="full")
        rho = float((pk * pk).sum() / (psf * psf).sum())
    if template is not None and template.get("var_ratio"):
        # template noise, relative to the frame's: sum (P * K_t)^2 / sum P^2, K_t the blur applied to the template
        pt = psf if t_kernel is None else fftconvolve(psf, t_kernel, mode="full")
        rho += float(template["var_ratio"] * (pt * pt).sum() / (psf * psf).sum())
    return dict(psi=psi, s=np.maximum(s, 0), rho=rho)


def sample(maps, x, y):
    from scipy.ndimage import map_coordinates
    at = np.array([np.ravel(y), np.ravel(x)])
    psi = map_coordinates(maps["psi"], at, order=1, cval=0.0).reshape(np.shape(x))
    s = map_coordinates(maps["s"], at, order=1, cval=0.0).reshape(np.shape(x))
    return psi, s


# --------------------------------------------------------------------------------------------- one night

def shifts_within(radius):
    g = np.arange(-np.ceil(radius / GRID), np.ceil(radius / GRID) + 1) * GRID
    e, n = np.meshgrid(g, g)
    keep = np.hypot(e, n) <= radius + 1e-9
    return np.stack([e[keep], n[keep]], 1)


def night_scores(frames, maps, base, offsets, radius, veto=None, coverage_min=0.7):
    """Best combined S/N within `radius` around base track + each offset.

    frames: list of frame dicts with 'map' (local_map, pixel of tangent offsets about ref) and 'c' (expected counts of the object).
    base: list of (e, n) arcsec of the detection's track at each frame's MJD, about the night's reference point.
    offsets: (K, 2) arcsec. veto: (M, 2) arcsec positions of static sources about the reference point.
    Returns dict per offset: score (best), flux ratio there, coverage (fraction of the detection-track weight).
    """
    from scipy.spatial import cKDTree
    sh = shifts_within(radius)
    K, S = len(offsets), len(sh)
    num = np.zeros((K, S)); den = np.zeros((K, S)); fl = np.zeros((K, S)); vetoed = np.zeros((K, S), bool)
    tree = cKDTree(veto) if veto is not None and len(veto) else None
    for fr, mp, b in zip(frames, maps, base):
        en = np.asarray(b)[None, None, :] + offsets[:, None, :] + sh[None, :, :]
        xy = to_pix(fr["map"], en)
        psi, s = sample(mp, xy[..., 0], xy[..., 1])
        c, rho = fr["c"], mp["rho"]
        num += psi * c / rho
        den += s * c * c / rho
        fl += psi * c / rho
        if tree is not None:
            d, _ = tree.query(en.reshape(-1, 2), k=1)
            vetoed |= (d < VETO_ARCSEC).reshape(K, S)
    score = np.where(den > 0, num / np.sqrt(np.maximum(den, 1e-300)), -np.inf)
    score[vetoed] = -np.inf
    ref_den = frames[0].get("ref_den")
    out = []
    for k in range(K):
        j = int(np.argmax(score[k]))
        cov = float(np.sqrt(den[k, j] / ref_den)) if ref_den else 1.0
        ok = np.isfinite(score[k, j]) and cov >= coverage_min
        out.append(dict(score=float(score[k, j]) if ok else None, flux_ratio=float(fl[k, j] / den[k, j]) if ok and den[k, j] > 0 else None,
                        shift=sh[j].tolist(), coverage=round(cov, 3), vetoed_frac=round(float(vetoed[k].mean()), 3)))
    return out


def reference_weight(frames, maps, base):
    """Detection-track weight sum(s c^2 / rho) at zero shift: the yardstick for 'coverage'."""
    den = 0.0
    for fr, mp, b in zip(frames, maps, base):
        x, y = to_pix(fr["map"], np.asarray(b))
        _, s = sample(mp, np.array([x]), np.array([y]))
        den += float(s[0]) * fr["c"] ** 2 / mp["rho"]
    return den


def pick_offsets(rng, n, ring, min_sep):
    out = []
    tries = 0
    while len(out) < n:
        tries += 1
        if tries > 200000:
            raise RuntimeError("could not place offsets")
        r = np.sqrt(rng.uniform(ring[0] ** 2, ring[1] ** 2))
        a = rng.uniform(0, 2 * np.pi)
        p = np.array([r * np.sin(a), r * np.cos(a)])
        if all(np.hypot(*(p - q)) >= min_sep for q in out):
            out.append(p)
    return np.array(out)


def run_night(frames, base, radius, veto, mag_r, seed, templates):
    """Simulated objects, empty positions, then the detection, for one night. frames carry raw images."""
    rng = np.random.default_rng(seed)
    fake_off = pick_offsets(rng, N_FAKE, FAKE_RING, 2 * radius + 3)
    fake_err = np.array([pick_offsets(rng, 1, (0, radius), 0)[0] for _ in range(N_FAKE)])
    empty_off = pick_offsets(rng, N_EMPTY, EMPTY_RING, 0)
    clean, faked = [], []
    for fr, b, tp in zip(frames, base, templates):
        clean.append(prepare_frame(fr, tp))
        counts = 10 ** (-0.4 * (mag_r + FAINTER + COLOR[fr["band"]] - fr["zeropt"]))
        pos = to_pix(fr["map"], np.asarray(b)[None] + fake_off + fake_err)
        faked.append(prepare_frame(fr, tp, [(x, y, counts) for x, y in pos]))
    ref = reference_weight(frames, clean, base)
    for fr in frames:
        fr["ref_den"] = ref
    sim = night_scores(frames, faked, base, fake_off, radius, veto)
    emp = night_scores(frames, clean, base, empty_off, radius, veto)
    det = night_scores(frames, clean, base, np.zeros((1, 2)), radius, veto)[0]
    return det, sim, emp, ref


def summarize(det, sim, emp, expected):
    ss = np.array([r["score"] for r in sim if r["score"] is not None])
    es = np.array([r["score"] for r in emp if r["score"] is not None])
    return dict(
        detection=det,
        expected_snr=round(expected, 2),
        simulated=dict(n=int(ss.size), median=round(float(np.median(ss)), 2) if ss.size else None,
                       scores=[round(float(x), 3) for x in ss],
                       p_real_as_low=(round((int((ss <= det["score"]).sum()) + 1) / (ss.size + 1), 4) if det["score"] is not None else None),
                       at_least_5=round(float((ss >= 5).mean()), 3) if ss.size else None,
                       flux_ratio_median=round(float(np.median([r["flux_ratio"] for r in sim if r["score"] is not None])), 3) if ss.size else None),
        empty=dict(n=int(es.size), median=round(float(np.median(es)), 2) if es.size else None,
                   p95=round(float(np.percentile(es, 95)), 2) if es.size else None,
                   at_least_5=round(float((es >= 5).mean()), 4) if es.size else None,
                   at_least_3=round(float((es >= 3).mean()), 4) if es.size else None,
                   as_high_as_detection=(round(float((es >= det["score"]).mean()), 4) if es.size and det["score"] is not None else None)),
    )


def verdict(nights):
    """Original frozen rule: passes at 5 on both nights; rejected below 3 on both, if 80% of injected reach 5."""
    d = [n["detection"]["score"] for n in nights]
    sim_ok = [n["simulated"]["at_least_5"] is not None and n["simulated"]["at_least_5"] >= 0.8 for n in nights]
    if all(x is not None and x >= 5 for x in d):
        return "PASSES"
    if all(x is not None and x < 3 for x in d) and all(sim_ok):
        return "rejected"
    return "open"


def verdict_amended(nights):
    """Amended rule (freeze.json amendments[0]): passes as before; rejected at 95% confidence if a real object
    at the measured magnitude + 0.25 would score as low on both nights with probability below 0.05."""
    d = [n["detection"]["score"] for n in nights]
    if all(x is not None and x >= 5 for x in d):
        return "PASSES", None
    p = [n["simulated"]["p_real_as_low"] for n in nights]
    if any(x is None for x in p):
        return "open", None
    joint = float(np.prod(p))
    return ("rejected at 95%" if joint < 0.05 else "open"), round(joint, 5)


# ------------------------------------------------------------------------------------------------- inputs

def freeze():
    return json.loads((HOME / "freeze.json").read_text())


def detections():
    rep = json.loads((ROOT / "data/decam_multi_season/multiseason_v17/report.json").read_text())
    tiles = {(r["field"], r["tile"]): r for r in json.loads((ROOT / "data/decam_multi_season/multiseason_v17/tiles.json").read_text())}
    return rep, tiles


def track_radec(c, tile, mjd):
    from decam_multi_season.v13_multiseason import _offsets_custom
    REF = 57702.0
    mjd = np.atleast_1d(np.asarray(mjd, float))
    off = _offsets_custom(mjd, REF, 1 / c["dist_au"], (c["ve"], c["vn"]), False, tile_ra=tile["ra"], tile_dec=tile["dec"], ref_mjd=REF)
    return untangent(tile["ra"], tile["dec"], off[:, 0] + c["e0"], off[:, 1] + c["n0"])


def night_list():
    """[(det, night, radius, [frame rows])] from the freeze, with frame rows from test_frames.csv."""
    import pandas as pd
    fz = freeze()
    tf = pd.read_csv(HOME / "test_frames.csv")
    # the frame-table zero point (test_frames.csv has none) from the frame query, x_frames.csv
    x = pd.read_csv(HOME / "x_frames.csv")
    x.columns = [c.strip("# ").strip() for c in x.columns]
    x = x.drop_duplicates(["visit", "ccd"])[["visit", "ccd", "zeropt", "sigma_sky"]]
    tf = tf.merge(x, on=["visit", "ccd"], how="left", validate="many_to_one")
    assert tf.zeropt.notna().all(), "a test frame has no zero point"
    out = []
    for det, d in fz["detections"].items():
        for night, nd in d["nights"].items():
            rows = tf[(tf.det == int(det)) & (tf.night == int(night))].sort_values("mjd")
            keys = {tuple(map(int, f.split()[0].split("-"))) for f in nd["frames"]}
            assert keys == set(zip(rows.visit, rows.ccd)), (det, night)
            out.append((int(det), int(night), float(nd["radius_arcsec"]), rows))
    return out


def plan():
    """Coadd cutouts (one per detection, night and band) and the static-veto SQL. No network.
    The coadd comes from the layer the night's frames belong to (Deep/UltraDeep or Wide)."""
    import pandas as pd
    rep, tiles = detections()
    x = pd.read_csv(HOME / "x_frames.csv")
    x.columns = [c.strip("# ").strip() for c in x.columns]
    layer = {(v, c): lay for v, c, lay in zip(x.visit, x.ccd, x.layer)}
    cuts, boxes = [], []
    for det, night, radius, rows in night_list():
        c = rep[det]
        ra, dec = track_radec(c, tiles[(c["field"], c["tile"])], rows.mjd.values)
        ra0, dec0 = float(np.mean(ra)), float(np.mean(dec))
        for band in sorted(set(rows.band)):
            lays = {layer[(v, cc)] for v, cc, b in zip(rows.visit, rows.ccd, rows.band) if b == band}
            rerun = "pdr3_dud" if "dud" in lays else "pdr3_wide"
            cuts.append(dict(det=det, night=night, band=band, ra=ra0, dec=dec0, sw=CUT_DEG, sh=CUT_DEG, rerun=rerun))
        h = CUT_DEG / 2 + 0.01
        boxes.append(f"(ra BETWEEN {ra0 - h / np.cos(np.radians(dec0)):.5f} AND {ra0 + h / np.cos(np.radians(dec0)):.5f} "
                     f"AND \"dec\" BETWEEN {dec0 - h:.5f} AND {dec0 + h:.5f})")
    (HOME / "coadd_cutouts.json").write_text(json.dumps(cuts, indent=1))
    mags = " OR ".join(f"{b}_{k} < {VETO_MAG}" for b in "gri" for k in ("cmodel_mag", "psfflux_mag"))
    # indexed cone searches (a box on ra/dec makes the server scan the whole table); 320" covers the cutout's trial area
    cones = {"dud": [], "wide": []}
    for cut in cuts:
        cones["dud" if cut["rerun"] == "pdr3_dud" else "wide"].append((cut["ra"], cut["dec"]))
    for layer_name, fname in (("dud", "veto.sql"), ("wide", "veto_wide.sql")):
        cs = sorted(set((round(a, 5), round(b, 5)) for a, b in cones[layer_name])) or [(0.0, 89.9)]
        where = "\n    OR ".join(f"coneSearch(coord, {a:.5f}, {b:.5f}, 320)" for a, b in cs)
        sql = (f"-- static veto for the frozen SSP test: PDR3 {layer_name} sources brighter than 26 in g, r or i (cmodel or PSF)\n"
               f"SELECT object_id, ra, \"dec\" FROM pdr3_{layer_name}.summary WHERE ({mags})\n  AND ({where});\n")
        (HOME / fname).write_text(sql)
    print(f"{len(cuts)} coadd cutouts of {CUT_DEG * 3600:.0f}\" -> coadd_cutouts.json; veto query -> veto.sql")


def fetch():
    from ssp_query import credential
    import subprocess
    cred = credential("hsc-ssp")
    auth = "Basic " + base64.b64encode(f"{cred['account_name']}:{cred['password']}".encode()).decode()
    out = HOME / "coadd"
    out.mkdir(exist_ok=True)
    from astropy.io import fits
    for i, c in enumerate(json.loads((HOME / "coadd_cutouts.json").read_text()), 1):
        name = out / f"coadd_{c['det']}_{c['night']}_{c['band']}.fits"
        if name.exists():
            continue
        fields = ["rerun", "type", "filter", "tract", "ra", "dec", "sw", "sh", "image", "mask", "variance"]
        vals = [c["rerun"], "coadd", c["band"], "any", f"{c['ra']:.16e}deg", f"{c['dec']:.16e}deg", f"{c['sw']:.16e}deg",
                f"{c['sh']:.16e}deg", "true", "true", "false"]
        body = ('--Boundary\r\nContent-Disposition: form-data; name="list"; filename="coordlist.txt"\r\n\r\n'
                + f"#? {' '.join(fields)}\n{' '.join(vals)}" + "\r\n--Boundary--\r\n").encode()
        req = urllib.request.Request(CUTOUT_API, data=body, method="POST", headers={
            "Authorization": auth, "Content-Type": 'multipart/form-data; boundary="Boundary"'})
        parts = []
        with urllib.request.urlopen(req, timeout=1800) as resp, tarfile.open(fileobj=resp, mode="r|") as tar:
            for info in tar:
                f = tar.extractfile(info)
                if f is not None:
                    parts.append((info.name, f.read()))
        if not parts:
            raise SystemExit(f"no cutout returned for {c}")
        # a cutout can straddle tracts; keep the one covering the centre with the most good pixels
        best = None
        for nm, data in parts:
            h = fits.open(io.BytesIO(data))
            img = h[1].data
            frac = float(np.isfinite(img).mean())
            if best is None or frac > best[0]:
                best = (frac, nm, h)
        frac, nm, h = best
        hdus = fits.HDUList([fits.PrimaryHDU(header=h[0].header),
                             fits.CompImageHDU(h[1].data.astype(np.float32), h[1].header, compression_type="RICE_1", quantize_level=16),
                             fits.CompImageHDU(h[2].data, h[2].header, compression_type="RICE_1")])
        hdus.writeto(name)
        print(f"[{i}] {name.name} from {nm} ({frac:.0%} good pixels, {name.stat().st_size / 1e6:.1f} MB)", flush=True)
    # the veto lists come from the catalogue database, whose job queue can be slow: after the cutouts
    for stem in ("veto", "veto_wide"):
        if not (HOME / f"{stem}.csv").exists():
            subprocess.run([sys.executable, "-I", str(ROOT / "scripts/planet_x2/ssp_query.py"), str(HOME / f"{stem}.sql"), str(HOME / f"{stem}.csv")], check=True)


# ------------------------------------------------------------------------------------------------ real run

def load_frame(visit, ccd, meta):
    from astropy.io import fits
    from astropy.wcs import WCS
    p = HOME / "corr" / f"CORR-{visit:07d}-{ccd:03d}.fits"
    with fits.open(p) as h:
        img, mask, var = h[1].data.astype(np.float32), h[2].data, h[3].data.astype(np.float32)
        wcs = WCS(h[1].header)
        bits = 0
        for name in BAD:
            k = f"MP_{name}"
            if k in h[2].header:
                bits |= 1 << int(h[2].header[k])
    good = ((mask & bits) == 0) & np.isfinite(img) & np.isfinite(var)
    return dict(img=np.where(good, img, 0), good=good, var=np.where(good, var, 0), wcs=wcs, zeropt=float(meta.zeropt),
                mjd=float(meta.mjd), band=meta.band, visit=visit, ccd=ccd)


def template_on(fr, band, det, night, box):
    """Coadd cutout resampled onto the frame's pixel box, in frame counts, with its PSF sigma (frame pixels)."""
    from astropy.io import fits
    from astropy.wcs import WCS
    from reproject import reproject_interp
    p = HOME / "coadd" / f"coadd_{det}_{night}_{band}.fits"
    with fits.open(p) as h:
        img, mask, hdr0, hdr = h[1].data.astype(float), h[2].data, h[0].header, h[1].header
        bits = 0
        for name in COADD_BAD:
            k = f"MP_{name}"
            if k in h[2].header:
                bits |= 1 << int(h[2].header[k])
    zp_c = 2.5 * np.log10(hdr0["FLUXMAG0"]) if "FLUXMAG0" in hdr0 else 27.0
    good = ((mask & bits) == 0) & np.isfinite(img)
    var_c = np.full(img.shape, np.var(img[good]) if good.any() else 1.0)
    y0, y1, x0, x1 = box
    w = fr["wcs"][y0:y1, x0:x1]
    # bicubic resampling pre-filters the whole image, so one NaN would spread everywhere: fill, and carry the mask apart
    fill = np.where(good, img, np.median(img[good]))
    out, foot = reproject_interp((fill, WCS(hdr)), w, shape_out=(y1 - y0, x1 - x0), order="bicubic")
    badmap, _ = reproject_interp(((~good).astype(float), WCS(hdr)), w, shape_out=(y1 - y0, x1 - x0), order="bilinear")
    out = np.where((foot > 0) & (np.nan_to_num(badmap, nan=1.0) < 0.01), out, np.nan) * 10 ** (0.4 * (fr["zeropt"] - zp_c))
    ok = np.isfinite(out)
    var_t = sky_variance(out, ok)
    _, sig_c, nstar = star_psf(np.where(ok, out, 0), ok, np.full(out.shape, var_t), min_stars=3)
    return dict(img=out, psf_sigma=sig_c, stars=nstar, zp=zp_c, var_t=var_t)


def flux_scale(img, good, tmpl, var_t, radius_px=15, min_sources=15, min_sn=60):
    """Frame / template flux ratio from bright compact-to-moderate sources in a 2.5" radius aperture (median)."""
    from scipy.ndimage import maximum_filter, gaussian_filter, binary_dilation
    ok = np.isfinite(tmpl) & good
    t = np.where(ok, tmpl, 0.0)
    i = np.where(good, img, 0.0) - background(np.where(good, img, 0.0), good)
    t = t - background(t, ok)
    sm = gaussian_filter(t, 1.5)
    peaks = (sm == maximum_filter(sm, 21)) & (sm / np.sqrt(var_t) * 2.1 > min_sn) & ~binary_dilation(~ok, iterations=radius_px + 2)
    yy, xx = np.mgrid[-radius_px:radius_px + 1, -radius_px:radius_px + 1]
    ap = xx * xx + yy * yy <= radius_px ** 2
    ratios = []
    for y, x in zip(*np.nonzero(peaks)):
        if radius_px < y < t.shape[0] - radius_px - 1 and radius_px < x < t.shape[1] - radius_px - 1:
            g = t[y - radius_px:y + radius_px + 1, x - radius_px:x + radius_px + 1][ap].sum()
            f = i[y - radius_px:y + radius_px + 1, x - radius_px:x + radius_px + 1][ap].sum()
            if g > 0:
                ratios.append(f / g)
    if len(ratios) < min_sources:
        raise RuntimeError(f"only {len(ratios)} sources for the photometric scale")
    r = np.array(ratios)
    med = np.median(r)
    mad = 1.4826 * np.median(np.abs(r - med))
    return float(np.median(r[np.abs(r - med) < 3 * mad])), len(r)


def sky_variance(img, ok):
    """Pixel variance of the sky, by clipped MAD (sources clipped)."""
    v = img[ok]
    for _ in range(5):
        med = np.median(v)
        sd = 1.4826 * np.median(np.abs(v - med))
        v = v[np.abs(v - med) < 3 * sd]
    return float(sd ** 2)


def run():
    import pandas as pd
    fz = freeze()
    rep, tiles = detections()
    parts = []
    for stem in ("veto", "veto_wide"):
        v = pd.read_csv(HOME / f"{stem}.csv")
        v.columns = [c.strip("# ").strip() for c in v.columns]
        parts.append(v)
    veto_cat = pd.concat(parts, ignore_index=True)
    results = json.loads((HOME / "result.json").read_text()) if (HOME / "result.json").exists() else {}
    for det, night, radius, rows in night_list():
        key = f"{det}/{night}"
        if key in results:
            continue
        c = rep[det]
        tile = tiles[(c["field"], c["tile"])]
        mag_r = 25.19 - 2.5 * np.log10(c["flux"])
        ra, dec = track_radec(c, tile, rows.mjd.values)
        ra0, dec0 = float(np.mean(ra)), float(np.mean(dec))
        base = np.stack(tangent(ra0, dec0, ra, dec), 1)
        ve, vn = tangent(ra0, dec0, veto_cat.ra.values, veto_cat["dec"].values)
        veto = np.stack([ve, vn], 1)[np.hypot(ve, vn) < 400]
        frames, templates = [], []
        reach = EMPTY_RING[1] + radius + 15
        for b, (_, r) in zip(base, rows.iterrows()):
            full = load_frame(int(r.visit), int(r.ccd), r)
            mp_, res = local_map(full["wcs"], ra0, dec0, full["img"].shape)
            assert res < 0.1, f"local map off by {res:.2f} px"
            cx, cy = to_pix(mp_, np.asarray(b))
            half = int(reach / PIX) + 40
            ny, nx = full["img"].shape
            y0, y1, x0, x1 = max(0, int(cy) - half), min(ny, int(cy) + half), max(0, int(cx) - half), min(nx, int(cx) + half)
            fr = {k: (v[y0:y1, x0:x1] if isinstance(v, np.ndarray) else v) for k, v in full.items()}
            fr["wcs"] = full["wcs"]
            fr["psf"], fr["psf_sigma"], fr["psf_stars"] = star_psf(full["img"], full["good"], full["var"])
            fr["map"] = dict(mp_, origin=np.array([x0, y0], float))
            tp = template_on(full, fr["band"], det, night, (y0, y1, x0, x1))
            # photometric scale from the sources themselves: the coadd is on the final calibration, the frame table is not
            # shallower Wide coadds have fewer bright sources in the box: lower the bar, and as a last resort use the
            # table zero point plus the median offset of the frames already scaled (none in the nights run so far)
            scale = None
            for min_sn, min_src in ((60, 15), (30, 15), (15, 10)):
                try:
                    scale, n_src = flux_scale(fr["img"], fr["good"], tp["img"], tp["var_t"], min_sources=min_src, min_sn=min_sn)
                    break
                except RuntimeError:
                    continue
            if scale is None:
                scale, n_src = 1.0, 0
                print("  photometric scale: too few sources, table zero point used", flush=True)
            tp["img"] = tp["img"] * scale
            tp["var_t"] *= scale ** 2
            fr["zeropt_table"] = fr["zeropt"]
            fr["zeropt"] = fr["zeropt"] + 2.5 * np.log10(scale)
            fr["scale_sources"] = n_src
            fr["c"] = 10 ** (-0.4 * (mag_r + COLOR[fr["band"]] - fr["zeropt"]))
            tp["var_ratio"] = tp["var_t"] / float(np.median(fr["var"][fr["good"]]))
            frames.append(fr)
            templates.append(tp)
            print(f"  {r.visit}-{r.ccd} {fr['band']} psf {fr['psf_sigma'] * PIX * 2.355:.2f}\" ({fr['psf_stars']} stars), "
                  f"coadd {tp['psf_sigma'] * PIX * 2.355:.2f}\" ({tp['stars']} stars), zp {fr['zeropt_table']:.3f} -> {fr['zeropt']:.3f} from {fr['scale_sources']} sources, template noise {tp['var_ratio']:.3f} of frame variance", flush=True)
        seed = 20261215 + 1000 * det + night % 1000
        det_r, sim, emp, ref = run_night(frames, base, radius, veto, mag_r, seed, templates)
        expected = np.sqrt(ref) * 10 ** (-0.4 * FAINTER)
        s = summarize(det_r, sim, emp, expected)
        s.update(det=det, night=night, radius=radius, frames=len(frames), mag_r=round(mag_r, 2), seed=seed)
        results[key] = s
        (HOME / "result.json").write_text(json.dumps(results, indent=1))
        e, d = s["empty"], s["detection"]
        print(f"det {det} night {night}: DETECTION {d['score']} (flux ratio {d['flux_ratio']}), simulated median {s['simulated']['median']} "
              f"({s['simulated']['at_least_5']:.0%} >= 5), empty median {e['median']}, 95th {e['p95']}, "
              f"{e['as_high_as_detection']} of empty as high", flush=True)
    for det in sorted({k.split("/")[0] for k in results}):
        nights = [v for k, v in results.items() if k.split("/")[0] == det]
        if len(nights) == len(freeze()["detections"][det]["nights"]):
            amended, joint = verdict_amended(nights)
            chance = [n["empty"]["as_high_as_detection"] for n in nights]
            print(f"det {det}: {amended} (probability a real object scores this low on both nights {joint}); "
                  f"original rule: {verdict(nights)}; scores {[n['detection']['score'] for n in nights]}, "
                  f"empty positions as high {chance}")


# -------------------------------------------------------------------------------------------- synthetic check

def selftest():
    """Synthetic frames and a deep template on a rotated grid: S/N recovery, null spread and the veto."""
    from astropy.wcs import WCS
    rng = np.random.default_rng(7)
    ra0, dec0 = 35.6, -4.1
    ny = nx = 2400

    def wcs(rot_deg, cx, cy):
        w = WCS(naxis=2)
        w.wcs.ctype = ["RA---TAN", "DEC--TAN"]
        w.wcs.crval, w.wcs.crpix = [ra0, dec0], [cx, cy]
        t = np.radians(rot_deg)
        w.wcs.cd = np.array([[-np.cos(t), np.sin(t)], [np.sin(t), np.cos(t)]]) * PIX / 3600
        return w

    # sky: stars and galaxies in arcsec offsets
    n_star, n_gal = 120, 900
    stars = np.c_[rng.uniform(-190, 190, (n_star, 2)), 10 ** rng.uniform(3.2, 4.6, n_star)]
    gals = np.c_[rng.uniform(-190, 190, (n_gal, 2)), 10 ** rng.uniform(1.0, 2.6, n_gal), rng.uniform(1.5, 4, n_gal)]

    def blob(img, x, y, f, sig):
        """Add a circular Gaussian of total flux f at sub-pixel (x, y)."""
        h = int(np.ceil(5 * sig))
        ix, iy = int(round(x)), int(round(y))
        if not (h < ix < nx - h - 1 and h < iy < ny - h - 1):
            return
        yy, xx = np.mgrid[iy - h:iy + h + 1, ix - h:ix + h + 1]
        g = np.exp(-((xx - x) ** 2 + (yy - y) ** 2) / (2 * sig * sig))
        img[iy - h:iy + h + 1, ix - h:ix + h + 1] += f * g / (2 * np.pi * sig * sig)

    def render(w, sigma_px, depth_scale, noise):
        img = np.zeros((ny, nx))
        A, b0, _ = local_affine(w, ra0, dec0)
        for e, n, f in stars:
            blob(img, *(np.array([e, n]) @ A.T + b0), f * depth_scale, sigma_px)
        for e, n, f, sz in gals:
            blob(img, *(np.array([e, n]) @ A.T + b0), f * depth_scale, np.hypot(sz, sigma_px))
        return img + rng.normal(0, noise, img.shape), np.full(img.shape, noise ** 2)

    w_t = wcs(17.0, 1210.3, 1190.8)
    deep, _ = render(w_t, 2.0, 1.0, 0.01)                          # deep template, zp 27
    shallow, _ = render(w_t, 2.0, 1.0, 0.05)                       # Wide-like: noise 2.0 against the frame's 3.0
    results = {}
    for label, sig, t_img, t_noise in (("frame broader than coadd", 2.9, deep, 0.01), ("frame sharper than coadd", 1.6, deep, 0.01),
                                       ("shallow template, frame broader", 2.9, shallow, 0.05),
                                       ("shallow template, frame sharper", 1.6, shallow, 0.05)):
        frames, templates, base = [], [], []
        for k in range(3):
            w = wcs(0.0, 1200.0 + 3 * k, 1200.0 - 2 * k)
            zp = 31.0
            noise = 3.0
            img, var = render(w, sig, 10 ** (0.4 * (zp - 27)), noise)
            good = np.ones(img.shape, bool)
            psf, ps, nst = star_psf(img, good, var)
            fr = dict(img=img, good=good, var=var, wcs=w, zeropt=zp, mjd=0.0 + k * 0.01, band="HSC-R", psf=psf, psf_sigma=ps)
            fr["map"], _ = local_map(w, ra0, dec0, img.shape)
            mag_r = 25.5
            fr["c"] = 10 ** (-0.4 * (mag_r - zp))
            from reproject import reproject_interp
            tp_img, foot = reproject_interp((t_img, w_t), w, shape_out=img.shape, order="bicubic")
            tp_ok = (foot > 0) & np.isfinite(tp_img)
            tp_sig = star_psf(np.where(tp_ok, tp_img, 0), tp_ok, np.full(tp_img.shape, t_noise ** 2), min_stars=3)[1]
            tp_scaled = np.where(foot > 0, tp_img, np.nan) * 10 ** (0.4 * (zp - 27))
            templates.append(dict(img=tp_scaled, psf_sigma=tp_sig,
                                  var_ratio=sky_variance(tp_scaled, np.isfinite(tp_scaled)) / noise ** 2))
            frames.append(fr)
            base.append((1.5 * k, -0.8 * k))
        veto = stars[stars[:, 2] > 10 ** 3.5][:, :2]
        det, sim, emp, ref = run_night(frames, base, 6.0, veto, 25.5, 11, templates)
        s = summarize(det, sim, emp, np.sqrt(ref) * 10 ** (-0.4 * FAINTER))
        plain = night_scores(frames, [prepare_frame(f, t) for f, t in zip(frames, templates)], base,
                             pick_offsets(np.random.default_rng(3), 300, (20, 150), 0), 0.0, veto)
        ps = np.array([r["score"] for r in plain if r["score"] is not None])
        results[label] = dict(psf_frame=round(frames[0]["psf_sigma"], 2), psf_coadd=round(templates[0]["psf_sigma"], 2),
                              expected=s["expected_snr"], sim_median=s["simulated"]["median"], sim_ge5=s["simulated"]["at_least_5"],
                              sim_flux_ratio=s["simulated"]["flux_ratio_median"],
                              empty_median_best=s["empty"]["median"], empty_p95_best=s["empty"]["p95"],
                              fixed_position_mean=round(float(ps.mean()), 2), fixed_position_std=round(float(ps.std()), 2),
                              detection_no_object=det["score"])
        print(label, json.dumps(results[label]), flush=True)
    for label, r in results.items():
        assert abs(r["sim_flux_ratio"] - 10 ** (-0.4 * FAINTER)) < 0.12, (label, "flux not recovered")
        assert abs(r["fixed_position_std"] - 1) < 0.2 and abs(r["fixed_position_mean"]) < 0.25, (label, "null not unit normal")
        assert abs(r["sim_median"] - r["expected"]) < 1.5, (label, "S/N not as expected")
    # verdicts on a synthetic pair of nights: no object (expect a 95% reject), and the object itself (expect a pass)
    empty_det = dict(score=3.0, flux_ratio=0.0)
    fake = dict(n=48, median=7.0, at_least_5=0.95, scores=list(np.random.default_rng(1).normal(7.0, 1.0, 48)))
    night_no = dict(detection=empty_det, simulated=dict(fake, p_real_as_low=(int((np.array(fake["scores"]) <= 3.0).sum()) + 1) / 49))
    assert verdict_amended([night_no, night_no])[0] == "rejected at 95%" and verdict([night_no, night_no]) == "open"
    night_yes = dict(detection=dict(score=7.2, flux_ratio=1.0), simulated=dict(fake, p_real_as_low=0.5))
    assert verdict_amended([night_yes, night_yes])[0] == "PASSES" and verdict([night_yes, night_yes]) == "PASSES"
    print("selftest passed")


if __name__ == "__main__":
    t0 = time.time()
    dict(plan=plan, fetch=fetch, selftest=selftest, run=run)[sys.argv[1]]()
    print(f"({time.time() - t0:.0f} s)")
