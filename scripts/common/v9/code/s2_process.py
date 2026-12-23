"""Build nightly matched-filter maps (psi, phi) from S2 instcal CCDs.

Steps per exposure: mask bad pixels (DQ mask), subtract background, scale to ZP=25 (with fields.ZERO_POINTS if set),
resample onto a common tangent-plane grid, Gaussian-homogenise to TARGET_FWHM.
Per band: median template over all nights (a moving body is elsewhere on other
nights), difference image = image - template. Optional fake moving sources are
injected into the native CCD images before masking and resampling, so template
self-subtraction and masking are tested too.
Per night: inverse-variance weighted, outlier-clipped combination across bands,
then matched filter: psi = sum(D*P)/var, phi = sum(P^2)/var (KBMOD-style).
Usage: s2_process.py [--fakes N] [--seed N] [--export-diffs]
  --export-diffs also writes per-exposure difference images (for KBMOD) to WORK/diffs*.npz
"""
from concurrent.futures import ThreadPoolExecutor
import json
import os
import sys
import warnings

import numpy as np
from astropy.io import fits
from astropy.wcs import WCS
from resample import mesh, project, SIGMA
from artifacts import mask_impulses
import fields
from scipy import ndimage

sys.path.insert(0, os.path.dirname(__file__))
from s2_common import (BLOCK, BOX_ARCMIN, sky_path, D_MAX, D_MIN, FIELD_DEC, FIELD_RA, MJD_HI, MJD_LO, PIX, RAW,
                       TARGET_FWHM, WORK, escape_speed, offsets)

# Optional V10 driver supplies acceleration and a per-worker phase timer.
prep = globals().get("preparation")
tick = prep.tick if prep else lambda stage: None
warnings.filterwarnings("ignore")
seed = int(sys.argv[sys.argv.index("--seed")+1]) if "--seed" in sys.argv else 42
if "--seed" in sys.argv:
    WORK = os.path.join(WORK, f"seed_{seed}")
os.makedirs(WORK, exist_ok=True)
NFAKE = int(sys.argv[sys.argv.index("--fakes") + 1]) if "--fakes" in sys.argv else 0
EXPORT = "--export-diffs" in sys.argv
REF = 0.5 * (MJD_LO + MJD_HI)
SIG2FWHM = 2.3548

# common grid: search box swept by the largest trajectory excursion + margin
ext_e = BLOCK * BOX_ARCMIN * 30 + 300 + 60 + (48 if MJD_HI-MJD_LO>44 else 0)   # arcsec half-width east (max |offset| ~4.7' at 250 AU)
ext_n = BLOCK * BOX_ARCMIN * 30 + 100 + 60
ext_e, ext_n = getattr(fields, "MAP_EXTENT", (ext_e, ext_n))
east, north = getattr(fields, "MAP_ORIGIN", (0, 0))
NX, NY = int(2 * ext_e / PIX), int(2 * ext_n / PIX)
grid = WCS(naxis=2)
grid.wcs.ctype = ["RA---TAN", "DEC--TAN"]
grid.wcs.crval = [FIELD_RA, FIELD_DEC]
grid.wcs.crpix = [NX / 2 + 0.5 + east / PIX, NY / 2 + 0.5 - north / PIX]
grid.wcs.cdelt = [-PIX / 3600, PIX / 3600]
print(f"grid {NX}x{NY} px at {PIX}\"/px")

plan = json.load(open(os.path.join(RAW, "plan.json")))


def headers(path):
    """Primary and image headers. The V10 driver keeps them between tiles."""
    if prep:
        return prep.headers(path)
    with fits.open(path) as f:
        return f[0].header, f[1].header


def zero_point(key, ph, h):
    """The measured value where fields.py lists them, otherwise the archive's."""
    measured = getattr(fields, "ZERO_POINTS", None)
    return measured.get(key) if measured is not None else ph.get("MAGZERO") or h.get("MAGZERO")


def background(img):
    """Block-median background (128 px blocks), bilinearly upsampled."""
    b = 128
    ny, nx = img.shape
    by, bx = ny // b, nx // b
    if prep and prep.backend:
        med = prep.backend.blocks(img)
    else:
        blk = img[:by * b, :bx * b].reshape(by, b, bx, b).transpose(0, 2, 1, 3).reshape(by, bx, -1)
        med = np.nanmedian(blk, axis=2)
    med = np.where(np.isfinite(med), med, np.nanmedian(med))
    tick("background_blocks")
    if prep and prep.backend:
        return med
    return ndimage.zoom(med, (ny / by, nx / bx), order=1)[:ny, :nx]


def process_exposure(entry):
    tick(None)
    key, im, mk, want = entry
    # Reject poor seeing before decompression and reprojection. Read the
    # same headers as the pixel loop, including the zero-point eligibility.
    fwhms = []
    for _, ext in want:
        fi = os.path.join(RAW, f"{key}_{ext}_img.fits")
        if not os.path.exists(fi):
            continue
        ph, h = headers(fi)
        if zero_point(key, ph, h) is not None and h.get("FWHM"):
            fwhms.append(h["FWHM"] * 0.263)
    tick("headers")
    if not fwhms or np.median(fwhms) > TARGET_FWHM:
        return None
    fwhm = float(np.median(fwhms))
    target = grid.deepcopy()
    band = im["ifilter"][0]
    stack = np.full((NY, NX), np.nan, np.float32)
    for i, ext in want:
        fi = os.path.join(RAW, f"{key}_{ext}_img.fits")
        fm = os.path.join(RAW, f"{key}_{ext}_dqm.fits")
        if not os.path.exists(fi):
            continue
        ph, h = headers(fi)
        tick("image_header")
        zp = zero_point(key, ph, h)
        if zp is None:
            continue
        gain = 10 ** (0.4 * (25.0 - zp))
        native_fwhm = h.get("FWHM") or fwhm/.263
        w_in = prep.wcs(fi, h) if prep else WCS(h)
        shape = h["NAXIS2"], h["NAXIS1"]
        # Project a sampled perimeter and pad for curvature between samples.
        # A DECam CCD covers only part of the tangent plane.
        edge = np.linspace(0, 1, 33)
        zero, one = np.zeros_like(edge), np.ones_like(edge)
        u = np.concatenate((edge, edge, zero, one))*shape[1]
        v = np.concatenate((zero, one, edge, edge))*shape[0]
        x, y = target.all_world2pix(*w_in.all_pix2world(u, v, 0), 0)
        x1, x2 = max(0, int(x.min())-16), min(NX, int(x.max())+17)
        y1, y2 = max(0, int(y.min())-16), min(NY, int(y.max())+17)
        tick("perimeter")
        if x2 <= x1 or y2 <= y1:
            continue
        sl = np.s_[y1:y2, x1:x2]
        # interpolation preserves surface brightness; rescale so pixel sums keep total flux
        in_scale = np.sqrt(abs(np.linalg.det(w_in.celestial.pixel_scale_matrix))) * 3600
        if prep and prep.backend:
            coords = mesh(w_in, target[sl], (y2-y1, x2-x1))
            tick("coordinate_mesh")
            if not fakes and prep.ccd(fi, fm, gain, native_fwhm, coords, (PIX / in_scale) ** 2, stack[sl]):
                continue
        data = prep.read(fi, fm) if prep else None
        if data is None:
            with fits.open(fi) as f:
                data = f[1].data.astype(np.float32)
            if os.path.exists(fm):
                with fits.open(fm) as g:
                    data[g[1].data != 0] = np.nan
            tick("astropy_decode_and_mask")
        if data.shape != shape:
            raise ValueError("header and image dimensions differ")
        EDGE_BORDER = int(os.environ.get("S2_EDGE_BORDER", "32"))
        if EDGE_BORDER > 0 and min(data.shape) > 4 * EDGE_BORDER:
            data[:EDGE_BORDER, :] = np.nan
            data[-EDGE_BORDER:, :] = np.nan
            data[:, :EDGE_BORDER] = np.nan
            data[:, -EDGE_BORDER:] = np.nan
        level = background(data)
        if prep and prep.backend:
            prep.backend.flatten(data, level, gain)
        else:
            data -= level
            data *= gain
        tick("background_zoom_scale")
        if fakes:
            inject(data,w_in,sky[key],fakes,native_fwhm)
        tick("inject")
        masked = mask_impulses(data,native_fwhm,prep.backend.maxima if prep and prep.backend else None)
        if masked:
            print(key,ext,"masked impulses",masked)
        tick("impulses")
        if prep and prep.backend:
            prep.backend.place(data, SIGMA, *coords, (PIX / in_scale) ** 2, stack[sl])
            tick("place")
            continue
        if prep:
            rep, foot = prep.project(data, w_in, target[sl], (y2-y1, x2-x1))
        else:
            rep, foot = project(data, w_in, target[sl], (y2-y1, x2-x1))
        tick("projection_tail")
        rep *= (PIX / in_scale) ** 2
        ok = (foot > 0.99) & np.isfinite(rep)
        stack[sl][ok] = rep[ok]
        tick("merge")
    if np.all(np.isnan(stack)):
        return None
    # Gaussian homogenisation to TARGET_FWHM (NaNs handled by normalised convolution)
    sk = np.sqrt(max(TARGET_FWHM**2 - fwhm**2 - (SIGMA*.263*SIG2FWHM)**2, 1e-6)) / SIG2FWHM / PIX
    hom = prep.backend.homogenize(stack, sk) if prep and prep.backend else None
    if hom is None:
        if prep:
            num, den = prep.blur(stack, sk)
        else:
            good = np.isfinite(stack)
            num = ndimage.gaussian_filter(np.where(good, stack, 0), sk)
            den = ndimage.gaussian_filter(good.astype(np.float32), sk)
        hom = np.where(den > 0.9, num / np.maximum(den, 1e-6), np.nan).astype(np.float32)
    tick("homogenize")
    print(f"{key} {band} valid={np.isfinite(hom).mean():.2f}", flush=True)
    return dict(key=key, band=band, mjd=im["mjd_obs"], img=hom, fwhm=fwhm)


from native_test import inject, catalogue
rng = np.random.default_rng(seed)
sig_pix = TARGET_FWHM / SIG2FWHM / PIX

fakes = []
for k in range(NFAKE):
    e0, n0 = rng.uniform(-BOX_ARCMIN * 30 + 20, BOX_ARCMIN * 30 - 20, 2)
    inv_d = rng.uniform(1 / D_MAX, 1 / D_MIN)
    # Bound orbits: uniform over the disc of allowed drifts (median speed equals the circular speed).
    speed, angle = escape_speed(inv_d)*np.sqrt(rng.uniform()), rng.uniform(0, 2*np.pi)
    v = speed*np.cos(angle), speed*np.sin(angle)
    mag = rng.uniform(22.5, 25.5)
    fakes.append(dict(e0=e0, n0=n0, inv_d=inv_d, ve=v[0], vn=v[1], mag=mag))
if fakes:
    # Positions are uniform over the block; each fake gets the parallax of its own position.
    half = BLOCK*BOX_ARCMIN*30-20
    for f in fakes:
        f["e0"], f["n0"] = f["e0"]*half/(BOX_ARCMIN*30-20), f["n0"]*half/(BOX_ARCMIN*30-20)
        ra, dec = grid.all_pix2world(NX/2-.5-f["e0"]/PIX, NY/2-.5+f["n0"]/PIX, 0)
        f["ra"], f["dec"] = float(ra), float(dec)
if "--fakes-file" in sys.argv:
    fakes = json.load(open(sys.argv[sys.argv.index("--fakes-file")+1]))
    NFAKE = len(fakes)
sky = {}
if fakes:
    times = [im["mjd_obs"] for _, im, _, _ in plan]
    tracks = np.array([sky_path(times, REF, f["inv_d"], (f["ve"], f["vn"]), f["ra"], f["dec"]) for f in fakes])
    sky = {key: (tracks[:, 0, i], tracks[:, 1, i]) for i, (key, *_) in enumerate(plan)}

tick(None)
with ThreadPoolExecutor(int(os.environ.get("S2_PREP_THREADS", "3"))) as pool:
    exps = [ex for ex in pool.map(process_exposure, plan) if ex is not None]
tick("exposures_wall")
print(len(exps), "usable exposures")

# ---- fake injection ------------------------------------------------------
json.dump(fakes, open(os.path.join(WORK, "fakes.json"), "w"), indent=1)

# ---- templates & differences --------------------------------------------
P = np.exp(-((np.arange(-8, 9)[None, :]) ** 2 + (np.arange(-8, 9)[:, None]) ** 2) / (2 * sig_pix**2))
P /= P.sum()
sumP2 = float((P**2).sum())


def each(work, items, threads):
    """Independent steps in order, concurrently under the V10 driver."""
    if not prep:
        return [work(x) for x in items]

    def timed(x):
        tick(None)
        return work(x)

    with ThreadPoolExecutor(threads) as pool:
        return list(pool.map(timed, items))


nights = {}
for band in sorted(set(x["band"] for x in exps)):
    bx = [x for x in exps if x["band"] == band]
    nn = len(set(int(np.floor(x["mjd"] - 0.625)) for x in bx))
    if nn < 4:
        print(f"band {band}: only {nn} nights, skipped")
        continue
    MIN_TMPL_N = int(os.environ.get("S2_MIN_TMPL_N", "3"))
    if prep and hasattr(prep, "template_from_images"):
        tmpl = prep.template_from_images([x["img"] for x in bx], MIN_TMPL_N)
    else:
        cube = np.stack([x["img"] for x in bx])
        tmpl = prep.template(cube) if prep else np.nanmedian(cube, axis=0)
        del cube
        if MIN_TMPL_N > 1:
            valid_n = np.zeros(tmpl.shape, dtype=np.uint16)
            for x in bx:
                valid_n += np.isfinite(x["img"])
            tmpl = np.where(valid_n >= MIN_TMPL_N, tmpl, np.nan)
            del valid_n
    tick("template")
    if prep and prep.backend:
        starmask = prep.backend.stars(tmpl, int(3 / PIX))
    else:
        tsig = 1.4826 * np.nanmedian(np.abs(tmpl - np.nanmedian(tmpl)))
        starmask = ndimage.binary_dilation(tmpl > 30 * tsig, iterations=int(3 / PIX))
    tick("star_mask")

    def difference(x):
        d = x.pop("img")        # reuse the memory, a block holds gigabytes of exposures
        if prep and prep.backend:
            s = 1.4826 * prep.backend.difference(d, tmpl, starmask)
            tick("differences")
            return d, s
        d -= tmpl
        d[starmask] = np.nan
        s = 1.4826 * np.nanmedian(np.abs(d - np.nanmedian(d)))
        tick("differences")
        return d, s

    for x, (d, s) in zip(bx, each(difference, bx, 6)):
        nights.setdefault(int(np.floor(x["mjd"] - 0.625)), []).append((x["mjd"], d, s, band))
    tick("differences_wall")
    print(f"band {band}: {len(bx)} exps over {nn} nights; masked {starmask.mean():.1%} around bright stars")



def coadd(D, sigma):
    """Inverse-variance mean and variance of one night's exposures."""
    w = np.array([1 / s**2 for s in sigma])[:, None, None] * np.isfinite(D)
    Dz = np.nan_to_num(D)
    mean = (Dz * w).sum(0) / np.maximum(w.sum(0), 1e-12)
    if len(D) >= 3:   # clip per-exposure outliers (cosmic rays, artefacts) at 5 sigma
        resid = np.abs(Dz - mean) * np.sqrt(w)
        w = w * (resid < 5)
    wsum = w.sum(0)
    comb = (Dz * w).sum(0) / np.maximum(wsum, 1e-12)
    return comb, np.where(wsum > 0, 1 / np.maximum(wsum, 1e-12), np.inf)


def combine(n):
    """Matched-filter maps of one night."""
    lst = nights[n]
    kernel = P.sum(0)
    if prep and prep.backend:
        psi, phi = prep.backend.combine([d for _, d, _, _ in lst], [s for _, _, s, _ in lst], kernel)
        tick("coadd")
        scale = 1.4826 * prep.backend.noise(psi, phi)
        psi /= scale**2
        phi /= scale**2
        tick("normalize")
        return float(np.mean([t for t, _, _, _ in lst])), psi, phi, scale
    # Pixels are independent here. Strips keep the double-precision work in cache.
    rows = 64 if prep else NY
    strips = [coadd(np.stack([d[y:y+rows] for _, d, _, _ in lst]), [s for _, _, s, _ in lst])
              for y in range(0, NY, rows)]
    comb, var = (np.concatenate(a) for a in zip(*strips))
    del strips
    tick("coadd")
    # pixel noise is correlated after resampling+smoothing; rescale var empirically below
    ok = np.isfinite(var)
    def separable(a, kernel):
        return ndimage.convolve1d(ndimage.convolve1d(a,kernel,axis=1),kernel,axis=0)
    psi = separable(np.where(ok, comb / var, 0),kernel)
    phi = separable(np.where(ok, 1 / var, 0),kernel**2)
    tick("matched_filter")
    # empirical normalisation: psi/sqrt(phi) should be unit-variance on blank sky
    snr = psi / np.sqrt(np.maximum(phi, 1e-30))
    m = phi > 0.5 * np.nanmedian(phi[phi > 0])
    scale = 1.4826 * np.median(np.abs(snr[m] - np.median(snr[m])))
    psi /= scale**2   # = inflating var by scale^2: SNR -> SNR/scale, flux psi/phi unchanged
    phi /= scale**2
    result = float(np.mean([t for t, _, _, _ in lst])), psi.astype(np.float32), phi.astype(np.float32)
    tick("normalize")
    return *result, scale


out_mjd, psis, phis = [], [], []
for n, (mjd, psi, phi, scale) in zip(sorted(nights), each(combine, sorted(nights), 8 if prep and prep.backend else 4)):
    out_mjd.append(mjd)
    psis.append(psi)
    phis.append(phi)
    print(f"night {n}: {len(nights[n])} exps ({''.join(sorted(b for *_, b in nights[n]))}), noise rescale {scale:.2f}", flush=True)
tick("combine_wall")

tag = f"_fakes{NFAKE}" if NFAKE else ""
if EXPORT:
    allx = sorted((x for lst in nights.values() for x in lst), key=lambda x: x[0])
    np.savez(os.path.join(WORK, f"diffs{tag}.npz"),
             mjd=np.array([x[0] for x in allx]), sci=np.stack([x[1] for x in allx]).astype(np.float32),
             sigma=np.array([x[2] for x in allx], np.float32), band=np.array([x[3] for x in allx]),
             wcs_header=grid.to_header_string(), psf_sigma_pix=TARGET_FWHM / SIG2FWHM / PIX)
    print("exported", len(allx), "difference images")
np.savez(os.path.join(WORK, f"nightly{tag}.npz"), mjd=np.array(out_mjd), psi=np.stack(psis),
                    phi=np.stack(phis), nx=NX, ny=NY, pix=PIX, ref=REF)
print("saved", len(out_mjd), "nightly maps")

tick("save")
