"""Build nightly matched-filter maps (psi, phi) from S2 instcal CCDs.

Steps per exposure: mask bad pixels (DQ mask), subtract background, scale to ZP=25,
resample onto a common tangent-plane grid, Gaussian-homogenise to TARGET_FWHM.
Per band: median template over all nights (a moving body is elsewhere on other
nights), difference image = image - template. Optional fake moving sources are
injected into the homogenised images before templating, so template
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
from resample import project, SIGMA
from scipy import ndimage

sys.path.insert(0, os.path.dirname(__file__))
from s2_common import (BOX_ARCMIN, D_MAX, D_MIN, FIELD_DEC, FIELD_RA, MJD_HI, MJD_LO, PIX, RAW,
                       TARGET_FWHM, V_ORB_MAX, WORK, offsets)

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
ext_e = BOX_ARCMIN * 30 + 300 + 60   # arcsec half-width east (max |offset| ~4.7' at 250 AU)
ext_n = BOX_ARCMIN * 30 + 100 + 60
NX, NY = int(2 * ext_e / PIX), int(2 * ext_n / PIX)
grid = WCS(naxis=2)
grid.wcs.ctype = ["RA---TAN", "DEC--TAN"]
grid.wcs.crval = [FIELD_RA, FIELD_DEC]
grid.wcs.crpix = [NX / 2 + 0.5, NY / 2 + 0.5]
grid.wcs.cdelt = [-PIX / 3600, PIX / 3600]
print(f"grid {NX}x{NY} px at {PIX}\"/px")

plan = json.load(open(os.path.join(RAW, "plan.json")))


def background(img):
    """Block-median background (128 px blocks), bilinearly upsampled."""
    b = 128
    ny, nx = img.shape
    by, bx = ny // b, nx // b
    blk = img[:by * b, :bx * b].reshape(by, b, bx, b).transpose(0, 2, 1, 3).reshape(by, bx, -1)
    med = np.nanmedian(blk, axis=2)
    med = np.where(np.isfinite(med), med, np.nanmedian(med))
    return ndimage.zoom(med, (ny / by, nx / bx), order=1)[:ny, :nx]


def process_exposure(entry):
    key, im, mk, want = entry
    # Reject poor seeing before decompression and reprojection. Read the
    # same headers as the pixel loop, including the zero-point eligibility.
    fwhms = []
    for _, ext in want:
        fi = os.path.join(RAW, f"{key}_{ext}_img.fits")
        if not os.path.exists(fi):
            continue
        with fits.open(fi) as f:
            h = f[1].header
            if (f[0].header.get("MAGZERO") or h.get("MAGZERO")) is not None and h.get("FWHM"):
                fwhms.append(h["FWHM"] * 0.263)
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
        with fits.open(fi) as f:
            ph = f[0].header
            h = f[1].header
            data = f[1].data.astype(np.float32)
        if os.path.exists(fm):
            with fits.open(fm) as f:
                data[f[1].data != 0] = np.nan
        zp = ph.get("MAGZERO") or h.get("MAGZERO")
        if zp is None:
            continue
        data -= background(data)
        data *= 10 ** (0.4 * (25.0 - zp))
        w_in = WCS(h)
        # Project a sampled perimeter and pad for curvature between samples.
        # A DECam CCD covers only part of the tangent plane.
        edge = np.linspace(0, 1, 33)
        zero, one = np.zeros_like(edge), np.ones_like(edge)
        u = np.concatenate((edge, edge, zero, one))*data.shape[1]
        v = np.concatenate((zero, one, edge, edge))*data.shape[0]
        x, y = target.all_world2pix(*w_in.all_pix2world(u, v, 0), 0)
        x1, x2 = max(0, int(x.min())-16), min(NX, int(x.max())+17)
        y1, y2 = max(0, int(y.min())-16), min(NY, int(y.max())+17)
        if x2 <= x1 or y2 <= y1:
            continue
        sl = np.s_[y1:y2, x1:x2]
        rep, foot = project(data, w_in, target[sl], (y2-y1, x2-x1))
        # interpolation preserves surface brightness; rescale so pixel sums keep total flux
        in_scale = np.sqrt(abs(np.linalg.det(w_in.celestial.pixel_scale_matrix))) * 3600
        rep *= (PIX / in_scale) ** 2
        ok = (foot > 0.99) & np.isfinite(rep)
        stack[sl][ok] = rep[ok]
    if np.all(np.isnan(stack)):
        return None
    # Gaussian homogenisation to TARGET_FWHM (NaNs handled by normalised convolution)
    sk = np.sqrt(max(TARGET_FWHM**2 - fwhm**2 - (SIGMA*.263*SIG2FWHM)**2, 1e-6)) / SIG2FWHM / PIX
    good = np.isfinite(stack)
    num = ndimage.gaussian_filter(np.where(good, stack, 0), sk)
    den = ndimage.gaussian_filter(good.astype(np.float32), sk)
    hom = np.where(den > 0.9, num / np.maximum(den, 1e-6), np.nan).astype(np.float32)
    print(f"{key} {band} valid={np.isfinite(hom).mean():.2f}", flush=True)
    return dict(key=key, band=band, mjd=im["mjd_obs"], img=hom, fwhm=fwhm)


with ThreadPoolExecutor(int(os.environ.get("S2_PREP_THREADS", "3"))) as pool:
    exps = [ex for ex in pool.map(process_exposure, plan) if ex is not None]
print(len(exps), "usable exposures")

# ---- fake injection ------------------------------------------------------
rng = np.random.default_rng(seed)
sig_pix = TARGET_FWHM / SIG2FWHM / PIX
yy, xx = np.mgrid[0:NY, 0:NX]
fakes = []
for k in range(NFAKE):
    e0, n0 = rng.uniform(-BOX_ARCMIN * 30 + 20, BOX_ARCMIN * 30 - 20, 2)
    inv_d = rng.uniform(1 / D_MAX, 1 / D_MIN)
    v = rng.uniform(-V_ORB_MAX, V_ORB_MAX, 2)
    mag = rng.uniform(22.5, 25.5)
    fakes.append(dict(e0=e0, n0=n0, inv_d=inv_d, ve=v[0], vn=v[1], mag=mag))
for f in fakes:
    flux = 10 ** (-0.4 * (f["mag"] - 25.0))
    for x in exps:
        o = offsets([x["mjd"]], REF, f["inv_d"], (f["ve"], f["vn"]))[0]
        cx = NX / 2 - 0.5 - (f["e0"] + o[0]) / PIX   # east = -x
        cy = NY / 2 - 0.5 + (f["n0"] + o[1]) / PIX
        sl = (slice(max(int(cy) - 10, 0), int(cy) + 11), slice(max(int(cx) - 10, 0), int(cx) + 11))
        g = flux / (2 * np.pi * sig_pix**2) * np.exp(-((xx[sl] - cx) ** 2 + (yy[sl] - cy) ** 2) / (2 * sig_pix**2))
        x["img"][sl] += g.astype(np.float32)
json.dump(fakes, open(os.path.join(WORK, "fakes.json"), "w"), indent=1)

# ---- templates & differences --------------------------------------------
P = np.exp(-((np.arange(-8, 9)[None, :]) ** 2 + (np.arange(-8, 9)[:, None]) ** 2) / (2 * sig_pix**2))
P /= P.sum()
sumP2 = float((P**2).sum())
nights = {}
for band in sorted(set(x["band"] for x in exps)):
    bx = [x for x in exps if x["band"] == band]
    nn = len(set(int(np.floor(x["mjd"] - 0.625)) for x in bx))
    if nn < 4:
        print(f"band {band}: only {nn} nights, skipped")
        continue
    tmpl = np.nanmedian(np.stack([x["img"] for x in bx]), axis=0)
    tsig = 1.4826 * np.nanmedian(np.abs(tmpl - np.nanmedian(tmpl)))
    starmask = ndimage.binary_dilation(tmpl > 30 * tsig, iterations=int(3 / PIX))
    for x in bx:
        d = x["img"] - tmpl
        d[starmask] = np.nan
        s = 1.4826 * np.nanmedian(np.abs(d - np.nanmedian(d)))
        nights.setdefault(int(np.floor(x["mjd"] - 0.625)), []).append((x["mjd"], d, s, band))
    print(f"band {band}: {len(bx)} exps over {nn} nights; masked {starmask.mean():.1%} around bright stars")

out_mjd, psis, phis = [], [], []
for n in sorted(nights):
    lst = nights[n]
    D = np.stack([d for _, d, _, _ in lst])
    w = np.array([1 / s**2 for _, _, s, _ in lst])[:, None, None] * np.isfinite(D)
    Dz = np.nan_to_num(D)
    mean = (Dz * w).sum(0) / np.maximum(w.sum(0), 1e-12)
    if len(lst) >= 3:   # clip per-exposure outliers (cosmic rays, artefacts) at 5 sigma
        resid = np.abs(Dz - mean) * np.sqrt(w)
        w = w * (resid < 5)
    wsum = w.sum(0)
    comb = (Dz * w).sum(0) / np.maximum(wsum, 1e-12)
    var = np.where(wsum > 0, 1 / np.maximum(wsum, 1e-12), np.inf)
    # pixel noise is correlated after resampling+smoothing; rescale var empirically below
    ok = np.isfinite(var)
    def separable(a, kernel):
        return ndimage.convolve1d(ndimage.convolve1d(a,kernel,axis=1),kernel,axis=0)
    kernel = P.sum(0)
    psi = separable(np.where(ok, comb / var, 0),kernel)
    phi = separable(np.where(ok, 1 / var, 0),kernel**2)
    # empirical normalisation: psi/sqrt(phi) should be unit-variance on blank sky
    snr = psi / np.sqrt(np.maximum(phi, 1e-30))
    m = phi > 0.5 * np.nanmedian(phi[phi > 0])
    scale = 1.4826 * np.median(np.abs(snr[m] - np.median(snr[m])))
    psi /= scale**2   # = inflating var by scale^2: SNR -> SNR/scale, flux psi/phi unchanged
    phi /= scale**2
    mjd = float(np.mean([t for t, _, _, _ in lst]))
    out_mjd.append(mjd)
    psis.append(psi.astype(np.float32))
    phis.append(phi.astype(np.float32))
    print(f"night {n}: {len(lst)} exps ({''.join(sorted(b for *_, b in lst))}), noise rescale {scale:.2f}", flush=True)

tag = f"_fakes{NFAKE}" if NFAKE else ""
if EXPORT:
    allx = sorted((x for lst in nights.values() for x in lst), key=lambda x: x[0])
    np.savez(os.path.join(WORK, f"diffs{tag}.npz"),
             mjd=np.array([x[0] for x in allx]), sci=np.stack([x[1] for x in allx]).astype(np.float32),
             sigma=np.array([x[2] for x in allx], np.float32), band=np.array([x[3] for x in allx]),
             wcs_header=grid.to_header_string(), psf_sigma_pix=TARGET_FWHM / SIG2FWHM / PIX)
    print("exported", len(allx), "difference images")
np.savez_compressed(os.path.join(WORK, f"nightly{tag}.npz"), mjd=np.array(out_mjd), psi=np.stack(psis),
                    phi=np.stack(phis), nx=NX, ny=NY, pix=PIX, ref=REF)
print("saved", len(out_mjd), "nightly maps")
