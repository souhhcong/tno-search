"""Known-TNO benchmark, step 3: nightly matched-filter stamps that follow each known object.

For each object-night (data/decam_single_season/known_bench/hits.ecsv), a 220"x220" tangent-plane grid (0.5"/px) is centred
on the object's mean SkyBoT position that night. Every usable exposure (FWHM <= TARGET_FWHM) is processed
exactly as in s2_process.py: DQ mask, block-median background, ZP=25 scaling, reprojection, Gaussian
homogenisation to TARGET_FWHM. Template per band = median over the exposures of *other* nights (the object
moves >~50" per day, so it is absent from them). The night's difference images are shifted by the
ephemeris motion relative to the night mean (so the object stays at the grid centre), combined with
inverse-variance weights and 5-sigma clipping, matched-filtered, and noise-rescaled on the stamp.
Output: data/decam_single_season/known_bench/stamps/<name>.npz with psi, phi (nights x NS x NS), mjd, n_exp, bands.
usage: python -I scripts/decam_single_season/known_stamps.py [n_workers]
"""
import json
import multiprocessing as mp
import os
import sys
import warnings

import numpy as np
from astropy.io import fits
from astropy.table import Table
from astropy.wcs import WCS
from reproject import reproject_interp
from scipy import ndimage
from pathlib import Path
sys.path.insert(0, str(next(p for p in Path(__file__).resolve().parents if p.name == "scripts")))
import codepaths  # noqa: E402

codepaths.add()
from known_query import ccd_wcs  # noqa: E402
from s2_common import PIX, RAW, TARGET_FWHM  # noqa: E402

warnings.filterwarnings("ignore")
OUT = "data/decam_single_season/known_bench"
HALF = 110.0                      # stamp half-width, arcsec
NS = int(2 * HALF / PIX)
SIG2FWHM = 2.3548
SIG_PIX = TARGET_FWHM / SIG2FWHM / PIX
NIGHT = lambda mjd: int(np.floor(mjd - 0.625))  # noqa: E731


def background(img):
    """Block-median background (128 px blocks), bilinearly upsampled (as s2_process.py)."""
    b = 128
    ny, nx = img.shape
    by, bx = ny // b, nx // b
    blk = img[:by * b, :bx * b].reshape(by, b, bx, b).transpose(0, 2, 1, 3).reshape(by, bx, -1)
    med = np.nanmedian(blk, axis=2)
    med = np.where(np.isfinite(med), med, np.nanmedian(med))
    return ndimage.zoom(med, (ny / by, nx / bx), order=1)[:ny, :nx]


def make_grid(ra, dec):
    g = WCS(naxis=2)
    g.wcs.ctype = ["RA---TAN", "DEC--TAN"]
    g.wcs.crval = [ra, dec]
    g.wcs.crpix = [NS / 2 + 0.5, NS / 2 + 0.5]
    g.wcs.cdelt = [-PIX / 3600, PIX / 3600]
    return g


def exposures():
    """usable exposures: key, band, mjd, fwhm, and per-CCD (extname, wcs, nx, ny)"""
    plan = json.load(open(f"{RAW}/plan.json"))
    ex = []
    for key, im, mk, _ in plan:
        hdrs = json.load(open(f"{RAW}/{key}_hdr.json"))
        fw = [h.get("FWHM") for h in hdrs[1:] if h.get("FWHM")]
        if mk is None or not fw or np.median(fw) * 0.263 > TARGET_FWHM:
            continue
        mjd = float(hdrs[0]["MJD-OBS"]) + 0.5 * float(hdrs[0]["EXPTIME"]) / 86400
        ccds = [(h["EXTNAME"], *ccd_wcs(h)) for h in hdrs[1:]]
        ex.append(dict(key=key, band=im["ifilter"][0], mjd=mjd, fwhm=float(np.median(fw)) * 0.263, ccds=ccds))
    return ex


def calibrated_ccd(fi, fm):
    """Calibrate one CCD for reuse by nearby stamps."""
    with fits.open(fi) as f:
        zp = f[0].header.get("MAGZERO") or f[1].header.get("MAGZERO")
        h = f[1].header
        data = f[1].data.astype(np.float32)
    if zp is None:
        return None, None
    with fits.open(fm) as f:
        data[f[1].data != 0] = np.nan
    data -= background(data)
    data *= 10 ** (0.4 * (25.0 - zp))
    w_in = WCS(h)
    return data, w_in


def stamp(ex, grid, cra, cdec, load_ccd=calibrated_ccd):
    """homogenised, ZP=25 stamp of one exposure on grid (NaN where no valid data)"""
    out = np.full((NS, NS), np.nan, np.float32)
    for ext, w, nx, ny in ex["ccds"]:
        ra, dec = w.all_pix2world([0, nx, 0, nx], [0, 0, ny, ny], 0)
        ee = (ra - cra) * np.cos(np.radians(cdec)) * 3600
        nn = (dec - cdec) * 3600
        if not (ee.max() > -HALF and ee.min() < HALF and nn.max() > -HALF and nn.min() < HALF):
            continue
        fi, fm = f"{RAW}/{ex['key']}_{ext}_img.fits", f"{RAW}/{ex['key']}_{ext}_dqm.fits"
        if not (os.path.exists(fi) and os.path.exists(fm)):
            continue
        data, w_in = load_ccd(fi, fm)
        if data is None:
            continue
        rep, foot = reproject_interp((data, w_in), grid, shape_out=(NS, NS))
        in_scale = np.sqrt(abs(np.linalg.det(w_in.celestial.pixel_scale_matrix))) * 3600
        rep *= (PIX / in_scale) ** 2
        ok = (foot > 0.99) & np.isfinite(rep)
        out[ok] = rep[ok]
    if np.all(np.isnan(out)):
        return None
    sk = np.sqrt(max(TARGET_FWHM**2 - ex["fwhm"] ** 2, 1e-6)) / SIG2FWHM / PIX
    good = np.isfinite(out)
    num = ndimage.gaussian_filter(np.where(good, out, 0), sk)
    den = ndimage.gaussian_filter(good.astype(np.float32), sk)
    return np.where(den > 0.9, num / np.maximum(den, 1e-6), np.nan).astype(np.float32)


P = np.exp(-((np.arange(-8, 9)[None, :]) ** 2 + (np.arange(-8, 9)[:, None]) ** 2) / (2 * SIG_PIX**2))
P /= P.sum()


def object_night(args, get_stamp=stamp):
    name, night, rows, exs = args
    cra, cdec = float(np.mean(rows["ra"])), float(np.mean(rows["dec"]))
    grid = make_grid(cra, cdec)
    on = {r["key"]: r for r in rows}
    bands = sorted(set(r["band"] for r in rows))
    st = {}
    for ex in exs:
        if ex["band"] in bands and (ex["key"] in on or NIGHT(ex["mjd"]) != night):
            s = get_stamp(ex, grid, cra, cdec)
            if s is not None:
                st[ex["key"]] = s
    diffs = []
    for ex in exs:
        if ex["key"] not in on or ex["key"] not in st:
            continue
        tpl = [st[e["key"]] for e in exs if e["band"] == ex["band"] and NIGHT(e["mjd"]) != night and e["key"] in st]
        if len(tpl) < 3:
            continue
        tmpl = np.nanmedian(np.stack(tpl), axis=0)
        tsig = 1.4826 * np.nanmedian(np.abs(tmpl - np.nanmedian(tmpl)))
        starmask = ndimage.binary_dilation(tmpl > 30 * tsig, iterations=int(3 / PIX))
        d = st[ex["key"]] - tmpl
        d[starmask] = np.nan
        # move the object to the grid centre: shift by -(object offset from the night-mean position)
        r = on[ex["key"]]
        de = (r["ra"] - cra) * np.cos(np.radians(cdec)) * 3600
        dn = (r["dec"] - cdec) * 3600
        dx, dy = de / PIX, -dn / PIX          # east = -x; north = +y. shift content by (+de -> +x)
        good = np.isfinite(d)
        d = ndimage.shift(np.where(good, d, 0), (dy, dx), order=1, cval=0)
        gm = ndimage.shift(good.astype(np.float32), (dy, dx), order=1, cval=0) > 0.99
        d[~gm] = np.nan
        s = 1.4826 * np.nanmedian(np.abs(d - np.nanmedian(d)))
        diffs.append((ex["mjd"], d, s, ex["band"]))
    if not diffs:
        return name, night, None
    D = np.stack([d for _, d, _, _ in diffs])
    w = np.array([1 / s**2 for _, _, s, _ in diffs])[:, None, None] * np.isfinite(D)
    Dz = np.nan_to_num(D)
    mean = (Dz * w).sum(0) / np.maximum(w.sum(0), 1e-12)
    if len(diffs) >= 3:
        w = w * (np.abs(Dz - mean) * np.sqrt(w) < 5)
    wsum = w.sum(0)
    comb = (Dz * w).sum(0) / np.maximum(wsum, 1e-12)
    var = np.where(wsum > 0, 1 / np.maximum(wsum, 1e-12), np.inf)
    ok = np.isfinite(var)
    psi = ndimage.convolve(np.where(ok, comb / var, 0), P)
    phi = ndimage.convolve(np.where(ok, 1 / var, 0), P**2)
    snr = psi / np.sqrt(np.maximum(phi, 1e-30))
    m = phi > 0.5 * np.nanmedian(phi[phi > 0])
    scale = 1.4826 * np.median(np.abs(snr[m] - np.median(snr[m])))
    return name, night, dict(mjd=float(np.mean([t for t, *_ in diffs])), psi=(psi / scale**2).astype(np.float32),
                             phi=(phi / scale**2).astype(np.float32), n_exp=len(diffs),
                             bands="".join(sorted(b for *_, b in diffs)), scale=float(scale))


def main():
    nw = int(sys.argv[1]) if len(sys.argv) > 1 else max(1, os.cpu_count() - 2)
    os.makedirs(f"{OUT}/stamps", exist_ok=True)
    hits = Table.read(f"{OUT}/hits.ecsv")
    exs = exposures()
    usable = {e["key"] for e in exs}
    hits = hits[[k in usable for k in hits["key"]]]
    nights = np.array([NIGHT(m) for m in hits["mjd"]])
    jobs = []
    for name in sorted(set(hits["name"])):
        if os.path.exists(f"{OUT}/stamps/{name.replace(' ', '_')}.npz"):
            continue
        for n in sorted(set(nights[hits["name"] == name])):
            jobs.append((name, int(n), hits[(hits["name"] == name) & (nights == n)], exs))
    print(f"{len(exs)} usable exposures; {len(jobs)} object-nights to build with {nw} workers", flush=True)
    res = {}
    with mp.Pool(nw) as pool:
        for name, night, r in pool.imap_unordered(object_night, jobs):
            print(f"  {name} night {night}: " + (f"{r['n_exp']} exps ({r['bands']}), rescale {r['scale']:.2f}"
                                                  if r else "no usable difference"), flush=True)
            if r:
                res.setdefault(name, {})[night] = r
    for name, d in res.items():
        ns = sorted(d)
        np.savez_compressed(f"{OUT}/stamps/{name.replace(' ', '_')}.npz", mjd=np.array([d[n]["mjd"] for n in ns]),
                            psi=np.stack([d[n]["psi"] for n in ns]), phi=np.stack([d[n]["phi"] for n in ns]),
                            n_exp=np.array([d[n]["n_exp"] for n in ns]), bands=np.array([d[n]["bands"] for n in ns]),
                            pix=PIX)
    print("done")


if __name__ == "__main__":
    main()
