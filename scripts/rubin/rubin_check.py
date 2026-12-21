"""Check one Rubin link in DECam images: predict where it should be, fetch only the CCDs holding that region.

    .venv/bin/python -B -m scripts.rubin.rubin_check plan  --link 0          # region and CCDs, headers only
    .venv/bin/python -B -m scripts.rubin.rubin_check fetch --link 0          # download those CCDs (image, mask, weight)
    .venv/bin/python -B -m scripts.rubin.rubin_check search --link 0         # sources in the region, and fakes for the depth
    .venv/bin/python -B -m scripts.rubin.rubin_check template --link 0 --night 2021-08-09   # older stack: which sources are static
    .venv/bin/python -B -m scripts.rubin.rubin_check history --link 0        # older exposures holding the region, any year

`--link` indexes data/rubin/fink_fields/backsearch.json. Output goes to data/rubin/rubin_check/link{N}/. Downloads use
the archive's per-HDU retrieval, so only the CCDs holding the region come down.
"""
from __future__ import annotations

import argparse
import concurrent.futures as cf
import json
import os
from pathlib import Path

import numpy as np

from scripts.common.decam_download import API, fetch, hdr_from_json, post

ROOT = Path(__file__).resolve().parents[2]
BACK = ROOT / "data" / "rubin" / "fink_fields" / "backsearch.json"
OUT = ROOT / "data" / "rubin" / "rubin_check"
PRODUCTS = {"image": "ooi", "dqmask": "ood", "wtmap": "oow"}


def detections(entry):
    from scripts.rubin import fink_fields as ff
    from scripts.rubin.rubin_backsearch import Detection

    rows = {str(x["r:diaSourceId"]): x for x in ff.load(entry["field"])}
    dets, meta = [], []
    for i in entry["link"]["ids"]:
        x = rows[i]
        s = 3600 * max(x["r:raErr"] * np.cos(np.radians(x["r:dec"])), x["r:decErr"])
        dets.append(Detection(x["r:midpointMjdTai"], x["r:ra"], x["r:dec"], float(s), ff.night_of(x)))
        meta.append(dict(id=i, mjd_tai=x["r:midpointMjdTai"], band=x["r:band"], snr=x["r:snr"],
                         mag=31.4 - 2.5 * np.log10(x["r:psfFlux"]), ra=x["r:ra"], dec=x["r:dec"], sigma=s))
    order = np.argsort([d.mjd_tai for d in dets])
    return [dets[i] for i in order], [meta[i] for i in order]


def archive_records(files):
    """md5sums of image, mask and weight for each archive_filename."""
    keys = {Path(f).name.split("_ooi_")[0]: f for f in files}
    out = {k: {} for k in keys}
    for prod, tag in PRODUCTS.items():
        for k in keys:
            date = Path(keys[k]).parts[4]  # /net/archive/pipe/YYYYMMDD/...
            r = post(f"{API}/adv_search/find/?limit=200", {
                "outfields": ["md5sum", "archive_filename", "dateobs_center"],
                "search": [["instrument", "decam"], ["proc_type", "instcal"], ["prod_type", prod],
                           ["caldat", f"{date[:4]}-{date[4:6]}-{date[6:]}", f"{date[:4]}-{date[4:6]}-{date[6:]}"]]})
            for row in r[1:]:
                name = Path(row["archive_filename"]).name
                if name.startswith(k + f"_{tag}_"):
                    out[k][prod] = dict(md5=row["md5sum"], file=row["archive_filename"], dateobs=row["dateobs_center"])
    return out


def headers(md5, path):
    if not path.exists():
        fetch(f"{API}/header/{md5}/?format=json", str(path))
    return json.load(open(path))


def ccds_holding(hdrs, ra, dec, pad=30):
    """HDUs whose pixel area (padded by `pad` pixels) holds any of the points."""
    from astropy.wcs import WCS

    hits = {}
    for i, h in enumerate(hdrs[1:], start=1):
        if "CRVAL1" not in h:
            continue
        w = WCS(hdr_from_json(h))
        x, y = w.all_world2pix(ra, dec, 0)
        inside = (x > -pad) & (x < h["NAXIS1"] + pad) & (y > -pad) & (y < h["NAXIS2"] + pad)
        if inside.any():
            hits[i] = dict(extname=h.get("EXTNAME"), points=int(inside.sum()))
    return hits


def plan(index: int, device: str):
    from astropy.time import Time

    from scripts.rubin.rubin_backsearch import fit
    from scripts.common.rubin_orbit import Observation, regions, sample_directions

    entry = json.load(open(BACK))[index]
    dets, meta = detections(entry)
    model, frame, orbit = fit(dets, device)
    files = [e["file"] for e in entry["result"]["exposures"]]
    recs = archive_records(files)
    out_dir = OUT / f"link{index}"
    (out_dir / "hdr").mkdir(parents=True, exist_ok=True)
    expo = []
    for k, rec in recs.items():
        t = Time(rec["image"]["dateobs"].rstrip("Z"), format="isot", scale="utc").tai.mjd
        ep = Observation.make(frame, "W84", float(t), 0.0, 0.0, 0.1, "decam")
        reg = next(regions(model, orbit, [ep]))
        dirs = next(sample_directions(model, orbit, [ep], np.random.default_rng(20261215), count=2048))
        los = dirs @ model.frame  # sampled unit vectors in equatorial axes
        sra = np.degrees(np.arctan2(los[:, 1], los[:, 0])) % 360
        sdec = np.degrees(np.arcsin(np.clip(los[:, 2], -1, 1)))
        hdrs = headers(rec["image"]["md5"], out_dir / "hdr" / f"{k}.json")
        hits = ccds_holding(hdrs, sra, sdec)
        expo.append(dict(key=k, mjd_tai=float(t), band=hdrs[0].get("BAND"), exptime=hdrs[0].get("EXPTIME"),
                         magzero=hdrs[0].get("MAGZERO"), seeing=hdrs[0].get("FWHM"),
                         region=dict(ra=reg["ra"], dec=reg["dec"], major=reg["major"], minor=reg["minor"], pa=reg["pa"]),
                         samples=dict(ra=sra.tolist(), dec=sdec.tolist()),
                         products={p: rec[p]["md5"] for p in rec}, ccds=hits))
        print(k, hdrs[0].get("BAND"), "region", f"{reg['major']:.0f} x {reg['minor']:.0f} arcsec, pa {reg['pa']:.0f}",
              "| sampled spread", f"{np.ptp(sra) * 3600 * np.cos(np.radians(sdec.mean())):.0f} x {np.ptp(sdec) * 3600:.0f} arcsec",
              "| CCDs", {i: (v["extname"], v["points"]) for i, v in hits.items()}, flush=True)
    json.dump(dict(link=entry["link"], detections=meta, chi2=orbit.residual_chi2, distance_au=1 / orbit.state[4],
                   exposures=expo), open(out_dir / "plan.json", "w"), indent=1, default=float)


def download(index: int):
    p = json.load(open(OUT / f"link{index}" / "plan.json"))
    jobs = []
    for e in p["exposures"]:
        for hdu, c in e["ccds"].items():
            for prod, md5 in e["products"].items():
                jobs.append((f"{API}/retrieve/{md5}/?hdus={hdu}",
                             str(OUT / f"link{index}" / f"{e['key']}_{c['extname']}_{PRODUCTS[prod]}.fits")))
    print(len(jobs), "files", flush=True)
    with cf.ThreadPoolExecutor(6) as ex:
        for path in ex.map(lambda j: fetch(*j), jobs):
            print(os.path.basename(path), f"{os.path.getsize(path) / 1e6:.1f} MB", flush=True)


def load_ccd(index, e):
    """Background-subtracted counts (masked pixels NaN), variance, WCS, zero point, FWHM in pixels."""
    from astropy.io import fits
    from astropy.wcs import WCS

    from scripts.decam_multi_season.maps.sharp_maps import _block_bg

    hdu, c = next(iter(e["ccds"].items()))
    base = OUT / f"link{index}" / f"{e['key']}_{c['extname']}"
    with fits.open(f"{base}_ooi.fits") as f:
        ph, h = f[0].header, f[1].header
        img = f[1].data.astype(np.float64)
    with fits.open(f"{base}_ood.fits") as f:
        bad = f[1].data != 0
    with fits.open(f"{base}_oow.fits") as f:
        wt = f[1].data.astype(np.float64)
    img[bad | (wt <= 0)] = np.nan
    img -= _block_bg(img)
    var = np.where(wt > 0, 1.0 / np.maximum(wt, 1e-30), np.nan)
    return img, var, WCS(h), float(ph["MAGZERO"]), float(h["FWHM"]), h


def snr_map(img, var, fwhm):
    """PSF-matched S/N for a point source (Gaussian kernel), rescaled so source-free pixels have unit spread."""
    from scipy import ndimage

    s = fwhm / 2.3548
    r = int(np.ceil(4 * s))
    yy, xx = np.mgrid[-r:r + 1, -r:r + 1]
    k = np.exp(-(xx**2 + yy**2) / (2 * s * s))
    k /= k.sum()
    good = np.isfinite(img)
    num = ndimage.convolve(np.where(good, img / np.where(good, var, 1), 0), k)
    den = ndimage.convolve(np.where(good, 1 / np.where(good, var, 1), 0), k * k)
    flux = num / np.maximum(den, 1e-30)  # counts, best-fit amplitude for a unit-sum kernel
    snr = num / np.sqrt(np.maximum(den, 1e-30))
    cover = ndimage.convolve(good.astype(float), k) > 0.8
    snr[~cover] = np.nan
    flux[~cover] = np.nan
    med = np.nanmedian(snr)
    spread = 1.4826 * np.nanmedian(np.abs(snr - med))  # sources are rare, so the median is the noise
    return (snr - med) / spread, flux, spread


def peaks(snr, cut):
    from scipy import ndimage

    filled = np.where(np.isfinite(snr), snr, -np.inf)
    m = (filled == ndimage.maximum_filter(filled, size=5)) & (filled >= cut)
    y, x = np.nonzero(m)
    return x, y, snr[y, x]


def hull_mask(shape, x, y, pad_px):
    """Pixels inside the convex hull of the orbit samples, widened by `pad_px`. The samples are a few arcsec
    apart, so the region is the area they fill. A fitted ellipse would overshoot: bound orbits stop sharply
    at the ends of the strip."""
    from scipy import ndimage
    from scipy.spatial import Delaunay

    pts = np.c_[x, y][np.isfinite(x) & np.isfinite(y)]
    x0, y0 = int(max(pts[:, 0].min() - pad_px - 2, 0)), int(max(pts[:, 1].min() - pad_px - 2, 0))
    x1, y1 = int(min(pts[:, 0].max() + pad_px + 3, shape[1])), int(min(pts[:, 1].max() + pad_px + 3, shape[0]))
    m = np.zeros(shape, bool)
    if x1 <= x0 or y1 <= y0:
        return m
    yy, xx = np.mgrid[y0:y1, x0:x1]
    inside = Delaunay(pts).find_simplex(np.c_[xx.ravel(), yy.ravel()]) >= 0
    m[y0:y1, x0:x1] = ndimage.binary_dilation(inside.reshape(xx.shape), iterations=int(np.ceil(pad_px)))
    return m


def search(index: int, fakes: int = 600, cut: float = 4.0):
    """Sources in the region where bound orbits land, their z counterparts, and fakes for the depth."""
    from scripts.common.psf_stamps import extract_star_library, render_star_stamp

    p = json.load(open(OUT / f"link{index}" / "plan.json"))
    data = {}
    for e in p["exposures"]:
        img, var, w, zp, fwhm, h = load_ccd(index, e)
        sx, sy = w.all_world2pix(e["samples"]["ra"], e["samples"]["dec"], 0)
        data[e["band"]] = dict(e=e, img=img, var=var, w=w, zp=zp, fwhm=fwhm, h=h, sx=sx, sy=sy)
    r, z = data["r"], data["z"]
    out = dict(cut=cut, exposures={})
    for b, d in data.items():
        snr, flux, spread = snr_map(d["img"], d["var"], d["fwhm"])
        d.update(snr=snr, flux=flux)
        reg = hull_mask(snr.shape, d["sx"], d["sy"], d["fwhm"])  # the area bound orbits fill
        reg &= np.isfinite(snr)
        d["reg"] = reg
        beams = reg.sum() / (np.pi * (d["fwhm"] / 2.3548) ** 2 * 4)  # independent PSF positions, roughly
        out["exposures"][b] = dict(key=d["e"]["key"], fwhm_arcsec=d["fwhm"] * 0.263, zp=d["zp"], spread=float(spread),
                                   region_pixels=int(reg.sum()), region_arcsec2=float(reg.sum() * 0.263**2),
                                   region_beams=float(beams), samples_on_ccd=int(np.isfinite(d["sx"]).sum()))
    # Point-source 5 sigma depth from the variance, in each band.
    for b, d in data.items():
        s = d["fwhm"] / 2.3548
        sig = np.sqrt(np.nanmedian(d["var"][d["reg"]]) * 4 * np.pi * s * s)
        out["exposures"][b]["depth5"] = float(d["zp"] - 2.5 * np.log10(5 * sig))
    # Sources in the r region, with the z S/N at the matching orbit's z position.
    x, y, s = peaks(r["snr"], cut)
    keep = r["reg"][y, x]
    src = []
    for xi, yi, si in zip(x[keep], y[keep], s[keep]):
        j = int(np.argmin((r["sx"] - xi) ** 2 + (r["sy"] - yi) ** 2))
        ra, dec = r["w"].all_pix2world(xi, yi, 0)
        # The same orbit sample moves from its r to its z position in 2.5 h.
        dra = (z["e"]["samples"]["ra"][j] - r["e"]["samples"]["ra"][j]) * 3600 * np.cos(np.radians(dec))
        ddec = (z["e"]["samples"]["dec"][j] - r["e"]["samples"]["dec"][j]) * 3600
        zx, zy = z["w"].all_world2pix(z["e"]["samples"]["ra"][j] + (ra - r["e"]["samples"]["ra"][j]),
                                      z["e"]["samples"]["dec"][j] + (dec - r["e"]["samples"]["dec"][j]), 0)
        ix, iy = int(round(float(zx))), int(round(float(zy)))
        zwin = z["snr"][max(iy - 2, 0):iy + 3, max(ix - 2, 0):ix + 3]
        zs = float(np.nanmax(zwin)) if zwin.size and np.isfinite(zwin).any() else float("nan")
        rmag = r["zp"] - 2.5 * np.log10(max(r["flux"][yi, xi], 1e-9))
        src.append(dict(x=int(xi), y=int(yi), ra=float(ra), dec=float(dec), snr_r=float(si), mag_r=float(rmag),
                        snr_z=zs, motion_arcsec=float(np.hypot(dra, ddec))))
    src.sort(key=lambda t: -t["snr_r"])
    out["sources_r"] = src
    # Fakes along the region in r, with real star stamps, a few at a time so they never touch.
    rng = np.random.default_rng(20261215)
    lib = extract_star_library(np.nan_to_num(r["img"]), r["fwhm"], 0.45 * float(r["h"].get("SATURATA") or 40000))
    gain = _gain(r["h"])
    ry, rx = np.nonzero(r["reg"])  # fakes anywhere in the region, not only on the samples
    rows = []
    per = 15
    for start in range(0, fakes, per):
        pick = rng.choice(len(rx), size=per, replace=False)
        fx = rx[pick] + rng.uniform(-0.5, 0.5, per)
        fy = ry[pick] + rng.uniform(-0.5, 0.5, per)
        # keep them 30 px apart
        okk = np.ones(per, bool)
        for i in range(per):
            for k in range(i):
                if okk[k] and np.hypot(fx[i] - fx[k], fy[i] - fy[k]) < 30:
                    okk[i] = False
        mags = rng.uniform(21.5, 25.0, per)
        img = np.nan_to_num(r["img"]).copy()
        for i in np.nonzero(okk)[0]:
            render_star_stamp(img, fx[i], fy[i], 10 ** (-0.4 * (mags[i] - r["zp"])), lib, rng=rng, gain_e_per_adu=gain)
        img[~np.isfinite(r["img"])] = np.nan
        snr, _, _ = snr_map(img, r["var"], r["fwhm"])
        for i in np.nonzero(okk)[0]:
            ix, iy = int(round(fx[i])), int(round(fy[i]))
            win = snr[max(iy - 2, 0):iy + 3, max(ix - 2, 0):ix + 3]
            before = r["snr"][max(iy - 2, 0):iy + 3, max(ix - 2, 0):ix + 3]
            rows.append(dict(mag=float(mags[i]), snr=float(np.nanmax(win)) if np.isfinite(win).any() else float("nan"),
                             before=float(np.nanmax(before)) if np.isfinite(before).any() else float("nan")))
    out["fakes"] = rows
    out["star_library"] = lib.summary()
    json.dump(out, open(OUT / f"link{index}" / "search.json", "w"), indent=1, default=float)
    ex = out["exposures"]
    for b in ex:
        print(b, {k: round(v, 3) if isinstance(v, float) else v for k, v in ex[b].items()})
    m = np.array([t["mag"] for t in rows]); sn = np.array([t["snr"] for t in rows]); bf = np.array([t["before"] for t in rows])
    clean = bf < cut  # fakes not dropped on an existing source
    for lo in np.arange(21.5, 25.0, 0.5):
        sel = clean & (m >= lo) & (m < lo + 0.5)
        print(f"fakes r {lo:.1f}-{lo + .5:.1f}: {np.mean(sn[sel] >= cut):.2f} found at S/N>={cut} (n={sel.sum()})")
    print(f"{np.mean(~clean):.3f} of fakes fell on an existing source (lost: it would look static)")
    print(len(src), f"sources at S/N >= {cut} in the r region")
    for t in src[:200]:
        print(f"  r S/N {t['snr_r']:5.1f}  r {t['mag_r']:5.2f}  z S/N {t['snr_z']:5.1f}  at {t['ra']:.5f} {t['dec']:.5f}  (x {t['x']}, y {t['y']})")


def template(index: int, caldat: str, count: int = 16, cut: float = 4.0):
    """Stack `count` older exposures from night `caldat` onto the r CCD's pixels and test each r source for a
    static counterpart. A bound object at this distance is far from its 2025 spot years earlier, so a source
    present in the stack is static."""
    import pandas as pd
    from astropy.io import fits
    from astropy.wcs import WCS
    from scipy import ndimage

    from scripts.decam_multi_season.maps.sharp_maps import _block_bg

    d = OUT / f"link{index}"
    tdir = d / f"template_{caldat}"
    (tdir / "hdr").mkdir(parents=True, exist_ok=True)
    p = json.load(open(d / "plan.json"))
    s = json.load(open(d / "search.json"))
    er = next(e for e in p["exposures"] if e["band"] == "r")
    rimg, rvar, rw, rzp, rfwhm, _ = load_ccd(index, er)
    sx, sy = rw.all_world2pix(er["samples"]["ra"], er["samples"]["dec"], 0)
    x1, x2 = int(sx.min()) - 40, int(sx.max()) + 41
    y1, y2 = max(int(sy.min()) - 40, 0), min(int(sy.max()) + 41, rimg.shape[0])
    yy, xx = np.mgrid[y1:y2, x1:x2]
    ra, dec = rw.all_pix2world(xx, yy, 0)

    # Exposures of that night, evenly spread, with their masks.
    recs = {}
    for prod in ("image", "dqmask"):
        r = post(f"{API}/adv_search/find/?limit=2000", {
            "outfields": ["md5sum", "archive_filename", "dateobs_center", "exposure", "ifilter"],
            "search": [["instrument", "decam"], ["proc_type", "instcal"], ["prod_type", prod], ["caldat", caldat, caldat],
                       ["ra_center", 292.0, 294.4], ["dec_center", -21.6, -19.4]]})
        df = pd.DataFrame(r[1:])
        df["key"] = df.archive_filename.map(lambda f: Path(f).name.split("_oo")[0])
        recs[prod] = df.sort_values("archive_filename").drop_duplicates("key", keep="last").set_index("key")
    keys = sorted(set(recs["image"].index) & set(recs["dqmask"].index))
    keys = [keys[i] for i in np.unique(np.linspace(0, len(keys) - 1, min(count, len(keys))).round().astype(int))]
    stack, wsum, used = np.zeros(xx.shape), np.zeros(xx.shape), []
    frames = []
    for k in keys:
        hdrs = headers(recs["image"].loc[k, "md5sum"], tdir / "hdr" / f"{k}.json")
        hits = ccds_holding(hdrs, np.array(er["samples"]["ra"]), np.array(er["samples"]["dec"]), pad=0)
        if not hits:
            continue
        hdu = max(hits, key=lambda i: hits[i]["points"])
        ext = hits[hdu]["extname"]
        fi, fm = tdir / f"{k}_{ext}_ooi.fits", tdir / f"{k}_{ext}_ood.fits"
        fetch(f"{API}/retrieve/{recs['image'].loc[k, 'md5sum']}/?hdus={hdu}", str(fi))
        fetch(f"{API}/retrieve/{recs['dqmask'].loc[k, 'md5sum']}/?hdus={hdu}", str(fm))
        with fits.open(fi) as f:
            zp, h, img = f[0].header.get("MAGZERO") or f[1].header.get("MAGZERO"), f[1].header, f[1].data.astype(np.float64)
        if zp is None:
            print(k, ext, "no zero point, skipped", flush=True)
            continue
        zp = float(zp)
        with fits.open(fm) as f:
            img[f[1].data != 0] = np.nan
        img -= _block_bg(img)
        tx, ty = WCS(h).all_world2pix(ra, dec, 0)
        good = np.isfinite(img)
        vals = ndimage.map_coordinates(np.where(good, img, 0), [ty, tx], order=1, cval=np.nan)
        ok = ndimage.map_coordinates(good.astype(float), [ty, tx], order=1, cval=0) > 0.99
        vals = np.where(ok, vals * 10 ** (-0.4 * (zp - rzp)), np.nan)  # into r-image counts at the r zero point
        noise = 1.4826 * np.nanmedian(np.abs(vals - np.nanmedian(vals)))
        frames.append(vals)
        w = 1 / noise**2
        stack += np.where(ok, vals * w, 0)
        wsum += np.where(ok, w, 0)
        used.append(dict(key=k, ext=ext, zp=zp, fwhm=float(h.get("FWHM") or np.nan), noise=float(noise)))
        print(k, ext, f"zp {zp:.2f} fwhm {h.get('FWHM')}", flush=True)
    # Weighted mean, after clipping pixels far from the per-pixel median (cosmic rays, satellite trails).
    cube = np.array(frames)
    med = np.nanmedian(cube, axis=0)
    spread = 1.4826 * np.nanmedian(np.abs(cube - med), axis=0)
    wts = np.array([1 / u["noise"] ** 2 for u in used])[:, None, None]
    keep = np.isfinite(cube) & (np.abs(cube - med) < 5 * np.maximum(spread, 1e-9))
    tmpl = np.nansum(np.where(keep, cube * wts, 0), axis=0) / np.maximum(np.sum(np.where(keep, wts, 0), axis=0), 1e-30)
    tmpl[np.sum(keep, axis=0) < max(3, len(used) // 2)] = np.nan
    tfwhm = float(np.nanmedian([u["fwhm"] for u in used]))
    noise = 1.4826 * np.nanmedian(np.abs(tmpl - np.nanmedian(tmpl)))
    tsnr, tflux, tspread = snr_map(tmpl, np.full(tmpl.shape, noise**2), tfwhm)
    sig = np.sqrt(noise**2 * 4 * np.pi * (tfwhm / 2.3548) ** 2) * tspread
    depth5 = rzp - 2.5 * np.log10(5 * sig)
    rows = []
    for t in s["sources_r"]:
        ix, iy = t["x"] - x1, t["y"] - y1
        win = tsnr[max(iy - 2, 0):iy + 3, max(ix - 2, 0):ix + 3]
        ts = float(np.nanmax(win)) if np.isfinite(win).any() else float("nan")
        tm = rzp - 2.5 * np.log10(max(float(np.nanmax(tflux[max(iy - 2, 0):iy + 3, max(ix - 2, 0):ix + 3])), 1e-9)) \
            if np.isfinite(win).any() else float("nan")
        rows.append(dict(t, template_snr=ts, template_mag=tm))
    out = dict(caldat=caldat, used=used, box=[x1, x2, y1, y2], template_fwhm_px=tfwhm, depth5_r_units=float(depth5),
               sources=rows)
    json.dump(out, open(tdir / "template.json", "w"), indent=1, default=float)
    np.save(tdir / "template.npy", tmpl.astype(np.float32))
    print(f"{len(used)} exposures stacked; template 5 sigma depth about {depth5:.2f} (VR scaled to the r zero point)")
    for t in rows:
        if t["mag_r"] > 22.6:
            print(f"  r {t['mag_r']:5.2f} S/N {t['snr_r']:4.1f}  ->  template S/N {t['template_snr']:6.1f} ({t['template_mag']:.2f})"
                  f"  at {t['ra']:.5f} {t['dec']:.5f}")


def history(index: int, device: str):
    """Every public DECam exposure, any year, whose field holds part of the region where bound orbits put the
    object at that time. Records only. Writes history.json, one row per night and band."""
    import pandas as pd
    from astropy.time import Time

    from scripts.rubin.rubin_backsearch import FOV, fit, separation
    from scripts.common.rubin_orbit import Observation, sample_directions

    entry = json.load(open(BACK))[index]
    dets, _ = detections(entry)
    model, frame, orbit = fit(dets, device)
    p = json.load(open(OUT / f"link{index}" / "plan.json"))
    ra0, dec0 = p["exposures"][0]["region"]["ra"], p["exposures"][0]["region"]["dec"]
    r = post(f"{API}/adv_search/find/?limit=20000", {
        "outfields": ["md5sum", "archive_filename", "ifilter", "exposure", "dateobs_center", "caldat", "ra_center",
                      "dec_center", "seeing", "depth", "release_date", "proposal"],
        "search": [["instrument", "decam"], ["proc_type", "instcal"], ["prod_type", "image"],
                   ["ra_center", ra0 - 2.0, ra0 + 2.0], ["dec_center", dec0 - 1.9, dec0 + 1.9], ["exposure", 30, 2000]]})
    df = pd.DataFrame(r[1:])
    df["key"] = df.archive_filename.map(lambda f: Path(f).name.split("_ooi_")[0])
    df = df.sort_values("archive_filename").drop_duplicates("key", keep="last")
    df["band"] = df.ifilter.fillna("?").astype(str).str.split().str[0]
    df["mjd"] = Time(list(df.dateobs_center.str.rstrip("Z")), format="isot", scale="utc").tai.mjd
    df = df[df.mjd < min(d.mjd_tai for d in dets) - 1].sort_values("mjd").reset_index(drop=True)
    epochs = [Observation.make(frame, "W84", float(t), 0.0, 0.0, 0.1, "decam") for t in df.mjd]
    cover, centre, length = [], [], []
    for (_, e), dirs in zip(df.iterrows(), sample_directions(model, orbit, epochs, np.random.default_rng(20261215), count=512),
                            strict=True):
        los = dirs @ model.frame
        sra = np.degrees(np.arctan2(los[:, 1], los[:, 0])) % 360
        sdec = np.degrees(np.arcsin(np.clip(los[:, 2], -1, 1)))
        cover.append(float(np.mean(separation(sra, sdec, e.ra_center, e.dec_center) < FOV)))
        centre.append((float(np.median(sra)), float(np.median(sdec))))
        length.append(float(np.ptp((sra - np.median(sra)) * np.cos(np.radians(sdec.mean()))) * 3600))
    df["cover"], df["length_arcsec"] = cover, length
    df["pred_ra"], df["pred_dec"] = [c[0] for c in centre], [c[1] for c in centre]
    df = df[df.cover > 0.05]
    df["public"] = pd.to_datetime(df.release_date.str[:10]) <= pd.Timestamp("2026-12-15")
    df.to_csv(OUT / f"link{index}" / "history_exposures.csv", index=False)
    g = df.groupby(["caldat", "band"]).agg(n=("key", "size"), seconds=("exposure", "sum"), cover=("cover", "max"),
                                          depth=("depth", "median"), seeing=("seeing", "median"),
                                          length=("length_arcsec", "median"), public=("public", "all"),
                                          proposal=("proposal", "first")).reset_index()
    g = g.sort_values("caldat", ascending=False)
    g.to_json(OUT / f"link{index}" / "history.json", orient="records", indent=1)
    print(g.to_string(index=False))


def _gain(h):
    ga, gb = h.get("GAINA"), h.get("GAINB")
    return 0.5 * (float(ga) + float(gb)) if ga and gb else 4.0


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("step", choices=("plan", "fetch", "search", "template", "history"))
    ap.add_argument("--link", type=int, default=0)
    ap.add_argument("--device", default="cpu")
    ap.add_argument("--night", default="2021-08-09", help="caldat of the older night to stack (template step)")
    ap.add_argument("--count", type=int, default=16)
    a = ap.parse_args()
    if a.step == "plan":
        plan(a.link, a.device)
    elif a.step == "fetch":
        download(a.link)
    elif a.step == "search":
        search(a.link)
    elif a.step == "template":
        template(a.link, a.night, a.count)
    else:
        history(a.link, a.device)


if __name__ == "__main__":
    main()
