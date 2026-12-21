"""Search one older DECam night for a Rubin link: stack the night along the motion its orbits predict, then
reject what is static with exposures from other nights.

    .venv/bin/python -B -m scripts.rubin.rubin_epoch --link 0 --night 2021-08-09 --tmpl 2021-08-08,2021-08-10,2021-08-11

Needs rubin_check plan and history for the link (data/rubin/rubin_check/link{N}/). Steps:
1. Bound orbits drawn from the link's fit give, for each exposure, where the object would be. Within one
   night they agree on the motion to a few hundredths of an arcsec, so one shift fits the whole region.
2. `--count` exposures with the best seeing (half from each half of the night) are resampled onto one grid
   that moves with the object. A clipped, weighted mean gives the night stack.
3. Exposures from the `--tmpl` nights, when the object is several arcsec away, are stacked without motion as
   the static template.
4. Peaks at S/N >= `--cut` inside the region where the orbits land are candidates unless the template shows
   a source there. Survivors get a motion test: between the first and second half of the night a static
   source shifts in the moving grid, and the object does not.
5. Moving fakes with real star shapes, put into the same frames, give the depth and the share of the region
   lost under static sources.
Only the CCDs holding the region are downloaded.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd

from scripts.common.decam_download import API, fetch, post
from scripts.rubin.rubin_check import BACK, OUT, ccds_holding, detections, headers, hull_mask, peaks

PIX = 0.263  # arcsec per pixel of the common grid
MAX_TEMPLATE_FWHM = 6.0  # px; worse template frames blur the static sky


def orbit_samples(index: int, mjds: np.ndarray, count: int = 2048):
    """Sampled sky positions (deg), shape (epochs, count), of bound orbits from the link's fit."""
    from scripts.rubin.rubin_backsearch import fit
    from scripts.common.rubin_orbit import Observation, sample_directions

    dets, _ = detections(json.load(open(BACK))[index])
    model, frame, orbit = fit(dets, "cpu")
    eps = [Observation.make(frame, "W84", float(t), 0.0, 0.0, 0.1, "decam") for t in mjds]
    ra, dec = [], []
    for dirs in sample_directions(model, orbit, eps, np.random.default_rng(20261215), count=count):
        los = dirs @ model.frame
        ra.append(np.degrees(np.arctan2(los[:, 1], los[:, 0])) % 360)
        dec.append(np.degrees(np.arcsin(np.clip(los[:, 2], -1, 1))))
    return np.array(ra), np.array(dec)


def archive(caldat: str, ra: float, dec: float, cache: Path):
    """Image and mask md5sums of every exposure on night `caldat` near (ra, dec), by exposure key.
    Kept in `cache`, and retried, so a rerun does not depend on the archive answering."""
    import time

    path = cache / f"records_{caldat}.json"
    if path.exists():
        return json.load(open(path))
    out = {}
    for prod in ("image", "dqmask"):
        for attempt in range(5):
            try:
                r = post(f"{API}/adv_search/find/?limit=5000", {
                    "outfields": ["md5sum", "archive_filename"],
                    "search": [["instrument", "decam"], ["proc_type", "instcal"], ["prod_type", prod],
                               ["caldat", caldat, caldat], ["ra_center", ra - 1.5, ra + 1.5],
                               ["dec_center", dec - 1.5, dec + 1.5]]})
                break
            except OSError as ex:  # URLError and SSL errors
                print("archive retry", caldat, prod, ex, flush=True)
                time.sleep(15 * (attempt + 1))
        else:
            raise RuntimeError(f"archive did not answer for {caldat}")
        df = pd.DataFrame(r[1:])
        df["key"] = df.archive_filename.map(lambda f: Path(f).name.split("_oo")[0])
        out[prod] = df.sort_values("archive_filename").drop_duplicates("key", keep="last").set_index("key").md5sum.to_dict()
    json.dump(out, open(path, "w"))
    return out


def grid_for(ra, dec, margin=60):
    """A north-up TAN grid at PIX arcsec covering the points."""
    from astropy.wcs import WCS

    w = WCS(naxis=2)
    w.wcs.ctype = ["RA---TAN", "DEC--TAN"]
    w.wcs.crval = [float(np.median(ra)), float(np.median(dec))]
    w.wcs.cdelt = [-PIX / 3600, PIX / 3600]
    w.wcs.crpix = [1, 1]
    x, y = w.all_world2pix(ra, dec, 0)
    nx, ny = int(np.ptp(x)) + 2 * margin, int(np.ptp(y)) + 2 * margin
    w.wcs.crpix = [1 + margin - x.min(), 1 + margin - y.min()]
    return w, (ny, nx)


def resample(files, grid, shape, shift_deg, rzp, step=16):
    """One exposure's CCDs on the grid, sampled at sky + shift (deg in RA, Dec), in counts at zero point rzp.
    The sky-to-pixel map is computed every `step` pixels and interpolated: it is smooth over a CCD."""
    from astropy.io import fits
    from astropy.wcs import WCS
    from scipy import ndimage

    from scripts.decam_multi_season.maps.sharp_maps import _block_bg

    ny, nx = shape
    cy, cx = np.mgrid[0:ny + step:step, 0:nx + step:step]
    cra, cdec = grid.all_pix2world(cx, cy, 0)
    cra, cdec = cra + shift_deg[0], cdec + shift_deg[1]
    out = np.full(shape, np.nan, np.float32)
    fwhm = []
    for fi, fm in files:
        with fits.open(fi) as f:
            zp, h, img = f[0].header.get("MAGZERO"), f[1].header, f[1].data.astype(np.float32)
        if zp is None:
            continue
        with fits.open(fm) as f:
            img[f[1].data != 0] = np.nan
        img -= _block_bg(img).astype(np.float32)
        img *= np.float32(10 ** (-0.4 * (float(zp) - rzp)))
        px, py = WCS(h).all_world2pix(cra, cdec, 0)
        fy, fx = np.mgrid[0:ny, 0:nx] / step
        X = ndimage.map_coordinates(px, [fy, fx], order=1)
        Y = ndimage.map_coordinates(py, [fy, fx], order=1)
        inside = (X >= 0) & (X <= img.shape[1] - 1) & (Y >= 0) & (Y <= img.shape[0] - 1)
        good = np.isfinite(img)
        vals = ndimage.map_coordinates(np.where(good, img, 0), [Y, X], order=1, cval=0)
        ok = inside & (ndimage.map_coordinates(good.astype(np.float32), [Y, X], order=1, cval=0) > 0.99)
        out[ok] = vals[ok]
        fwhm.append(float(h.get("FWHM") or np.nan))
    noise = 1.4826 * np.nanmedian(np.abs(out - np.nanmedian(out)))
    return out, float(noise), float(np.nanmedian(fwhm))


def combine(cube, noises, seeing_slack=0.2):
    """Clipped weighted mean. A pixel is dropped from a frame if it is 5 noise (plus 20% of the median, for
    seeing changes on stars) from the per-pixel median: cosmic rays, trails, edges."""
    med = np.nanmedian(cube, axis=0)
    n = np.asarray(noises, np.float32)[:, None, None]
    keep = np.isfinite(cube) & (np.abs(cube - med) < 5 * np.sqrt(n * n + (seeing_slack * med) ** 2))
    w = np.where(keep, 1 / (n * n), 0).astype(np.float32)
    wsum = w.sum(axis=0)
    stack = np.where(wsum > 0, (np.where(keep, cube, 0) * w).sum(axis=0) / np.maximum(wsum, 1e-30), np.nan)
    stack[keep.sum(axis=0) < max(3, len(noises) // 2)] = np.nan
    return stack.astype(np.float32), np.where(wsum > 0, 1 / np.maximum(wsum, 1e-30), np.nan).astype(np.float32)


def kernel(fwhm):
    s = fwhm / 2.3548
    r = int(np.ceil(4 * s))
    yy, xx = np.mgrid[-r:r + 1, -r:r + 1]
    k = np.exp(-(xx**2 + yy**2) / (2 * s * s))
    return k / k.sum()


def snr_raw(img, var, fwhm):
    """PSF-matched S/N and flux (unit-sum Gaussian), not yet rescaled."""
    from scipy import ndimage

    k = kernel(fwhm)
    good = np.isfinite(img) & np.isfinite(var)
    iv = np.where(good, 1 / np.where(good, var, 1), 0)
    num = ndimage.convolve(np.where(good, img, 0) * iv, k)
    den = ndimage.convolve(iv, k * k)
    cover = ndimage.convolve(good.astype(np.float32), k) > 0.8
    snr = np.where(cover, num / np.sqrt(np.maximum(den, 1e-30)), np.nan)
    flux = np.where(cover, num / np.maximum(den, 1e-30), np.nan)
    return snr, flux


def window_max(a, x, y, h=2):
    win = a[max(y - h, 0):y + h + 1, max(x - h, 0):x + h + 1]
    return float(np.nanmax(win)) if win.size and np.isfinite(win).any() else float("nan")


def centroid(img, x, y, r=4):
    a = np.nan_to_num(img[y - r:y + r + 1, x - r:x + r + 1].astype(float))
    a = np.clip(a - np.median(a), 0, None)
    yy, xx = np.mgrid[-r:r + 1, -r:r + 1]
    f = a.sum()
    return (float((a * xx).sum() / f), float((a * yy).sum() / f)) if f > 0 else (np.nan, np.nan)


def run(index: int, caldat: str, tmpl_nights: list[str], count: int, cut: float, fakes: int):
    from scripts.common.psf_stamps import extract_star_library, render_star_stamp

    d = OUT / f"link{index}"
    raw = d / f"decam_{caldat[:7]}"
    (raw / "hdr").mkdir(parents=True, exist_ok=True)
    rzp = float(next(e for e in json.load(open(d / "plan.json"))["exposures"] if e["band"] == "r")["magzero"])
    H = pd.read_csv(d / "history_exposures.csv")
    night = H[(H.caldat == caldat)].sort_values("mjd").reset_index(drop=True)
    tmpl = H[H.caldat.isin(tmpl_nights) & H.band.isin(night.band.unique())].sort_values("mjd").reset_index(drop=True)
    allx = pd.concat([night.assign(role="night"), tmpl.assign(role="tmpl")], ignore_index=True)
    tmid = float(np.median(night.mjd))
    sra, sdec = orbit_samples(index, np.r_[allx.mjd.values, tmid])
    mra, mdec = sra[-1], sdec[-1]  # where the orbits are at mid-night
    grid, shape = grid_for(mra, mdec)
    gx, gy = grid.all_world2pix(mra, mdec, 0)
    region = hull_mask(shape, gx, gy, 4)
    # Shift of the orbits' mean position from mid-night, per exposure (deg). The template frames are not shifted.
    cosd = np.cos(np.radians(np.median(mdec)))
    dra = (np.median(sra[:-1], axis=1) - np.median(mra) + 180) % 360 - 180
    ddec = np.median(sdec[:-1], axis=1) - np.median(mdec)
    spread = [float(np.std((sra[i] - mra) * cosd * 3600 - dra[i] * cosd * 3600)) for i in range(len(allx))]
    print(f"{len(night)} night exposures, {len(tmpl)} template exposures; grid {shape}; region "
          f"{region.sum() * PIX**2:.0f} arcsec2; motion spread across orbits <= {max(spread[:len(night)]):.3f} arcsec", flush=True)

    # CCDs and seeing from headers; then pick the night exposures.
    md5 = {c: archive(c, float(np.median(mra)), float(np.median(mdec)), raw) for c in [caldat, *tmpl_nights]}
    rows = []
    for i, e in allx.iterrows():
        k = Path(e.archive_filename).name.split("_ooi_")[0]
        m = md5[e.caldat]
        if k not in m["image"] or k not in m["dqmask"]:
            continue
        hd = headers(m["image"][k], raw / "hdr" / f"{k}.json")
        hits = ccds_holding(hd, mra + dra[i] * (e.role == "night"), mdec + ddec[i] * (e.role == "night"), pad=0)
        if not hits:
            continue
        seeing = np.nanmedian([float(hd[j].get("FWHM") or np.nan) for j in hits])
        rows.append(dict(i=i, key=k, role=e.role, mjd=e.mjd, hits=hits, seeing=seeing, img=m["image"][k], dq=m["dqmask"][k]))
    sel = pd.DataFrame(rows)
    nt = sel[sel.role == "night"]
    half = nt.mjd < tmid
    pick = pd.concat([nt[half].nsmallest(count // 2, "seeing"), nt[~half].nsmallest(count - count // 2, "seeing")])
    use = pd.concat([pick, sel[sel.role == "tmpl"]]).sort_values("mjd")
    jobs = []
    for _, u in use.iterrows():
        for hdu, c in u.hits.items():
            for md, tag in ((u.img, "ooi"), (u.dq, "ood")):
                jobs.append((f"{API}/retrieve/{md}/?hdus={hdu}", raw / f"{u.key}_{c['extname']}_{tag}.fits"))
    print(f"using {len(pick)} night exposures (seeing {pick.seeing.min():.2f}-{pick.seeing.max():.2f} px) and "
          f"{(use.role == 'tmpl').sum()} template exposures: {len(jobs)} files", flush=True)
    import concurrent.futures as cf
    with cf.ThreadPoolExecutor(6) as ex:
        list(ex.map(lambda j: fetch(j[0], str(j[1])), jobs))

    frames, noises, fw, times, tf, tn, tfw = [], [], [], [], [], [], []
    for _, u in use.iterrows():
        files = [(raw / f"{u.key}_{c['extname']}_ooi.fits", raw / f"{u.key}_{c['extname']}_ood.fits") for c in u.hits.values()]
        if u.role == "night":
            a, n, f = resample(files, grid, shape, (dra[u.i], ddec[u.i]), rzp)
            if np.isfinite(n) and np.isfinite(f):  # no zero point or nothing on the grid: skip
                frames.append(a), noises.append(n), fw.append(f), times.append(u.mjd)
        else:
            a, n, f = resample(files, grid, shape, (0.0, 0.0), rzp)
            if np.isfinite(n) and np.isfinite(f) and f <= MAX_TEMPLATE_FWHM:
                tf.append(a), tn.append(n), tfw.append(f)
    print(f"resampled: {len(frames)} night frames, {len(tf)} template frames", flush=True)
    cube = np.array(frames)
    stack, var = combine(cube, noises)
    tstack, tvar = combine(np.array(tf), tn)
    fwhm, tfwhm = float(np.median(fw)), float(np.median(tfw))
    snr, flux = snr_raw(stack, var, fwhm)
    med, scale = np.nanmedian(snr), 1.4826 * np.nanmedian(np.abs(snr - np.nanmedian(snr)))
    snr = (snr - med) / scale
    tsnr, tflux = snr_raw(tstack, tvar, tfwhm)
    tmed, tscale = np.nanmedian(tsnr), 1.4826 * np.nanmedian(np.abs(tsnr - np.nanmedian(tsnr)))
    tsnr = (tsnr - tmed) / tscale

    def depth(v, f, sc):
        return float(rzp - 2.5 * np.log10(5 * np.sqrt(np.nanmedian(v[region]) * 4 * np.pi * (f / 2.3548) ** 2) * sc))

    # Noise check: negative peaks in the region.
    nx_, ny_, _ = peaks(-np.where(region, snr, np.nan), cut)
    x, y, s = peaks(np.where(region, snr, np.nan), cut)
    early = np.array(times) < tmid
    h1, _ = combine(cube[early], np.array(noises)[early])
    h2, _ = combine(cube[~early], np.array(noises)[~early])
    # A static source sits at sky - shift in the moving grid, so between the halves it moves by the change of shift.
    gxa, gya = grid.all_world2pix(np.median(mra) + np.r_[np.mean(dra[pick.i[pick.mjd < tmid]]), np.mean(dra[pick.i[pick.mjd >= tmid]])],
                                  np.median(mdec) + np.r_[np.mean(ddec[pick.i[pick.mjd < tmid]]), np.mean(ddec[pick.i[pick.mjd >= tmid]])], 0)
    static_shift = (-(gxa[1] - gxa[0]), -(gya[1] - gya[0]))
    cands = []
    for xi, yi, si in zip(x, y, s):
        t = window_max(tsnr, xi, yi)
        c1, c2 = centroid(h1, xi, yi), centroid(h2, xi, yi)
        ra, dec = grid.all_pix2world(xi, yi, 0)
        cands.append(dict(x=int(xi), y=int(yi), ra=float(ra), dec=float(dec), snr=float(si),
                          mag=float(rzp - 2.5 * np.log10(max(float(flux[yi, xi]), 1e-9))), template_snr=t,
                          static=bool(t >= 3), shift_px=[c2[0] - c1[0], c2[1] - c1[1]]))
    cands.sort(key=lambda c: -c["snr"])
    survivors = [c for c in cands if not c["static"]]
    # Fakes: real star stamps from each frame, at fixed grid positions (so moving with the orbits), stacked in windows.
    rng = np.random.default_rng(20261216)
    libs = [extract_star_library(np.nan_to_num(f), w_, 40000.0) for f, w_ in zip(frames, fw)]
    ry, rx = np.nonzero(region & np.isfinite(snr))
    fk = []
    hw = 20
    for _ in range(fakes):
        j = rng.integers(len(rx))
        X, Y = int(rx[j]), int(ry[j])
        if X < hw or Y < hw or X >= shape[1] - hw or Y >= shape[0] - hw:
            continue
        mag = float(rng.uniform(22.5, 25.5))
        fx, fy = hw + rng.uniform(-0.5, 0.5), hw + rng.uniform(-0.5, 0.5)
        win = cube[:, Y - hw:Y + hw + 1, X - hw:X + hw + 1].copy()
        for k in range(len(win)):
            stamp = np.nan_to_num(win[k]).copy()
            render_star_stamp(stamp, fx, fy, 10 ** (-0.4 * (mag - rzp)), libs[k], rng=rng, gain_e_per_adu=4.0)
            win[k] = np.where(np.isfinite(win[k]), stamp, np.nan)
        ws, wv = combine(win, noises)
        sn, _ = snr_raw(ws, wv, fwhm)
        sn = (sn - med) / scale
        fk.append(dict(mag=mag, snr=window_max(sn, hw, hw), before=window_max(snr, X, Y), template_snr=window_max(tsnr, X, Y)))
    fk = pd.DataFrame(fk)
    found = (fk.snr >= cut) & (fk.template_snr < 3)
    out = dict(caldat=caldat, templates=tmpl_nights, night_exposures=len(frames), template_exposures=len(tf),
               fwhm_px=fwhm, template_fwhm_px=tfwhm, depth5=depth(var, fwhm, scale), template_depth5=depth(tvar, tfwhm, tscale),
               region_arcsec2=float(region.sum() * PIX**2), noise_peaks=int(len(nx_)), static_shift_px=list(map(float, static_shift)),
               candidates=cands, survivors=survivors, fakes=fk.to_dict("records"), cut=cut)
    json.dump(out, open(d / f"epoch_{caldat}.json", "w"), indent=1, default=float)
    np.save(d / f"epoch_{caldat}_stack.npy", stack)
    np.save(d / f"epoch_{caldat}_template.npy", tstack)
    print(f"stack 5 sigma {out['depth5']:.2f}, template {out['template_depth5']:.2f} (r zero point); fwhm {fwhm:.2f} px; "
          f"{len(cands)} peaks at S/N >= {cut} in the region, {len(survivors)} not in the template; "
          f"{len(nx_)} negative peaks; a static source shifts {static_shift[0]:+.2f}, {static_shift[1]:+.2f} px between halves")
    for lo in np.arange(22.5, 25.5, 0.25):
        s_ = (fk.mag >= lo) & (fk.mag < lo + 0.25)
        print(f"fakes {lo:.2f}-{lo + .25:.2f}: {found[s_].mean():.2f} found and not on a static source "
              f"({(fk.snr[s_] >= cut).mean():.2f} found at all, n={s_.sum()})")
    for c in survivors[:30]:
        print(f"  S/N {c['snr']:5.1f} mag {c['mag']:5.2f} template S/N {c['template_snr']:5.1f} "
              f"half shift {c['shift_px'][0]:+.2f},{c['shift_px'][1]:+.2f} at {c['ra']:.5f} {c['dec']:.5f}")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--link", type=int, default=0)
    ap.add_argument("--night", required=True, help="caldat to search")
    ap.add_argument("--tmpl", required=True, help="comma-separated caldats for the static template")
    ap.add_argument("--count", type=int, default=40)
    ap.add_argument("--cut", type=float, default=5.0)
    ap.add_argument("--fakes", type=int, default=600)
    a = ap.parse_args()
    run(a.link, a.night, a.tmpl.split(","), a.count, a.cut, a.fakes)


if __name__ == "__main__":
    main()
