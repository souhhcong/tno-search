"""Confirm a single-night ZTF TNO candidate on independent ZTF nights within +/-45 days.

Given (ra, dec, mjd, v_east, v_north) from the discovery night (e.g. 2024-01-08):
1. Estimates barycentric distance d0 from Earth's reflex velocity at (ra, dec, mjd).
2. Queries IRSA for all OTHER ZTF zr/zg exposures of that sky position within +/-45 days
   (excluding the discovery night itself).
3. Downloads tiny 0.06 deg (~200x200 px) server-side cutouts centered on the predicted
   barycentric-parallax + linear-drift trajectory, aligns them, and runs a 2D (d, v_orb)
   confirmation shift-and-stack on the independent nights.
4. Saves confirmation stamp + SNR diagnostic plot.

Usage:
  .venv/bin/python scripts/ztf_confirm.py \
      --ra 93.17743 --dec 21.76367 --mjd 60317.30 --ve -99.0 --vn 12.5 \
      --out data/ztf_sweep_f563/confirm_th422.png
"""
import argparse
import io
import os
import shutil
import time
import warnings

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import requests
from astropy.coordinates import get_body_barycentric
from astropy.io import fits
from astropy.time import Time
from astropy.wcs import WCS
from scipy import ndimage

warnings.filterwarnings("ignore")

ZP_TARGET = 26.0
SIG2FWHM = 2.354820045


def unit_vec(ra, dec):
    a, d = np.radians(ra), np.radians(dec)
    return np.array([np.cos(d) * np.cos(a), np.cos(d) * np.sin(a), np.sin(d)])


def earth_xyz(mjds):
    return get_body_barycentric("earth", Time(np.atleast_1d(mjds), format="mjd")).xyz.to_value("AU").T


def predict_radec(mjds, mjd0, ra0, dec0, d_au, v_orb_e, v_orb_n):
    """Predict (ra, dec) in deg for a body at (ra0, dec0) at mjd0, distance d_au,
    with transverse barycentric orbital drift (v_orb_e, v_orb_n) in arcsec/day."""
    mjds = np.atleast_1d(mjds)
    u0 = unit_vec(ra0, dec0)
    e = np.array([-np.sin(np.radians(ra0)), np.cos(np.radians(ra0)), 0.0])
    n = np.cross(u0, e)
    E0 = earth_xyz([mjd0])[0]
    r0 = E0 + d_au * u0
    vel = (v_orb_e * e + v_orb_n * n) / 206264.806 * d_au  # AU/day
    E = earth_xyz(mjds)
    r = r0 + np.outer(mjds - mjd0, vel) - E
    r /= np.linalg.norm(r, axis=1)[:, None]
    ra = np.degrees(np.arctan2(r[:, 1], r[:, 0])) % 360.0
    dec = np.degrees(np.arcsin(np.clip(r[:, 2], -1.0, 1.0)))
    return ra, dec


def estimate_distance(ra0, dec0, mjd0, ve_obs, vn_obs):
    """Estimate barycentric distance d0 (AU) from observed reflex velocity."""
    ra_p, dec_p = predict_radec([mjd0 - 0.5, mjd0 + 0.5], mjd0, ra0, dec0, 100.0, 0.0, 0.0)
    ve_100 = (ra_p[1] - ra_p[0]) * np.cos(np.radians(dec0)) * 3600.0
    vn_100 = (dec_p[1] - dec_p[0]) * 3600.0
    # Project observed velocity onto reflex direction
    r_mag = np.hypot(ve_100, vn_100)
    proj = (ve_obs * ve_100 + vn_obs * vn_100) / max(r_mag, 1e-6)
    d_est = 100.0 * r_mag / max(proj, 1.0)
    return float(np.clip(d_est, 15.0, 300.0)), ve_100, vn_100


def cutout_url(row, ra_c, dec_c, size_deg=0.06):
    ff = str(int(row["filefracday"])).zfill(14)
    return (
        f"https://irsa.ipac.caltech.edu/ibe/data/ztf/products/sci/"
        f"{ff[:4]}/{ff[4:8]}/{ff[8:]}/"
        f"ztf_{ff}_{int(row['field']):06d}_{str(row['filtercode']).strip()}_"
        f"c{int(row['ccdid']):02d}_o_q{int(row['qid'])}_scimrefdiffimg.fits.fz"
        f"?center={ra_c:.5f},{dec_c:.5f}&size={size_deg:.3f}deg"
    )


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ra", type=float, required=True)
    ap.add_argument("--dec", type=float, required=True)
    ap.add_argument("--mjd", type=float, required=True)
    ap.add_argument("--ve", type=float, required=True, help="Observed v_east (arcsec/day)")
    ap.add_argument("--vn", type=float, required=True, help="Observed v_north (arcsec/day)")
    ap.add_argument("--window-days", type=float, default=45.0)
    ap.add_argument("--max-exps", type=int, default=40)
    ap.add_argument("--out", type=str, default="data/ztf_sweep_f563/confirm.png")
    ap.add_argument("--linear", action="store_true",
                    help="Short-window mode: extrapolate the measured on-sky velocity linearly (use with --window-days <= ~10) "
                         "and search a fine velocity grid around it, instead of the (distance, orbital drift) model")
    ap.add_argument("--dv-max", type=float, default=3.0, help="--linear: half-width of the velocity grid (arcsec/day)")
    ap.add_argument("--dv-step", type=float, default=0.25, help="--linear: velocity grid step (arcsec/day)")
    ap.add_argument("--track-lookup", action="store_true",
                    help="(orbit mode) find frames night by night at the predicted position instead of within 0.5 deg "
                         "of the discovery position; use a larger --cutout-deg to cover the drift/distance grid")
    ap.add_argument("--per-night", type=int, default=2, help="max exposures kept per night")
    ap.add_argument("--cutout-deg", type=float, default=0.06)
    args = ap.parse_args()

    d0, ve100, vn100 = estimate_distance(args.ra, args.dec, args.mjd, args.ve, args.vn)
    print(f"Estimated distance d0 = {d0:.1f} AU (100 AU reflex = ({ve100:.1f}, {vn100:.1f}) \"/day)", flush=True)

    cosd = np.cos(np.radians(args.dec))

    def linear_radec(mjds, dve=0.0, dvn=0.0):
        dt = np.atleast_1d(mjds) - args.mjd
        return (args.ra + (args.ve + dve) * dt / 3600.0 / cosd, args.dec + (args.vn + dvn) * dt / 3600.0)

    jd0 = args.mjd + 2400000.5
    session = requests.Session()
    base = "https://irsa.ipac.caltech.edu/ibe/search/ztf/products/sci"
    filt = "+AND+infobits=0+AND+filtercode=%27zr%27&ct=csv"
    if args.linear:
        pos_fn = lambda m: linear_radec(m)
    else:
        pos_fn = lambda m: predict_radec(np.atleast_1d(m), args.mjd, args.ra, args.dec, d0, 0.0, 0.0)
    if args.linear or args.track_lookup:
        # Look up frames that contain the predicted position night by night (the object moves ~0.03 deg/day,
        # so over weeks it leaves any fixed search circle around the discovery position).
        parts = []
        for k in np.arange(-np.floor(args.window_days), np.floor(args.window_days) + 1):
            if abs(k) < 0.6:
                continue
            ra_k, dec_k = pos_fn([args.mjd + k])
            q = (f"{base}?POS={ra_k[0]:.5f},{dec_k[0]:.5f}"
                 f"&WHERE=obsjd>{jd0 + k - 0.5:.3f}+AND+obsjd<{jd0 + k + 0.5:.3f}{filt}")
            rk = session.get(q, timeout=60)
            rk.raise_for_status()
            dk = pd.read_csv(io.StringIO(rk.text))
            if len(dk):
                parts.append(dk)
        df = pd.concat(parts, ignore_index=True) if parts else pd.DataFrame(columns=["obsjd", "seeing", "maglimit", "obsdate"])
        df = df.drop_duplicates(subset=["filefracday", "field", "ccdid", "qid"]) if len(df) else df
    else:
        qurl = (f"{base}?POS={args.ra:.5f},{args.dec:.5f}&SIZE=0.5"
                f"&WHERE=obsjd>{jd0 - args.window_days:.2f}+AND+obsjd<{jd0 + args.window_days:.2f}{filt}")
        r = session.get(qurl, timeout=60)
        r.raise_for_status()
        df = pd.read_csv(io.StringIO(r.text))
    # Exclude the discovery night (+/- 0.6 days)
    df = df[np.abs(df["obsjd"] - jd0) > 0.6].copy()
    df = df[(df["seeing"] <= 4.0) & (df["maglimit"] >= 19.5)].sort_values("obsjd").reset_index(drop=True)
    # Keep at most --per-night exposures per night so we sample independent nights broadly
    df["night"] = df["obsdate"].str[:10]
    df = df.groupby("night").head(args.per_night).reset_index(drop=True)
    if len(df) > args.max_exps:
        sel = np.linspace(0, len(df) - 1, args.max_exps).round().astype(int)
        df = df.iloc[sel].reset_index(drop=True)
    print(f"Found {len(df)} independent-night zr exposures across {df['night'].nunique()} nights", flush=True)
    if len(df) < 5:
        print("Too few independent-night exposures for confirmation.")
        return

    mjds = df["obsjd"].values - 2400000.5
    if args.linear:
        pred_ra, pred_dec = linear_radec(mjds)
    else:
        pred_ra, pred_dec = predict_radec(mjds, args.mjd, args.ra, args.dec, d0, 0.0, 0.0)
    tmp_dir = os.path.join(os.path.dirname(os.path.abspath(args.out)), "tmp_confirm")
    os.makedirs(tmp_dir, exist_ok=True)

    frames = []
    for i, row in df.iterrows():
        u = cutout_url(row, pred_ra[i], pred_dec[i], size_deg=args.cutout_deg)
        p = os.path.join(tmp_dir, f"c_{i:03d}.fits.gz")
        ok = False
        for att in range(3):
            try:
                rr = session.get(u, timeout=45)
                if rr.status_code == 200 and len(rr.content) > 5000:
                    with open(p, "wb") as f:
                        f.write(rr.content)
                    ok = True
                    break
            except Exception:
                pass
            time.sleep(3.0 * (att + 1))
        if not ok:
            continue
        try:
            with fits.open(p) as hdul:
                hdu = next(h for h in hdul if h.data is not None)
                hdr, data = hdu.header.copy(), hdu.data.astype(np.float32)
            data *= np.float32(10.0 ** (0.4 * (ZP_TARGET - float(hdr["MAGZP"]))))
            fin = np.isfinite(data)
            if fin.mean() < 0.5:
                continue
            data -= np.float32(np.median(data[fin]))
            sig = float(1.4826 * np.median(np.abs(data[fin])))
            frames.append((mjds[i], data, sig, WCS(hdr), float(row["seeing"])))
        finally:
            if os.path.exists(p):
                os.remove(p)
    shutil.rmtree(tmp_dir, ignore_errors=True)
    print(f"Loaded {len(frames)} independent cutouts", flush=True)
    if len(frames) < 5:
        return

    # 2D search over (inv_d, v_orb_e, v_orb_n) around d0
    inv_d_grid = np.linspace(max(1 / 300.0, 1 / d0 - 0.008), min(1 / 15.0, 1 / d0 + 0.008), 17)
    ve_orb_grid = np.linspace(-12.0, 12.0, 9)
    vn_orb_grid = np.linspace(-12.0, 12.0, 9)

    # Pre-convolve each cutout with its Gaussian PSF
    psfs = []
    for mjd_i, d_i, sig_i, w_i, see_i in frames:
        sp = see_i / SIG2FWHM
        r = max(3, int(np.ceil(3 * sp)))
        yy, xx = np.mgrid[-r : r + 1, -r : r + 1]
        k = np.exp(-0.5 * (xx**2 + yy**2) / (sp**2)).astype(np.float32)
        k /= k.sum()
        m = np.isfinite(d_i).astype(np.float32)
        d0_i = np.where(m > 0, d_i, np.float32(0.0))
        iv = np.float32(1.0 / (sig_i**2))
        pt = ndimage.convolve(d0_i, k, mode="constant", cval=0.0) * iv
        qt = ndimage.convolve(m, k * k, mode="constant", cval=0.0) * iv
        psfs.append((mjd_i, pt, qt, d_i, w_i))

    # Score each trajectory with a trimmed sum (drop the N_TRIM strongest frames) so a single
    # cosmic ray / star residual / passing asteroid cannot fake a confirmation, and only allow
    # orbital drift below the escape speed at the trial distance (bound orbits only).
    N_TRIM = 2
    best = (-1e9, d0, 0.0, 0.0, 0.0, 0.0, 0, 0)
    f_mjds = np.array([x[0] for x in psfs])
    f_nights = np.floor(f_mjds - 0.3)
    trials = []  # (d, a, b, ra_t, dec_t): (distance, orbital drift) or, in --linear mode, (d0, dve, dvn)
    if args.linear:
        dvs = np.arange(-args.dv_max, args.dv_max + 1e-6, args.dv_step)
        for dve in dvs:
            for dvn in dvs:
                trials.append((d0, float(dve), float(dvn)) + linear_radec(f_mjds, dve, dvn))
    else:
        for inv_d in inv_d_grid:
            d_try = 1.0 / inv_d
            v_esc_kms = 42.1 / np.sqrt(d_try)
            v_esc_asd = v_esc_kms * 86400.0 / (d_try * 1.496e8) * 206264.8  # arcsec/day
            for voe in ve_orb_grid:
                for von in vn_orb_grid:
                    if np.hypot(voe, von) <= v_esc_asd:
                        trials.append((d_try, voe, von) + predict_radec(f_mjds, args.mjd, args.ra, args.dec, d_try, voe, von))
    for d_try, voe, von, ra_t, dec_t in trials:
        ps, qs, used = [], [], []
        for k_i, (_, pt, qt, _, w_i) in enumerate(psfs):
            x, y = w_i.world_to_pixel_values(ra_t[k_i], dec_t[k_i])
            ix, iy = int(round(float(x))), int(round(float(y)))
            if 2 <= ix < pt.shape[1] - 2 and 2 <= iy < pt.shape[0] - 2 and qt[iy, ix] > 0:
                ps.append(float(pt[iy, ix]))
                qs.append(float(qt[iy, ix]))
                used.append(k_i)
        if len(ps) < 5 + N_TRIM:
            continue
        ps, qs = np.array(ps), np.array(qs)
        z = ps / np.sqrt(qs)
        keep = np.argsort(z)[: len(z) - N_TRIM]
        snr_trim = ps[keep].sum() / np.sqrt(qs[keep].sum())
        if snr_trim > best[0]:
            snr_all = ps.sum() / np.sqrt(qs.sum())
            n_nights_pos = len(np.unique(f_nights[np.array(used)[z > 1.0]]))
            best = (snr_trim, d_try, voe, von, snr_all, float(z.max()), len(ps), n_nights_pos)

    best_snr, best_d, best_voe, best_von, best_all, best_zmax, best_n, best_nn = best
    where = (f"with velocity offset ({best_voe:+.2f},{best_von:+.2f}) \"/d" if args.linear
             else f"at d={best_d:.1f} AU, v_orb=({best_voe:+.1f},{best_von:+.1f}) \"/d")
    print(
        f"Best independent-night confirmation: trimmed SNR={best_snr:.2f} (untrimmed {best_all:.2f}, "
        f"max single-frame z={best_zmax:.1f}, frames={best_n}, nights with z>1: {best_nn}) {where}",
        flush=True,
    )
    verdict = "CONFIRMED-LIKE" if (best_snr >= 5.0 and best_nn >= 3) else "NOT CONFIRMED"
    print(f"Verdict: {verdict} (needs trimmed SNR >= 5 and >= 3 nights with z > 1; inspect the median stamp)", flush=True)

    # Extract 21x21 stamp at best orbit
    if args.linear:
        ra_t, dec_t = linear_radec(f_mjds, best_voe, best_von)
    else:
        ra_t, dec_t = predict_radec(f_mjds, args.mjd, args.ra, args.dec, best_d, best_voe, best_von)
    r = 10
    stamps = []
    for k_i, (_, _, _, d_i, w_i) in enumerate(psfs):
        x, y = w_i.world_to_pixel_values(ra_t[k_i], dec_t[k_i])
        ix, iy = int(round(float(x))), int(round(float(y)))
        if ix - r >= 0 and ix + r + 1 <= d_i.shape[1] and iy - r >= 0 and iy + r + 1 <= d_i.shape[0]:
            stamps.append(d_i[iy - r : iy + r + 1, ix - r : ix + r + 1])
    if stamps:
        cube = np.stack(stamps, axis=0)
        fig, axs = plt.subplots(1, 2, figsize=(6, 3))
        for ax, (nm, st) in zip(axs, [("Mean (indep nights)", np.nanmean(cube, axis=0)), ("Median (indep nights)", np.nanmedian(cube, axis=0))]):
            fin = st[np.isfinite(st)]
            vmin, vmax = np.percentile(fin, [5, 99.5]) if len(fin) else (-1, 1)
            ax.imshow(st, origin="lower", cmap="gray", vmin=vmin, vmax=vmax)
            ax.axhline(r, color="cyan", lw=0.5, alpha=0.6)
            ax.axvline(r, color="cyan", lw=0.5, alpha=0.6)
            ax.set_title(nm, fontsize=9)
        fig.suptitle(f"Indep-night confirm: trimmed SNR={best_snr:.1f} (raw {best_all:.1f}), d={best_d:.1f} AU, N={len(stamps)}", fontsize=10)
        plt.tight_layout()
        plt.savefig(args.out, dpi=140)
        plt.close()
        print(f"Saved {args.out}", flush=True)


if __name__ == "__main__":
    main()
