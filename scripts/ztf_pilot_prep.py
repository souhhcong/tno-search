"""Stream-download ZTF high-cadence difference images for one quadrant, align via
exact TPV-fitted affine transforms, temporally bin with outlier rejection, inject
synthetic moving TNOs, build a static Milky Way dipole/variable mask, and compute
empirically calibrated matched-filter (psi, phi) maps.

Usage:
  .venv/bin/python scripts/ztf_pilot_prep.py \
      --field 563 --ccd 16 --qid 4 --jd-lo 2460317.5 --jd-hi 2460318.2 \
      --bin-size 15 --n-fakes 20 --out-dir data/ztf_pilot
"""
import argparse
import concurrent.futures as cf
import io
import json
import os
import shutil
import time
import warnings

import numpy as np
import pandas as pd
import requests
from astropy.io import fits
from astropy.wcs import WCS
from scipy import ndimage

warnings.filterwarnings("ignore")

SIG2FWHM = 2.354820045
ZP_TARGET = 26.0

# Benchmark KBO (456826) 2007 TH422 approximate mid-night position on 2024-01-08
# (used only to keep injected fakes >= 100 px away from the benchmark KBO)
BENCH_RA, BENCH_DEC = 93.1756, 21.7637


def diff_url(row, cutout=""):
    ff = str(int(row["filefracday"])).zfill(14)
    yyyy, mmdd, frac = ff[:4], ff[4:8], ff[8:]
    fld = int(row["field"])
    ccd = int(row["ccdid"])
    qid = int(row["qid"])
    filt = str(row["filtercode"]).strip()
    url = (
        f"https://irsa.ipac.caltech.edu/ibe/data/ztf/products/sci/"
        f"{yyyy}/{mmdd}/{frac}/"
        f"ztf_{ff}_{fld:06d}_{filt}_c{ccd:02d}_o_q{qid}_scimrefdiffimg.fits.fz"
    )
    if cutout:
        ra_c, dec_c, sz_c = [x.strip() for x in cutout.split(",")]
        url += f"?center={ra_c},{dec_c}&size={sz_c}deg"
    return url


def read_fits_hdu(path):
    with fits.open(path) as hdul:
        for hdu in hdul:
            if hdu.data is not None:
                return hdu.header.copy(), hdu.data.astype(np.float32)
    raise RuntimeError(f"No image HDU found in {path}")


def download_one(url, dst, session):
    if os.path.exists(dst) and os.path.getsize(dst) > 10000:
        return dst
    part = dst + ".part"
    backoffs = (3.0, 6.0, 12.0, 20.0)
    last_err = None
    for attempt in range(4):
        try:
            r = session.get(url, timeout=60)
            if r.status_code == 200 and len(r.content) > 10000:
                with open(part, "wb") as f:
                    f.write(r.content)
                os.replace(part, dst)
                return dst
            last_err = f"HTTP {r.status_code} ({len(r.content)} B)"
        except Exception as e:
            last_err = str(e)
        time.sleep(backoffs[attempt])
    print(f"  dl failed after 4 attempts ({last_err}): {os.path.basename(dst)}", flush=True)
    return None


def fit_affine_rc(ref_wcs, src_wcs, H, W):
    """Fit 2x3 affine mapping (row_ref, col_ref) -> (row_src, col_src) on a 5x5 grid."""
    m = max(30.0, 0.08 * min(H, W))
    ys = np.linspace(m, H - m, 5)
    xs = np.linspace(m, W - m, 5)
    xx, yy = np.meshgrid(xs, ys)
    x_ref = xx.ravel()
    y_ref = yy.ravel()
    ra, dec = ref_wcs.pixel_to_world_values(x_ref, y_ref)
    x_src, y_src = src_wcs.world_to_pixel_values(ra, dec)
    A = np.column_stack([y_ref, x_ref, np.ones_like(y_ref)])
    cy, _, _, _ = np.linalg.lstsq(A, y_src, rcond=None)
    cx, _, _, _ = np.linalg.lstsq(A, x_src, rcond=None)
    pred_y = A @ cy
    pred_x = A @ cx
    max_resid = float(np.max(np.hypot(pred_x - x_src, pred_y - y_src)))
    matrix = np.array([[cy[0], cy[1]], [cx[0], cx[1]]], dtype=np.float64)
    offset = np.array([cy[2], cx[2]], dtype=np.float64)
    return matrix, offset, max_resid


def wcs_sky_vel_to_pix(wcs, H, W):
    """Return 2x2 Jacobian J such that [vx, vy] (px/day) = J @ [v_east, v_north] (arcsec/day)."""
    cx, cy = W / 2.0, H / 2.0
    ra0, dec0 = wcs.pixel_to_world_values(cx, cy)
    cosd = np.cos(np.radians(dec0))
    step = 10.0  # arcsec
    x_e, y_e = wcs.world_to_pixel_values(ra0 + step / 3600.0 / cosd, dec0)
    x_n, y_n = wcs.world_to_pixel_values(ra0, dec0 + step / 3600.0)
    J = np.array(
        [[(x_e - cx) / step, (x_n - cx) / step], [(y_e - cy) / step, (y_n - cy) / step]],
        dtype=np.float64,
    )
    return J


def add_gaussian_psf(img, x0, y0, flux, sigma_psf):
    """Add a normalized 2D Gaussian PSF centered at (x0, y0) into img in-place."""
    H, W = img.shape
    r = int(np.ceil(4.0 * sigma_psf)) + 1
    ix, iy = int(round(x0)), int(round(y0))
    x1, x2 = max(0, ix - r), min(W, ix + r + 1)
    y1, y2 = max(0, iy - r), min(H, iy + r + 1)
    if x1 >= x2 or y1 >= y2:
        return
    yy, xx = np.mgrid[y1:y2, x1:x2]
    g = np.exp(-0.5 * ((xx - x0) ** 2 + (yy - y0) ** 2) / (sigma_psf**2))
    g /= g.sum()
    patch = img[y1:y2, x1:x2]
    ok = np.isfinite(patch)
    patch[ok] += (flux * g[ok]).astype(np.float32)


def make_gaussian_kernel(sigma_psf):
    r = max(3, int(np.ceil(3.0 * sigma_psf)))
    yy, xx = np.mgrid[-r : r + 1, -r : r + 1]
    k = np.exp(-0.5 * (xx**2 + yy**2) / (sigma_psf**2)).astype(np.float32)
    k /= k.sum()
    return k


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--field", type=int, default=563)
    ap.add_argument("--ccd", type=int, default=16)
    ap.add_argument("--qid", type=int, default=4)
    ap.add_argument("--jd-lo", type=float, default=2460317.5)
    ap.add_argument("--jd-hi", type=float, default=2460318.2)
    ap.add_argument("--bin-size", type=int, default=15)
    ap.add_argument("--min-per-bin", type=int, default=3)
    ap.add_argument("--max-frames", type=int, default=0)
    ap.add_argument("--cutout", type=str, default="")
    ap.add_argument("--n-fakes", type=int, default=20)
    ap.add_argument("--out-dir", type=str, default="data/ztf_pilot")
    ap.add_argument("--workers", type=int, default=1)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--keep-raw", action="store_true")
    ap.add_argument("--exclude-sweep-frames", type=int, default=0,
                    help="drop the N frames a ztf_sweep.py run with --max-frames N used, for an independent re-stack")
    args = ap.parse_args()

    os.makedirs(args.out_dir, exist_ok=True)
    tmp_dir = os.path.join(args.out_dir, "tmp_raw")
    os.makedirs(tmp_dir, exist_ok=True)
    session = requests.Session()
    ext = ".fits.gz" if args.cutout else ".fits.fz"

    # 1. Query IRSA IBE metadata
    qurl = (
        f"https://irsa.ipac.caltech.edu/ibe/search/ztf/products/sci?"
        f"WHERE=field={args.field}+AND+ccdid={args.ccd}+AND+qid={args.qid}"
        f"+AND+obsjd>{args.jd_lo}+AND+obsjd<{args.jd_hi}"
        f"+AND+infobits=0+AND+filtercode=%27zr%27&ct=csv"
    )
    print(f"Querying IRSA IBE for f{args.field} c{args.ccd:02d} q{args.qid} ...", flush=True)
    for attempt in range(5):
        try:
            resp = requests.get(qurl, timeout=180)
            resp.raise_for_status()
            break
        except requests.RequestException as e:
            if attempt == 4:
                raise
            print(f"  metadata query failed ({e}); retrying", flush=True)
            time.sleep(20 * (attempt + 1))
    df = pd.read_csv(io.StringIO(resp.text)).sort_values("obsjd").reset_index(drop=True)
    n_tot = len(df)
    keep = (df["seeing"] <= 4.5) & (df["maglimit"] >= 19.0)
    df = df[keep].reset_index(drop=True)
    print(
        f"Metadata: {n_tot} total exposures -> {len(df)} kept "
        f"(dropped {n_tot - len(df)} with seeing>4.5 or maglimit<19.0), "
        f"span={(df['obsjd'].max() - df['obsjd'].min()) * 24:.2f} hr",
        flush=True,
    )
    df.to_csv(os.path.join(args.out_dir, "meta.csv"), index=False)
    if args.exclude_sweep_frames > 0:
        # Drop the frames ztf_sweep.py used (same filter, same uniform subsample) to get an independent set.
        used = np.unique(np.linspace(0, len(df) - 1, args.exclude_sweep_frames).round().astype(int))
        df = df.drop(index=used).reset_index(drop=True)
        print(f"Excluded the {len(used)} frames used by the sweep -> {len(df)} independent frames", flush=True)
    if args.max_frames > 0 and args.max_frames < len(df):
        sel_idx = np.linspace(0, len(df) - 1, args.max_frames).round().astype(int)
        df = df.iloc[sel_idx].reset_index(drop=True)
        print(f"Uniformly subsampled to {len(df)} frames across {(df['obsjd'].max()-df['obsjd'].min())*24:.2f} hr", flush=True)

    # 2. Pick reference exposure (closest to median obsjd with seeing < 40th pct)
    med_jd = float(df["obsjd"].median())
    see_cut = float(df["seeing"].quantile(0.4))
    cand_ref = df[df["seeing"] <= see_cut]
    ref_idx = int((cand_ref["obsjd"] - med_jd).abs().idxmin())
    ref_row = df.iloc[ref_idx]
    ref_path = os.path.join(tmp_dir, f"ref_diff{ext}")
    if not download_one(diff_url(ref_row, args.cutout), ref_path, session):
        raise RuntimeError("Failed to download reference ZTF difference image")
    ref_hdr, ref_data = read_fits_hdu(ref_path)
    H, W = ref_data.shape
    del ref_data
    ref_wcs = WCS(ref_hdr)
    print(
        f"Reference frame: filefracday={ref_row['filefracday']} "
        f"seeing={ref_row['seeing']:.2f} shape=({H},{W})",
        flush=True,
    )

    # 3. Stream-download & temporally bin
    n_bins = int(np.ceil(len(df) / args.bin_size))
    diff_bins = []
    mjd_bins = []
    sig_bins = []
    fwhm_bins = []
    max_affine_resid = 0.0
    n_dl_fail = 0
    n_dl_ok = 0

    t_start = time.time()
    for b in range(n_bins):
        sub = df.iloc[b * args.bin_size : (b + 1) * args.bin_size]
        if len(sub) < args.min_per_bin:
            continue
        jobs = []
        for _, row in sub.iterrows():
            ff = str(int(row["filefracday"])).zfill(14)
            dst = os.path.join(tmp_dir, f"b{b:02d}_{ff}{ext}")
            jobs.append((diff_url(row, args.cutout), dst))
        if args.workers <= 1:
            paths = [download_one(u, d, session) for u, d in jobs]
        else:
            with cf.ThreadPoolExecutor(max_workers=args.workers) as ex:
                paths = list(ex.map(lambda ud: download_one(ud[0], ud[1], session), jobs))

        warped_list = []
        sig_list = []
        mjd_list = []
        see_list = []
        for (_, row), p in zip(sub.iterrows(), paths):
            if p is None:
                n_dl_fail += 1
                continue
            n_dl_ok += 1
            try:
                hdr, data = read_fits_hdu(p)
                zp = float(hdr["MAGZP"])
                data *= np.float32(10.0 ** (0.4 * (ZP_TARGET - zp)))
                fin = np.isfinite(data)
                if fin.mean() < 0.5:
                    continue
                med = float(np.median(data[fin]))
                data -= np.float32(med)
                sig_i = float(1.4826 * np.median(np.abs(data[fin])))
                if not np.isfinite(sig_i) or sig_i <= 0:
                    continue

                mat, off, resid = fit_affine_rc(ref_wcs, WCS(hdr), H, W)
                if resid > max_affine_resid:
                    max_affine_resid = resid
                d0 = np.where(fin, data, np.float32(0.0))
                m0 = fin.astype(np.float32)
                wd = ndimage.affine_transform(
                    d0, mat, offset=off, output_shape=(H, W), order=1, mode="constant", cval=0.0
                )
                wm = ndimage.affine_transform(
                    m0, mat, offset=off, output_shape=(H, W), order=1, mode="constant", cval=0.0
                )
                wimg = np.where(wm > 0.99, wd / np.maximum(wm, np.float32(1e-6)), np.nan).astype(np.float32)

                warped_list.append(wimg)
                sig_list.append(sig_i)
                mjd_list.append(float(row["obsjd"]) - 2400000.5)
                see_list.append(float(row["seeing"]))
            except Exception as e:
                print(f"  warn: frame {p} failed: {e}", flush=True)
            finally:
                if not args.keep_raw and os.path.exists(p):
                    os.remove(p)

        if len(warped_list) < args.min_per_bin:
            print(f"Bin {b+1}/{n_bins}: skipped (only {len(warped_list)} valid frames)", flush=True)
            continue

        stack = np.stack(warped_list, axis=0)  # (K, H, W)
        sigs = np.array(sig_list, dtype=np.float32)[:, None, None]
        med_img = np.nanmedian(stack, axis=0)
        good = np.isfinite(stack) & (np.abs(stack - med_img) <= 3.5 * sigs)
        n_good = np.sum(good, axis=0)
        w = np.where(good, 1.0 / (sigs**2), np.float32(0.0))
        wsum = np.sum(w, axis=0)
        num = np.sum(np.where(good, stack * w, np.float32(0.0)), axis=0)
        d_bin = np.where(
            (n_good >= args.min_per_bin) & (wsum > 0), num / np.maximum(wsum, np.float32(1e-12)), np.nan
        ).astype(np.float32)
        fin_b = np.isfinite(d_bin)
        b_med = float(np.median(d_bin[fin_b]))
        d_bin -= np.float32(b_med)
        sig_b = float(1.4826 * np.median(np.abs(d_bin[fin_b])))
        diff_bins.append(d_bin)
        mjd_bins.append(float(np.mean(mjd_list)))
        sig_bins.append(sig_b)
        fwhm_bins.append(float(np.median(see_list)))
        if (b + 1) % 2 == 0 or b == 0 or b == n_bins - 1:
            print(
                f"Bin {b+1:2d}/{n_bins}: K={len(warped_list):2d}, sig={sig_b:.2f}, "
                f"fwhm={fwhm_bins[-1]:.2f}, max_resid={max_affine_resid:.3f} px "
                f"({time.time() - t_start:.0f}s)",
                flush=True,
            )

    if not args.keep_raw:
        shutil.rmtree(tmp_dir, ignore_errors=True)

    print(
        f"Download summary: {n_dl_ok} ok, {n_dl_fail} failed ({100*n_dl_fail/max(1,n_dl_ok+n_dl_fail):.1f}% fail), "
        f"max affine residual = {max_affine_resid:.4f} px",
        flush=True,
    )
    if len(diff_bins) < 10:
        raise RuntimeError(f"Too few valid bins built: {len(diff_bins)}")

    diff = np.stack(diff_bins, axis=0)  # (T, H, W)
    mjd = np.array(mjd_bins, dtype=np.float64)
    sigma = np.array(sig_bins, dtype=np.float32)
    fwhm = np.array(fwhm_bins, dtype=np.float32)
    mjd_mid = float(0.5 * (mjd.min() + mjd.max()))
    T = len(mjd)

    # 4. Inject synthetic moving TNOs before static masking & matched filtering
    rng = np.random.default_rng(args.seed)
    J = wcs_sky_vel_to_pix(ref_wcs, H, W)
    bx, by = ref_wcs.world_to_pixel_values(BENCH_RA, BENCH_DEC)
    fakes = []
    mags = np.linspace(20.5, 23.7, args.n_fakes)
    rng.shuffle(mags)
    em = max(60.0, 0.12 * min(H, W))
    bench_excl = min(80.0, 0.12 * min(H, W))
    for k, mag in enumerate(mags):
        while True:
            xm = float(rng.uniform(em, W - em))
            ym = float(rng.uniform(em, H - em))
            if np.hypot(xm - bx, ym - by) > bench_excl:
                break
        ve = float(rng.uniform(-145.0, -18.0))
        vn = float(rng.uniform(-35.0, 35.0))
        vx, vy = (J @ np.array([ve, vn])).tolist()
        flux = float(10.0 ** (0.4 * (ZP_TARGET - mag)))
        ra_m, dec_m = ref_wcs.pixel_to_world_values(xm, ym)
        for t in range(T):
            dt = mjd[t] - mjd_mid
            add_gaussian_psf(diff[t], xm + vx * dt, ym + vy * dt, flux, float(fwhm[t]) / SIG2FWHM)
        fakes.append(
            {
                "id": k,
                "mag": float(mag),
                "flux": flux,
                "x_mid": xm,
                "y_mid": ym,
                "ra_mid": float(ra_m),
                "dec_mid": float(dec_m),
                "v_east": ve,
                "v_north": vn,
                "vx": float(vx),
                "vy": float(vy),
            }
        )
    with open(os.path.join(args.out_dir, "fakes.json"), "w") as f:
        json.dump(fakes, f, indent=2)
    print(f"Injected {len(fakes)} synthetic TNOs (mag 20.5-23.7)", flush=True)

    # 5. Static Milky Way star / dipole / variable-star mask across bins
    z_stack = diff / sigma[:, None, None]
    med_z = np.nanmedian(z_stack, axis=0)
    mad_z = 1.4826 * np.nanmedian(np.abs(z_stack - med_z), axis=0)
    frac_ok = np.mean(np.isfinite(z_stack), axis=0)
    del z_stack

    static_bad = (np.abs(med_z) > 1.5) | (mad_z > 2.0) | (frac_ok < 0.5) | (~np.isfinite(med_z))
    extreme_core = (np.abs(med_z) > 5.0) | (mad_z > 4.0)
    static_bad = ndimage.binary_dilation(static_bad, iterations=1) | ndimage.binary_dilation(
        extreme_core, iterations=3
    )
    masked_pct = 100.0 * float(static_bad.mean())
    print(f"Static Milky Way mask: {masked_pct:.2f}% of pixels masked", flush=True)
    diff[:, static_bad] = np.nan

    # 6. Matched-filter (psi, phi) maps with per-bin empirical noise calibration
    psi = np.zeros((T, H, W), dtype=np.float32)
    phi = np.zeros((T, H, W), dtype=np.float32)
    emp_scales = []
    for t in range(T):
        sig_psf = float(fwhm[t]) / SIG2FWHM
        kern = make_gaussian_kernel(sig_psf)
        kern2 = kern * kern
        m = np.isfinite(diff[t]).astype(np.float32)
        d0 = np.where(m > 0, diff[t], np.float32(0.0))
        inv_var = np.float32(1.0 / (float(sigma[t]) ** 2))
        pt = ndimage.convolve(d0, kern, mode="constant", cval=0.0) * inv_var
        qt = ndimage.convolve(m, kern2, mode="constant", cval=0.0) * inv_var
        cov = ndimage.convolve(m, kern, mode="constant", cval=0.0)
        bad = (cov < 0.7) | (qt <= 0)
        pt[bad] = 0.0
        qt[bad] = 0.0
        ok = ~bad
        snr_pix = pt[ok] / np.sqrt(qt[ok])
        s_emp = float(1.4826 * np.median(np.abs(snr_pix - np.median(snr_pix))))
        if np.isfinite(s_emp) and s_emp > 0:
            pt /= np.float32(s_emp * s_emp)
            qt /= np.float32(s_emp * s_emp)
            emp_scales.append(s_emp)
        psi[t] = pt
        phi[t] = qt

    print(
        f"Matched filter calibrated: T={T}, median empirical noise scale={np.median(emp_scales):.3f}",
        flush=True,
    )
    out_npz = os.path.join(args.out_dir, f"f{args.field}_c{args.ccd:02d}_q{args.qid}_bins.npz")
    np.savez(
        out_npz,
        mjd=mjd,
        mjd_mid=mjd_mid,
        psi=psi,
        phi=phi,
        diff=diff,
        sigma=sigma,
        fwhm=fwhm,
        static_bad=static_bad,
        wcs_header=ref_hdr.tostring(sep="\n"),
    )
    print(f"Saved {out_npz} ({os.path.getsize(out_npz) / 1e9:.2f} GB)", flush=True)


if __name__ == "__main__":
    main()
