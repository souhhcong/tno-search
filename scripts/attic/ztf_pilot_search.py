"""Run linear shift-and-stack search + prograde null test + vetting + Horizons/MPC/SkyBoT
cross-match + visual stamp diagnostics on a prepared ZTF high-cadence quadrant cube.

Usage:
  .venv/bin/python scripts/ztf_pilot_search.py --npz data/ztf_pilot/f563_c16_q4_bins.npz
"""
import argparse
import ctypes
import json
import os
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
# JPL Horizons exact ephemeris for (456826) 2007 TH422 at Palomar (I41) on 2024-01-08
TH422_JD = np.array([2460317.65, 2460317.85, 2460318.00])
TH422_RA = np.array([93.18153, 93.17559, 93.17117])
TH422_DEC = np.array([21.76289, 21.76370, 21.76428])
TH422_VE = -4.12 * 24.0  # arcsec/day
TH422_VN = +0.61 * 24.0  # arcsec/day


def load_c_lib(path):
    lib = ctypes.CDLL(path)
    f32p = ctypes.POINTER(ctypes.c_float)
    i32p = ctypes.POINTER(ctypes.c_int32)
    lib.shift_stack_tiles.argtypes = [
        ctypes.c_int, ctypes.c_int, ctypes.c_int,
        f32p, f32p, f32p,
        ctypes.c_int, f32p, f32p,
        ctypes.c_float, ctypes.c_int,
        f32p, i32p, f32p,
    ]
    lib.shift_stack_tiles.restype = None
    return lib


def wcs_sky_vel_to_pix(wcs, H, W):
    cx, cy = W / 2.0, H / 2.0
    ra0, dec0 = wcs.pixel_to_world_values(cx, cy)
    cosd = np.cos(np.radians(dec0))
    step = 10.0
    x_e, y_e = wcs.world_to_pixel_values(ra0 + step / 3600.0 / cosd, dec0)
    x_n, y_n = wcs.world_to_pixel_values(ra0, dec0 + step / 3600.0)
    return np.array(
        [[(x_e - cx) / step, (x_n - cx) / step], [(y_e - cy) / step, (y_n - cy) / step]],
        dtype=np.float64,
    )


def run_stack(lib, psi, phi, dt, vx, vy, min_phi, n_threads=10):
    T, H, W = psi.shape
    Nv = len(vx)
    best_snr = np.empty((H, W), dtype=np.float32)
    best_vidx = np.empty((H, W), dtype=np.int32)
    best_flux = np.empty((H, W), dtype=np.float32)
    t0 = time.time()
    lib.shift_stack_tiles(
        T, H, W,
        psi.ctypes.data_as(ctypes.POINTER(ctypes.c_float)),
        phi.ctypes.data_as(ctypes.POINTER(ctypes.c_float)),
        dt.ctypes.data_as(ctypes.POINTER(ctypes.c_float)),
        Nv,
        vx.ctypes.data_as(ctypes.POINTER(ctypes.c_float)),
        vy.ctypes.data_as(ctypes.POINTER(ctypes.c_float)),
        ctypes.c_float(min_phi),
        int(n_threads),
        best_snr.ctypes.data_as(ctypes.POINTER(ctypes.c_float)),
        best_vidx.ctypes.data_as(ctypes.POINTER(ctypes.c_int32)),
        best_flux.ctypes.data_as(ctypes.POINTER(ctypes.c_float)),
    )
    return best_snr, best_vidx, best_flux, time.time() - t0


def bilinear_sample_series(cube, x0, y0, vx, vy, dt):
    """Bilinear sample cube[t, y0 + vy*dt[t], x0 + vx*dt[t]] for all t."""
    T, H, W = cube.shape
    xs = x0 + vx * dt
    ys = y0 + vy * dt
    ix = np.floor(xs).astype(np.int32)
    iy = np.floor(ys).astype(np.int32)
    ok = (ix >= 0) & (ix < W - 1) & (iy >= 0) & (iy < H - 1)
    out = np.zeros(T, dtype=np.float32)
    if not np.any(ok):
        return out
    t_idx = np.nonzero(ok)[0]
    fx = (xs[ok] - ix[ok]).astype(np.float32)
    fy = (ys[ok] - iy[ok]).astype(np.float32)
    ix0, iy0 = ix[ok], iy[ok]
    v00 = cube[t_idx, iy0, ix0]
    v10 = cube[t_idx, iy0, ix0 + 1]
    v01 = cube[t_idx, iy0 + 1, ix0]
    v11 = cube[t_idx, iy0 + 1, ix0 + 1]
    out[ok] = (
        (1 - fx) * (1 - fy) * v00
        + fx * (1 - fy) * v10
        + (1 - fx) * fy * v01
        + fx * fy * v11
    )
    return out


def vet_candidate(psi, phi, dt, x0, y0, ve0, vn0, J, refine=True, static_snr=None):
    T = len(dt)
    best_ve, best_vn = ve0, vn0
    sgn = -1.0 if ve0 < 0 else 1.0
    if refine:
        # Fine sub-grid: +/- 5 "/day in 1.0 "/day steps around (ve0, vn0), clamped to |ve| >= 15
        ves = [v for v in (ve0 + np.arange(-5.0, 5.1, 1.0)) if v * sgn >= 15.0]
        vns = vn0 + np.arange(-5.0, 5.1, 1.0)
        best_s = -1e9
        for ve in ves:
            for vn in vns:
                vx, vy = J @ np.array([ve, vn])
                ps = bilinear_sample_series(psi, x0, y0, vx, vy, dt)
                qs = bilinear_sample_series(phi, x0, y0, vx, vy, dt)
                qsum = float(np.sum(qs))
                if qsum > 0:
                    s = float(np.sum(ps)) / np.sqrt(qsum)
                    if s > best_s:
                        best_s = s
                        best_ve, best_vn = float(ve), float(vn)
        # Second-pass 0.5 "/day polish
        for ve in [v for v in (best_ve + np.arange(-1.0, 1.1, 0.5)) if v * sgn >= 15.0]:
            for vn in best_vn + np.arange(-1.0, 1.1, 0.5):
                vx, vy = J @ np.array([ve, vn])
                ps = bilinear_sample_series(psi, x0, y0, vx, vy, dt)
                qs = bilinear_sample_series(phi, x0, y0, vx, vy, dt)
                qsum = float(np.sum(qs))
                if qsum > 0:
                    s = float(np.sum(ps)) / np.sqrt(qsum)
                    if s > best_s:
                        best_s = s
                        best_ve, best_vn = float(ve), float(vn)

    vx, vy = J @ np.array([best_ve, best_vn])
    ps = bilinear_sample_series(psi, x0, y0, vx, vy, dt)
    qs = bilinear_sample_series(phi, x0, y0, vx, vy, dt)
    valid = qs > 0
    n_valid = int(np.sum(valid))
    if n_valid < max(6, int(0.5 * T)):
        return None

    qsum = float(np.sum(qs[valid]))
    psum = float(np.sum(ps[valid]))
    snr_ref = psum / np.sqrt(qsum)
    flux = psum / qsum

    # Trimmed SNR: drop 2 highest and 2 lowest per-bin z_t
    z = ps[valid] / np.sqrt(qs[valid])
    order = np.argsort(z)
    keep = order[2:-2] if len(order) > 6 else order
    p_v, q_v = ps[valid][keep], qs[valid][keep]
    snr_trim = float(np.sum(p_v) / np.sqrt(np.sum(q_v)))

    # Split-half and even/odd consistency
    mid = T // 2
    def sub_snr(mask):
        m = valid & mask
        qs_m = float(np.sum(qs[m]))
        return float(np.sum(ps[m]) / np.sqrt(qs_m)) if qs_m > 0 else 0.0

    idx = np.arange(T)
    snr_h1 = sub_snr(idx < mid)
    snr_h2 = sub_snr(idx >= mid)
    snr_even = sub_snr((idx % 2) == 0)
    snr_odd = sub_snr((idx % 2) == 1)

    snr_v0 = 0.0
    if static_snr is not None:
        iy = int(np.clip(round(y0), 0, static_snr.shape[0] - 1))
        ix = int(np.clip(round(x0), 0, static_snr.shape[1] - 1))
        snr_v0 = float(static_snr[iy, ix])

    passed = (
        (snr_h1 >= 3.0)
        and (snr_h2 >= 3.0)
        and (snr_even >= 3.0)
        and (snr_odd >= 3.0)
        and (snr_ref > 0)
        and (snr_trim / snr_ref >= 0.75)
        and (n_valid >= 0.5 * T)
        and (abs(best_ve) >= 15.0)
        and (snr_ref > max(snr_v0, 0.0) + 2.5)
    )
    mag = ZP_TARGET - 2.5 * np.log10(max(flux, 1e-9))
    return {
        "x": float(x0),
        "y": float(y0),
        "v_east": float(best_ve),
        "v_north": float(best_vn),
        "vx": float(vx),
        "vy": float(vy),
        "snr_ref": float(snr_ref),
        "snr_trim": float(snr_trim),
        "snr_v0": float(snr_v0),
        "snr_h1": float(snr_h1),
        "snr_h2": float(snr_h2),
        "snr_even": float(snr_even),
        "snr_odd": float(snr_odd),
        "flux": float(flux),
        "mag": float(mag),
        "n_valid": n_valid,
        "passed": bool(passed),
    }


def extract_and_vet(best_snr, best_vidx, ve_grid, vn_grid, psi, phi, dt, J, wcs, static_snr=None, snr_cut=6.5, max_peaks=500):
    H, W = best_snr.shape
    loc_max = (best_snr == ndimage.maximum_filter(best_snr, size=11)) & (best_snr >= snr_cut)
    loc_max[:15, :] = False
    loc_max[-15:, :] = False
    loc_max[:, :15] = False
    loc_max[:, -15:] = False
    ys, xs = np.nonzero(loc_max)
    order = np.argsort(best_snr[ys, xs])[::-1][:max_peaks]
    rows = []
    for k in order:
        y0, x0 = int(ys[k]), int(xs[k])
        vi = int(best_vidx[y0, x0])
        if vi < 0:
            continue
        res = vet_candidate(psi, phi, dt, x0, y0, float(ve_grid[vi]), float(vn_grid[vi]), J, refine=True, static_snr=static_snr)
        if res is None:
            continue
        ra, dec = wcs.pixel_to_world_values(x0, y0)
        res["ra"] = float(ra)
        res["dec"] = float(dec)
        res["snr_raw"] = float(best_snr[y0, x0])
        rows.append(res)
    return pd.DataFrame(rows)


def extract_stamps(diff, x0, y0, vx, vy, dt, r=10):
    """Extract shifted 21x21 mean, median, half-1, half-2 stamps."""
    T, H, W = diff.shape
    s = 2 * r + 1
    cube = np.full((T, s, s), np.nan, dtype=np.float32)
    for t in range(T):
        xc = int(round(x0 + vx * dt[t]))
        yc = int(round(y0 + vy * dt[t]))
        if xc - r >= 0 and xc + r + 1 <= W and yc - r >= 0 and yc + r + 1 <= H:
            cube[t] = diff[t, yc - r : yc + r + 1, xc - r : xc + r + 1]
    mid = T // 2
    return (
        np.nanmean(cube, axis=0),
        np.nanmedian(cube, axis=0),
        np.nanmean(cube[:mid], axis=0),
        np.nanmean(cube[mid:], axis=0),
    )


def sep_arcsec(ra1, dec1, ra2, dec2):
    return np.hypot((ra1 - ra2) * np.cos(np.radians(dec2)), dec1 - dec2) * 3600.0


def query_skybot(ra, dec, jd):
    try:
        url = (
            f"https://ssp.imcce.fr/webservices/skybot/api/conesearch.php?"
            f"-ep={jd:.6f}&-ra={ra:.6f}&-dec={dec:.6f}&-sr=0.05&-mime=text"
        )
        r = requests.get(url, timeout=15)
        best = None
        for line in r.text.splitlines():
            if line.startswith("#") or not line.strip():
                continue
            p = [x.strip() for x in line.split("|")]
            if len(p) >= 12:
                d_as = float(p[7])
                if best is None or d_as < best[0]:
                    best = (d_as, f"{p[1]} ({p[4]}, Mv={p[5]}, d={d_as:.1f}\")")
        return best[1] if best else "none"
    except Exception as e:
        return f"err:{e}"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--npz", type=str, default="data/ztf_pilot/f563_c16_q4_bins.npz")
    ap.add_argument("--fakes", type=str, default="data/ztf_pilot/fakes.json")
    ap.add_argument("--lib", type=str, default="scripts/libztfstack.so")
    ap.add_argument("--threads", type=int, default=10)
    ap.add_argument("--out-dir", type=str, default="data/ztf_pilot")
    args = ap.parse_args()

    z = np.load(args.npz)
    mjd = z["mjd"].astype(np.float64)
    mjd_mid = float(z["mjd_mid"])
    dt = (mjd - mjd_mid).astype(np.float32)
    psi = np.ascontiguousarray(z["psi"], dtype=np.float32)
    phi = np.ascontiguousarray(z["phi"], dtype=np.float32)
    diff = z["diff"].astype(np.float32)
    static_bad = z["static_bad"].astype(bool)
    wcs = WCS(fits.Header.fromstring(str(z["wcs_header"]), sep="\n"))
    T, H, W = psi.shape
    J = wcs_sky_vel_to_pix(wcs, H, W)
    print(f"Loaded {args.npz}: T={T}, H={H}, W={W}, span={(mjd.max()-mjd.min())*24:.2f} hr", flush=True)
    print(f"WCS Jacobian (px/arcsec): J=\n{J}", flush=True)

    # PSF-scale temporal-median static halo mask (kills diffuse Milky Way star wings without masking movers)
    z_psf = np.where(phi > 0, psi / np.sqrt(np.maximum(phi, 1e-12)), np.nan)
    med_z_psf = np.nanmedian(z_psf, axis=0)
    psf_static_bad = (np.abs(med_z_psf) > 1.00) | (~np.isfinite(med_z_psf))
    psi = psi.copy()
    phi = phi.copy()
    psi[:, psf_static_bad] = 0.0
    phi[:, psf_static_bad] = 0.0
    psi = np.ascontiguousarray(psi, dtype=np.float32)
    phi = np.ascontiguousarray(phi, dtype=np.float32)
    tot_mask = static_bad | psf_static_bad
    print(
        f"PSF-scale static mask: +{100*(psf_static_bad & ~static_bad).mean():.2f}% "
        f"(total {100*tot_mask.mean():.2f}% masked)",
        flush=True,
    )

    tot_phi = np.sum(phi, axis=0)
    med_phi = float(np.median(tot_phi[~tot_mask]))
    min_phi = 0.5 * med_phi
    static_snr = np.sum(psi, axis=0) / np.sqrt(np.maximum(tot_phi, 1e-12))
    print(f"Median total phi={med_phi:.4e} -> min_phi={min_phi:.4e}", flush=True)

    # Velocity grids (4.0 "/day step -> <0.72 px half-span mismatch; |v_east| >= 16 "/day covers d ~ 18-210 AU)
    ve_sci = np.arange(-170.0, -15.9, 4.0)
    ve_null = np.arange(16.0, 170.1, 4.0)
    vn_arr = np.arange(-45.0, 45.1, 4.0)

    def make_grid(ve_1d, vn_1d):
        VE, VN = np.meshgrid(ve_1d, vn_1d, indexing="ij")
        ve_f = VE.ravel().astype(np.float64)
        vn_f = VN.ravel().astype(np.float64)
        pix_v = (J @ np.vstack([ve_f, vn_f])).astype(np.float32)
        return ve_f, vn_f, np.ascontiguousarray(pix_v[0]), np.ascontiguousarray(pix_v[1])

    ve_s, vn_s, vx_s, vy_s = make_grid(ve_sci, vn_arr)
    ve_n, vn_n, vx_n, vy_n = make_grid(ve_null, vn_arr)
    print(f"Velocity grids: science={len(ve_s)}, null={len(ve_n)}", flush=True)

    lib = load_c_lib(args.lib)
    snr_s, vidx_s, flux_s, t_s = run_stack(lib, psi, phi, dt, vx_s, vy_s, min_phi, args.threads)
    print(f"Science stack done in {t_s:.1f}s (max raw SNR={np.max(snr_s):.2f})", flush=True)
    snr_n, vidx_n, flux_n, t_n = run_stack(lib, psi, phi, dt, vx_n, vy_n, min_phi, args.threads)
    print(f"Null    stack done in {t_n:.1f}s (max raw SNR={np.max(snr_n):.2f})", flush=True)

    df_sci = extract_and_vet(snr_s, vidx_s, ve_s, vn_s, psi, phi, dt, J, wcs, static_snr=static_snr, snr_cut=6.5)
    df_null = extract_and_vet(snr_n, vidx_n, ve_n, vn_n, psi, phi, dt, J, wcs, static_snr=static_snr, snr_cut=6.5)

    vet_null = df_null[df_null["passed"]] if len(df_null) else pd.DataFrame()
    vet_sci = df_sci[df_sci["passed"]] if len(df_sci) else pd.DataFrame()
    max_null = float(vet_null["snr_trim"].max()) if len(vet_null) else 0.0
    thresh = max(7.5, max_null + 0.5)
    print(
        f"Peaks (>=6.5): sci={len(df_sci)} ({len(vet_sci)} vetted), "
        f"null={len(df_null)} ({len(vet_null)} vetted, max snr_trim={max_null:.2f}) -> THRESH={thresh:.2f}",
        flush=True,
    )

    # Benchmark KBO (456826) 2007 TH422 exact Horizons position at mjd_mid
    jd_mid = mjd_mid + 2400000.5
    th_ra = float(np.interp(jd_mid, TH422_JD, TH422_RA))
    th_dec = float(np.interp(jd_mid, TH422_JD, TH422_DEC))
    th_x, th_y = wcs.world_to_pixel_values(th_ra, th_dec)
    forced_th = vet_candidate(psi, phi, dt, float(th_x), float(th_y), TH422_VE, TH422_VN, J, refine=True, static_snr=static_snr)
    print(
        f"\n--- Benchmark KBO (456826) 2007 TH422 (V=22.43) at ({th_ra:.5f}, {th_dec:.5f}) px=({th_x:.1f},{th_y:.1f}) ---",
        flush=True,
    )
    if forced_th:
        print(
            f"Forced photometry: snr_ref={forced_th['snr_ref']:.2f}, snr_trim={forced_th['snr_trim']:.2f}, "
            f"h1={forced_th['snr_h1']:.2f}, h2={forced_th['snr_h2']:.2f}, mag={forced_th['mag']:.2f}, "
            f"v=({forced_th['v_east']:.1f}, {forced_th['v_north']:.1f}) \"/day, passed={forced_th['passed']}",
            flush=True,
        )

    # Match fakes & TH422 among vetted science detections above THRESH
    surv = vet_sci[vet_sci["snr_trim"] >= thresh].copy().reset_index(drop=True) if len(vet_sci) else pd.DataFrame()
    fakes = json.load(open(args.fakes))
    is_fake = np.zeros(len(surv), dtype=bool)
    fake_rec = []
    for f in fakes:
        hit = False
        if len(surv):
            d_as = sep_arcsec(surv["ra"].values, surv["dec"].values, f["ra_mid"], f["dec_mid"])
            dv = np.hypot(surv["v_east"].values - f["v_east"], surv["v_north"].values - f["v_north"])
            m = (d_as < 5.0) & (dv < 8.0)
            is_fake |= m
            hit = bool(np.any(m))
        fake_rec.append((f["mag"], hit))

    print(f"\n--- Fake recovery ({sum(h for _, h in fake_rec)}/{len(fakes)} above THRESH={thresh:.2f}) ---", flush=True)
    bins = np.arange(20.5, 24.0, 0.5)
    f_mags = np.array([m for m, _ in fake_rec])
    f_hits = np.array([h for _, h in fake_rec], dtype=float)
    fracs = []
    for lo, hi in zip(bins[:-1], bins[1:]):
        sel = (f_mags >= lo) & (f_mags < hi)
        fr = float(f_hits[sel].mean()) if np.any(sel) else np.nan
        fracs.append(fr)
        print(f"  mag [{lo:.1f}, {hi:.1f}): {int(f_hits[sel].sum())}/{int(sel.sum())} ({100*fr if np.isfinite(fr) else 0:.0f}%)", flush=True)

    plt.figure(figsize=(5.5, 3.5))
    plt.step(bins[:-1], fracs, where="post", lw=2)
    plt.xlabel("Injected r magnitude (ZP=26)")
    plt.ylabel("Recovered fraction")
    plt.ylim(-0.05, 1.05)
    plt.title(f"ZTF f563 c16 q4 Fake Recovery (THRESH={thresh:.2f})")
    plt.grid(alpha=0.3)
    plt.tight_layout()
    plt.savefig(os.path.join(args.out_dir, "fake_recovery.png"), dpi=140)
    plt.close()

    # Non-fake survivors
    cands = surv[~is_fake].sort_values("snr_trim", ascending=False).reset_index(drop=True) if len(surv) else pd.DataFrame()
    print(f"\n--- Non-fake vetted survivors above THRESH={thresh:.2f}: {len(cands)} ---", flush=True)
    th_blind = False
    skybot_matches = []
    for i, row in cands.iterrows():
        d_th = float(sep_arcsec(row["ra"], row["dec"], th_ra, th_dec))
        if d_th < 5.0:
            th_blind = True
            match_str = f"2007 TH422 (d={d_th:.2f}\", dv=({row['v_east']-TH422_VE:+.1f},{row['v_north']-TH422_VN:+.1f}) \"/day)"
        else:
            match_str = query_skybot(row["ra"], row["dec"], jd_mid)
        skybot_matches.append(match_str)
        print(
            f"  #{i+1:2d}: RA={row['ra']:.5f} Dec={row['dec']:+.5f} "
            f"v=({row['v_east']:+6.1f},{row['v_north']:+5.1f}) \"/d "
            f"snr_trim={row['snr_trim']:.2f} (h1={row['snr_h1']:.1f},h2={row['snr_h2']:.1f}) "
            f"r={row['mag']:.2f} | {match_str}",
            flush=True,
        )
    print(f"2007 TH422 blindly recovered above THRESH: {th_blind}", flush=True)

    if len(cands):
        cands["match"] = skybot_matches
        cands.to_csv(os.path.join(args.out_dir, "candidates.csv"), index=False)

    # Diagnostic stamp mosaic: TH422 forced + top non-fake candidates
    stamp_items = []
    if forced_th:
        stamp_items.append(("2007 TH422 (forced)", forced_th["x"], forced_th["y"], forced_th["vx"], forced_th["vy"], forced_th["snr_trim"], forced_th["mag"]))
    for i, row in cands.head(8).iterrows():
        stamp_items.append((f"Cand #{i+1} ({row['match'][:18]})", row["x"], row["y"], row["vx"], row["vy"], row["snr_trim"], row["mag"]))

    if stamp_items:
        nrows = len(stamp_items)
        fig, axs = plt.subplots(nrows, 4, figsize=(10, 2.4 * nrows), squeeze=False)
        titles = ["Mean", "Median", "Half-1", "Half-2"]
        for r_i, (label, x0, y0, vx, vy, snr_t, mag) in enumerate(stamp_items):
            stamps = extract_stamps(diff, x0, y0, vx, vy, dt, r=10)
            for c_i, st in enumerate(stamps):
                ax = axs[r_i, c_i]
                fin = st[np.isfinite(st)]
                vmin, vmax = (np.percentile(fin, [5, 99.5]) if len(fin) else (-1, 1))
                ax.imshow(st, origin="lower", cmap="gray", vmin=vmin, vmax=vmax)
                ax.axhline(10, color="cyan", lw=0.4, alpha=0.5)
                ax.axvline(10, color="cyan", lw=0.4, alpha=0.5)
                ax.set_xticks([])
                ax.set_yticks([])
                if r_i == 0:
                    ax.set_title(titles[c_i], fontsize=10)
                if c_i == 0:
                    ax.set_ylabel(f"{label}\nSNR={snr_t:.1f} r={mag:.2f}", fontsize=8)
        plt.tight_layout()
        out_png = os.path.join(args.out_dir, "candidate_stamps.png")
        plt.savefig(out_png, dpi=140)
        plt.close()
        print(f"Saved {out_png}", flush=True)


if __name__ == "__main__":
    main()
