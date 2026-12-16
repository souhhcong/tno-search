"""Production multi-quadrant ZTF high-cadence Galactic-plane TNO sweeper.

Self-contained, resumable, low-RAM (<3 GB peak on full 3080x3072 quadrants).
Auto-compiles scripts/ztf_shift_stack.c if scripts/libztfstack.so is missing.

Usage:
  python -u scripts/ztf_sweep.py \
      --field 563 --jd-lo 2460317.5 --jd-hi 2460318.2 \
      --quadrants 16:4,16:2,16:1,16:3,15:1,15:3,15:4,12:1,12:3,14:3 \
      --max-frames 120 --bin-size 5 --min-per-bin 3 --out-dir data/ztf_sweep_f563
"""
import argparse
import ctypes
import gc
import io
import json
import os
import platform
import shutil
import subprocess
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

SIG2FWHM = 2.354820045
ZP_TARGET = 26.0


def ensure_c_lib(c_src, lib_path):
    if os.path.exists(lib_path):
        return lib_path
    os.makedirs(os.path.dirname(os.path.abspath(lib_path)), exist_ok=True)
    is_linux = platform.system().lower() == "linux"
    cc = "gcc" if is_linux else "clang"
    cmd = [cc, "-O3", "-ffast-math", "-shared", "-fPIC", "-pthread", "-o", lib_path, c_src]
    if is_linux:
        cmd.append("-lm")
    print("Compiling C engine:", " ".join(cmd), flush=True)
    subprocess.run(cmd, check=True)
    return lib_path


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


def diff_url(row):
    ff = str(int(row["filefracday"])).zfill(14)
    yyyy, mmdd, frac = ff[:4], ff[4:8], ff[8:]
    fld = int(row["field"])
    ccd = int(row["ccdid"])
    qid = int(row["qid"])
    filt = str(row["filtercode"]).strip()
    return (
        f"https://irsa.ipac.caltech.edu/ibe/data/ztf/products/sci/"
        f"{yyyy}/{mmdd}/{frac}/"
        f"ztf_{ff}_{fld:06d}_{filt}_c{ccd:02d}_o_q{qid}_scimrefdiffimg.fits.fz"
    )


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
    m = max(30.0, 0.08 * min(H, W))
    ys = np.linspace(m, H - m, 5)
    xs = np.linspace(m, W - m, 5)
    xx, yy = np.meshgrid(xs, ys)
    x_ref, y_ref = xx.ravel(), yy.ravel()
    ra, dec = ref_wcs.pixel_to_world_values(x_ref, y_ref)
    x_src, y_src = src_wcs.world_to_pixel_values(ra, dec)
    A = np.column_stack([y_ref, x_ref, np.ones_like(y_ref)])
    cy, _, _, _ = np.linalg.lstsq(A, y_src, rcond=None)
    cx, _, _, _ = np.linalg.lstsq(A, x_src, rcond=None)
    max_resid = float(np.max(np.hypot(A @ cx - x_src, A @ cy - y_src)))
    matrix = np.array([[cy[0], cy[1]], [cx[0], cx[1]]], dtype=np.float64)
    offset = np.array([cy[2], cx[2]], dtype=np.float64)
    return matrix, offset, max_resid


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


def make_gaussian_kernel(sigma_psf):
    r = max(3, int(np.ceil(3.0 * sigma_psf)))
    yy, xx = np.mgrid[-r : r + 1, -r : r + 1]
    k = np.exp(-0.5 * (xx**2 + yy**2) / (sigma_psf**2)).astype(np.float32)
    k /= k.sum()
    return k


def run_stack(lib, psi, phi, dt, vx, vy, min_phi, n_threads):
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


# Precomputed 21x21 stamp radial masks for PSF / dipole / halo vetting
_YY, _XX = np.mgrid[0:21, 0:21]
_RR = np.hypot(_XX - 10.0, _YY - 10.0)
_CORE2 = _RR <= 2.0
_CORE15 = _RR <= 1.5
_INNER4 = _RR <= 4.0
_INNER7 = _RR <= 7.0
_ANN = (_RR >= 5.0) & (_RR <= 9.0)


def vet_candidate(psi, phi, diff, dt, x0, y0, ve0, vn0, J, static_snr):
    T = len(dt)
    best_ve, best_vn = ve0, vn0
    sgn = -1.0 if ve0 < 0 else 1.0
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

    z = ps[valid] / np.sqrt(qs[valid])
    order = np.argsort(z)
    k_trim = 1 if len(order) <= 20 else 2
    keep = order[k_trim:-k_trim] if len(order) > 2 * k_trim + 2 else order
    snr_trim = float(np.sum(ps[valid][keep]) / np.sqrt(np.sum(qs[valid][keep])))

    mid = T // 2
    idx = np.arange(T)

    def sub_snr(mask):
        m = valid & mask
        qs_m = float(np.sum(qs[m]))
        return float(np.sum(ps[m]) / np.sqrt(qs_m)) if qs_m > 0 else 0.0

    snr_h1 = sub_snr(idx < mid)
    snr_h2 = sub_snr(idx >= mid)
    snr_even = sub_snr((idx % 2) == 0)
    snr_odd = sub_snr((idx % 2) == 1)
    H_s, W_s = static_snr.shape
    iy = int(np.clip(round(y0), 0, H_s - 1))
    ix = int(np.clip(round(x0), 0, W_s - 1))
    snr_v0 = float(static_snr[iy, ix])

    # Trajectory-averaged static SNR check (kills diffraction spikes & broad halos)
    xs_t = np.clip(np.round(x0 + vx * dt).astype(np.int32), 0, W_s - 1)
    ys_t = np.clip(np.round(y0 + vy * dt).astype(np.int32), 0, H_s - 1)
    traj_static_med = float(np.median(static_snr[ys_t, xs_t]))

    # Shifted 21x21 stamp PSF / dipole / centeredness check
    stamp_ok = False
    if diff is not None:
        st_mean, st_med, _, _ = extract_stamps(diff, x0, y0, vx, vy, dt, r=10)
        if np.isfinite(st_mean[_CORE2]).mean() >= 0.5 and np.isfinite(st_mean[_ANN]).mean() >= 0.5:
            bg_mean = float(np.nanmedian(st_mean[_ANN]))
            bg_med = float(np.nanmedian(st_med[_ANN]))
            sig_ann = float(1.4826 * np.nanmedian(np.abs(st_mean[_ANN] - bg_mean)))
            peak_core = float(np.nanmax(st_mean[_CORE2]) - bg_mean)
            core_mean = float(np.nanmean(st_mean[_CORE15]) - bg_mean)
            core_med = float(np.nanmean(st_med[_CORE15]) - bg_med)
            min_inner = float(np.nanmin(st_mean[_INNER4]) - bg_mean)
            max_outer = float(np.nanmax(st_mean[_INNER7]) - bg_mean)
            stamp_ok = (
                (peak_core > 0.0)
                and (core_mean > 0.0)
                and (min_inner > -0.75 * peak_core)
                and (peak_core >= 0.85 * max_outer)
                and (core_med >= 0.35 * core_mean)
                and (core_mean / max(sig_ann, 1e-6) >= 2.0)
            )
    else:
        stamp_ok = True

    passed = (
        (snr_h1 >= 3.0)
        and (snr_h2 >= 3.0)
        and (snr_even >= 3.0)
        and (snr_odd >= 3.0)
        and (snr_ref > 0)
        and (snr_trim / snr_ref >= 0.75)
        and (n_valid >= 0.5 * T)
        and (abs(best_ve) >= 15.0)
        and (snr_ref > max(snr_v0, 0.0) + 3.0)
        and (snr_ref > max(traj_static_med, 0.0) + 3.0)
        and stamp_ok
    )
    mag = ZP_TARGET - 2.5 * np.log10(max(flux, 1e-9))
    return {
        "x": float(x0), "y": float(y0),
        "v_east": float(best_ve), "v_north": float(best_vn),
        "vx": float(vx), "vy": float(vy),
        "snr_ref": float(snr_ref), "snr_trim": float(snr_trim),
        "snr_v0": float(snr_v0), "traj_static_med": float(traj_static_med),
        "stamp_ok": bool(stamp_ok),
        "snr_h1": float(snr_h1), "snr_h2": float(snr_h2),
        "snr_even": float(snr_even), "snr_odd": float(snr_odd),
        "flux": float(flux), "mag": float(mag), "n_valid": n_valid, "passed": bool(passed),
    }


def extract_and_vet(best_snr, best_vidx, ve_grid, vn_grid, psi, phi, diff, dt, J, wcs, static_snr, snr_cut=6.5, max_peaks=2500):
    loc_max = (best_snr == ndimage.maximum_filter(best_snr, size=11)) & (best_snr >= snr_cut)
    loc_max[:15, :] = False
    loc_max[-15:, :] = False
    loc_max[:, :15] = False
    loc_max[:, -15:] = False
    ys, xs = np.nonzero(loc_max)
    n_raw = len(ys)
    order = np.argsort(best_snr[ys, xs])[::-1][:max_peaks]
    rows = []
    for k in order:
        y0, x0 = int(ys[k]), int(xs[k])
        vi = int(best_vidx[y0, x0])
        if vi < 0:
            continue
        res = vet_candidate(psi, phi, diff, dt, x0, y0, float(ve_grid[vi]), float(vn_grid[vi]), J, static_snr)
        if res is None:
            continue
        ra, dec = wcs.pixel_to_world_values(x0, y0)
        res["ra"] = float(ra)
        res["dec"] = float(dec)
        res["snr_raw"] = float(best_snr[y0, x0])
        rows.append(res)
    return pd.DataFrame(rows), n_raw


def extract_stamps(diff, x0, y0, vx, vy, dt, r=10):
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


def load_mpc_distant(out_dir, jd_t):
    path = os.path.join(out_dir, "Distant.txt")
    if not os.path.exists(path) or os.path.getsize(path) < 100000:
        print("Downloading MPC Distant.txt ...", flush=True)
        r = requests.get("https://minorplanetcenter.net/iau/MPCORB/Distant.txt", timeout=60)
        r.raise_for_status()
        with open(path, "wb") as f:
            f.write(r.content)

    def unpack_epoch(s):
        yr = {"I": 1800, "J": 1900, "K": 2000}[s[0]] + int(s[1:3])
        return Time(f"{yr:04d}-{int(s[3], 36):02d}-{int(s[4], 36):02d}T00:00:00", scale="tt").jd

    earth = get_body_barycentric("earth", Time(jd_t, format="jd")).xyz.to_value("AU")
    eps = np.radians(23.4392911)
    R = np.array([[1, 0, 0], [0, np.cos(eps), -np.sin(eps)], [0, np.sin(eps), np.cos(eps)]])
    ras, decs, names, vs = [], [], [], []
    with open(path) as f:
        for line in f:
            if len(line) < 105:
                continue
            try:
                H = float(line[8:13])
                jd0 = unpack_epoch(line[20:25])
                M0 = np.radians(float(line[26:35]))
                w = np.radians(float(line[37:46]))
                Om = np.radians(float(line[48:57]))
                inc = np.radians(float(line[59:68]))
                e = float(line[70:79])
                n = np.radians(float(line[80:91]))
                a = float(line[92:103])
            except Exception:
                continue
            if a < 10.0:
                continue
            M = M0 + n * (jd_t - jd0)
            E = M
            for _ in range(8):
                E -= (E - e * np.sin(E) - M) / (1.0 - e * np.cos(E))
            xv = a * (np.cos(E) - e)
            yv = a * np.sqrt(1.0 - e * e) * np.sin(E)
            cw, sw, cO, sO, ci, si = np.cos(w), np.sin(w), np.cos(Om), np.sin(Om), np.cos(inc), np.sin(inc)
            r_eq = R @ np.array([
                (cO * cw - sO * sw * ci) * xv + (-cO * sw - sO * cw * ci) * yv,
                (sO * cw + cO * sw * ci) * xv + (-sO * sw + cO * cw * ci) * yv,
                sw * si * xv + cw * si * yv,
            ])
            dv = r_eq - earth
            D = np.linalg.norm(dv)
            rh = np.linalg.norm(r_eq)
            ra = np.degrees(np.arctan2(dv[1], dv[0])) % 360.0
            dec = np.degrees(np.arcsin(dv[2] / D))
            V = H + 5.0 * np.log10(rh * D)
            name = line[166:194].strip() or line[:7].strip()
            ras.append(ra)
            decs.append(dec)
            names.append(name)
            vs.append(V)
    print(f"Loaded {len(ras)} MPC Distant objects propagated to JD {jd_t:.3f}", flush=True)
    return np.array(ras), np.array(decs), names, np.array(vs)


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


def process_quadrant(field, ccd, qid, jd_lo, jd_hi, max_frames, bin_size, min_per_bin, out_dir, lib, n_threads, mpc_cat):
    tag = f"f{field}_c{ccd:02d}_q{qid}"
    sum_path = os.path.join(out_dir, f"summary_{tag}.json")
    if os.path.exists(sum_path):
        print(f"[{tag}] already complete ({sum_path}), skipping.", flush=True)
        return

    t_quad = time.time()
    tmp_dir = os.path.join(out_dir, f"tmp_{tag}")
    os.makedirs(tmp_dir, exist_ok=True)
    session = requests.Session()

    qurl = (
        f"https://irsa.ipac.caltech.edu/ibe/search/ztf/products/sci?"
        f"WHERE=field={field}+AND+ccdid={ccd}+AND+qid={qid}"
        f"+AND+obsjd>{jd_lo}+AND+obsjd<{jd_hi}"
        f"+AND+infobits=0+AND+filtercode=%27zr%27&ct=csv"
    )
    print(f"\n==================== [{tag}] ====================", flush=True)
    for attempt in range(6):  # IRSA's search service returns transient 502/503s; retry with backoff
        try:
            resp = session.get(qurl, timeout=180)
            resp.raise_for_status()
            df = pd.read_csv(io.StringIO(resp.text))
            if "obsjd" in df.columns:
                break
            raise ValueError("IRSA reply has no obsjd column")
        except Exception as e:
            if attempt == 5:
                raise
            print(f"  [{tag}] metadata query failed ({str(e)[:80]}); retry {attempt+1}/5", flush=True)
            time.sleep(30 * (attempt + 1))
    df = df.sort_values("obsjd").reset_index(drop=True)
    df = df[(df["seeing"] <= 4.5) & (df["maglimit"] >= 19.0)].reset_index(drop=True)
    if max_frames > 0 and max_frames < len(df):
        sel_idx = np.linspace(0, len(df) - 1, max_frames).round().astype(int)
        df = df.iloc[sel_idx].reset_index(drop=True)
    print(f"[{tag}] {len(df)} frames selected, span={(df['obsjd'].max()-df['obsjd'].min())*24:.2f} hr", flush=True)

    # Reference frame
    med_jd = float(df["obsjd"].median())
    cand_ref = df[df["seeing"] <= float(df["seeing"].quantile(0.4))]
    ref_row = df.iloc[int((cand_ref["obsjd"] - med_jd).abs().idxmin())]
    ref_path = os.path.join(tmp_dir, "ref_diff.fits.fz")
    if not download_one(diff_url(ref_row), ref_path, session):
        raise RuntimeError(f"[{tag}] failed to download reference frame")
    ref_hdr, ref_data = read_fits_hdu(ref_path)
    H, W = ref_data.shape
    del ref_data
    ref_wcs = WCS(ref_hdr)

    # Stream-download & bin
    n_bins = int(np.ceil(len(df) / bin_size))
    diff_bins, mjd_bins, sig_bins, fwhm_bins = [], [], [], []
    n_ok = n_fail = 0
    max_resid = 0.0
    t_dl = time.time()
    for b in range(n_bins):
        sub = df.iloc[b * bin_size : (b + 1) * bin_size]
        if len(sub) < min_per_bin:
            continue
        warped, sigs_b, mjds_b, sees_b = [], [], [], []
        for _, row in sub.iterrows():
            ff = str(int(row["filefracday"])).zfill(14)
            dst = os.path.join(tmp_dir, f"b{b:02d}_{ff}.fits.fz")
            p = download_one(diff_url(row), dst, session)
            if p is None:
                n_fail += 1
                continue
            n_ok += 1
            try:
                hdr, data = read_fits_hdu(p)
                data *= np.float32(10.0 ** (0.4 * (ZP_TARGET - float(hdr["MAGZP"]))))
                fin = np.isfinite(data)
                if fin.mean() < 0.5:
                    continue
                data -= np.float32(np.median(data[fin]))
                sig_i = float(1.4826 * np.median(np.abs(data[fin])))
                if not np.isfinite(sig_i) or sig_i <= 0:
                    continue
                mat, off, resid = fit_affine_rc(ref_wcs, WCS(hdr), H, W)
                max_resid = max(max_resid, resid)
                d0 = np.where(fin, data, np.float32(0.0))
                m0 = fin.astype(np.float32)
                wd = ndimage.affine_transform(d0, mat, offset=off, output_shape=(H, W), order=1, mode="constant", cval=0.0)
                wm = ndimage.affine_transform(m0, mat, offset=off, output_shape=(H, W), order=1, mode="constant", cval=0.0)
                wimg = np.where(wm > 0.99, wd / np.maximum(wm, np.float32(1e-6)), np.nan).astype(np.float32)
                warped.append(wimg)
                sigs_b.append(sig_i)
                mjds_b.append(float(row["obsjd"]) - 2400000.5)
                sees_b.append(float(row["seeing"]))
            except Exception as e:
                print(f"  warn: {e}", flush=True)
            finally:
                if os.path.exists(p):
                    os.remove(p)

        if len(warped) < min_per_bin:
            continue
        st = np.stack(warped, axis=0)
        s_arr = np.array(sigs_b, dtype=np.float32)[:, None, None]
        med_img = np.nanmedian(st, axis=0)
        good = np.isfinite(st) & (np.abs(st - med_img) <= 3.5 * s_arr)
        ng = np.sum(good, axis=0)
        w = np.where(good, 1.0 / (s_arr**2), np.float32(0.0))
        wsum = np.sum(w, axis=0)
        num = np.sum(np.where(good, st * w, np.float32(0.0)), axis=0)
        d_bin = np.where((ng >= min_per_bin) & (wsum > 0), num / np.maximum(wsum, np.float32(1e-12)), np.nan).astype(np.float32)
        fin_b = np.isfinite(d_bin)
        d_bin -= np.float32(np.median(d_bin[fin_b]))
        sig_b = float(1.4826 * np.median(np.abs(d_bin[fin_b])))
        diff_bins.append(d_bin)
        mjd_bins.append(float(np.mean(mjds_b)))
        sig_bins.append(sig_b)
        fwhm_bins.append(float(np.median(sees_b)))
        if (b + 1) % 6 == 0 or b == 0 or b == n_bins - 1:
            print(f"  [{tag}] bin {b+1:2d}/{n_bins} K={len(warped)} sig={sig_b:.2f} ({time.time()-t_dl:.0f}s)", flush=True)

    shutil.rmtree(tmp_dir, ignore_errors=True)
    dl_sec = time.time() - t_dl
    print(f"[{tag}] Download+bin: {n_ok} ok, {n_fail} fail, T={len(diff_bins)}, max_resid={max_resid:.3f} px in {dl_sec:.1f}s", flush=True)

    diff = np.stack(diff_bins, axis=0)
    del diff_bins
    mjd = np.array(mjd_bins, dtype=np.float64)
    sigma = np.array(sig_bins, dtype=np.float32)
    fwhm = np.array(fwhm_bins, dtype=np.float32)
    mjd_mid = float(0.5 * (mjd.min() + mjd.max()))
    dt = (mjd - mjd_mid).astype(np.float32)
    T = len(mjd)

    # Low-RAM strip-wise static per-pixel mask
    static_bad = np.zeros((H, W), dtype=bool)
    extreme_core = np.zeros((H, W), dtype=bool)
    strip = (H + 3) // 4
    for r0 in range(0, H, strip):
        r1 = min(H, r0 + strip)
        zs = diff[:, r0:r1, :] / sigma[:, None, None]
        mz = np.nanmedian(zs, axis=0)
        madz = 1.4826 * np.nanmedian(np.abs(zs - mz), axis=0)
        fok = np.mean(np.isfinite(zs), axis=0)
        static_bad[r0:r1] = (np.abs(mz) > 1.5) | (madz > 2.0) | (fok < 0.5) | (~np.isfinite(mz))
        extreme_core[r0:r1] = (np.abs(mz) > 5.0) | (madz > 4.0)
        del zs
    static_bad = ndimage.binary_dilation(static_bad, iterations=1) | ndimage.binary_dilation(extreme_core, iterations=4)
    del extreme_core
    diff[:, static_bad] = np.nan

    # Matched-filter (psi, phi) + strip-wise PSF-scale static halo mask
    psi = np.zeros((T, H, W), dtype=np.float32)
    phi = np.zeros((T, H, W), dtype=np.float32)
    for t in range(T):
        kern = make_gaussian_kernel(float(fwhm[t]) / SIG2FWHM)
        m = np.isfinite(diff[t]).astype(np.float32)
        d0 = np.where(m > 0, diff[t], np.float32(0.0))
        iv = np.float32(1.0 / (float(sigma[t]) ** 2))
        pt = ndimage.convolve(d0, kern, mode="constant", cval=0.0) * iv
        qt = ndimage.convolve(m, kern * kern, mode="constant", cval=0.0) * iv
        cov = ndimage.convolve(m, kern, mode="constant", cval=0.0)
        bad = (cov < 0.7) | (qt <= 0)
        pt[bad] = 0.0
        qt[bad] = 0.0
        ok = ~bad
        sp = pt[ok] / np.sqrt(qt[ok])
        s_emp = float(1.4826 * np.median(np.abs(sp - np.median(sp))))
        if np.isfinite(s_emp) and s_emp > 0:
            pt /= np.float32(s_emp * s_emp)
            qt /= np.float32(s_emp * s_emp)
        psi[t] = pt
        phi[t] = qt

    psf_bad = np.zeros((H, W), dtype=bool)
    for r0 in range(0, H, strip):
        r1 = min(H, r0 + strip)
        zp = np.where(phi[:, r0:r1, :] > 0, psi[:, r0:r1, :] / np.sqrt(np.maximum(phi[:, r0:r1, :], 1e-12)), np.nan)
        mzp = np.nanmedian(zp, axis=0)
        psf_bad[r0:r1] = (np.abs(mzp) > 1.10) | (~np.isfinite(mzp))
        del zp
    psf_bad = ndimage.binary_dilation(psf_bad, iterations=1)
    psi[:, psf_bad] = 0.0
    phi[:, psf_bad] = 0.0
    tot_mask = static_bad | psf_bad
    mask_pct = 100.0 * float(tot_mask.mean())
    tot_phi = np.sum(phi, axis=0)
    min_phi = 0.5 * float(np.median(tot_phi[~tot_mask]))
    static_snr = np.sum(psi, axis=0) / np.sqrt(np.maximum(tot_phi, 1e-12))

    # Shift-and-stack (science + prograde null, 544 velocities covering d ~ 21-210 AU)
    J = wcs_sky_vel_to_pix(ref_wcs, H, W)
    ve_sci = np.arange(-140.0, -15.9, 4.0)
    ve_null = np.arange(16.0, 140.1, 4.0)
    vn_arr = np.arange(-32.0, 32.1, 4.0)

    def make_grid(ve_1d, vn_1d):
        VE, VN = np.meshgrid(ve_1d, vn_1d, indexing="ij")
        ve_f, vn_f = VE.ravel().astype(np.float64), VN.ravel().astype(np.float64)
        pv = (J @ np.vstack([ve_f, vn_f])).astype(np.float32)
        return ve_f, vn_f, np.ascontiguousarray(pv[0]), np.ascontiguousarray(pv[1])

    ve_s, vn_s, vx_s, vy_s = make_grid(ve_sci, vn_arr)
    ve_n, vn_n, vx_n, vy_n = make_grid(ve_null, vn_arr)

    snr_s, vidx_s, _, t_s = run_stack(lib, psi, phi, dt, vx_s, vy_s, min_phi, n_threads)
    snr_n, vidx_n, _, t_n = run_stack(lib, psi, phi, dt, vx_n, vy_n, min_phi, n_threads)

    df_sci, n_raw_s = extract_and_vet(snr_s, vidx_s, ve_s, vn_s, psi, phi, diff, dt, J, ref_wcs, static_snr, snr_cut=6.5)
    df_null, n_raw_n = extract_and_vet(snr_n, vidx_n, ve_n, vn_n, psi, phi, diff, dt, J, ref_wcs, static_snr, snr_cut=6.5)
    vet_null = df_null[df_null["passed"]] if len(df_null) else pd.DataFrame()
    vet_sci = df_sci[df_sci["passed"]] if len(df_sci) else pd.DataFrame()
    max_null = float(vet_null["snr_trim"].max()) if len(vet_null) else 0.0
    thresh = max(6.8, max_null + 0.8)
    surv = vet_sci[vet_sci["snr_trim"] >= thresh].sort_values("snr_trim", ascending=False).reset_index(drop=True) if len(vet_sci) else pd.DataFrame()

    print(
        f"[{tag}] Mask={mask_pct:.1f}% | Stack={t_s:.1f}s+{t_n:.1f}s | "
        f"Raw(>6.5): sci={n_raw_s}, null={n_raw_n} | "
        f"Null vetted={len(vet_null)} (max={max_null:.2f}) -> THRESH={thresh:.2f} | Survivors={len(surv)}",
        flush=True,
    )
    if len(vet_sci):
        top_s = vet_sci.sort_values("snr_trim", ascending=False).head(3)
        print("  Top vetted science peaks:", flush=True)
        for _, r_s in top_s.iterrows():
            print(
                f"    RA={r_s['ra']:.5f} Dec={r_s['dec']:+.5f} v=({r_s['v_east']:+.1f},{r_s['v_north']:+.1f}) "
                f"snr_trim={r_s['snr_trim']:.2f} r={r_s['mag']:.2f} h1={r_s['snr_h1']:.1f} h2={r_s['snr_h2']:.1f}",
                flush=True,
            )
    if len(vet_null):
        top_n = vet_null.sort_values("snr_trim", ascending=False).head(5)
        print("  Top vetted null peaks:", flush=True)
        for _, r_n in top_n.iterrows():
            print(
                f"    x={r_n['x']:.0f} y={r_n['y']:.0f} v=({r_n['v_east']:+.1f},{r_n['v_north']:+.1f}) "
                f"snr_trim={r_n['snr_trim']:.2f} snr_v0={r_n['snr_v0']:.2f} traj_st={r_n['traj_static_med']:.2f}",
                flush=True,
            )

    # Cross-match survivors against MPC Distant + SkyBoT
    jd_mid = mjd_mid + 2400000.5
    mpc_ra, mpc_dec, mpc_names, mpc_v = mpc_cat
    cand_rows = []
    n_known = n_unknown = 0
    for i, row in surv.iterrows():
        d_mpc = sep_arcsec(row["ra"], row["dec"], mpc_ra, mpc_dec)
        j_min = int(np.argmin(d_mpc))
        mpc_str = f"{mpc_names[j_min]} (V={mpc_v[j_min]:.1f}, d={d_mpc[j_min]:.1f}\")" if d_mpc[j_min] < 60.0 else "none"
        sb_str = query_skybot(row["ra"], row["dec"], jd_mid)
        is_known = (mpc_str != "none") or (sb_str != "none" and not sb_str.startswith("err:"))
        status = "KNOWN" if is_known else "UNKNOWN"
        if is_known:
            n_known += 1
        else:
            n_unknown += 1
        rec = dict(row)
        rec.update({
            "field": field, "ccdid": ccd, "qid": qid, "mjd_mid": mjd_mid,
            "thresh": thresh, "mpc_match": mpc_str, "skybot_match": sb_str, "status": status,
        })
        cand_rows.append(rec)
        banner = " *** UNKNOWN CANDIDATE ***" if status == "UNKNOWN" else ""
        print(
            f"  [{tag}] #{i+1} [{status}] RA={row['ra']:.5f} Dec={row['dec']:+.5f} "
            f"v=({row['v_east']:+6.1f},{row['v_north']:+5.1f}) \"/d "
            f"snr={row['snr_trim']:.2f} (h1={row['snr_h1']:.1f},h2={row['snr_h2']:.1f}) r={row['mag']:.2f} "
            f"| MPC={mpc_str} | SB={sb_str}{banner}",
            flush=True,
        )

    # Save candidates + stamps
    if cand_rows:
        cdf = pd.DataFrame(cand_rows)
        csv_path = os.path.join(out_dir, "sweep_candidates.csv")
        cdf.to_csv(csv_path, mode="a", header=not os.path.exists(csv_path), index=False)

        nrows = min(len(cand_rows), 12)
        fig, axs = plt.subplots(nrows, 4, figsize=(10, 2.4 * nrows), squeeze=False)
        titles = ["Mean", "Median", "Half-1", "Half-2"]
        for r_i, rec in enumerate(cand_rows[:nrows]):
            stamps = extract_stamps(diff, rec["x"], rec["y"], rec["vx"], rec["vy"], dt, r=10)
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
                    lbl = rec["status"]
                    if rec["skybot_match"] != "none":
                        lbl += " " + rec["skybot_match"].split("(")[0].strip()
                    ax.set_ylabel(f"{lbl}\nSNR={rec['snr_trim']:.1f} r={rec['mag']:.2f}", fontsize=8)
        plt.tight_layout()
        plt.savefig(os.path.join(out_dir, f"stamps_{tag}.png"), dpi=130)
        plt.close()

    summary = {
        "tag": tag, "field": field, "ccdid": ccd, "qid": qid,
        "n_ok": n_ok, "n_fail": n_fail, "T": T, "mask_pct": round(mask_pct, 2),
        "max_resid_px": round(max_resid, 4), "dl_sec": round(dl_sec, 1),
        "stack_sec": round(t_s + t_n, 1), "total_sec": round(time.time() - t_quad, 1),
        "null_vetted": len(vet_null), "null_max": round(max_null, 2), "thresh": round(thresh, 2),
        "n_known": n_known, "n_unknown": n_unknown,
    }
    with open(sum_path, "w") as f:
        json.dump(summary, f, indent=2)

    del diff, psi, phi, snr_s, snr_n, vidx_s, vidx_n
    gc.collect()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--field", type=int, default=563)
    ap.add_argument("--jd-lo", type=float, default=2460317.5)
    ap.add_argument("--jd-hi", type=float, default=2460318.2)
    ap.add_argument("--quadrants", type=str, required=True, help="Comma-separated ccd:qid list, e.g. 16:4,16:2")
    ap.add_argument("--max-frames", type=int, default=120)
    ap.add_argument("--bin-size", type=int, default=5)
    ap.add_argument("--min-per-bin", type=int, default=3)
    ap.add_argument("--threads", type=int, default=0)
    ap.add_argument("--out-dir", type=str, default="data/ztf_sweep_f563")
    ap.add_argument("--c-src", type=str, default="scripts/ztf_shift_stack.c")
    ap.add_argument("--lib", type=str, default="scripts/libztfstack.so")
    args = ap.parse_args()

    os.makedirs(args.out_dir, exist_ok=True)
    n_threads = args.threads if args.threads > 0 else (os.cpu_count() or 4)
    lib_path = ensure_c_lib(args.c_src, args.lib)
    lib = load_c_lib(lib_path)
    mpc_cat = load_mpc_distant(args.out_dir, 0.5 * (args.jd_lo + args.jd_hi))

    qlist = []
    for item in args.quadrants.split(","):
        c, q = item.strip().split(":")
        qlist.append((int(c), int(q)))
    print(f"Sweeping {len(qlist)} quadrant(s) of Field {args.field} with {n_threads} threads", flush=True)
    for ccd, qid in qlist:
        try:
            process_quadrant(
                args.field, ccd, qid, args.jd_lo, args.jd_hi,
                args.max_frames, args.bin_size, args.min_per_bin,
                args.out_dir, lib, n_threads, mpc_cat,
            )
        except Exception as e:
            print(f"[f{args.field}_c{ccd:02d}_q{qid}] ERROR: {e}", flush=True)


if __name__ == "__main__":
    main()
