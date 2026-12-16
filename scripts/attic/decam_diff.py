"""One-CCD DECam difference-image cube + matched-filter (psi, phi) maps for shift-and-stack.

Per band, a template is built from the best-seeing exposures of other nights (clipped mean
after resampling onto the reference-exposure grid). Every science exposure is resampled onto
the same grid, optionally gets fake moving sources injected, and the template is PSF-matched
to it with a spatially varying delta-function-basis kernel (Bramich 2008), fit on 512 px tiles
and blended with tent weights. The difference image gets a data-driven variance model
var = a(tile) + b*M + c*M^2 (M = matched template: Poisson noise of stars plus residuals that
scale with star flux, which dominate in crowded fields).

Fluxes are put on an "r-equivalent" scale: an object with r = 25 and the assumed colours
(r - z = COLOR['z'], r - VR = COLOR['VR']) gives total flux 1 in every band.
psi = (D/var) * P, phi = (1/var) * P^2 per exposure (Gaussian P from the CP FWHM), each
normalised so psi/sqrt(phi) has unit robust scatter, then 2x2 binned to 0.526"/px.

Outputs (in --work): cube_psi.npy, cube_phi.npy, cube_diff.npy (T,H/2,W/2 float32 memmaps),
meta.json (per-exposure mjd/band/fwhm/scale + grid WCS), fakes.json, static_snr.npy.
Usage: decam_diff.py --raw data/decam_bulge/f1_58696 --work data/decam_bulge/f1_58696_work --fakes 150
"""
import argparse
import os as _os
for _v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "VECLIB_MAXIMUM_THREADS", "MKL_NUM_THREADS"):
    _os.environ.setdefault(_v, "2")
import json
import os
import time
import warnings

import numpy as np
import pandas as pd
from astropy.io import fits
from astropy.wcs import WCS
from reproject import reproject_interp
from scipy import ndimage, signal

warnings.filterwarnings("ignore")
SIG2FWHM = 2.354820045
PIXSCALE = 0.263
COLOR = {"r": 0.0, "z": 0.5, "VR": -0.1}   # r - band, assumed TNO colours
KHALF = 6            # kernel 13x13
TILE = 512
NSAMP = 60000        # pixels per tile used in the kernel fit
BIN = 2


def load(raw, key):
    with fits.open(os.path.join(raw, f"{key}_img.fits")) as f:
        hdu = next(h for h in f if h.data is not None)
        h = hdu.header.copy()
        d = hdu.data.astype(np.float32)
        ph = f[0].header
    mpath = os.path.join(raw, f"{key}_dqm.fits")
    if os.path.exists(mpath):
        with fits.open(mpath) as f:
            m = next(x for x in f if x.data is not None).data
        d[m != 0] = np.nan
    sat = h.get("SATURATA") or h.get("SATURATE") or ph.get("SATURATE")
    if sat:
        d[d >= 0.9 * float(sat)] = np.nan
    return h, ph, d


def background(img, b=256):
    ny, nx = img.shape
    by, bx = max(ny // b, 1), max(nx // b, 1)
    blk = img[:by * b, :bx * b].reshape(by, b, bx, b).transpose(0, 2, 1, 3).reshape(by, bx, -1)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        med = np.nanpercentile(blk, 30, axis=2)   # crowded field: lower percentile tracks the sky
    med = np.where(np.isfinite(med), med, np.nanmedian(med))
    med = ndimage.median_filter(med, 3, mode="nearest")
    return ndimage.zoom(med, (ny / by, nx / bx), order=1, mode="nearest")[:ny, :nx].astype(np.float32)


def resample(d, h, grid, shape):
    """Flux-conserving bilinear resample of a CCD onto the grid; NaN propagation via footprint."""
    good = np.isfinite(d)
    d0 = np.where(good, d, 0).astype(np.float32)
    w_in = WCS(h)
    rep, foot = reproject_interp((d0, w_in), grid, shape_out=shape, order="bilinear")
    gm, _ = reproject_interp((good.astype(np.float32), w_in), grid, shape_out=shape, order="bilinear")
    rep = np.where((foot > 0) & (gm > 0.999), rep, np.nan).astype(np.float32)
    return rep


def measure_fwhm(d, sat=30000.0):
    """FWHM (px) from a median stack of isolated, unsaturated star stamps (robust in crowded fields)."""
    from scipy.optimize import curve_fit
    f = np.where(np.isfinite(d), d, -1e9)
    sky_sig = 1.4826 * np.nanmedian(np.abs(d - np.nanmedian(d)))
    mx = ndimage.maximum_filter(f, size=13)
    pk = (f == mx) & (f > 30 * sky_sig) & (f < 0.4 * sat)
    pk[:10, :] = pk[-10:, :] = False
    pk[:, :10] = pk[:, -10:] = False
    ys, xs = np.nonzero(pk)
    if len(ys) < 20:
        return np.nan
    o = np.argsort(f[ys, xs])[::-1][:400]
    st = []
    for y, x in zip(ys[o], xs[o]):
        s_ = d[y - 7:y + 8, x - 7:x + 8]
        if np.isfinite(s_).all():
            st.append(s_ / s_[7, 7])
    if len(st) < 15:
        return np.nan
    m = np.median(np.stack(st), axis=0)
    yy, xx = np.mgrid[-7:8, -7:8]
    r2 = (xx**2 + yy**2).ravel()
    try:
        (A, sg, c), _ = curve_fit(lambda r2, A, sg, c: A * np.exp(-0.5 * r2 / sg**2) + c, r2, m.ravel(), p0=(1, 2, 0))
    except Exception:  # noqa: BLE001
        return np.nan
    return float(SIG2FWHM * abs(sg))


def gauss_psf(sigma, r=None):
    r = r or max(4, int(np.ceil(4 * sigma)))
    yy, xx = np.mgrid[-r:r + 1, -r:r + 1]
    p = np.exp(-0.5 * (xx**2 + yy**2) / sigma**2)
    return (p / p.sum()).astype(np.float32)


def tile_centres(n, t):
    k = max(1, int(round(n / t)))
    edges = np.linspace(0, n, k + 1)
    return edges, 0.5 * (edges[:-1] + edges[1:])


def fit_kernel(R, S, rng):
    """Delta-function-basis kernel + constant, least squares on a random pixel subsample."""
    k = 2 * KHALF + 1
    H, W = S.shape
    ys, xs = np.mgrid[KHALF:H - KHALF, KHALF:W - KHALF]
    ys, xs = ys.ravel(), xs.ravel()
    ok = np.isfinite(S[ys, xs])
    Rf = np.where(np.isfinite(R), R, np.nan)
    # require the whole kernel footprint finite in R
    fin = ndimage.minimum_filter(np.isfinite(Rf).astype(np.uint8), size=k) > 0
    ok &= fin[ys, xs]
    ys, xs = ys[ok], xs[ok]
    if len(ys) < 5000:
        return None
    for it in range(2):
        if len(ys) > NSAMP:
            sel = rng.choice(len(ys), NSAMP, replace=False)
            yy, xx = ys[sel], xs[sel]
        else:
            yy, xx = ys, xs
        X = np.empty((len(yy), k * k + 1), np.float64)
        c = 0
        for dy in range(-KHALF, KHALF + 1):
            for dx in range(-KHALF, KHALF + 1):
                X[:, c] = Rf[yy - dy, xx - dx]
                c += 1
        X[:, -1] = 1.0
        y = S[yy, xx].astype(np.float64)
        # weights: Poisson-ish (sky + source) estimated from the science pixel itself
        w = 1.0 / np.maximum(np.abs(y) + np.median(np.abs(y)), 1e-3)
        Xw = X * np.sqrt(w)[:, None]
        coef, *_ = np.linalg.lstsq(Xw, y * np.sqrt(w), rcond=None)
        res = (y - X @ coef) * np.sqrt(w)
        s = 1.4826 * np.median(np.abs(res - np.median(res)))
        if it == 0:
            # clip outliers (variables, CRs, bad template pixels) and refit
            r_all = np.full(len(ys), 0.0)
            keep = np.ones(len(ys), bool)
            if len(ys) > NSAMP:
                keep[:] = True
                keep[sel[np.abs(res) > 4 * s]] = False
            else:
                keep = np.abs(res) <= 4 * s
            ys, xs = ys[keep], xs[keep]
    K = coef[:-1].reshape(k, k)[::-1, ::-1]   # convert correlation weights to a convolution kernel
    return K.astype(np.float32), float(coef[-1])


def psf_match(R, S, rng):
    """Spatially varying kernel: fit per tile, blend K*R + b with tent weights."""
    H, W = S.shape
    ey, cy = tile_centres(H, TILE)
    ex, cx = tile_centres(W, TILE)
    ty, tx = (ey[1] - ey[0]), (ex[1] - ex[0])
    R0 = np.where(np.isfinite(R), R, 0).astype(np.float32)
    Rm = np.isfinite(R).astype(np.float32)
    model = np.zeros((H, W), np.float32)
    wsum = np.zeros((H, W), np.float32)
    badc = np.zeros((H, W), np.float32)
    ksums = []
    for iy in range(len(cy)):
        for ix in range(len(cx)):
            y0, y1 = int(ey[iy]), int(ey[iy + 1])
            x0, x1 = int(ex[ix]), int(ex[ix + 1])
            fk = fit_kernel(R[y0:y1, x0:x1], S[y0:y1, x0:x1], rng)
            if fk is None:
                continue
            K, b = fk
            ksums.append(float(K.sum()))
            # region influenced by this tile's tent weight
            Y0, Y1 = max(0, int(cy[iy] - ty)), min(H, int(cy[iy] + ty) + 1)
            X0, X1 = max(0, int(cx[ix] - tx)), min(W, int(cx[ix] + tx) + 1)
            pad = KHALF
            P0, P1 = max(0, Y0 - pad), min(H, Y1 + pad)
            Q0, Q1 = max(0, X0 - pad), min(W, X1 + pad)
            conv = signal.oaconvolve(R0[P0:P1, Q0:Q1], K, mode="same")[Y0 - P0:Y1 - P0, X0 - Q0:X1 - Q0]
            mconv = signal.oaconvolve(1 - Rm[P0:P1, Q0:Q1], np.abs(K), mode="same")[Y0 - P0:Y1 - P0, X0 - Q0:X1 - Q0]
            wy = np.clip(1 - np.abs(np.arange(Y0, Y1) + 0.5 - cy[iy]) / ty, 0, 1)
            wx = np.clip(1 - np.abs(np.arange(X0, X1) + 0.5 - cx[ix]) / tx, 0, 1)
            wt = (wy[:, None] * wx[None, :]).astype(np.float32) + 1e-6
            model[Y0:Y1, X0:X1] += wt * (conv + b)
            badc[Y0:Y1, X0:X1] += wt * mconv
            wsum[Y0:Y1, X0:X1] += wt
    model /= np.maximum(wsum, 1e-12)
    badc /= np.maximum(wsum, 1e-12)
    model[(wsum <= 0) | (badc > 0.02 * np.median(ksums))] = np.nan
    return model, float(np.median(ksums))


def variance_model(D, M):
    """var = a(tile) + b*M + c*M^2, fit from robust scatter of D in bins of matched template M."""
    ok = np.isfinite(D) & np.isfinite(M)
    d, m = D[ok], M[ok]
    sky_sig = 1.4826 * np.median(np.abs(d - np.median(d)))
    qs = np.unique(np.quantile(m, np.linspace(0.02, 0.995, 40)))
    xs, vs, ns = [], [], []
    for lo, hi in zip(qs[:-1], qs[1:]):
        sel = (m >= lo) & (m < hi)
        if sel.sum() < 300:
            continue
        dd = d[sel]
        xs.append(np.median(m[sel]))
        vs.append((1.4826 * np.median(np.abs(dd - np.median(dd)))) ** 2)
        ns.append(sel.sum())
    xs, vs = np.array(xs), np.array(vs)
    mp = np.maximum(xs, 0)
    A = np.column_stack([np.ones_like(mp), mp, mp**2])
    coef, *_ = np.linalg.lstsq(A / vs[:, None], np.ones_like(vs), rcond=None)
    a, b, c = coef
    b, c = max(b, 0.0), max(c, 0.0)
    a = max(a, 0.5 * sky_sig**2)
    # spatially varying sky term: tile-wise robust scatter at low M
    H, W = D.shape
    ey, _ = tile_centres(H, TILE)
    ex, _ = tile_centres(W, TILE)
    amap = np.zeros((len(ey) - 1, len(ex) - 1), np.float32)
    for iy in range(len(ey) - 1):
        for ix in range(len(ex) - 1):
            sl = (slice(int(ey[iy]), int(ey[iy + 1])), slice(int(ex[ix]), int(ex[ix + 1])))
            dd, mm = D[sl], M[sl]
            sel = np.isfinite(dd) & np.isfinite(mm) & (mm < np.nanquantile(mm, 0.3))
            amap[iy, ix] = (1.4826 * np.median(np.abs(dd[sel] - np.median(dd[sel])))) ** 2 if sel.sum() > 500 else a
    amap = np.clip(amap, 0.5 * a, 3 * a)
    afull = ndimage.zoom(amap, (H / amap.shape[0], W / amap.shape[1]), order=1, mode="nearest")[:H, :W]
    Mp = np.where(np.isfinite(M), np.maximum(M, 0), 0)
    var = afull + b * Mp + c * Mp**2
    return var.astype(np.float32), dict(a=float(a), b=float(b), c=float(c), sky_sig=float(sky_sig))


def bin2(x, how="mean"):
    H, W = x.shape
    H2, W2 = H // BIN, W // BIN
    v = x[:H2 * BIN, :W2 * BIN].reshape(H2, BIN, W2, BIN)
    return v.mean(axis=(1, 3)) if how == "mean" else v.sum(axis=(1, 3))


G = {}


def prep_row(row):
    return G["prep"](row)


def process_one(args):
    """Subtract, build psi/phi for one science exposure (runs in a forked worker; reads globals G)."""
    t, row = args
    t0 = time.time()
    rng = np.random.default_rng(G["seed"] * 100003 + t)
    W, H = G["W"], G["H"]
    S, zp, fwhm_pix = G["prep"](row)
    if not np.isfinite(fwhm_pix):
        return t, None
    band = row.band
    sig_psf = fwhm_pix / SIG2FWHM
    dt_h = (row.mjd - G["mjd_mid"]) * 24
    yy, xx = np.mgrid[-12:13, -12:13]
    for f in G["fakes"]:
        cx = f["x0"] + f["vx"] * dt_h
        cy = f["y0"] + f["vy"] * dt_h
        ix, iy = int(round(cx)), int(round(cy))
        if not (12 <= ix < W - 12 and 12 <= iy < H - 12):
            continue
        flux = 10 ** (-0.4 * (f["mag"] - COLOR[band] - 25.0))
        g = np.exp(-0.5 * ((xx + ix - cx) ** 2 + (yy + iy - cy) ** 2) / sig_psf**2)
        g *= flux / g.sum()
        S[iy - 12:iy + 13, ix - 12:ix + 13] += g.astype(np.float32)
    M, ksum = psf_match(G["templates"][band], S, rng)
    D = S - M
    var, vpar = variance_model(D, M)
    bad = ~np.isfinite(D)
    sc = np.float32(10 ** (-0.4 * COLOR[band]))
    Dr = np.where(bad, 0, D * sc)
    ivr = np.where(bad, 0, 1.0 / (var * sc * sc)).astype(np.float32)
    P = gauss_psf(sig_psf)
    psi = signal.oaconvolve(Dr * ivr, P, mode="same")
    phi = signal.oaconvolve(ivr, P * P, mode="same")
    cov = signal.oaconvolve((~bad).astype(np.float32), P, mode="same")
    badp = (cov < 0.7) | (phi <= 0)
    psi[badp] = 0
    phi[badp] = 0
    okp = ~badp
    z = psi[okp] / np.sqrt(phi[okp])
    s_emp = float(1.4826 * np.median(np.abs(z - np.median(z))))
    psi /= s_emp**2
    phi /= s_emp**2
    dn = np.where(bad, np.nan, D * sc / np.sqrt(var * sc * sc) / s_emp)
    med_phi = float(np.median(phi[okp]))
    md = dict(t=int(t), expkey=row.expkey, mjd=float(row.mjd), dt_h=float(dt_h), band=band, zp=zp,
              fwhm_arcsec=fwhm_pix * PIXSCALE, ksum=ksum, s_emp=s_emp, frac_bad=float(badp.mean()),
              depth_5sig=float(25 - 2.5 * np.log10(5 / np.sqrt(med_phi))), sec=time.time() - t0, **vpar)
    return t, (md, bin2(psi, "mean").astype(np.float32), bin2(phi, "mean").astype(np.float32),
               bin2(np.nan_to_num(dn), "mean").astype(np.float32))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--raw", required=True)
    ap.add_argument("--work", required=True)
    ap.add_argument("--fakes", type=int, default=0)
    ap.add_argument("--fake-mag", type=str, default="22.0,25.5")
    ap.add_argument("--vmin", type=float, default=0.8, help="arcsec/hr, along-ecliptic retrograde")
    ap.add_argument("--vmax", type=float, default=5.5)
    ap.add_argument("--vperp", type=float, default=0.6)
    ap.add_argument("--max-sci", type=int, default=0)
    ap.add_argument("--seed", type=int, default=1)
    ap.add_argument("--workers", type=int, default=5)
    ap.add_argument("--ntmpl", type=int, default=15, help="best-seeing template exposures kept per band")
    a = ap.parse_args()
    os.makedirs(a.work, exist_ok=True)
    t_start = time.time()
    rng = np.random.default_rng(a.seed)
    ex = pd.read_csv(os.path.join(a.raw, "exposures.csv"))
    ex = ex[[os.path.exists(os.path.join(a.raw, f"{k}_img.fits")) for k in ex.expkey]].reset_index(drop=True)
    sci = ex[ex.role == "sci"].sort_values("mjd").reset_index(drop=True)
    if a.max_sci:
        sci = sci.iloc[np.linspace(0, len(sci) - 1, a.max_sci).round().astype(int)].reset_index(drop=True)
    tmpl = ex[ex.role == "tmpl"]
    # reference grid: best-seeing science exposure in the middle half of the night
    mid = sci[(sci.mjd > sci.mjd.quantile(0.25)) & (sci.mjd < sci.mjd.quantile(0.75))]
    refkey = mid.iloc[len(mid) // 2].expkey
    rh, _, rd = load(a.raw, refkey)
    grid = WCS(rh).celestial
    shape = rd.shape
    H, W = shape
    print(f"reference {refkey}: grid {W}x{H}; {len(sci)} science, {len(tmpl)} template exposures", flush=True)

    def prep(row):
        h, ph, d = load(a.raw, row.expkey)
        if h.get("EXTNAME") != rh.get("EXTNAME"):
            raise RuntimeError(f"{row.expkey}: CCD {h.get('EXTNAME')} != {rh.get('EXTNAME')}")
        d = d - background(d)
        zp = float(ph.get("MAGZERO"))
        sat = float(h.get("SATURATA") or 30000.0)
        d = resample(d, h, grid, shape) if row.expkey != refkey else d
        fw = measure_fwhm(d, sat)
        return d * np.float32(10 ** (0.4 * (25.0 - zp))), zp, fw   # band-native ZP=25 units

    # ---------- templates ----------
    templates = {}
    import multiprocessing as mp
    tmpl_info = []
    for band, s in tmpl.groupby("band"):
        t0 = time.time()
        G.update(prep=prep)
        with mp.get_context("fork").Pool(a.workers) as pool:
            got = pool.map(prep_row, [r for _, r in s.iterrows()])
        fws = np.array([g[2] for g in got])
        order = np.argsort(np.where(np.isfinite(fws), fws, 99))[:a.ntmpl]
        st = np.stack([got[i][0] for i in order])
        del got
        s = s.iloc[order].assign(fwhm_pix=fws[order])
        tmpl_info += [dict(expkey=k, band=band, fwhm_arcsec=float(f) * PIXSCALE) for k, f in zip(s.expkey, s.fwhm_pix)]
        med = np.nanmedian(st, axis=0)
        sig = 1.4826 * np.nanmedian(np.abs(st - med), axis=0)
        good = np.isfinite(st) & (np.abs(st - med) <= 3 * np.maximum(sig, 1e-6))
        n = good.sum(0)
        T_ = np.where(n >= max(3, len(s) // 3), np.where(good, st, 0).sum(0) / np.maximum(n, 1), np.nan).astype(np.float32)
        templates[band] = T_
        print(f"template {band}: {len(s)} exps, FWHM {s.fwhm_pix.min() * PIXSCALE:.2f}-{s.fwhm_pix.max() * PIXSCALE:.2f}\", "
              f"valid {np.isfinite(T_).mean():.3f} ({time.time() - t0:.0f}s)", flush=True)
        del st, good
        fits.writeto(os.path.join(a.work, f"template_{band}.fits"), T_, grid.to_header(), overwrite=True)

    # ---------- fakes ----------
    sci = sci[sci.band.isin(templates)].reset_index(drop=True)
    mjd_mid = 0.5 * (sci.mjd.min() + sci.mjd.max())
    ra_c, dec_c = grid.pixel_to_world_values(W / 2, H / 2)
    from astropy.coordinates import SkyCoord, GeocentricTrueEcliptic
    import astropy.units as u
    c0 = SkyCoord(ra_c * u.deg, dec_c * u.deg)
    ecl = c0.transform_to(GeocentricTrueEcliptic())
    c1 = SkyCoord(lon=ecl.lon - 10 * u.arcsec, lat=ecl.lat, frame=GeocentricTrueEcliptic()).icrs  # retrograde
    pa_retro = c0.position_angle(c1).deg          # east of north
    # unit vectors (east, north) of retrograde-along and perpendicular (towards +lat-ish) directions
    th = np.radians(pa_retro)
    u_al = np.array([np.sin(th), np.cos(th)])
    u_pp = np.array([np.cos(th), -np.sin(th)])
    # pixel jacobian (grid px per arcsec east/north)
    step = 10.0
    xe, ye = grid.world_to_pixel_values(ra_c + step / 3600 / np.cos(np.radians(dec_c)), dec_c)
    xn, yn = grid.world_to_pixel_values(ra_c, dec_c + step / 3600)
    J = np.array([[(xe - W / 2) / step, (xn - W / 2) / step], [(ye - H / 2) / step, (yn - H / 2) / step]])
    fakes = []
    m_lo, m_hi = map(float, a.fake_mag.split(","))
    for i in range(a.fakes):
        v_al = rng.uniform(max(a.vmin, 1.0), min(a.vmax, 5.0))
        v_pp = rng.uniform(-0.8 * a.vperp, 0.8 * a.vperp)
        ve, vn = v_al * u_al + v_pp * u_pp
        vx, vy = J @ np.array([ve, vn])          # native px / hr
        x0, y0 = rng.uniform(60, W - 60), rng.uniform(60, H - 60)
        ra0, dec0 = grid.pixel_to_world_values(x0, y0)
        fakes.append(dict(id=i, x0=float(x0), y0=float(y0), ra0=float(ra0), dec0=float(dec0), mag=float(rng.uniform(m_lo, m_hi)),
                          v_al=float(v_al), v_pp=float(v_pp), v_east=float(ve), v_north=float(vn), vx=float(vx), vy=float(vy)))
    json.dump(dict(mjd_mid=mjd_mid, fakes=fakes), open(os.path.join(a.work, "fakes.json"), "w"), indent=1)

    # ---------- science loop ----------
    T = len(sci)
    H2, W2 = H // BIN, W // BIN
    mm = {k: np.lib.format.open_memmap(os.path.join(a.work, f"cube_{k}.npy"), "w+", np.float32, (T, H2, W2))
          for k in ("psi", "phi", "diff")}
    G.update(templates=templates, fakes=fakes, mjd_mid=mjd_mid, prep=prep, W=W, H=H, seed=a.seed)
    import multiprocessing as mp
    ctx = mp.get_context("fork")
    meta = []
    with ctx.Pool(a.workers) as pool:
        for t, out in pool.imap_unordered(process_one, [(t, row) for t, row in sci.iterrows()]):
            if out is None:
                print(f"[{t + 1}/{T}] skipped (FWHM measurement failed)", flush=True)
                continue
            md, bpsi, bphi, bdiff = out
            mm["psi"][t] = bpsi
            mm["phi"][t] = bphi
            mm["diff"][t] = bdiff
            meta.append(md)
            print(f"[{len(meta)}/{T}] t={t} {md['expkey']} {md['band']} fwhm={md['fwhm_arcsec']:.2f}\" ksum={md['ksum']:.3f} "
                  f"s_emp={md['s_emp']:.2f} bad={md['frac_bad']:.3f} m5={md['depth_5sig']:.2f} ({md['sec']:.1f}s)", flush=True)
    meta.sort(key=lambda m: m["t"])
    for k in mm:
        mm[k].flush()
    gh = grid.to_header()
    json.dump(dict(refkey=refkey, H=H, W=W, H2=H2, W2=W2, bin=BIN, mjd_mid=mjd_mid, pa_retro=pa_retro,
                   u_al=u_al.tolist(), u_pp=u_pp.tolist(), J=J.tolist(), colors=COLOR, wcs=gh.tostring(),
                   exposures=meta, templates=tmpl_info, runtime_s=time.time() - t_start), open(os.path.join(a.work, "meta.json"), "w"), indent=1)
    print(f"done in {time.time() - t_start:.0f}s")


if __name__ == "__main__":
    main()
