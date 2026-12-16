"""Per-bin diagnostics for a single-night ZTF shift-and-stack candidate, from a cutout cube built by
`ztf_pilot_prep.py --cutout ...`: per-bin forced SNR along the trajectory, per-bin stamps, centroid
residuals, and the sweep's own vetting on the same cube.

Usage: .venv/bin/python scripts/ztf_cand_diag.py --npz CUBE.npz --ra RA --dec DEC --mjd MJD_REF --ve VE --vn VN --out PREFIX
"""
import argparse, sys, os
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from astropy.io import fits
from astropy.wcs import WCS
from scipy import ndimage
sys.path.insert(0, os.path.dirname(__file__))
import ztf_sweep as sw

ap = argparse.ArgumentParser()
ap.add_argument("--npz", required=True)
ap.add_argument("--ra", type=float, required=True)
ap.add_argument("--dec", type=float, required=True)
ap.add_argument("--mjd", type=float, required=True, help="epoch of --ra/--dec")
ap.add_argument("--ve", type=float, required=True)
ap.add_argument("--vn", type=float, required=True)
ap.add_argument("--out", required=True)
a = ap.parse_args()

z = np.load(a.npz)
mjd = z["mjd"].astype(np.float64); mjd_mid = float(z["mjd_mid"])
dt = (mjd - mjd_mid).astype(np.float32)
psi, phi, diff = z["psi"].astype(np.float32), z["phi"].astype(np.float32), z["diff"].astype(np.float32)
wcs = WCS(fits.Header.fromstring(str(z["wcs_header"]), sep="\n"))
T, H, W = psi.shape
J = sw.wcs_sky_vel_to_pix(wcs, H, W)
cosd = np.cos(np.radians(a.dec))
ra_m = a.ra + a.ve * (mjd_mid - a.mjd) / 3600.0 / cosd
dec_m = a.dec + a.vn * (mjd_mid - a.mjd) / 3600.0
x0, y0 = [float(v) for v in wcs.world_to_pixel_values(ra_m, dec_m)]
vx, vy = J @ np.array([a.ve, a.vn])
print(f"cube T={T} {H}x{W}; candidate at mid-epoch pixel ({x0:.1f},{y0:.1f}); v_pix/day=({vx:.1f},{vy:.1f})")

# Same PSF-scale static mask as the sweep
zp = np.where(phi > 0, psi / np.sqrt(np.maximum(phi, 1e-12)), np.nan)
mz = np.nanmedian(zp, axis=0)
pb = ndimage.binary_dilation((np.abs(mz) > 1.10) | (~np.isfinite(mz)), iterations=1)
psi_m, phi_m = psi.copy(), phi.copy(); psi_m[:, pb] = 0; phi_m[:, pb] = 0
static_snr = np.sum(psi_m, axis=0) / np.sqrt(np.maximum(np.sum(phi_m, axis=0), 1e-12))

res = sw.vet_candidate(psi_m, phi_m, diff, dt, x0, y0, a.ve, a.vn, J, static_snr)
print("sweep vetting on this cube:", None if res is None else {k: (round(v, 2) if isinstance(v, float) else v) for k, v in res.items()})
ve_b, vn_b = (res["v_east"], res["v_north"]) if res else (a.ve, a.vn)
vx, vy = J @ np.array([ve_b, vn_b])

xs, ys = x0 + vx * dt, y0 + vy * dt
ps = sw.bilinear_sample_series(psi, x0, y0, vx, vy, dt)
qs = sw.bilinear_sample_series(phi, x0, y0, vx, vy, dt)
psm = sw.bilinear_sample_series(psi_m, x0, y0, vx, vy, dt)
zt = np.where(qs > 0, ps / np.sqrt(np.maximum(qs, 1e-12)), np.nan)
masked = (sw.bilinear_sample_series(phi_m, x0, y0, vx, vy, dt) <= 0)
flux = np.where(qs > 0, ps / np.maximum(qs, 1e-12), np.nan)
mag = np.where(flux > 0, 26.0 - 2.5 * np.log10(np.maximum(flux, 1e-9)), np.nan)

# Per-bin centroid in a 9x9 box on the PSF-smoothed diff
cen = []
for t in range(T):
    ix, iy = int(round(xs[t])), int(round(ys[t]))
    sub = psi[t, iy - 4:iy + 5, ix - 4:ix + 5]
    if sub.shape != (9, 9) or not np.isfinite(sub).all() or sub.max() <= 0:
        cen.append((np.nan, np.nan)); continue
    w = np.clip(sub, 0, None)
    yy, xx = np.mgrid[-4:5, -4:5]
    cen.append(((w * xx).sum() / w.sum() + ix - xs[t], (w * yy).sum() / w.sum() + iy - ys[t]))
cen = np.array(cen)

print(f"{'bin':>3} {'dt_hr':>6} {'z':>6} {'mag':>6} {'masked':>6} {'dx':>5} {'dy':>5}")
for t in range(T):
    print(f"{t:3d} {dt[t]*24:6.2f} {zt[t]:6.2f} {mag[t]:6.2f} {str(bool(masked[t])):>6} {cen[t,0]:5.1f} {cen[t,1]:5.1f}")
ok = np.isfinite(zt)
print(f"unmasked-cube SNR along track: {np.nansum(ps)/np.sqrt(np.nansum(qs)):.2f} using {ok.sum()} bins; "
      f"bins with z>2: {(zt>2).sum()}, z<0: {(zt<0).sum()}; masked-by-sweep bins: {int(masked.sum())}")

# Figure: per-bin stamps + z(t)
r = 10
fig = plt.figure(figsize=(14, 7))
for t in range(T):
    ax = fig.add_subplot(3, 7, t + 1)
    ix, iy = int(round(xs[t])), int(round(ys[t]))
    st = diff[t, iy - r:iy + r + 1, ix - r:ix + r + 1]
    if st.shape == (2 * r + 1, 2 * r + 1):
        fin = st[np.isfinite(st)]
        vmin, vmax = (np.percentile(fin, [5, 99.5]) if fin.size else (-1, 1))
        ax.imshow(st, origin="lower", cmap="gray", vmin=vmin, vmax=vmax)
    ax.set_title(f"{t}: z={zt[t]:.1f}{' M' if masked[t] else ''}", fontsize=8)
    ax.axhline(r, color="c", lw=0.3); ax.axvline(r, color="c", lw=0.3)
    ax.set_xticks([]); ax.set_yticks([])
ax = fig.add_subplot(3, 7, (19, 21))
ax.axhline(0, color="k", lw=0.5)
ax.plot(dt * 24, zt, "o-")
ax.plot((dt * 24)[masked], zt[masked], "rx", label="masked in sweep")
ax.set_xlabel("hours from mid-night"); ax.set_ylabel("per-bin z"); ax.legend(fontsize=7)
plt.tight_layout(); plt.savefig(a.out + "_bins.png", dpi=110); plt.close()
print("saved", a.out + "_bins.png")
