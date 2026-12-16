"""Picture and animation of a candidate's motion during one night, from a cutout cube built by ztf_pilot_prep.py.
The night is split into chunks; each chunk is stacked along the measured motion (so the object is sharp at the
chunk's mid-time) and drawn in a FIXED sky frame, so the dot visibly moves from chunk to chunk.

Usage: python scripts/show_motion.py --npz CUBE --ra RA --dec DEC --mjd MJD --ve VE --vn VN --chunks 4 --out PREFIX
"""
import argparse, sys, os
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib import animation
from astropy.io import fits
from astropy.wcs import WCS
from astropy.time import Time
from scipy import ndimage
sys.path.insert(0, os.path.dirname(__file__))
import ztf_sweep as sw

ap = argparse.ArgumentParser()
for k in ("npz", "out"): ap.add_argument(f"--{k}", required=True)
for k in ("ra", "dec", "mjd", "ve", "vn"): ap.add_argument(f"--{k}", type=float, required=True)
ap.add_argument("--chunks", type=int, default=4)
ap.add_argument("--half", type=int, default=24, help="half-size of the displayed box, pixels (1 px ~ 1 arcsec)")
ap.add_argument("--title", default="")
a = ap.parse_args()

z = np.load(a.npz)
diff = z["diff"].astype(np.float32); sig = z["sigma"].astype(np.float32)
mjd = z["mjd"].astype(np.float64); mjd_mid = float(z["mjd_mid"]); dt = mjd - mjd_mid
wcs = WCS(fits.Header.fromstring(str(z["wcs_header"]), sep="\n"))
J = sw.wcs_sky_vel_to_pix(wcs, *diff.shape[1:])
vx, vy = J @ np.array([a.ve, a.vn])
cosd = np.cos(np.radians(a.dec))
x0, y0 = [float(v) for v in wcs.world_to_pixel_values(a.ra + a.ve * (mjd_mid - a.mjd) / 3600 / cosd,
                                                       a.dec + a.vn * (mjd_mid - a.mjd) / 3600)]
T = len(dt); groups = np.array_split(np.arange(T), a.chunks)
fw = float(np.nanmedian(z["fwhm"])) if "fwhm" in z.files else 2.8
H = a.half; cx, cy = int(round(x0)), int(round(y0))

def chunk_image(idx):
    tc = float(np.mean(dt[idx])); acc = np.zeros_like(diff[0]); n = np.zeros_like(diff[0])
    for t in idx:
        im = np.nan_to_num(diff[t] / sig[t]); ok = np.isfinite(diff[t]).astype(np.float32)
        sh = (-(vy * (dt[t] - tc)), -(vx * (dt[t] - tc)))  # align this frame to the chunk mid-time
        acc += ndimage.shift(im * ok, sh, order=1); n += ndimage.shift(ok, sh, order=1)
    img = np.where(n > 0.5 * len(idx), acc / np.maximum(n, 1e-6) * np.sqrt(n), np.nan)  # in units of sigma
    img = ndimage.gaussian_filter(np.nan_to_num(img), fw / 2.355)  # light PSF smoothing for the eye
    return tc, img[cy - H:cy + H + 1, cx - H:cx + H + 1]

chunks = [chunk_image(g) for g in groups]
allimg = chunk_image(np.arange(T))[1]
s = np.std(np.concatenate([c[1].ravel() for c in chunks])); vmin, vmax = -1.5 * s, 4.5 * s
pos = [(x0 + vx * tc - cx + H, y0 + vy * tc - cy + H) for tc, _ in chunks]
utc = lambda tc: Time(mjd_mid + tc, format="mjd").datetime.strftime("%H:%M UT")

# Still figure: chunks side by side in the same sky frame, plus the full-night track stack
fig, ax = plt.subplots(1, a.chunks + 1, figsize=(3.2 * (a.chunks + 1), 3.9))
for k, (tc, im) in enumerate(chunks):
    ax[k].imshow(im, origin="lower", cmap="gray", vmin=vmin, vmax=vmax)
    for j, (px, py) in enumerate(pos):
        ax[k].plot(px, py, "o", mfc="none", mec="tab:orange" if j == k else (1, 1, 1, 0.25), ms=13, mew=1.4 if j == k else 0.8)
    ax[k].set_title(f"{utc(tc)}  (~{len(groups[k])*10} frames)", fontsize=9)
    ax[k].set_xticks([]); ax[k].set_yticks([])
ax[-1].imshow(allimg, origin="lower", cmap="gray", vmin=-1.5 * np.std(allimg), vmax=4.5 * np.std(allimg))
ax[-1].plot([p[0] for p in pos], [p[1] for p in pos], "-", color="tab:orange", lw=0.8)
ax[-1].set_title("whole night, stacked on the track", fontsize=9); ax[-1].set_xticks([]); ax[-1].set_yticks([])
# scale bar 10" and compass (pixel axes are close to east/north; draw from WCS)
for axx in ax:
    axx.plot([3, 13], [3, 3], "w-", lw=2); axx.text(8, 5, '10"', color="w", ha="center", fontsize=8)
e = J @ np.array([1.0, 0.0]); n_ = J @ np.array([0.0, 1.0]); e /= np.hypot(*e); n_ /= np.hypot(*n_)
ax[0].annotate("", xy=(2 * H - 6 + 7 * e[0], 6 + 7 * e[1]), xytext=(2 * H - 6, 6), arrowprops=dict(arrowstyle="->", color="w"))
ax[0].annotate("", xy=(2 * H - 6 + 7 * n_[0], 6 + 7 * n_[1]), xytext=(2 * H - 6, 6), arrowprops=dict(arrowstyle="->", color="w"))
ax[0].text(2 * H - 6 + 9 * e[0], 6 + 9 * e[1], "E", color="w", fontsize=8, ha="center", va="center")
ax[0].text(2 * H - 6 + 9 * n_[0], 6 + 9 * n_[1], "N", color="w", fontsize=8, ha="center", va="center")
fig.suptitle(a.title or "Candidate motion during one night (fixed sky frame; each panel stacks ~1/%d of the night)" % a.chunks, fontsize=10)
plt.tight_layout(); plt.savefig(a.out + "_motion.png", dpi=110); plt.close()

# Animation: same chunks, looping
fig, axx = plt.subplots(figsize=(4.2, 4.5))
im0 = axx.imshow(chunks[0][1], origin="lower", cmap="gray", vmin=vmin, vmax=vmax)
mk, = axx.plot([], [], "o", mfc="none", mec="tab:orange", ms=14, mew=1.4)
trail, = axx.plot([], [], ":", color="tab:orange", lw=1)
ttl = axx.set_title(""); axx.set_xticks([]); axx.set_yticks([])
axx.plot([3, 13], [3, 3], "w-", lw=2); axx.text(8, 5, '10"', color="w", ha="center", fontsize=8)
def upd(k):
    tc, im = chunks[k]; im0.set_data(im); mk.set_data([pos[k][0]], [pos[k][1]])
    trail.set_data([p[0] for p in pos[:k + 1]], [p[1] for p in pos[:k + 1]]); ttl.set_text(f"2024-01-08  {utc(tc)}")
    return im0, mk, trail, ttl
animation.FuncAnimation(fig, upd, frames=len(chunks), interval=900).save(a.out + "_motion.gif", writer="pillow", dpi=90)
print("moved %.1f px (%.1f arcsec) over %.1f h; saved %s_motion.png/.gif" % (np.hypot(pos[-1][0] - pos[0][0], pos[-1][1] - pos[0][1]),
      np.hypot(a.ve, a.vn) * (chunks[-1][0] - chunks[0][0]), (chunks[-1][0] - chunks[0][0]) * 24, a.out))
