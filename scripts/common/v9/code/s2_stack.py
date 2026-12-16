"""Shift-and-stack the nightly matched-filter maps along physical trajectories.

Trajectory = parallax path for distance 1/inv_d (D_MIN..D_MAX AU) plus a linear
orbital drift limited in magnitude by the distance-dependent escape speed. Offsets are quantised to the
search pixel (1"), duplicates removed. For every search pixel we keep the best
score over the seed grid, capping nightly SNR at ±4 by default. The default
search refits peaks at native resolution, then subpixel precision, and tests for extended emission.
Runs on +psi (search) and -psi (null: no real source can produce a negative
stack, so its peak distribution measures the false-alarm rate).
Usage: s2_stack.py <nightly.npz> [--plain | --capped | --refined]
"""
import json
import os
import sys
import time

import numpy as np
from astropy.wcs import WCS

sys.path.insert(0, os.path.dirname(__file__))
from s2_common import BOX_ARCMIN, FIELD_DEC, FIELD_RA, TARGET_FWHM, BLOCK, escape_speed, offsets, search_options, sky_path

from fast_stack import CAP, prepare, search
from refine import extended, grid_tracks, refine, subpixel

SPIX = 1.0  # search pixel, arcsec (maps subsampled 2x from 0.5")

args, fn, WORK, tag = search_options(__doc__)
z = np.load(fn)
mjd, ref, pix = z["mjd"], float(z["ref"]), float(z["pix"])
step = int(round(SPIX / pix))
full_p, full_f = z["psi"], z["phi"]
psi, phi = full_p[:, ::step, ::step], full_f[:, ::step, ::step]
N, H, W = psi.shape
half = int(BOX_ARCMIN * 30 / SPIX)
c_full = (int(z["nx"]) / 2 - 0.5, int(z["ny"]) / 2 - 0.5)   # grid centre, 0.5" pixels (x, y)
cx, cy = c_full[0] / step, c_full[1] / step                   # in search pixels (fractional)
half = int(BOX_ARCMIN * 30 / SPIX)
grid = WCS(naxis=2)
grid.wcs.ctype = ["RA---TAN", "DEC--TAN"]
grid.wcs.crval = [FIELD_RA, FIELD_DEC]
grid.wcs.crpix = [int(z["nx"]) / 2 + 0.5, int(z["ny"]) / 2 + 0.5]
grid.wcs.cdelt = [-pix / 3600, pix / 3600]

prepared = prepare(psi, phi, None if args.plain else CAP)
out = dict(mode=tag.split("_")[0], metric="score", boxes=[], candidates=[], null=[])


def search_box(bi, bj):
    """Search one 10' box (bi west-to-x, bj north) of the prepared block with paths for its own sky position."""
    x0 = int(round(cx + (bi-(BLOCK-1)/2)*2*half)) - half
    y0 = int(round(cy + (bj-(BLOCK-1)/2)*2*half)) - half
    covered = float(((phi[:, y0:y0+2*half, x0:x0+2*half] > 0).sum(0) >= 5).mean())
    if covered == 0:
        print(f"box {bi} {bj}: fewer than five nights, skipped", flush=True)
        return
    centre = (x0+half)*step, (y0+half)*step
    box_ra, box_dec = (float(a) for a in grid.all_pix2world(*centre, 0))

    def parallax(inv):
        if BLOCK == 1:
            return offsets(mjd, ref, inv)
        x, y = grid.all_world2pix(*sky_path(mjd, ref, inv, (0., 0.), box_ra, box_dec), 0)
        return np.column_stack((centre[0]-x, y-centre[1]))*pix   # east, north arcsec in the block plane

    # ---- trajectory grid ------------------------------------------------------
    dt = mjd - ref
    offs, params, models = grid_tracks(mjd, ref, SPIX, 1.25*SPIX if args.wide else SPIX if args.refine else 0.5*SPIX, parallax)
    print(f"{len(offs)} unique trajectories")
    # bounds check
    mx = np.abs(offs[:, 0, :]).max(), np.abs(offs[:, 1, :]).max()
    assert x0 - mx[0] >= 0 and x0 + 2 * half + mx[0] <= W and y0 - mx[1] >= 0 and y0 + 2 * half + mx[1] <= H, "grid too small"


    def peaks(best, thr, r=4):
        from scipy import ndimage
        mxf = ndimage.maximum_filter(best, size=2 * r + 1)
        yy, xx = np.nonzero((best == mxf) & (best >= thr))
        return sorted(zip(best[yy, xx], yy, xx), reverse=True)


    t0 = time.perf_counter()
    res = search(*prepared, offs, x0, y0, 2*half, 2*half,
                 threads=int(os.environ.get("S2_THREADS", "8")))
    print(f"both signs in {time.perf_counter()-t0:.2f}s", flush=True)
    # Use the same reference-position exclusion zones and consistency test for both signs.
    excluded = np.zeros((2*half, 2*half), bool)
    if not args.plain:
        from astropy.table import Table
        from s2_common import star_radius_arcsec
        from scipy.stats import chi2

        if not args.wide:
            stars = Table.read("data/kbmod_compare/kbmod_results/gaia_bright.ecsv")
            sx, sy = grid.world_to_pixel_values(stars["ra"], stars["dec"])
            for x, y, r in zip(sx/step-x0, sy/step-y0, star_radius_arcsec(stars["g"])/SPIX):
                l, h = max(0, int(x-r)), min(2*half, int(x+r)+1)
                a, b = max(0, int(y-r)), min(2*half, int(y+r)+1)
                if l < h and a < b:
                    excluded[a:b, l:h] |= (np.arange(l,h)-x)**2 + (np.arange(a,b)[:,None]-y)**2 < r*r
        limits = chi2.isf(0.001, np.arange(N+1))


    def seeds(sign):
        best, arg = res[sign]
        found = peaks(np.where(excluded, -np.inf, best), 5.0)
        if not args.refine:
            for score, y, x in found:
                t = arg[y,x]
                loc = (np.arange(N), y0+y+offs[t,1], x0+x+offs[t,0])
                yield score, ((x0+x)*step, (y0+y)*step), params[t], sign*psi[loc], phi[loc]
            return
        for start in range(0, len(found), 512):
            _, y, x = zip(*found[start:start+512])
            t = arg[y, x]
            xy = np.column_stack((np.array(x)+x0, np.array(y)+y0))*step
            velocity = params[t, 1:]*[-1, 1]
            vmax = escape_speed(params[t, 0])
            scores, positions, vel, ps, fs, tracks = refine(full_p, full_f, dt, pix, xy, models[t], velocity, sign, vmax)
            if args.wide:
                path = models[t] + (vel-velocity)[..., None]*dt
                scores, positions, vel, ps, fs, tracks = subpixel(full_p, full_f, dt, pix, positions, path, vel, sign, vmax=vmax)
            scores[extended(full_p, full_f, tracks, pix, sign, TARGET_FWHM, 0.2 if args.wide else 1/3)] = -np.inf
            if args.wide:
                from polish import polish
                polished_paths = models[t] + (vel-velocity)[..., None]*dt
                polish(full_p, full_f, dt, pix, scores, positions, vel, polished_paths, ps, fs,
                       tracks, sign, limits, TARGET_FWHM, vmax)
            for score, pos, v, param, p, f in zip(scores, positions, vel, params[t], ps, fs):
                xx, yy = np.rint(pos/step).astype(int) - [x0, y0]
                if 0 <= xx < 2*half and 0 <= yy < 2*half and not excluded[yy, xx] and score >= 5:
                    yield score, pos, (param[0], -v[0], v[1]), p, f


    def candidates(sign):
        for score, pos, param, p, f in seeds(sign):
            good = (f > 0) & np.isfinite(p) & np.isfinite(f)
            p, f = p[good].astype(float), f[good].astype(float)
            if len(p) < 5:
                continue
            sn = p / np.sqrt(f)
            flux = p.sum()/f.sum()
            # Allow 25% fractional scatter for colour, rotation and grid mismatch.
            residual = sn - flux*np.sqrt(f)
            chisq = np.sum(residual**2 / (1 + 0.25**2 * flux**2 * f))
            if not args.plain and chisq > limits[len(p)-1]:
                continue
            keep = np.argsort(sn)[:-2]
            robust = p[keep].sum()/np.sqrt(f[keep].sum())
            pn = np.full(N, np.nan)
            pn[good] = sn
            ra, dec = grid.all_pix2world([pos[0]], [pos[1]], 0)
            inv, ve, vn = param
            yield dict(score=float(score), snr=float(p.sum()/np.sqrt(f.sum())), robust_snr=float(robust),
                       ra=float(ra[0]), dec=float(dec[0]), mjd_ref=ref, dist_au=float(1/inv),
                       v_e=float(ve), v_n=float(vn), n_nights=len(p), n_pos=int((sn>1).sum()),
                       max_night_frac=float(sn.max()/sn.sum()) if sn.sum()>0 else 1,
                       per_night=[None if not np.isfinite(v) else round(float(v),2) for v in pn],
                       flux=float(flux), chisq=float(chisq))


    null = list(candidates(-1))
    cands = list(candidates(1))
    metric = "robust_snr" if args.plain else "score"
    if not null:
        print(f"box {bi} {bj}: no negative peaks, skipped", flush=True)
        return
    threshold = max(7.1, max(c[metric] for c in null))
    # Keep the detection statistic and astrometric measurement separate. Clipping
    # makes bright sources flat over several pixels, so fit their uncapped maps.
    if args.wide:
        selected = [c for c in cands if c[metric] > threshold]
        if selected:
            sky = np.array([[c["ra"], c["dec"]] for c in selected])
            xy = grid.all_world2pix(sky, 0)
            vel = np.array([[-c["v_e"], c["v_n"]] for c in selected])
            parallax = np.array([parallax(1/c["dist_au"]).T for c in selected])
            vmax = escape_speed([1/c["dist_au"] for c in selected])
            paths = parallax * np.array([[-1], [1]]) + vel[..., None]*dt
            _, fit, velocity, _, _, _ = subpixel(full_p, full_f, dt, pix, xy, paths, vel, 1, cap=None, vmax=vmax)
            for c, (ra, dec), (vx, vy) in zip(selected, grid.all_pix2world(fit, 0), velocity):
                c["astrometry"] = dict(ra=ra, dec=dec, v_e=-vx, v_n=vy)

    for c in cands:
        c["box"], c["threshold"] = [bi, bj], threshold
    out["boxes"].append(dict(box=[bi, bj], ra=box_ra, dec=box_dec, trajectories=len(offs), null_count=len(null),
                             null_max=max(c["score"] for c in null), threshold=threshold, covered=covered))
    for c in cands + null:
        for p in (c, c.get("astrometry", c)):
            if not np.hypot(p["v_e"],p["v_n"]) <= escape_speed(1/c["dist_au"])+1e-10:
                raise ValueError("trajectory exceeds escape limit")
    out.setdefault("controls", []).extend(null)
    out["candidates"] += cands
    out["null"] += sorted((c["score"] for c in null), reverse=True)[:50]
    print(f"box {bi} {bj}: {len(offs)} paths, {len(null)} null peaks, {len(cands)} positive peaks, "
          f"{sum(c[metric] > threshold for c in cands)} above {threshold:.3f}", flush=True)


for bj in range(BLOCK):
    for bi in range(BLOCK):
        search_box(bi, bj)
if not out["boxes"]:
    raise RuntimeError("no box could be searched")
out["threshold"] = max(b["threshold"] for b in out["boxes"])
out["null_max"] = max(b["null_max"] for b in out["boxes"])
name = os.path.join(WORK, f"candidates_{tag}.json")
with open(name, "w") as stream:
    json.dump(out, stream, indent=1)
print("wrote", name)
