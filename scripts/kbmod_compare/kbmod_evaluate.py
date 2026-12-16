"""Evaluate KBMOD Colab results for DES SN field S2.

Reads the per-slice tables downloaded from the Colab run, applies a bright-star exclusion
zone (radius scaled with Gaia G magnitude) symmetrically to search and null results,
sets the detection threshold from the null (negated-image) maximum, measures fake recovery
and lists surviving candidates.

usage: python -I scripts/kbmod_compare/kbmod_evaluate.py [results_dir]
"""
import glob
import json
import os
import sys

import numpy as np
from astropy.table import Table, vstack
from astropy.wcs import WCS
from scipy.spatial import cKDTree
from pathlib import Path
sys.path.insert(0, str(next(p for p in Path(__file__).resolve().parents if p.name == "scripts")))
import codepaths  # noqa: E402

codepaths.add()
from s2_common import FIELD_DEC, FIELD_RA, PIX, WORK, star_radius_arcsec  # noqa: E402

RES = sys.argv[1] if len(sys.argv) > 1 else "data/kbmod_compare/kbmod_results"
W, H = 2640, 1840
cx, cy = W / 2 - 0.5, H / 2 - 0.5


def grid_wcs():
    w = WCS(naxis=2)
    w.wcs.ctype = ["RA---TAN", "DEC--TAN"]
    w.wcs.crval = [FIELD_RA, FIELD_DEC]
    w.wcs.crpix = [W / 2 + 0.5, H / 2 + 0.5]
    w.wcs.cdelt = [-PIX / 3600, PIX / 3600]
    return w


def load(sign):
    files = sorted(glob.glob(f"{RES}/slices/{sign:+d}_*.ecsv"))
    return vstack([Table.read(f) for f in files]) if files else Table(), len(files)


def main():
    wcs = grid_wcs()
    res, nres = load(+1)
    null, nnull = load(-1)
    fakes = json.load(open(f"{WORK}/fakes.json"))
    stars = Table.read(f"{RES}/gaia_bright.ecsv")
    sx, sy = wcs.world_to_pixel_values(np.asarray(stars["ra"]), np.asarray(stars["dec"]))
    srad = star_radius_arcsec(np.asarray(stars["g"])) / PIX

    def near_star(t):
        if not len(t):
            return np.zeros(0, bool)
        x, y = np.asarray(t["x_ref"], float), np.asarray(t["y_ref"], float)
        m = np.zeros(len(t), bool)
        for a, b, r in zip(sx, sy, srad):
            m |= np.hypot(x - a, y - b) < r
        return m

    ms, mn = near_star(res), near_star(null)
    null_max_raw = float(np.max(null["likelihood"])) if len(null) else 0.0
    null_max = float(np.max(null["likelihood"][~mn])) if (~mn).any() else 0.0
    thresh = max(7.0, null_max)
    print(f"{nres} search slices ({len(res)} rows), {nnull} null slices ({len(null)} rows)")
    print(f"null max likelihood: {null_max_raw:.2f} raw, {null_max:.2f} outside bright-star zones "
          f"-> threshold {thresh:.2f}")

    xr, yr, lh = (np.asarray(res[c], float) for c in ("x_ref", "y_ref", "likelihood"))
    f_mag = np.array([f["mag"] for f in fakes])
    best = np.full(len(fakes), -np.inf)
    is_fake = np.zeros(len(res), bool)
    for i, f in enumerate(fakes):
        r = np.hypot(xr - (cx - f["e0"] / PIX), yr - (cy + f["n0"] / PIX)) * PIX
        m = r < 2.0
        if m.any():
            best[i] = lh[m].max()
        is_fake |= r < 10.0
    rec = best >= thresh
    print(f"fakes recovered above threshold: {rec.sum()}/{len(fakes)}")
    bins = np.arange(22.5, 26.01, 0.5)
    comp = []
    for lo, hi in zip(bins[:-1], bins[1:]):
        sel = (f_mag >= lo) & (f_mag < hi)
        if sel.any():
            comp.append(dict(lo=float(lo), hi=float(hi), n=int(sel.sum()), rec=int(rec[sel].sum())))
            print(f"  {lo:.1f}-{hi:.1f} mag: {rec[sel].sum()}/{sel.sum()}")

    c = res[(lh >= thresh) & ~is_fake & ~ms]
    c.sort("likelihood", reverse=True)
    # greedy non-maximum suppression within 3" (rows are sorted by likelihood)
    pts = np.c_[np.asarray(c["x_ref"], float), np.asarray(c["y_ref"], float)]
    tree = cKDTree(pts) if len(c) else None
    alive = np.ones(len(c), bool)
    keep = []
    for i in range(len(c)):
        if alive[i]:
            keep.append(i)
            alive[tree.query_ball_point(pts[i], 3.0 / PIX)] = False
    c = c[keep]
    ra, dec = wcs.pixel_to_world_values(np.asarray(c["x_ref"], float), np.asarray(c["y_ref"], float))
    c["ra_ref"], c["dec_ref"] = ra, dec
    n_star = int(((lh >= thresh) & ~is_fake & ms).sum())
    print(f"{len(c)} candidate(s) above threshold (not fakes, outside star zones); "
          f"{n_star} above-threshold rows fell in bright-star zones")
    if len(c):
        print(c["ra_ref", "dec_ref", "likelihood", "flux", "dist_au", "vx", "vy", "obs_count"][:20])
    c.write(f"{RES}/candidates.ecsv", overwrite=True)
    json.dump(dict(threshold=thresh, null_max_raw=null_max_raw, null_max_masked=null_max,
                   n_search_slices=nres, n_null_slices=nnull, completeness=comp,
                   fakes=[dict(mag=float(m), dist_au=float(1 / f["inv_d"]), best_lh=float(b), recovered=bool(r))
                          for m, f, b, r in zip(f_mag, fakes, best, rec)],
                   n_candidates=len(c)),
              open(f"{RES}/evaluation.json", "w"), indent=1)


if __name__ == "__main__":
    main()
