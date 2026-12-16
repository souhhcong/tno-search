"""Re-score KBMOD trajectories with the CPU pipeline's robust statistic.

KBMOD's likelihood is a plain stacked SNR, so static residuals (bright-star halos,
over-subtracted galaxies) that hit a trajectory on a few nights give it a heavy-tailed
null. Here every distinct KBMOD trajectory (search and null, outside bright-star zones)
is evaluated on the local nightly matched-filter maps (nightly_fakes40.npz, same 0.5"
grid and reference epoch) with the drop-two-strongest-nights robust SNR. The maximum
over null trajectories sets the threshold; fakes give the completeness.

usage: python -I scripts/kbmod_compare/kbmod_vet.py [results_dir] [n_top]
"""
import glob
import json
import os
import sys

import numpy as np
from astropy.table import Table, vstack
from scipy.spatial import cKDTree
from pathlib import Path
sys.path.insert(0, str(next(p for p in Path(__file__).resolve().parents if p.name == "scripts")))
import codepaths  # noqa: E402

codepaths.add()
import kbmod_evaluate as ke  # noqa: E402
from s2_common import PIX, WORK, offsets  # noqa: E402

RES = sys.argv[1] if len(sys.argv) > 1 else "data/kbmod_compare/kbmod_results"
NTOP = int(sys.argv[2]) if len(sys.argv) > 2 else 600
DROP = 2

z = np.load(f"{WORK}/nightly_fakes40.npz")
mjd_n, psi, phi, REF = z["mjd"], z["psi"], z["phi"], float(z["ref"])
NN, H, W = psi.shape
cx, cy = W / 2 - 0.5, H / 2 - 0.5
wcs = ke.grid_wcs()


def robust(x_ref, y_ref, dist, vx, vy, sign):
    """robust SNR and per-night SNRs for a KBMOD trajectory (parallax-removed frame of its slice)"""
    e0, n0 = -(x_ref - cx) * PIX, (y_ref - cy) * PIX
    o = offsets(mjd_n, REF, 1.0 / dist, (-vx * PIX, vy * PIX))
    xs = np.rint(cx - (e0 + o[:, 0]) / PIX).astype(int)
    ys = np.rint(cy + (n0 + o[:, 1]) / PIX).astype(int)
    ps, fs = [], []
    for n in range(NN):
        if 0 <= xs[n] < W and 0 <= ys[n] < H and phi[n, ys[n], xs[n]] > 0:
            ps.append(sign * psi[n, ys[n], xs[n]])
            fs.append(phi[n, ys[n], xs[n]])
    ps, fs = np.array(ps), np.array(fs)
    if len(ps) <= DROP + 2:
        return -np.inf, len(ps)
    keep = np.argsort(ps / np.sqrt(fs))[:-DROP]
    return float(ps[keep].sum() / np.sqrt(fs[keep].sum())), len(ps)


def top_unique(t, n, r_px=6.0):
    """highest-likelihood row per position (greedy suppression within r_px), up to n rows"""
    t = t[np.argsort(-np.asarray(t["likelihood"], float))]
    pts = np.c_[np.asarray(t["x_ref"], float), np.asarray(t["y_ref"], float)]
    tree = cKDTree(pts)
    alive = np.ones(len(t), bool)
    keep = []
    for i in range(len(t)):
        if alive[i]:
            keep.append(i)
            alive[tree.query_ball_point(pts[i], r_px)] = False
            if len(keep) >= n:
                break
    return t[keep]


def main():
    stars = Table.read(f"{RES}/gaia_bright.ecsv")
    sx, sy = wcs.world_to_pixel_values(np.asarray(stars["ra"]), np.asarray(stars["dec"]))
    srad = ke.star_radius_arcsec(np.asarray(stars["g"])) / PIX
    fakes = json.load(open(f"{WORK}/fakes.json"))
    fx = np.array([cx - f["e0"] / PIX for f in fakes])
    fy = np.array([cy + f["n0"] / PIX for f in fakes])

    tabs = {}
    for sign in (+1, -1):
        t = vstack([Table.read(f) for f in sorted(glob.glob(f"{RES}/slices/{sign:+d}_*.ecsv"))])
        x, y = np.asarray(t["x_ref"], float), np.asarray(t["y_ref"], float)
        m = np.zeros(len(t), bool)
        for a, b, r in zip(sx, sy, srad):
            m |= np.hypot(x - a, y - b) < r
        tabs[sign] = t[~m]

    # every trajectory at a given position is scored, best kept: KBMOD's top-likelihood row
    # need not be the best robust one when an artefact inflates a few nights
    def score_table(t, sign, nmax_per_pos=8):
        u = top_unique(t, NTOP)
        tree = cKDTree(np.c_[np.asarray(t["x_ref"], float), np.asarray(t["y_ref"], float)])
        out = []
        for r in u:
            idx = tree.query_ball_point([r["x_ref"], r["y_ref"]], 4.0)
            sub = t[idx]
            sub = sub[np.argsort(-np.asarray(sub["likelihood"], float))][:nmax_per_pos]
            best = max((robust(s["x_ref"], s["y_ref"], s["dist_au"], s["vx"], s["vy"], sign) + (s,) for s in sub),
                       key=lambda q: q[0])
            out.append(best)
        return out

    null = score_table(tabs[-1], -1)
    null_rob = np.array([q[0] for q in null])
    thr = float(np.max(null_rob))
    print(f"null: {len(null)} distinct positions scored; robust SNR max {thr:.2f}, "
          f"99th pct {np.percentile(null_rob, 99):.2f}")

    # fakes: best robust score among KBMOD trajectories within 2" of the fake's reference position
    t = tabs[+1]
    xr, yr = np.asarray(t["x_ref"], float), np.asarray(t["y_ref"], float)
    fk = []
    for i, f in enumerate(fakes):
        idx = np.where(np.hypot(xr - fx[i], yr - fy[i]) * PIX < 2.0)[0]
        idx = idx[np.argsort(-np.asarray(t["likelihood"][idx], float))][:8]
        best = max((robust(t["x_ref"][j], t["y_ref"][j], t["dist_au"][j], t["vx"][j], t["vy"][j], +1)[0] for j in idx),
                   default=-np.inf)
        fk.append((f["mag"], 1 / f["inv_d"], best))
    fk = np.array(fk)
    rec = fk[:, 2] > thr
    print(f"fakes recovered (robust > {thr:.2f}): {rec.sum()}/{len(fakes)}")
    comp = []
    for lo in np.arange(22.5, 25.5, 0.5):
        s = (fk[:, 0] >= lo) & (fk[:, 0] < lo + 0.5)
        comp.append(dict(lo=float(lo), hi=float(lo + 0.5), n=int(s.sum()), rec=int(rec[s].sum())))
        print(f"  {lo:.1f}-{lo + 0.5:.1f} mag: {rec[s].sum()}/{s.sum()}  "
              f"(robust {', '.join(f'{v:.1f}' for v in fk[s, 2])})")

    # search: exclude anything whose trajectory comes within 3" of a fake on any night
    srch = score_table(t, +1)
    cands = []
    for rob, nn, s in srch:
        o = offsets(mjd_n, REF, 1.0 / s["dist_au"], (-s["vx"] * PIX, s["vy"] * PIX))
        e0, n0 = -(s["x_ref"] - cx) * PIX, (s["y_ref"] - cy) * PIX
        near_fake = False
        for f in fakes:
            of = offsets(mjd_n, REF, f["inv_d"], (f["ve"], f["vn"]))
            d = np.hypot((e0 + o[:, 0]) - (f["e0"] + of[:, 0]), (n0 + o[:, 1]) - (f["n0"] + of[:, 1]))
            near_fake |= bool(d.min() < 3.0)
        if not near_fake:
            ra, dec = wcs.pixel_to_world_values(float(s["x_ref"]), float(s["y_ref"]))
            cands.append(dict(robust=rob, n_nights=nn, likelihood=float(s["likelihood"]), ra=float(ra), dec=float(dec),
                              dist_au=float(s["dist_au"]), vx=float(s["vx"]), vy=float(s["vy"]),
                              obs_count=int(s["obs_count"]), flux=float(s["flux"])))
    cands.sort(key=lambda c: -c["robust"])
    above = [c for c in cands if c["robust"] > thr]
    print(f"search: {len(srch)} distinct positions scored, {len(cands)} not fake-related; "
          f"{len(above)} with robust SNR above the null maximum")
    for c in cands[:10]:
        print(f"  robust {c['robust']:5.2f} (lh {c['likelihood']:5.1f}, obs {c['obs_count']}, nights {c['n_nights']}) "
              f"RA {c['ra']:.5f} Dec {c['dec']:+.5f} d={c['dist_au']:.0f} AU")
    json.dump(dict(null_robust_max=thr, null_robust_p99=float(np.percentile(null_rob, 99)), completeness=comp,
                   fakes=[dict(mag=float(a), dist_au=float(b), robust=float(c)) for a, b, c in fk],
                   candidates_above=above, top_candidates=cands[:50]),
              open(f"{RES}/vet.json", "w"), indent=1)


if __name__ == "__main__":
    main()
