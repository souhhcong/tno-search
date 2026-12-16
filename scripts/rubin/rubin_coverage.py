"""Does the predicted region hold the object? Simulated objects seen on the same Rubin nights as a real link.

    .venv/bin/python -B -m scripts.rubin.rubin_coverage --link 0 --count 200

For each simulated object (random bound orbit through the link's first position, 250-1500 AU):
1. True positions on the link's three Rubin times, from the X05 site, by common.orbits.integrate_gravity: the
   integrator checked against real KBOs, separate from the fitting code.
2. Noise as in the link: each detection's own error, plus 0.03 arcsec per night.
3. The same fit (rubin_backsearch.fit) and the same orbit samples (rubin_orbit.sample_directions).
4. Truth at the DECam epochs searched, from W84, compared with the searched region: the convex hull of the
   samples widened by one FWHM. Also the linear 95% ellipse (rubin_orbit.regions).
Writes data/rubin/rubin_check/link{N}/coverage.json.
"""
from __future__ import annotations

import argparse
import json

import numpy as np

from scripts.rubin.rubin_check import BACK, OUT, detections

EPOCHS = {"2025-05-24 r": (None, 0.83), "2021-08-09 night": (None, 4 * 0.263)}  # (mjd_tai, pad arcsec)


def hull_distance(pts: np.ndarray, p: np.ndarray) -> float:
    """0 inside the convex hull of pts, else the distance to it (same units)."""
    from scipy.spatial import ConvexHull, Delaunay

    if Delaunay(pts).find_simplex(p[None])[0] >= 0:
        return 0.0
    h = pts[ConvexHull(pts).vertices]
    a, b = h, np.roll(h, -1, axis=0)
    ab = b - a
    t = np.clip(((p - a) * ab).sum(1) / np.maximum((ab * ab).sum(1), 1e-30), 0, 1)
    return float(np.min(np.linalg.norm(a + t[:, None] * ab - p, axis=1)))


def plane(ra, dec, ra0, dec0):
    """Arcsec east and north of (ra0, dec0), gnomonic."""
    a, d, a0, d0 = map(np.radians, (ra, dec, ra0, dec0))
    c = np.sin(d0) * np.sin(d) + np.cos(d0) * np.cos(d) * np.cos(a - a0)
    x = np.cos(d) * np.sin(a - a0) / c
    y = (np.cos(d0) * np.sin(d) - np.sin(d0) * np.cos(d) * np.cos(a - a0)) / c
    return np.degrees(x) * 3600, np.degrees(y) * 3600


def run(index: int, count: int, seed: int = 20261217):
    import pandas as pd

    from scripts.common.orbits import MU, PULLS, integrate_gravity
    from scripts.rubin.rubin_backsearch import Detection, fit
    from scripts.common.rubin_orbit import Observation, regions, sample_directions, site_position

    d = OUT / f"link{index}"
    entry = json.load(open(BACK))[index]
    dets, meta = detections(entry)
    plan = json.load(open(d / "plan.json"))
    rexp = next(e for e in plan["exposures"] if e["band"] == "r")
    hist = pd.read_csv(d / "history_exposures.csv")
    night = hist[hist.caldat == "2021-08-09"].mjd
    epochs = {"2025-05-24 r": (float(rexp["mjd_tai"]), 0.83), "2021-08-09 night": (float(np.median(night)), 4 * 0.263)}
    t_rubin = np.array([x.mjd_tai for x in dets])
    rubin_sites = [site_position("X05", float(t)) for t in t_rubin]
    decam_sites = {k: site_position("W84", v[0]) for k, v in epochs.items()}
    ref_tdb = rubin_sites[0][0]
    gm = MU * sum(PULLS.values())
    rng = np.random.default_rng(seed)
    u0 = np.array([np.cos(np.radians(dets[0].dec)) * np.cos(np.radians(dets[0].ra)),
                   np.cos(np.radians(dets[0].dec)) * np.sin(np.radians(dets[0].ra)), np.sin(np.radians(dets[0].dec))])
    rows = []
    for k in range(count):
        dist = float(np.exp(rng.uniform(np.log(250), np.log(1500))))
        r0 = rubin_sites[0][1] + dist * u0
        vesc = np.sqrt(2 * gm / np.linalg.norm(r0))
        v = rng.normal(size=3)
        v0 = v / np.linalg.norm(v) * vesc * rng.uniform(0, 0.95) ** (1 / 3)  # uniform in the bound velocity ball
        ra, dec = integrate_gravity(r0, v0, ref_tdb, np.array([s[0] for s in rubin_sites]), np.array([s[1] for s in rubin_sites]))
        sim = []
        for j, x in enumerate(dets):
            sys_ = rng.normal(0, 0.03, 2)
            e, n = rng.normal(0, x.sigma, 2) + sys_
            sim.append(Detection(x.mjd_tai, float(ra[j] + e / 3600 / np.cos(np.radians(dec[j]))), float(dec[j] + n / 3600),
                                 x.sigma, x.night))
        got = fit(sim, "cpu")
        row = dict(k=k, dist=dist, vfrac=float(np.linalg.norm(v0) / vesc), ok=got is not None)
        if got is None:
            rows.append(row)
            continue
        model, frame, orbit = got
        row.update(chi2=float(orbit.residual_chi2), fit_dist=float(1 / orbit.state[4]), bound=bool(orbit.bound))
        obs = [Observation.make(frame, "W84", v[0], 0.0, 0.0, 0.1, "decam") for v in epochs.values()]
        try:
            draws = list(sample_directions(model, orbit, obs, np.random.default_rng(20261215), count=2048))
        except (ValueError, RuntimeError) as ex:
            row["error"] = str(ex)[:80]
            rows.append(row)
            continue
        lin = list(regions(model, orbit, obs))
        for (name, (t, pad)), dirs, reg in zip(epochs.items(), draws, lin, strict=True):
            los = dirs @ model.frame
            sra = np.degrees(np.arctan2(los[:, 1], los[:, 0])) % 360
            sdec = np.degrees(np.arcsin(np.clip(los[:, 2], -1, 1)))
            tra, tdec = integrate_gravity(r0, v0, ref_tdb, np.array([decam_sites[name][0]]), np.array([decam_sites[name][1]]))
            ra0, dec0 = float(np.median(sra)), float(np.median(sdec))
            x, y = plane(sra, sdec, ra0, dec0)
            tx, ty = plane(tra, tdec, ra0, dec0)
            p = np.array([tx[0], ty[0]])
            gap = hull_distance(np.c_[x, y], p)
            gap1024 = hull_distance(np.c_[x[:1024], y[:1024]], p)  # rubin_epoch built the 2021 region from 1024
            # Linear ellipse, in the same plane.
            cx, cy = plane(np.array([reg["ra"]]), np.array([reg["dec"]]), ra0, dec0)
            q = p - np.array([cx[0], cy[0]])
            m2 = float(q @ np.linalg.inv(reg["cov"]) @ q)
            row[name] = dict(gap=gap, gap1024=gap1024, inside=bool(gap <= pad), m2_linear=m2,
                             length=float(np.ptp(x)), offset=float(np.hypot(*(p - [np.median(x), np.median(y)]))))
        rows.append(row)
        if (k + 1) % 20 == 0:
            done = [r for r in rows if "2025-05-24 r" in r]
            print(f"{k + 1}: " + ", ".join(f"{n} {np.mean([r[n]['inside'] for r in done]):.3f}" for n in epochs), flush=True)
    json.dump(dict(epochs={k: v[0] for k, v in epochs.items()}, rows=rows, real_chi2=None), open(d / "coverage.json", "w"),
              indent=1, default=float)
    done = [r for r in rows if "2025-05-24 r" in r]
    print(f"{len(rows)} simulated, {sum(r['ok'] for r in rows)} fitted, {len(done)} sampled")
    for n, (_, pad) in epochs.items():
        g = np.array([r[n]["gap"] for r in done])
        m2 = np.array([r[n]["m2_linear"] for r in done])
        g1 = np.array([r[n]["gap1024"] for r in done])
        print(f"{n}: truth in hull of 1024 samples +{pad:.2f}\" {np.mean(g1 <= pad):.3f}")
        print(f"{n}: truth in hull+{pad:.2f}\" {np.mean(g <= pad):.3f}; outside by median {np.median(g[g > pad]) if (g > pad).any() else 0:.1f}\" "
              f"(max {g.max():.0f}\"); in linear 95% ellipse {np.mean(m2 <= 5.99):.3f}")
    chi = np.array([r["chi2"] for r in rows if "chi2" in r])
    print(f"fit chi2 of simulated objects: median {np.median(chi):.2f}, 95th percentile {np.quantile(chi, .95):.2f}, "
          f"share above the real link's 5.80: {np.mean(chi >= 5.8):.3f}")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--link", type=int, default=0)
    ap.add_argument("--count", type=int, default=200)
    a = ap.parse_args()
    run(a.link, a.count)


if __name__ == "__main__":
    main()
