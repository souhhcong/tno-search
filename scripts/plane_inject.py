"""Add simulated distant objects to the images of a field, then measure how many the whole search recovers.

make:  write fakes.json for a new run. score: report recovery by magnitude. Other detections are never printed.
"""

import json
import os
import sys
from pathlib import Path

import numpy as np
from known_query import ccd_wcs
from plane_coverage import earth

ROOT = Path(os.environ["PLANE_ROOT"])
OUT = ROOT / os.environ["PLANE_RUN"]
GM = 2.9591220828559115e-4
COLOR = dict(g=0.7, r=0.0, i=-0.3, z=-0.4)  # typical distant object, relative to r
COUNT, MAGS, DIST = 400, (18.5, 22.5), (28, 90)


def make():
    OUT.mkdir(exist_ok=False)
    plan = json.loads((ROOT / "plan.json").read_text())
    heads = {r[0]: json.loads((ROOT / f"raw/{r[0]}_hdr.json").read_text()) for r in plan}
    rng = np.random.default_rng(20261213)
    ra, dec = [], []
    for r in plan:
        for i, _ in r[3]:
            w, nx, ny = ccd_wcs(heads[r[0]][i])
            a, d = w.all_pix2world(nx / 2, ny / 2, 0)
            ra.append(a)
            dec.append(d)
    ra = rng.uniform(min(ra), max(ra), COUNT)
    dec = rng.uniform(min(dec), max(dec), COUNT)
    mag, dist = rng.uniform(*MAGS, COUNT), rng.uniform(*DIST, COUNT)
    mjd = np.array([r[1]["mjd_obs"] for r in plan])
    mid = mjd.mean()
    e0, m = earth(np.array([mid]))
    e = earth(mjd)[0]
    a, d = np.radians(ra), np.radians(dec)
    v = np.c_[np.cos(d) * np.cos(a), np.cos(d) * np.sin(a), np.sin(d)] @ m.T
    k = v @ e0[0]
    r0 = v * (-k + np.sqrt(k * k - e0[0] @ e0[0] + dist**2))[:, None] + e0[0]
    pole = np.c_[rng.normal(0, 0.25, (COUNT, 2)), np.ones(COUNT)]
    vel = np.cross(pole, r0)
    vel *= (np.sqrt(GM / dist) * rng.uniform(0.85, 1.15, COUNT) / np.linalg.norm(vel, axis=1))[:, None]
    ccd, where = {}, {}
    for r, t, earth_now in zip(plan, mjd, e, strict=True):
        dt = t - mid
        g = (r0 + vel * dt - 0.5 * GM * r0 / dist[:, None] ** 3 * dt**2 - earth_now) @ m
        g /= np.linalg.norm(g, axis=1)[:, None]
        x_ra, x_dec = np.degrees(np.arctan2(g[:, 1], g[:, 0])) % 360, np.degrees(np.arcsin(g[:, 2]))
        zero = heads[r[0]][0]["MAGZERO"]
        for i, ext in r[3]:
            w, nx, ny = ccd_wcs(heads[r[0]][i])
            x, y = w.all_world2pix(x_ra, x_dec, 0, quiet=True)
            for q in np.flatnonzero((x > 5) & (x < nx - 6) & (y > 5) & (y < ny - 6)):
                counts = 10 ** (0.4 * (zero - mag[q] - COLOR[r[1]["ifilter"][0]]))
                ccd.setdefault(f"{r[0]}_{ext}", []).append([float(x[q]), float(y[q]), float(counts)])
                where.setdefault(int(q), {}).setdefault(r[0][4:10], []).append([float(t), float(x_ra[q]), float(x_dec[q]), r[1]["ifilter"][0]])
    truth = [dict(mag=float(mag[q]), distance=float(dist[q]), seen=where.get(q, {})) for q in range(COUNT)]
    (OUT / "fakes.json").write_text(json.dumps(dict(ccd=ccd, truth=truth)))
    print(COUNT, "simulated objects,", sum(len(t["seen"]) >= 4 for t in truth), "imaged on at least 4 nights")


def score():
    truth = json.loads((OUT / "fakes.json").read_text())["truth"]
    trans = json.loads((OUT / "transients.json").read_text())
    links = [r for r in json.loads((OUT / "links.json").read_text())["links"] if r["accepted"]] if (OUT / "links.json").exists() else []
    pos = {n: np.array([[r["mjd"], r["ra"], r["dec"], len(r["mags"])] for r in rows]).reshape(-1, 4) for n, rows in trans.items()}
    rows = []
    for t in truth:
        if len(t["seen"]) < 4:
            continue
        hit = {}
        for n, s in t["seen"].items():
            s = np.array([p[:3] for p in s])
            for j, p in enumerate(pos[n]):
                k = np.abs(s[:, 0] - p[0]).argmin()
                if np.hypot((p[1] - s[k, 1]) * np.cos(np.radians(p[2])), p[2] - s[k, 2]) * 3600 < 1.5:
                    hit[n] = j
        linked = any(sum(hit.get(n) == k for n, k in r["hit"].items()) >= 4 for r in links)
        rows.append((t["mag"], len(t["seen"]), len(hit), sum(pos[n][j, 3] >= 2 for n, j in hit.items()), linked, t["distance"]))
    rows = np.array(rows, float)
    print("r mag      objects  found per night  found on 4+ nights  linked")
    for lo in np.arange(MAGS[0], MAGS[1], 0.5):
        q = rows[(rows[:, 0] >= lo) & (rows[:, 0] < lo + 0.5)]
        print("%.1f-%.1f %9d %16.2f %19.2f %7.2f" % (lo, lo + 0.5, len(q), q[:, 2].sum() / q[:, 1].sum(), (q[:, 2] >= 4).mean(), q[:, 4].mean()))


if __name__ == "__main__":
    {"make": make, "score": score}[sys.argv[1]]()
