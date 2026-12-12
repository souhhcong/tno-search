"""Link transients from at least four nights, two of them seen in two bands, onto a bound path at 25 to 100 AU."""

import itertools
import json
import os
from pathlib import Path

import numpy as np
from plane_coverage import earth
from scipy.optimize import least_squares
from scipy.spatial import cKDTree

OUT = Path(os.environ.get("PLANE_ROOT", "data/plane_test")) / os.environ.get("PLANE_RUN", "run")
SETTINGS = dict(min_nights=4, min_double=2, tolerance=0.8, rms=0.35, d_min=25.0, d_max=100.0, steps=160, scatter=0.7)
GM = 2.9591220828559115e-4
ARC = 206264.806


def sky(rows):
    a, d = np.radians([r["ra"] for r in rows]), np.radians([r["dec"] for r in rows])
    return np.c_[np.cos(d) * np.cos(a), np.cos(d) * np.sin(a), np.sin(d)]


def helio(v, e, d):
    k = (v * e).sum(1)
    r = v * (-k + np.sqrt(k * k - (e * e).sum(1) + d * d))[:, None] + e
    return r / d


def fit(v, e, t, d0):
    """Straight heliocentric motion over two weeks, corrected for solar gravity. Returns rms, distance, speed ratio."""
    c = v.mean(0) / np.linalg.norm(v.mean(0))
    x = np.cross([0, 0, 1.0], c)
    x /= np.linalg.norm(x)
    y = np.cross(c, x)

    def model(p):
        los = c + (p[0] * x + p[1] * y) / ARC
        los = los / np.linalg.norm(los)
        em = e.mean(0)
        k = los @ em
        r0 = los * (-k + np.sqrt(k * k - em @ em + 1 / p[4] ** 2)) + em
        vel = (p[2] * x + p[3] * y) / ARC / p[4]
        dt = (t - t.mean())[:, None]
        g = r0 + vel * dt - 0.5 * GM * r0 * p[4] ** 3 * dt**2 - e
        g /= np.linalg.norm(g, axis=1)[:, None]
        return np.r_[(g - v) @ x, (g - v) @ y] * ARC

    s = least_squares(model, [0, 0, 0, 0, 1 / d0], x_scale=[1, 1, 1, 1, 1e-3], bounds=([-9e9] * 4 + [1 / 150], [9e9] * 4 + [1 / 15]))
    d = 1 / s.x[4]
    speed = np.hypot(*s.x[2:4]) / ARC * d / np.sqrt(2 * GM / d)
    return float(np.sqrt((s.fun**2).sum() / len(t))), float(d), float(speed)


def link(nights):
    names = sorted(n for n in nights if len(nights[n]))
    t = {n: np.array([r["mjd"] for r in nights[n]]) for n in names}
    e, v = {}, {}
    for n in names:
        e[n], m = earth(t[n])  # ecliptic axes
        v[n] = sky(nights[n]) @ m.T
    double = {n: np.array([len(r["mags"]) >= 2 for r in nights[n]]) for n in names}
    found = {}
    gap = int(np.argmax(np.diff([np.median(t[n]) for n in names]))) + 1  # widest break between nights
    early, late = names[:gap], names[gap:]
    for inv in np.linspace(1 / SETTINGS["d_max"], 1 / SETTINGS["d_min"], SETTINGS["steps"]):
        d = 1 / inv
        h = {n: helio(v[n], e[n], d) for n in names}
        tree = {n: cKDTree(h[n]) for n in names}
        vmax = np.sqrt(2 * GM / d) / d
        for a, b in itertools.product(early, late):
            near = tree[a].sparse_distance_matrix(tree[b], vmax * (t[b].max() - t[a].min()), output_type="ndarray")
            i, j = near["i"], near["j"]
            rate = (h[b][j] - h[a][i]) / (t[b][j] - t[a][i])[:, None]
            ok = np.linalg.norm(rate, axis=1) <= vmax
            i, j, rate = i[ok], j[ok], rate[ok]
            hits = {a: i, b: j}
            count = np.full(len(i), 2)
            both = double[a][i].astype(int) + double[b][j]
            for n in names:
                if n not in hits:
                    p = h[a][i] + rate * (np.median(t[n]) - t[a][i])[:, None]
                    s, k = tree[n].query(p, distance_upper_bound=SETTINGS["tolerance"] / ARC)
                    got = np.isfinite(s)
                    hits[n] = np.where(got, k, -1)
                    count += got
                    both += got & double[n][np.minimum(k, len(double[n]) - 1)]
            for q in np.flatnonzero((count >= SETTINGS["min_nights"]) & (both >= SETTINGS["min_double"])):
                found.setdefault(tuple((n, int(hits[n][q])) for n in names if hits[n][q] >= 0), d)
    out = []
    for hit, d in found.items():
        rows = [nights[n][k] for n, k in hit]
        pick = lambda m: np.concatenate([m[n][[k]] for n, k in hit])  # noqa: E731
        rms, dist, speed = fit(pick(v), pick(e), pick(t), d)
        spread = [np.ptp([r["mags"][b] for r in rows if b in r["mags"]] or [0]) for b in "griz"]
        ok = rms <= SETTINGS["rms"] and speed <= 1 and SETTINGS["d_min"] <= dist <= SETTINGS["d_max"] and max(spread) <= SETTINGS["scatter"]
        out.append(dict(hit=dict(hit), nights=len(hit), rms=rms, distance=dist, speed=speed, spread=float(max(spread)), accepted=bool(ok)))
    out.sort(key=lambda r: (-r["accepted"], -r["nights"], r["rms"]))
    return out


def shifted(nights, rng):
    """Move every night by its own random offset so that no real track survives."""
    out = {}
    for n, rows in nights.items():
        a, r = rng.uniform(0, 2 * np.pi), rng.uniform(60, 300) / 3600
        out[n] = [dict(x, ra=x["ra"] + r * np.cos(a) / np.cos(np.radians(x["dec"])), dec=x["dec"] + r * np.sin(a)) for x in rows]
    return out


def main():
    nights = json.loads((OUT / "transients.json").read_text())
    real = link(nights)
    rng = np.random.default_rng(20261212)
    control = [link(shifted(nights, rng)) for _ in range(20)]
    (OUT / "links.json").write_text(json.dumps(dict(settings=SETTINGS, links=real, control=[[r for r in c if r["accepted"]] for c in control]), indent=1))
    print("groups", len(real), "accepted", sum(r["accepted"] for r in real))
    print("control accepted per run", [sum(r["accepted"] for r in c) for c in control])
    for r in [r for r in real if r["accepted"]][:20]:
        print(r["nights"], "nights rms %.2f dist %.1f AU speed %.2f spread %.2f" % (r["rms"], r["distance"], r["speed"], r["spread"]))


if __name__ == "__main__":
    main()
