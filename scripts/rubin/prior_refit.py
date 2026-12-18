"""Do the searched DECam regions of our Rubin leads survive a velocity prior scaled to the fitted distance? (docs/rubin.md)

    .venv/bin/python -B -m scripts.rubin.prior_refit

rubin_backsearch.fit scales its velocity prior to the starting distance (200, 400, 800 or 1600 AU) and keeps the
lowest-chi2 start. For known TNOs at 40 AU that prior was ~11x too tight (known_decam). Here each lead is refitted
with the prior scaled to its own fitted distance, iterated until the distance changes by < 0.1%, and its bound draws
are compared with the positions that were actually searched:

- the four COSMOS leads (cosmos_plan): forced photometry at the dense 65,536 draws per exposure. A new draw counts as
  covered if a searched draw lies within 1" (the matched filter's sigma is 0.7").
- the 534 AU link (rubin_check, rubin_epoch): the convex hull of 2,048 draws widened by one FWHM, on 23 May 2025 and
  the median time of 9 August 2021.

Local only. Writes data/rubin/prior_refit.json.
"""
import json
from pathlib import Path

import numpy as np

from scripts.common.rubin_orbit import Dynamics, Observation, correct, sample_directions
from scripts.rubin.rubin_backsearch import STARTS, Detection
from scripts.rubin.rubin_link import AS, basis

ROOT = Path(__file__).resolve().parents[2]
COSMOS = ROOT / "data" / "rubin" / "cosmos_decam"
CHECK = ROOT / "data" / "rubin" / "rubin_check" / "link0"
DRAWS = 8192


def setup(dets):
    frame = basis(dets[0].ra, dets[0].dec)
    obs = [Observation.make(frame, "X05", d.mjd_tai, d.ra, d.dec, max(d.sigma, 0.02), d.night) for d in dets]
    return frame, obs, Dynamics(frame, max(o.t for o in obs), device="cpu")


def start_at(obs, au):
    last = max(obs, key=lambda o: o.t)
    g = 1.0 / au
    s = np.zeros(6)
    s[:2] = last.xy * (1 - g * last.station[2]) + AS * g * last.station[:2]
    s[4] = g
    return s


def per_start(model, obs):
    """Each of rubin_backsearch's starts: fitted distance and chi2 (None if it failed)."""
    out = {}
    for au in STARTS:
        try:
            o = correct(model, obs, start_at(obs, au))
            out[au] = dict(distance=1 / o.state[4], chi2=o.residual_chi2, bound=o.bound)
        except (ValueError, RuntimeError):
            out[au] = None
    return out


def original(model, obs):
    """rubin_backsearch.fit: lowest chi2 over the four starts."""
    best = None
    for au in STARTS:
        try:
            o = correct(model, obs, start_at(obs, au))
        except (ValueError, RuntimeError):
            continue
        if best is None or o.residual_chi2 < best.residual_chi2 - 1e-6:
            best = o
    return best


def scaled(model, obs, first):
    """Refit with the prior scaled to the current fitted distance until it stops moving."""
    orbit = first
    for i in range(20):
        new = correct(model, obs, orbit.state.copy())
        if abs(new.state[4] / orbit.state[4] - 1) < 1e-3:
            return new, i + 1
        orbit = new
    raise RuntimeError("prior scaling did not converge")


def radec(frame, dirs):
    xyz = dirs @ frame
    return np.degrees(np.arctan2(xyz[:, 1], xyz[:, 0])) % 360, np.degrees(np.arcsin(np.clip(xyz[:, 2], -1, 1)))


def offsets(ra, dec, ra0, dec0):
    a, d, a0, d0 = map(np.radians, (ra, dec, ra0, dec0))
    c = np.sin(d0) * np.sin(d) + np.cos(d0) * np.cos(d) * np.cos(a - a0)
    x = np.cos(d) * np.sin(a - a0) / c
    y = (np.cos(d0) * np.sin(d) - np.sin(d0) * np.cos(d) * np.cos(a - a0)) / c
    return np.c_[np.degrees(x), np.degrees(y)] * 3600


def draws(model, frame, orbit, mjds, seed):
    eps = [Observation.make(frame, "W84", float(t), 0.0, 0.0, 0.1, "decam") for t in mjds]
    return [radec(frame, d) for d in sample_directions(model, orbit, eps, np.random.default_rng(seed), count=DRAWS)]


def near_cover(new, old, radius=1.0):
    from scipy.spatial import cKDTree

    ra0, dec0 = old[0].mean(), old[1].mean()
    tree = cKDTree(offsets(*old, ra0, dec0))
    d, _ = tree.query(offsets(*new, ra0, dec0))
    return float((d <= radius).mean())


def hull_cover(new, old, widen):
    from scipy.spatial import ConvexHull

    ra0, dec0 = old[0].mean(), old[1].mean()
    eq = ConvexHull(offsets(*old, ra0, dec0)).equations
    p = offsets(*new, ra0, dec0)
    return float(np.all(p @ eq[:, :2].T + eq[:, 2] <= widen, axis=1).mean())


def summary(tag, model, frame, obs, first, new, iters):
    return dict(lead=tag, detections=len(obs), starts=per_start(model, obs),
                original=dict(distance=1 / first.state[4], chi2=first.residual_chi2, bound=first.bound),
                scaled=dict(distance=1 / new.state[4], chi2=new.residual_chi2, bound=new.bound, iterations=iters))


def cosmos_detections(lead):
    """A COSMOS lead's four Rubin detections as cosmos_plan.propagate fitted them, and its report."""
    from scripts.rubin import survey_link as S

    reports = json.loads((ROOT / "data/rubin/survey_link/retired_348_dev/late_fourth_diagnostics.json").read_text())["reports"]
    c = S.candidates(2, negative=False)
    rep = next(a for a in reports if round(a["link"]["distance_au"]) == lead)
    k = np.flatnonzero(np.isin(c["diaSourceId"], np.array(rep["link"]["ids"], dtype=np.int64)))
    return [Detection(float(c["midpointMjdTai"][i]), float(c["ra"][i]), float(c["dec"][i]), .14, str(c["day"][i]))
            for i in sorted(k, key=lambda i: c["day"][i])], rep


def cosmos():
    out = []
    for lead in (315, 245, 231, 185):
        dets, rep = cosmos_detections(lead)
        frame, obs, model = setup(dets)
        first = original(model, obs)
        assert abs(first.residual_chi2 - rep["decam"]["chi2"]) < 1e-5
        new, iters = scaled(model, obs, first)
        rows = json.loads((COSMOS / f"{lead}.json").read_text())
        dense = np.load(COSMOS / f"dense_{lead}.npz")
        mjds = [r["mjd"] for r in rows]
        res = summary(f"COSMOS {lead} AU", model, frame, obs, first, new, iters)
        res["epochs"] = []
        for r, nd in zip(rows, draws(model, frame, new, mjds, 20261218 + lead), strict=True):
            old = dense[r["key"]]
            shift = offsets(np.array([nd[0].mean()]), np.array([nd[1].mean()]), old[0].mean(), old[1].mean())[0]
            res["epochs"].append(dict(key=r["key"], date=r["date"], covered=near_cover(nd, old),
                                      centre_shift_arcsec=float(np.hypot(*shift)),
                                      old_extent_arcsec=float(np.ptp(offsets(*old, old[0].mean(), old[1].mean()), axis=0).max()),
                                      new_extent_arcsec=float(np.ptp(offsets(*nd, old[0].mean(), old[1].mean()), axis=0).max())))
        out.append(res)
        print(res["lead"], "start distances", {a: (None if v is None else round(v["distance"], 1)) for a, v in res["starts"].items()},
              "original", round(res["original"]["distance"], 1), "scaled", round(res["scaled"]["distance"], 1),
              "covered min", round(min(e["covered"] for e in res["epochs"]), 4), flush=True)
    return out


def link534():
    import pandas as pd
    from scripts.rubin.rubin_check import BACK, detections

    dets, _ = detections(json.loads(BACK.read_text())[0])
    frame, obs, model = setup(dets)
    first = original(model, obs)
    new, iters = scaled(model, obs, first)
    plan = json.loads((CHECK / "plan.json").read_text())
    hist = pd.read_csv(CHECK / "history_exposures.csv")
    t2021 = float(np.median(hist[hist.caldat == "2021-08-09"].mjd))
    mjds = [e["mjd_tai"] for e in plan["exposures"]] + [t2021]
    fwhm = [e["seeing"] * 0.263 if e["seeing"] and e["seeing"] > 2 else 1.0 for e in plan["exposures"]] + [3.30 * 0.263]
    olds = draws(model, frame, first, mjds, 20261215)
    news = draws(model, frame, new, mjds, 20261215)
    res = summary("534 AU link", model, frame, obs, first, new, iters)
    res["epochs"] = []
    for t, f, o, n in zip(mjds, fwhm, olds, news, strict=True):
        shift = offsets(np.array([n[0].mean()]), np.array([n[1].mean()]), o[0].mean(), o[1].mean())[0]
        res["epochs"].append(dict(mjd_tai=t, covered=hull_cover(n, o, f), centre_shift_arcsec=float(np.hypot(*shift)),
                                  old_extent_arcsec=float(np.ptp(offsets(*o, o[0].mean(), o[1].mean()), axis=0).max()),
                                  new_extent_arcsec=float(np.ptp(offsets(*n, o[0].mean(), o[1].mean()), axis=0).max())))
    print(res["lead"], "start distances", {a: (None if v is None else round(v["distance"], 1)) for a, v in res["starts"].items()},
          "original", round(res["original"]["distance"], 1), "scaled", round(res["scaled"]["distance"], 1),
          "covered", [round(e["covered"], 4) for e in res["epochs"]], flush=True)
    return [res]


if __name__ == "__main__":
    rows = cosmos() + link534()
    (ROOT / "data" / "rubin" / "prior_refit.json").write_text(json.dumps(rows, indent=1, default=float))
