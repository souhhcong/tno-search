"""From linked Rubin detections to the DECam exposures that should show the object. Records only, no images.

    .venv/bin/python -B -m scripts.rubin.rubin_backsearch test --device cpu   # simulated movers on real Rubin nights

The link is fitted with rubin_orbit (Sun and giant planets, light time). For every 2024-2025 DECam exposure
in data/common/decam_recent/exposures.csv (decam_recent.py fetch) whose field holds the predicted position, it
gives the 95% region there. Search the most recent exposures first: their regions are the smallest
(docs/data.md, "Recent DECam images first").
"""
from __future__ import annotations

import argparse
import json
from dataclasses import dataclass
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
RECENT = ROOT / "data" / "common" / "decam_recent" / "exposures.csv"
FOV = 0.98  # deg, radius of a disc of 3 deg2
STARTS = (200.0, 400.0, 800.0, 1600.0)  # AU, starting distances for the fit


@dataclass
class Detection:
    mjd_tai: float
    ra: float
    dec: float
    sigma: float  # arcsec per axis
    night: str


def fit(dets: list[Detection], device: str, scaled: bool = True):
    """Best of four starts. Returns (model, frame, orbit) or None.

    rubin_orbit.correct scales its velocity prior to the starting distance. With scaled=True (since 18 December
    2026) each start is refitted with the prior at its own fitted distance until the distance changes by < 0.1%:
    a 200 AU start had left the prior ~11x too tight for 40 AU known TNOs (docs/rubin.md, known_decam).
    scaled=False reproduces the fits searched before then.
    """
    from scripts.rubin.rubin_link import basis
    from scripts.common.rubin_orbit import Observation

    frame = basis(dets[0].ra, dets[0].dec)
    obs = [Observation.make(frame, "X05", d.mjd_tai, d.ra, d.dec, max(d.sigma, 0.02), d.night) for d in dets]
    return fit_observations(frame, obs, device, scaled)


def fit_observations(frame, obs, device: str, scaled: bool = True, starts: tuple = STARTS):
    """fit() for observations from any station, already projected into frame."""
    from scripts.rubin.rubin_link import AS
    from scripts.common.rubin_orbit import Dynamics, correct

    model = Dynamics(frame, max(o.t for o in obs), device=device)
    last = max(obs, key=lambda o: o.t)
    best = None
    for d in starts:
        g = 1.0 / d
        start = np.zeros(6)
        start[:2] = last.xy * (1 - g * last.station[2]) + AS * g * last.station[:2]
        start[4] = g
        try:
            orbit = correct(model, obs, start)
            if scaled:
                orbit = rescale(model, obs, orbit)
        except (ValueError, RuntimeError):
            continue
        if best is None or orbit.residual_chi2 < best.residual_chi2 - 1e-6:
            best = orbit
    return None if best is None else (model, frame, best)


def rescale(model, obs, orbit, steps: int = 20):
    """Refit with the velocity prior scaled to the current fitted distance until it settles."""
    from scripts.common.rubin_orbit import correct

    for _ in range(steps):
        new = correct(model, obs, orbit.state.copy())
        if abs(new.state[4] / orbit.state[4] - 1) < 1e-3:
            return new
        orbit = new
    raise RuntimeError("prior scaling did not converge")


def recent_exposures(ra: float, dec: float, reach: float = 6.0):
    """2024-2025 g/r/i/z exposures of 30 s or more within `reach` deg of (ra, dec)."""
    import pandas as pd

    df = pd.read_csv(RECENT)
    df = df[df.ra_center.notna() & df.dec_center.notna()].copy()
    df["band"] = df.ifilter.fillna("?").astype(str).str[0]
    df = df[df.band.isin(list("griz"))]
    df["key"] = df.archive_filename.map(lambda s: Path(s).name.split("_ooi_")[0])
    df = df.sort_values("archive_filename").drop_duplicates("key", keep="last")
    df = df[separation(df.ra_center.values, df.dec_center.values, ra, dec) < reach]
    df["mjd"] = pd.to_datetime(df.dateobs_center.str.rstrip("Z")).map(lambda t: t.to_julian_date() - 2400000.5)
    df["public"] = pd.to_datetime(df.release_date.str[:10]) <= pd.Timestamp("2026-12-15")
    return df


def separation(ra1, dec1, ra2, dec2):
    a1, d1, a2, d2 = map(np.radians, (ra1, dec1, ra2, dec2))
    c = np.sin(d1) * np.sin(d2) + np.cos(d1) * np.cos(d2) * np.cos(a1 - a2)
    return np.degrees(np.arccos(np.clip(c, -1, 1)))


def predict(model, frame, orbit, mjds: np.ndarray, sigma: float = 0.1) -> list[dict]:
    from scripts.common.rubin_orbit import Observation, regions

    epochs = [Observation.make(frame, "W84", float(t), 0.0, 0.0, sigma, "decam") for t in mjds]
    return list(regions(model, orbit, epochs))


def backsearch(dets: list[Detection], device: str) -> dict:
    """Which 2024-2025 DECam exposures hold the predicted position, newest first."""
    got = fit(dets, device)
    if got is None:
        return dict(ok=False)
    model, frame, orbit = got
    ra0, dec0 = dets[-1].ra, dets[-1].dec
    df = recent_exposures(ra0, dec0)
    out = dict(ok=True, bound=orbit.bound, chi2=orbit.residual_chi2, detections=len(dets), exposures=[])
    if not len(df):
        return out
    # Coarse path every 10 days, then exact regions only for exposures near it.
    grid = np.arange(df.mjd.min() - 10, df.mjd.max() + 10, 10.0)
    path = predict(model, frame, orbit, grid)
    pra = np.unwrap(np.radians([p["ra"] for p in path]))
    pdec = np.array([p["dec"] for p in path])
    near_ra = np.degrees(np.interp(df.mjd.values, grid, pra)) % 360
    near_dec = np.interp(df.mjd.values, grid, pdec)
    df = df[separation(df.ra_center.values, df.dec_center.values, near_ra, near_dec) < FOV + 0.3]
    if not len(df):
        return out
    for (_, e), r in zip(df.iterrows(), predict(model, frame, orbit, df.mjd.values), strict=True):
        if separation(e.ra_center, e.dec_center, r["ra"], r["dec"]) > FOV:
            continue
        out["exposures"].append(dict(file=e.archive_filename, date=str(e.caldat), band=e.band, exposure=float(e.exposure),
                                     public=bool(e.public), ra=r["ra"], dec=r["dec"], major_arcsec=r["major"],
                                     minor_arcsec=r["minor"], area_arcsec2=r["area"]))
    out["exposures"].sort(key=lambda x: x["date"], reverse=True)
    return out


def test(device: str, count: int = 40) -> None:
    """Simulated movers on the real Rubin nights of the local 30' field: fit each and look for exposures."""
    from scripts.rubin.rubin_pilot import FRAME, load, observer, simulate
    from scripts.rubin.rubin_link import AS

    t0, nights = load()
    rng = np.random.default_rng(20261215)
    old = (-3652.5, observer(t0 - 3652.5, FRAME))
    dist = np.repeat([180.0, 250.0, 500.0, 1000.0, 2000.0], count // 5)
    fake, _ = simulate(rng, nights, dist, old)
    rows = []
    for j, d in enumerate(dist):
        dets = []
        for k, n in enumerate(fake):
            if k >= 5 and rng.random() < 0.5:
                continue  # faint objects miss some late nights
            xy = n.xy[j] / AS
            unit = np.r_[xy, 1.0] @ FRAME
            unit /= np.linalg.norm(unit)
            dets.append(Detection(t0 + float(n.t[j]), float(np.degrees(np.arctan2(unit[1], unit[0])) % 360),
                                  float(np.degrees(np.arcsin(unit[2]))), 0.12, str(k)))
        res = backsearch(dets, device)
        ex = res.get("exposures", [])
        rows.append(dict(au=d, ok=res["ok"], exposures=len(ex), public=sum(e["public"] for e in ex),
                         newest=ex[0]["date"] if ex else None,
                         median_area=float(np.median([e["area_arcsec2"] for e in ex])) if ex else None))
        print(rows[-1], flush=True)
    out = ROOT / "data" / "rubin" / "rubin_backsearch_test.json"
    out.write_text(json.dumps(rows, indent=1))


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("what", choices=("test",))
    ap.add_argument("--device", choices=["cpu"], required=True)
    a = ap.parse_args()
    test(a.device)
