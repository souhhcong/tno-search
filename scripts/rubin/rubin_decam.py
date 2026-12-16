"""Rubin alert, then a targeted look in DECam: how many more fakes does a Rubin orbit confirm?

    .venv/bin/python -B -m scripts.rubin.rubin_decam fit --device cpu     # simulate Rubin detections and fit orbits
    .venv/bin/python -B -m scripts.rubin.rubin_decam report               # gate the saved v17 candidates

Tuning tile only (E1 t-04+02, the 1,200 gravity fakes of v18_bench). No new maps and no images.

For every fake, Rubin astrometry is simulated in 2026 (and 2027) from its true state under the Sun and
giant planets, fitted with rubin_orbit, and propagated back to the 2016 reference date. The fit gives a
predicted position and motion on the DECam maps, with a covariance. A v17 candidate found blind is accepted
for that object when it lies inside this region and its score passes a cutoff set so that chance peaks
inside the region are rare (expected number alpha per object), from the 31 control runs.

This is a lower bound on a targeted search: v17 saves only its own peaks, so a fake with no saved peak
counts as missed even if a forced stack along its orbit would have found it.
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from dataclasses import replace
from multiprocessing import Pool
from pathlib import Path

import numpy as np
from scipy.stats import chi2
sys.path.insert(0, str(next(p for p in Path(__file__).resolve().parents if p.name == "scripts")))
import codepaths  # noqa: E402

ROOT_DIR = Path(__file__).resolve().parents[2]
codepaths.add()

from decam_multi_season import harness as hn# noqa: E402
from decam_multi_season import tile5 as t5# noqa: E402
from common.orbits import basis as tile_basis  # noqa: E402
from common.orbits import ARC, integrate_gravity  # noqa: E402

TILE = replace(t5.TILES["e1_kbo"], folder="tune_e1_t-04+02_gravity",
               near_seeds=(20280901, 20280902, 20280903, 20280904), new="v18")
V17 = "v17_tier1_v2"
SEED = 20261215
OPPOSITION_2026 = 61314.0  # 1 October 2026; the field (RA 7 deg) is opposite the Sun then
NIGHT = 0.15  # about 03:30 UTC, near local midnight at Cerro Pachon
PAIR = 0.023  # Rubin revisits a field about 33 minutes later on the same night
# Rubin cadences. Nights are days from the 2026 opposition; each night has two visits.
SCENARIOS = {
    "3_nights": (-14.0, -10.0, -2.0),  # the fewest Rubin's own linking needs, within two weeks
    "1_season": tuple(float(d) for d in np.arange(-60.0, 61.0, 12.0)),  # 11 nights over four months
    "2_seasons": tuple(float(d) for d in np.arange(-60.0, 61.0, 12.0)) + tuple(365.25 + d for d in np.arange(-60.0, 61.0, 12.0)),
}
RUBIN_LIMIT = 24.5  # r, 5 sigma in one visit; see docs/data.md
OUT = ROOT_DIR / "data" / "rubin" / "rubin_decam"


def use_tile() -> None:
    hn.use("e1_gravity", TILE)


def sigma_for(mag: float) -> float:
    """Per-axis position error of one Rubin visit: 0.1 arcsec at the 5 sigma limit, scaling with S/N."""
    return float(max(0.01, 0.1 * 10 ** (0.4 * (mag - RUBIN_LIMIT))))


def fakes() -> list[dict]:
    """Every fake on the tile, with its true state and the place the 2016 images show it."""
    use_tile()
    rows = {(r["seed"], r["id"]): r for r in t5.fake_rows((*TILE.seeds, *TILE.near_seeds), light_time=True)}
    out = []
    for seed in (*TILE.seeds, *TILE.near_seeds):
        truth = json.loads((t5.ROOT / f"round_{seed}" / "2016" / "truth.json").read_text())
        if truth["meta"].get("orbit_mode") != "gravity":
            raise SystemExit(f"round {seed} fakes do not move under gravity")
        for f in truth["fakes"]:
            r = rows[(seed, int(f["id"]))]
            late = f["dist_au"] / 173.1446
            out.append(dict(seed=seed, id=int(f["id"]), mag_r=f["mag_r"], dist_au=f["dist_au"],
                            e0=r["e0"], n0=r["n0"], ve=f["ve"], vn=f["vn"], late=late,
                            r0=f["r0_au"], v0=f["v0_au_d"], near=seed in TILE.near_seeds))
    return out


def tile_en(unit: np.ndarray) -> np.ndarray:
    """Gnomonic east and north offsets (arcsec) from the tile centre."""
    b = tile_basis(t5.RA, t5.DEC)
    p = b @ unit
    return ARC * p[:2] / p[2]


def motion(state: np.ndarray, frame: np.ndarray, epoch: float) -> np.ndarray:
    """v17's (ve, vn) in arcsec/day: barycentric velocity at the reference date over distance from CTIO."""
    from scipy.integrate import solve_ivp

    from common.orbits import MU, PULLS, _pull_positions, observer_ephemeris
    from scripts.common.rubin_orbit import initial

    pv, _ = initial(state)
    y0 = np.r_[frame.T @ pv[:3], frame.T @ pv[3:]]
    gm = MU * np.array(list(PULLS.values()))[:, None]
    where = _pull_positions()

    def rhs(t: float, y: np.ndarray) -> np.ndarray:
        d = where(t) - y[:3]
        return np.concatenate([y[3:], (gm * d / np.linalg.norm(d, axis=1)[:, None] ** 3).sum(0)])

    sol = solve_ivp(rhs, (epoch, t5.REF), y0, rtol=1e-10, atol=1e-12)
    if not sol.success:
        raise RuntimeError(sol.message)
    r, v = sol.y[:3, -1], sol.y[3:, -1]
    rel = r - observer_ephemeris(np.array([t5.REF]))[0][0]
    unit = rel / np.linalg.norm(rel)
    b = tile_basis(np.degrees(np.arctan2(unit[1], unit[0])) % 360.0, np.degrees(np.arcsin(unit[2])))
    return np.array([b[0] @ v, b[1] @ v]) * ARC / np.linalg.norm(rel)


def simulate_and_fit(f: dict, scenario: str, device: str):
    """Simulated Rubin positions of one fake, and the best of four orbit fits (None if all fail)."""
    from scripts.rubin.rubin_link import AS, basis
    from scripts.common.rubin_orbit import Dynamics, Observation, correct, site_position

    rng = np.random.default_rng([SEED, f["seed"], f["id"], list(SCENARIOS).index(scenario)])
    mjds = np.array([OPPOSITION_2026 + d + NIGHT + k * PAIR for d in SCENARIOS[scenario] for k in (0, 1)])
    sites = [site_position("X05", float(m)) for m in mjds]
    tdb = np.array([s[0] for s in sites])
    station = np.array([s[1] for s in sites])
    ra, dec = integrate_gravity(np.array(f["r0"]), np.array(f["v0"]), t5.REF, tdb, station)
    sigma = sigma_for(f["mag_r"])
    frame = basis(ra[0], dec[0])
    obs = []
    for k, m in enumerate(mjds):
        o = Observation.make(frame, "X05", float(m), float(ra[k]), float(dec[k]), sigma, str(k // 2))
        o.xy = o.xy + rng.normal(0.0, sigma, 2)
        obs.append(o)
    model = Dynamics(frame, max(o.t for o in obs), device=device)
    last = max(obs, key=lambda o: o.t)
    best, tries = None, []
    for d in (200.0, 400.0, 800.0, 1600.0):
        g = 1.0 / d
        start = np.zeros(6)
        start[:2] = last.xy * (1 - g * last.station[2]) + AS * g * last.station[:2]
        start[4] = g
        try:
            orbit = correct(model, obs, start)
        except (ValueError, RuntimeError) as err:
            tries.append(str(err)[:60])
            continue
        tries.append(round(orbit.residual_chi2, 2))
        if best is None or orbit.residual_chi2 < best.residual_chi2 - 1e-6:
            best = orbit
    return model, frame, obs, best, tries, sigma


def fit_one(args: tuple) -> dict:
    """Simulate one fake's Rubin detections, fit them, and predict its 2016 position and motion."""
    from scripts.rubin.rubin_link import AS
    from scripts.common.rubin_orbit import Observation

    f, scenario, device = args
    model, frame, obs, best, tries, sigma = simulate_and_fit(f, scenario, device)
    row = dict(seed=f["seed"], id=f["id"], scenario=scenario, sigma=sigma, tries=tries)
    if best is None:
        return row | dict(ok=False)
    # Predicted apparent position at the reference date, seen from CTIO, and the motion in v17's terms.
    epochs = [Observation.make(frame, "W84", t5.REF, t5.RA, t5.DEC, 0.0, "decam")]
    try:
        xy, jac = model.evaluate(best.state, epochs)
    except (ValueError, RuntimeError) as err:
        return row | dict(ok=False, error=str(err)[:80])

    def to_en(p: np.ndarray) -> np.ndarray:
        unit = np.r_[p / AS, 1.0] @ frame
        return tile_en(unit / np.linalg.norm(unit))

    h = np.empty((2, 2))
    for i in range(2):
        dp = np.zeros(2)
        dp[i] = 0.01
        h[:, i] = (to_en(xy[0] + dp) - to_en(xy[0] - dp)) / 0.02
    vel = motion(best.state, frame, model.epoch)
    step = np.maximum(1e-4 * np.sqrt(np.diag(best.covariance)), 1e-9)
    dvel = np.empty((2, 6))
    for i in range(6):
        ds = np.zeros(6)
        ds[i] = step[i]
        dvel[:, i] = (motion(best.state + ds, frame, model.epoch) - motion(best.state - ds, frame, model.epoch)) / (2 * step[i])
    mean = np.r_[to_en(xy[0]), vel]
    big = np.vstack([h @ jac[0], dvel])
    cov = big @ best.covariance @ big.T
    pv_dist = float(np.linalg.norm(np.r_[best.state[:2] / AS, 1.0]) / best.state[4])
    return row | dict(ok=True, bound=best.bound, chi2=best.residual_chi2, nobs=len(obs), dist_fit=pv_dist,
                      mean=mean.tolist(), cov=cov.tolist())


def fit(device: str, workers: int, limit: int | None) -> None:
    rows = fakes()
    OUT.mkdir(parents=True, exist_ok=True)
    jobs = [(f, s, device) for s in SCENARIOS for f in rows[:limit]]
    start = time.monotonic()
    done = []
    with Pool(workers) as pool:
        for k, r in enumerate(pool.imap_unordered(fit_one, jobs, chunksize=4)):
            done.append(r)
            if (k + 1) % 100 == 0:
                print(f"{k + 1}/{len(jobs)} fits, {time.monotonic() - start:.0f} s", flush=True)
    name = "fits.json" if limit is None else f"fits_{limit}.json"
    (OUT / name).write_text(json.dumps(dict(seed=SEED, scenarios=SCENARIOS, seconds=time.monotonic() - start, fits=done)))
    print(f"{len(done)} fits in {time.monotonic() - start:.0f} s -> {OUT / name}")


def candidates(part: str) -> np.ndarray:
    c = json.loads((t5.ROOT / "runs" / V17 / f"{part}.json").read_text())["candidates"]
    return np.array([[x["score"], x["e0"], x["n0"], x["ve"], x["vn"]] for x in c], dtype=float).reshape(-1, 5)


CCD_ARCSEC2 = 2048 * 4096 * 0.263 ** 2  # one DECam CCD


def report(name: str, floor: float, alphas: tuple[float, ...]) -> dict:
    """Gate the saved v17 candidates by predicted position and count what passes.

    Only position is used. v17 trades distance against motion for near objects, so its motion can be off by
    up to 2 arcsec/day while its position is right; gating on motion would throw real detections away.
    """
    use_tile()
    _, rep = t5.score(V17, light_time=True)
    blind = rep["operating_points"]["far_5"]["threshold"]
    covered = json.loads((t5.ROOT / "runs" / "v10_baseline" / "covered.json").read_text())
    truth = {(f["seed"], f["id"]): f for f in fakes()}
    data = json.loads((OUT / name).read_text())
    controls = np.vstack([candidates(p) for p in ["anti"] + [f"shuffle_{i}" for i in range(t5.SHUFFLES)]])
    runs = 1 + t5.SHUFFLES
    box = 600.0 * 600.0 * covered  # arcsec^2 that v17 searched with data, as in tile5.score
    found = {seed: candidates(f"fakes_{seed}") for seed in (*TILE.seeds, *TILE.near_seeds)}
    q = chi2.ppf(0.999, 2)
    scores = np.sort(controls[:, 0])[::-1]
    density = np.arange(1, len(scores) + 1) / runs / box  # chance peaks per arcsec^2 above each score
    out_rows = []
    for r in data["fits"]:
        f = truth[(r["seed"], r["id"])]
        row = dict(seed=r["seed"], id=r["id"], scenario=r["scenario"], mag_r=f["mag_r"], dist_au=f["dist_au"],
                   near=f["near"], ok=r["ok"])
        cands = found[r["seed"]]
        mine = cands[np.hypot(cands[:, 1] - f["e0"], cands[:, 2] - f["n0"]) < t5.MATCH_ARCSEC]
        row["blind_score"] = float(mine[:, 0].max()) if len(mine) else None
        row["blind"] = bool(len(mine) and mine[:, 0].max() > blind)
        if not r["ok"]:
            out_rows.append(row)
            continue
        mean = np.array(r["mean"])[:2]
        pp = np.array(r["cov"])[:2, :2] + floor ** 2 * np.eye(2)
        ipp = np.linalg.inv(pp)

        def inside(xy: np.ndarray) -> np.ndarray:
            d = xy - mean
            return np.einsum("ij,jk,ik->i", d, ipp, d) <= q

        area = float(np.pi * q * np.sqrt(np.linalg.det(pp)))
        row.update(truth_inside=bool(inside(np.array([[f["e0"], f["n0"]]]))[0]), area_arcsec2=area,
                   ccds=area / CCD_ARCSEC2,
                   chance_at_blind=float(np.interp(blind, scores[::-1], density[::-1] * area)))
        hit = mine[inside(mine[:, 1:3])] if len(mine) else mine
        row["gated_score"] = float(hit[:, 0].max()) if len(hit) else None
        for a in alphas:
            k = int(np.searchsorted(density * area, a, side="right"))  # chance peaks above scores[k-1] stay under a
            cut = float(scores[max(k - 1, 0)])
            row[f"cut_{a}"] = cut
            row[f"at_floor_{a}"] = k >= len(scores)  # v17 saved nothing lower, so the cut cannot go lower
            row[f"beyond_controls_{a}"] = k == 0  # even the highest control peak is too common here: rate unmeasured
            row[f"found_{a}"] = bool(row["gated_score"] is not None and row["gated_score"] > cut)
        out_rows.append(row)
    summary = summarize(out_rows, alphas, blind)
    (OUT / f"report_{Path(name).stem}.json").write_text(json.dumps(dict(blind_cut=blind, floor=floor, summary=summary,
                                                                         rows=out_rows), indent=1))
    return summary


def summarize(rows: list[dict], alphas: tuple[float, ...], blind: float) -> dict:
    print(f"blind v17 cutoff (5 chance peaks per deg2): {blind:.3f}; v17 saves peaks down to about 5.85")
    bins = (("r<=24.5 (Rubin sees it)", 0, RUBIN_LIMIT), ("24.5-25.5", RUBIN_LIMIT, 25.5), ("25.5-26", 25.5, 26.1))
    summary = {}
    for scen in SCENARIOS:
        part = [r for r in rows if r["scenario"] == scen]
        if not part:
            continue
        ok = [r for r in part if r["ok"]]
        med = lambda k: float(np.median([r[k] for r in ok]))  # noqa: E731
        s = dict(fits=len(part), failed=len(part) - len(ok), truth_inside=sum(r["truth_inside"] for r in ok),
                 median_area_arcsec2=med("area_arcsec2"), p90_area_arcsec2=float(np.percentile([r["area_arcsec2"] for r in ok], 90)),
                 median_ccds=med("ccds"), median_chance_at_blind=med("chance_at_blind"))
        print(f"\n{scen}: {len(part)} fakes, {s['failed']} fits failed, truth inside the 99.9% region {s['truth_inside']}/{len(ok)}")
        print(f"  region at 2016: median {s['median_area_arcsec2']:.0f} arcsec2 ({s['median_ccds']:.3f} CCD), 90th percentile "
              f"{s['p90_area_arcsec2']:.0f}; chance peaks inside at the blind cutoff: {s['median_chance_at_blind']:.2g} per object")
        for label, lo, hi in bins:
            b = [r for r in part if lo < r["mag_r"] <= hi]
            cells = dict(n=len(b), blind=sum(r["blind"] for r in b))
            for a in alphas:
                cells[f"targeted_{a}"] = sum(r.get(f"found_{a}", False) for r in b)
                cells[f"median_cut_{a}"] = float(np.median([r[f"cut_{a}"] for r in b if r["ok"]]))
                cells[f"at_floor_{a}"] = sum(r.get(f"at_floor_{a}", False) for r in b)
                cells[f"beyond_controls_{a}"] = sum(r.get(f"beyond_controls_{a}", False) for r in b)
            s[label] = cells
            print(f"  {label:24s} n={len(b):4d}  blind {cells['blind']:4d}  " + "  ".join(
                f"| chance {a}/object: found {cells[f'targeted_{a}']:4d}, cut {cells[f'median_cut_{a}']:.2f}"
                f" ({cells[f'at_floor_{a}']} at v17's floor, {cells[f'beyond_controls_{a}']} beyond the controls)" for a in alphas))
        summary[scen] = s
    return summary


# DECam dates to compare: the nearer to Rubin, the smaller the region. Days before the 2026 opposition.
AREA_DATES = {"2025-10": 365.25, "2025-07": 455.25, "2024-10": 730.5, "2019-10": 7 * 365.25,
              "2016-11": 61314.0 - 57702.0, "2013-10": 13 * 365.25}


def area_one(args: tuple):
    from scripts.common.rubin_orbit import Observation, regions

    f, scenario, device = args
    model, frame, obs, best, _, _ = simulate_and_fit(f, scenario, device)
    if best is None:
        return None
    ra, dec = 0.0, 0.0  # unused: only the date and site of an epoch matter for a prediction
    epochs = [Observation.make(frame, "W84", OPPOSITION_2026 - back, ra, dec, 0.1, "decam") for back in AREA_DATES.values()]
    out = list(regions(model, best, epochs))
    return scenario, f["mag_r"], [r["area"] for r in out], [r["major"] for r in out]


def areas(device: str, workers: int, every: int) -> None:
    """95% region (with 0.1 arcsec measurement error) at each DECam date, for fakes Rubin could see."""
    rows = [f for f in fakes()[::every] if f["mag_r"] <= RUBIN_LIMIT]
    with Pool(workers) as pool:
        res = [r for r in pool.map(area_one, [(f, s, device) for s in SCENARIOS for f in rows]) if r]
    out = {}
    for scen in SCENARIOS:
        a = np.array([r[2] for r in res if r[0] == scen])
        m = np.array([r[3] for r in res if r[0] == scen])
        print(f"{scen}: {len(a)} fakes with r <= {RUBIN_LIMIT}; median 95% area in arcsec2 (median half-length in arcsec)")
        out[scen] = {}
        for k, name in enumerate(AREA_DATES):
            out[scen][name] = dict(area=float(np.median(a[:, k])), half_length=float(np.median(m[:, k])))
            print(f"   {name}: {np.median(a[:, k]):12.0f}  ({np.median(m[:, k]):7.1f})")
    (OUT / "areas.json").write_text(json.dumps(dict(every=every, fakes=len(rows), areas=out), indent=1))


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("what", choices=("fit", "report", "areas"))
    ap.add_argument("--device", choices=["cpu"])
    ap.add_argument("--workers", type=int, default=8)
    ap.add_argument("--limit", type=int, help="fit only the first N fakes (a quick check)")
    ap.add_argument("--fits", default="fits.json")
    ap.add_argument("--floor", type=float, default=0.8, help="arcsec added to the region for v17's position error (99%% are within 0.8)")
    a = ap.parse_args()
    if a.what in ("fit", "areas") and a.device != "cpu":
        raise SystemExit("orbit fitting runs on the CPU; pass --device cpu")
    if a.what == "fit":
        fit(a.device, a.workers, a.limit)
    elif a.what == "areas":
        areas(a.device, a.workers, 4)
    else:
        report(a.fits, a.floor, (0.01, 0.001))
