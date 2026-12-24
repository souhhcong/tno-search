"""Search Subaru source lists of one deep field for slow objects at 25-2000 AU (docs/hsc-deep2-3-search-plan.md).

    .venv/bin/python -B -m scripts.hsc.deep_search slid      # every night slid sideways: the chance level
    .venv/bin/python -B -m scripts.hsc.deep_search fakes     # artificial objects
    .venv/bin/python -B -m scripts.hsc.deep_search lock      # fix the rules and this code by checksum
    .venv/bin/python -B -m scripts.hsc.deep_search real      # refused until locked
    .venv/bin/python -B -m scripts.hsc.deep_search places NAME ...    # predicted places of known objects, from JPL Horizons
    .venv/bin/python -B -m scripts.hsc.deep_search report

1. Sources seen at the same place on another night are fixed and dropped. Nothing is dropped for standing still within a
   night: beyond 100 AU objects hardly move in an hour.
2. A night's detections of one object are joined. A full night has two at least, WAIT apart; the rest are single.
3. Two full nights give a first orbit, which season_gpu follows into the other nights (Metal). A link has three full
   nights, or two and at least SINGLES single ones.
4. Each link is refitted with one bound orbit through the first and second half of every full night, so its drift within
   the nights counts too, and through its single nights.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import math
import time
from itertools import product
from pathlib import Path

import numpy as np
from scipy.sparse import coo_matrix
from scipy.sparse.csgraph import connected_components
from scipy.spatial import cKDTree
from scipy.stats import chi2

from scripts.common.orbits import integrate_gravity, kbo_colors
from scripts.common.rubin_orbit import AS, MASSES, basis, project
from scripts.planet_x2.ssp_bright import band_mag, inside, observer_xyz
from scripts.rubin import season_gpu as O
from scripts.rubin.season_search import bound, slid, unit
from scripts.rubin.survey_link import brightness_p

ROOT = Path(__file__).resolve().parents[2]
LISTS = ROOT / "data/planet_x2/hsc/ssp/bright/deep23"
OUT = ROOT / "data/planet_x2/hsc/deep23"
RULES = ROOT / "scripts/hsc/plans/deep23_pilot.md"
CODE = [Path(__file__).resolve(), RULES, *(ROOT / "scripts" / n for n in (
    "rubin/season_gpu.py", "rubin/season_gpu.m", "rubin/season_gpu.metal", "rubin/season_search.py", "rubin/survey_link.py",
    "planet_x2/ssp_bright.py", "common/orbits.py", "common/rubin_orbit.py"))]
PICTURES = 56
CENTRE = 352.3, -0.2        # deg
FIXED = 0.6                 # arcsec: a source this near one of another night is fixed
APART = 0.8                 # days between nights compared for that
COVERED = 20.0              # arcsec: a night with a source this near has looked here
WAIT = 15 / 1440            # days between the first and last sighting of a night
SPEED = 1.6                 # arcsec per hour, fastest drift within a night (1.4 at 25 AU on these nights)
JOIN = 0.25                 # arcsec added to that drift
CENTROID, SYSTEM = 0.6, 0.05    # error of one position: CENTROID x seeing / (S/N), and a fixed part in arcsec
RULE = O.Rule(sigma=0.08, floor=0.3)
NEAR, FAR = 25.0, 2000.0    # AU
NIGHTS = 3
SINGLES = 1                 # single nights a link needs if it has only two full ones
CHANCE_P = 1e-3
BRIGHT_P = 1e-6             # brightness_p assumes average colours; the 1e-3 of the Rubin search lost 2% of the artificial objects
TILE = 0.5                  # deg
STARTS = 130.0,             # AU, first guesses of the distance
TWO_STARTS = 38.0, 130.0    # from 130 AU alone the solver can settle on a wrong, far orbit through two nights
SLIDES = 10
SEED = 20261224
FAKE_DISTANCES = (35.0, 45.0, 60.0, 90.0, 140.0, 200.0, 400.0, 1000.0)
FAKES = 500                 # per distance
FAKE_MAG = 22.5, 25.5       # r
FAKE_HALF = 1.3             # deg
FAKE_LOSS = 0.05            # flagged or otherwise lost sources
BLEND = 1.0                 # arcsec: hidden by a source of the same picture
KNOWN = 1.0                 # arcsec between a known object's predicted place and a source


# ---------------------------------------------------------------- source lists

def visits() -> list[dict]:
    out = []
    for path in sorted(LISTS.glob("[0-9]*.npz")):
        if ".part" in path.name:
            continue
        z = np.load(path)
        zero = dict(zip(z["feet_ccd"].tolist(), z["zeropt"].astype(float)))
        scale = 10 ** (-.4 * (np.array([zero[c] for c in z["ccd"].tolist()]) - 31.4))
        out.append(dict(visit=int(path.stem), mjd=float(z["mjd"]), band=str(z["band"]), seeing=float(z["seeing"]),
                        xyz=unit(z["ra"], z["dec"]), flux=z["flux"] * scale, err=z["err"] * scale, good=~(z["bad"] | z["parent"]),
                        feet=z["feet"], noise=z["depth"].astype(float) * 10 ** (-.4 * (z["zeropt"].astype(float) - 31.4))))
    seen, _ = observer_xyz(np.array([v["mjd"] for v in out]))
    for v, xyz in zip(out, seen):
        v["observer"], v["night"] = xyz, int(v["mjd"])
    return out


def stack(vs: list[dict], fakes: list[dict] | None = None) -> dict:
    """Usable sources of all visits, one row each. fake is -1 for a real source."""
    cols = {k: [] for k in ("xyz", "flux", "err", "mjd", "night", "seeing", "band", "observer", "fake")}
    for i, v in enumerate(vs):
        add = fakes[i] if fakes else None
        n, good = int(v["good"].sum()), v["good"]
        m = len(add["flux"]) if add else 0
        for k in ("xyz", "flux", "err"):
            cols[k].append(np.concatenate([v[k][good], add[k]]) if m else v[k][good])
        cols["fake"].append(np.r_[np.full(n, -1), add["fake"]] if m else np.full(n, -1))
        for k in ("mjd", "night", "seeing"):
            cols[k].append(np.full(n + m, v[k]))
        cols["band"].append(np.full(n + m, v["band"][4].lower()))
        cols["observer"].append(np.broadcast_to(v["observer"], (n + m, 3)))
    return {k: np.concatenate(x) for k, x in cols.items()}


def moving(col: dict, vs: list[dict], fakes: list[dict] | None = None) -> np.ndarray:
    """Rows not seen at the same place on another night, where another night has looked. Flagged sources count as seen,
    and so do the artificial objects: a very slow one hides itself, as a real one would."""
    clear, looked = np.ones(len(col["mjd"]), bool), np.zeros(len(col["mjd"]), bool)
    when = {n: np.mean([v["mjd"] for v in vs if v["night"] == n]) for n in {v["night"] for v in vs}}
    for n in when:
        tree = cKDTree(np.concatenate([x["xyz"] for x in (*vs, *(fakes or [])) if x["night"] == n]))
        rows = np.flatnonzero(clear & np.isin(col["night"], [m for m in when if abs(when[m] - when[n]) > APART]))
        far = tree.query(col["xyz"][rows], distance_upper_bound=COVERED / AS, workers=-1)[0] * AS
        clear[rows[far < FIXED]] = False
        looked[rows[far < COVERED]] = True
    return np.flatnonzero(clear & looked)


# ---------------------------------------------------------------- one night

def sightings(col: dict, frame: np.ndarray) -> dict:
    """Objects of each night: their mean place, and in a full night (two sightings, WAIT apart) the place in each half."""
    xy, error = project(col["xyz"] @ frame.T), np.hypot(SYSTEM, CENTROID * col["seeing"] * col["err"] / np.abs(col["flux"]))
    out = {k: [] for k in ("mean", "halves", "night", "flux", "err", "band", "fake", "count", "rate", "full")}
    for night in np.unique(col["night"]):
        rows = np.flatnonzero(col["night"] == night)
        rows = rows[np.argsort(col["mjd"][rows], kind="stable")]
        t = col["mjd"][rows]
        i, j = cKDTree(xy[rows]).query_pairs(JOIN + SPEED * 24 * np.ptp(t), output_type="ndarray").T
        dt = 24 * np.abs(t[i] - t[j])
        ok = (dt > 0) & (np.linalg.norm(xy[rows[i]] - xy[rows[j]], axis=1) < JOIN + SPEED * dt)
        label = connected_components(coo_matrix((np.ones(ok.sum(), bool), (i[ok], j[ok])), (len(rows),) * 2), directed=False)[1]
        by = np.argsort(label, kind="stable")
        for k in np.split(rows[by], np.flatnonzero(np.diff(label[by])) + 1):
            when = col["mjd"][k]
            full = when[-1] - when[0] >= WAIT
            w = 1 / error[k] ** 2
            middle = np.average(when, weights=w)
            half = when > (when[0] + when[-1]) / 2
            mean = lambda a, m: np.average(a[m], axis=0, weights=w[m])
            place = lambda m: (*mean(xy[k], m), mean(when, m), *mean(col["observer"][k], m) @ frame.T)
            whole = place(np.ones(len(k), bool))
            first, second = (place(~half), place(half)) if full else (whole, whole)
            out["mean"].append(whole), out["halves"].append((first, second)), out["full"].append(full)
            out["rate"].append([(second[c] - first[c]) / (second[2] - first[2]) if full else 0 for c in (0, 1)])
            f = 1 / col["err"][k] ** 2
            out["night"].append(night), out["count"].append(len(k)), out["band"].append(col["band"][k[0]])
            out["flux"].append(np.average(col["flux"][k], weights=f)), out["err"].append(f.sum() ** -.5)
            out["fake"].append(col["fake"][k[0]] if (col["fake"][k] == col["fake"][k[0]]).all() else -2)
    return {k: np.array(v) for k, v in out.items()}


def orbit_points(s: dict, rows: np.ndarray, t0: float) -> tuple[np.ndarray, np.ndarray]:
    """Points of the fit for sightings `rows`: both halves of a full night, one place of a single one. And how many each."""
    use = np.c_[np.ones(len(rows), bool), s["full"][rows]]
    return as_points(s["halves"][rows][use], t0), use.sum(1)


def as_points(rows: np.ndarray, t0: float) -> np.ndarray:
    rows = rows.reshape(-1, 6)
    return O.points(rows[:, :2], rows[:, 2] - t0, rows[:, 3:])


# ---------------------------------------------------------------- linking

def pairs(s: dict, sigma: float = RULE.sigma, longest: float = np.inf) -> np.ndarray:
    """Objects of two full nights whose drifts lead to each other, at most `longest` days apart, as rows (earlier, later)."""
    out = [np.empty((0, 2), int)]
    m, rate = s["mean"], s["rate"]
    wait = np.maximum(s["halves"][:, 1, 2] - s["halves"][:, 0, 2], WAIT / 2)
    loose = 4 * math.sqrt(2) * sigma / wait
    nights = np.unique(s["night"])
    for a, first in enumerate(nights):
        for second in nights[a + 1:][nights[a + 1:] - first <= longest]:
            i, j = (np.flatnonzero((s["night"] == n) & s["full"]) for n in (first, second))
            if not len(i) or not len(j):
                continue
            gap = m[j, 2].mean() - m[i, 2].mean()
            bend = 0.5 * 0.0003 * gap ** 2 / NEAR * AS        # the Earth's acceleration, 0.0003 AU/day^2, at the nearest distance
            tree = cKDTree(m[j, :2])
            near = tree.query_ball_point(m[i, :2] + rate[i] * gap, loose[i] * gap + bend + 1, workers=-1)
            k = np.repeat(i, [len(x) for x in near])
            if not len(k):
                continue
            l = j[np.concatenate([x for x in near if x]).astype(int)]
            dt = (m[l, 2] - m[k, 2])[:, None]
            back = np.linalg.norm(m[l, :2] - rate[l] * dt - m[k, :2], axis=1)
            ok = back < loose[l] * dt[:, 0] + bend + 1
            out.append(np.c_[k[ok], l[ok]])
    return np.concatenate(out)


def first_orbits(p: np.ndarray, s: dict, t0: float, start: float = STARTS[0]) -> np.ndarray:
    """Tracks of two nights, started on a line at `start` AU."""
    a, b = s["mean"][p[:, 0]], s["mean"][p[:, 1]]
    def body(m):
        ray = np.c_[m[:, :2] / AS, np.ones(len(m))]
        return m[:, 3:] + start * ray / np.linalg.norm(ray, axis=1)[:, None]
    ra, rb = body(a), body(b)
    epoch = (a[:, 2] + b[:, 2]) / 2 - t0
    mid, v = (ra + rb) / 2, (rb - ra) / (b[:, 2] - a[:, 2])[:, None]
    state = np.c_[mid[:, :2] / mid[:, 2:] * AS, v[:, :2] / mid[:, 2:] * AS, 1 / mid[:, 2]]
    return O.tracks(state, epoch, np.full(len(p), 4))


def link(s: dict, t0: float, rule: O.Rule = RULE, longest: float = np.inf, tile: float = TILE, margin: float = 900.0,
         keeps=bound, starts: tuple = STARTS) -> list[dict]:
    """Links of NIGHTS nights or more, each sighting used once; the longest and best fitting first. First orbits start
    from nights at most `longest` days apart. They are followed `margin` arcsec beyond their tile of `tile` degrees. `keeps` tells which
    orbits count: bound ones, or `may_be_bound`."""
    if len(s["night"]) < NIGHTS:
        return []
    order = np.argsort(s["night"], kind="stable")
    s = {k: v[order] for k, v in s.items()}
    dets = as_points(s["mean"], t0)
    sets: dict = {}
    seeds = pairs(s, rule.sigma, longest)
    place = np.floor(s["mean"][:, :2] / (3600 * tile)).astype(int)
    keys, which = np.unique(place[seeds[:, 0]], axis=0, return_inverse=True)
    for (n, key), start in product(enumerate(keys), starts):
        p = seeds[which.ravel() == n]
        pts = as_points(s["halves"][p].reshape(-1, 6), t0)
        track = first_orbits(p, s, t0, start)
        for _ in range(2):      # one run of the solver changes the distance by at most a factor of 4.8
            fit = O.settle(track, pts, rule)
            track["state"] = fit["state"]
        ok = np.flatnonzero(fit["chi"] < rule.per_dof * 3)
        if not len(ok):
            continue
        track = track[ok]
        track["first"], p = 4 * ok, p[ok]
        low, high = key * 3600 * tile - margin, (key + 1) * 3600 * tile + margin
        local = np.flatnonzero(((s["mean"][:, :2] > low) & (s["mean"][:, :2] < high)).all(1))
        k, j, f = O.follow(track, pts, dets[local], s["night"][local], NIGHTS - 3, rule)
        for a, b, x in zip(k, j, f):
            rows = {int(s["night"][q]): int(q) for q in (local[i] for i in x["hits"][:min(x["nights"], 8)])}
            rows |= {int(s["night"][q]): int(q) for q in (*p[a], local[b])}
            if enough(s["full"][list(rows.values())]):
                sets.setdefault(tuple(sorted(rows.values())), (x["state"], track["epoch"][a]))
    return best(sets, s, t0, rule, keeps)


def enough(full: np.ndarray) -> bool:
    return full.sum() >= NIGHTS or full.sum() == 2 and (~full).sum() >= SINGLES


def may_be_bound(state: np.ndarray) -> bool:
    """Sideways motion alone below escape speed: weeks of data hardly show motion along the line of sight."""
    return bound(np.r_[state[:5], 0.0])


def best(sets: dict, s: dict, t0: float, rule: O.Rule = RULE, keeps=bound) -> list[dict]:
    if not sets:
        return []
    pts, each = orbit_points(s, np.concatenate([list(r) for r in sets]), t0)
    size = np.add.reduceat(each, np.r_[0, np.cumsum([len(r) for r in sets])[:-1]])
    track = O.tracks(np.zeros((len(sets), 5)), np.array([e for _, e in sets.values()]), size)
    track["state"] = [x for x, _ in sets.values()]
    out = []
    for rows, n, f in zip(sets, size, O.settle(track, pts, rule)):
        p, distance = float(chi2.sf(f["chi"], 2 * n - 6)), float(1 / f["state"][4])
        if p < CHANCE_P or not keeps(f["state"]) or not NEAR <= distance < FAR:
            continue
        r = list(rows)
        bright = brightness_p(s["flux"][r], s["err"][r], s["band"][r])
        if bright >= BRIGHT_P:
            out.append(dict(rows=r, nights=len(r), full=int(s["full"][r].sum()), chi=round(float(f["chi"]), 2), p=round(p, 4), distance_au=round(distance, 1),
                            brightness_p=round(bright, 4), fakes=sorted({int(x) for x in s["fake"][r]}),
                            place=[[*map(float, m[:3])] for m in s["mean"][r]], band="".join(s["band"][r]), count=s["count"][r].tolist(),
                            mag=np.round(31.4 - 2.5 * np.log10(s["flux"][r]), 2).tolist()))
    kept, used = [], set()
    for x in sorted(out, key=lambda x: (-x["nights"], -x["full"], x["chi"])):
        if not used & set(x["rows"]):
            used |= set(x["rows"])
            kept.append(x)
    return kept


# ---------------------------------------------------------------- artificial objects

def make_fakes(vs: list[dict], frame: np.ndarray, count: int = FAKES, seed: int = SEED) -> tuple[list[dict], list[dict]]:
    """Bound objects added to the source lists, picture by picture, and the truth about each."""
    rng = np.random.default_rng(seed)
    mjd, seen = np.array([v["mjd"] for v in vs]), np.array([v["observer"] for v in vs])
    colours, ref = kbo_colors(), len(vs) // 2
    path, truth = [], []
    for distance in FAKE_DISTANCES:
        for _ in range(count):
            ra, dec = CENTRE[0] + rng.uniform(-FAKE_HALF, FAKE_HALF), CENTRE[1] + rng.uniform(-FAKE_HALF, FAKE_HALF)
            r0, way = seen[ref] + distance * unit(ra, dec)[0], rng.normal(size=3)
            v0 = way / np.linalg.norm(way) * math.sqrt(2 * MASSES.sum() / np.linalg.norm(r0)) * rng.uniform(0, .95) ** (1 / 3)
            path.append(project(unit(*integrate_gravity(r0, v0, mjd[ref], mjd, seen)) @ frame.T))
            truth.append(dict(distance=distance, mag=float(rng.uniform(*FAKE_MAG)), colour=list(map(float, colours[rng.integers(len(colours))]))))
    path, added = np.array(path), []
    for i, v in enumerate(vs):
        xy, ccd = path[:, i], np.full(len(path), -1)
        for c, foot in enumerate(v["feet"]):
            ccd[inside(project(unit(foot[:, 0], foot[:, 1]) @ frame.T), xy)] = c
        k = np.flatnonzero((ccd >= 0) & (rng.random(len(path)) > FAKE_LOSS))
        noise = v["noise"][ccd[k]]
        flux = 10 ** (-.4 * (np.array([band_mag(truth[q]["mag"], *truth[q]["colour"], v["band"]) for q in k]) - 31.4)) + rng.normal(size=len(k)) * noise
        rays = np.c_[xy[k] / AS, np.ones(len(k))] @ frame
        rays /= np.linalg.norm(rays, axis=1)[:, None]
        hidden = cKDTree(v["xyz"]).query(rays, distance_upper_bound=BLEND / AS)[0] < np.inf
        ok = (flux > 5 * noise) & ~hidden
        k, flux, noise = k[ok], flux[ok], noise[ok]
        error = np.hypot(SYSTEM, CENTROID * v["seeing"] * noise / flux)[:, None]
        rays = np.c_[(xy[k] + rng.normal(size=(len(k), 2)) * error) / AS, np.ones(len(k))] @ frame
        added.append(dict(xyz=rays / np.linalg.norm(rays, axis=1)[:, None], flux=flux, err=noise, fake=k, night=v["night"]))
    times: dict = {}
    for v, a in zip(vs, added):
        for q in a["fake"]:
            times.setdefault(int(q), {}).setdefault(v["night"], []).append(v["mjd"])
    for q, t in enumerate(truth):
        t["nights"] = sum(max(x) - min(x) >= WAIT for x in times.get(q, {}).values())
    return added, truth


# ---------------------------------------------------------------- known objects

def places(names: list[str]) -> None:
    """Predicted RA and Dec of known objects at every picture, saved for `report`. Only public names go to JPL."""
    from scripts.planet_x2.known_eph import horizons
    from scripts.planet_x2.ssp_bright import HOME
    import pandas as pd

    when = pd.read_csv(HOME / "deep23_pilot_frames.csv").groupby("visit").mjd.first()
    out = {name: [[int(v), r["ra"], r["dec"]] for v, r in zip(when.index, horizons(name + ";", when.to_numpy() + 2400000.5))] for name in names}
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / "known_places.json").write_text(json.dumps(out))


def known(vs: list[dict], links: list[dict]) -> list[dict]:
    """For each known object: the nights on which its place holds a usable source twice, WAIT apart, and its link."""
    frame, trees = basis(*CENTRE), {v["visit"]: cKDTree(v["xyz"][v["good"]]) for v in vs}
    out = []
    for name, rows in json.loads((OUT / "known_places.json").read_text()).items():
        at = {v: unit(ra, dec)[0] for v, ra, dec in rows}
        times: dict = {}
        for v in vs:
            if trees[v["visit"]].query(at[v["visit"]])[0] * AS < KNOWN:
                times.setdefault(v["night"], []).append(v["mjd"])
        nights = [n for n, t in times.items() if max(t) - min(t) >= WAIT]
        path = np.array([[v["mjd"], *project(at[v["visit"]] @ frame.T)] for v in vs])
        path = path[np.argsort(path[:, 0])]
        off = lambda x: max(math.dist((p[0], p[1]), [np.interp(p[2], path[:, 0], path[:, c]) for c in (1, 2)]) for p in x["place"])
        mine = [k for k, x in enumerate(links) if off(x) < 2 * KNOWN]
        out.append(dict(name=name, nights=len(nights), links=mine))
    return out


# ---------------------------------------------------------------- runs

def checksums() -> dict:
    lists = sorted(p for p in LISTS.glob("[0-9]*.npz") if ".part" not in p.name)
    return {str(p.relative_to(ROOT)): hashlib.sha256(p.read_bytes()).hexdigest() for p in (*CODE, *lists)}


def lock() -> None:
    files, path = checksums(), OUT / "lock.json"
    if path.exists():
        raise SystemExit("already locked")
    if len(files) != len(CODE) + PICTURES:
        raise SystemExit(f"{len(files) - len(CODE)} of {PICTURES} pictures are here")
    path.write_text(json.dumps(dict(locked=time.strftime("%Y-%m-%d %H:%M"), files=files), indent=1))


def locked() -> bool:
    path = OUT / "lock.json"
    return path.is_file() and json.loads(path.read_text())["files"] == checksums()


def prepare(fakes: bool, seed: int = SEED) -> tuple[dict, float, dict]:
    frame, vs = basis(*CENTRE), visits()
    added, truth = make_fakes(vs, frame, seed=seed) if fakes else (None, [])
    col = stack(vs, added)
    keep = moving(col, vs, added)
    s = sightings({k: v[keep] for k, v in col.items()}, frame)
    nights = sorted({v["night"] for v in vs})
    return s, min(v["mjd"] for v in vs), dict(visits=len(vs), nights=nights, sources=len(col["mjd"]), moving=len(keep), truth=truth,
                                              full=[int((s["full"] & (s["night"] == n)).sum()) for n in nights],
                                              single=[int((~s["full"] & (s["night"] == n)).sum()) for n in nights])


def slide(s: dict, rng: np.random.Generator) -> dict:
    pts = np.zeros(len(s["night"]), O.POINT)
    moved = slid(pts, s["night"], rng)
    shift = np.c_[moved["x"], moved["y"]].astype(float) * AS
    mean, halves = s["mean"].copy(), s["halves"].copy()
    mean[:, :2] += shift
    halves[:, :, :2] += shift[:, None]
    return dict(s, mean=mean, halves=halves)


KINDS = [(2, 1), (3, 0), (2, 2), (2, 3), (3, 1), (3, 2), (4, 0), (4, 1), (5, 0)]     # full and single nights


def tally(links: list[dict]) -> dict:
    """Links by their number of full and single nights."""
    return {f"{f}+{o}": sum((x["full"], x["nights"] - x["full"]) == (f, o) for x in links) for f, o in KINDS}


def recovered(links: list[dict], truth: list[dict]) -> dict:
    """Of the objects seen on NIGHTS nights: how many are found, by distance and by brightness."""
    whole = {x["fakes"][0] for x in links if len(x["fakes"]) == 1 and x["fakes"][0] >= 0}
    able = [(t, q in whole) for q, t in enumerate(truth) if t["nights"] >= NIGHTS]
    count = lambda rows: [len(rows), sum(f for _, f in rows)]
    out = {f"{d:.0f} AU, r<=24.5": count([x for x in able if x[0]["distance"] == d and x[0]["mag"] <= 24.5]) for d in FAKE_DISTANCES}
    extra = [q in whole for q, t in enumerate(truth) if t["nights"] == 2]
    out["seen on two full nights"] = [len(extra), sum(extra)]
    return out | {f"r {m:.1f}-{m + .5:.1f}": count([x for x in able if m < x[0]["mag"] <= m + .5]) for m in np.arange(22.5, 25.5, .5)}


def run(step: str) -> None:
    ready = locked()
    if step == "real" and not ready:
        raise SystemExit("the rules are not locked, or the rules or code changed since")
    OUT.mkdir(parents=True, exist_ok=True)
    began = time.monotonic()
    seed = SEED + 100 * ready       # new random numbers for the runs that are judged
    s, t0, info = prepare(step == "fakes", seed)
    truth = info.pop("truth")
    print(json.dumps(info), f"{time.monotonic() - began:.0f} s", flush=True)
    result = dict(info, locked=ready)
    if step == "slid":
        rng = np.random.default_rng(seed + 1)
        result["skies"] = []
        for _ in range(SLIDES):
            found = link(slide(s, rng), t0)
            result["skies"].append(tally(found))
            print(result["skies"][-1], f"{time.monotonic() - began:.0f} s", flush=True)
    elif step == "fakes":
        links = [x for x in link(s, t0) if max(x["fakes"]) >= 0]     # links of real sources stay hidden
        result.update(recovered=recovered(links, truth), mixed=sum(len(x["fakes"]) > 1 for x in links), links=links, truth=truth)
        print(json.dumps(result["recovered"], indent=1), "mixed", result["mixed"], f"{time.monotonic() - began:.0f} s")
    else:
        result["links"] = link(s, t0)
    (OUT / f"{step}{'' if ready else '_trial'}.json").write_text(json.dumps(result))


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("step", choices=("slid", "fakes", "places", "real", "lock", "report"))
    ap.add_argument("names", nargs="*")
    args = ap.parse_args()
    step = args.step
    if step == "lock":
        lock()
    elif step == "places":
        places(args.names)
    elif step == "report":
        found = json.loads((OUT / "real.json").read_text())["links"]
        skies = json.loads((OUT / "slid.json").read_text())["skies"]
        for kind, n in tally(found).items():
            print(f"{kind} nights: {n} links, {np.mean([k[kind] for k in skies]):.1f} by chance")
        seen = [k for k in known(visits(), found) if k["nights"] >= NIGHTS]
        print(f"known objects seen on {NIGHTS} nights: {len(seen)}, linked: {sum(bool(k['links']) for k in seen)}")
        for k in seen:
            print(f"  {k['name']}: {k['nights']} nights, " + (", ".join(f"link of {found[n]['nights']}" for n in k["links"]) or "missed"))
        old = {n for k in seen for n in k["links"]}
        print("links of unknown objects, 4 nights or more:", sum(x["nights"] > NIGHTS and n not in old for n, x in enumerate(found)))
    else:
        run(step)


if __name__ == "__main__":
    main()
