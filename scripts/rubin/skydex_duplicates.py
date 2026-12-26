"""Find distant objects posted to Skydex more than once under different names.

    git clone --depth 1 --filter=blob:none --no-checkout https://github.com/macrogrants/skydex data/surveys/skydex
    git -C data/surveys/skydex sparse-checkout set --no-cone '/*' '!/findings/assets' && git -C data/surveys/skydex checkout
                                                        # later: git -C data/surveys/skydex pull --depth 1
    .venv/bin/python -B -m scripts.rubin.skydex_duplicates [--repo PATH] [--slides 3]

Skydex's own check compares one sky position per entry, so it cannot tell that an object seen in 2014 and one seen in
2022 are the same body. This one reads the positions in the entries' ADES files (.psv) and the orbits in their tables:
  shared   the same detection (5 minutes, 1 arcsec) is listed under two names. Works for any moving object.
  orbit    one orbit beyond 20 AU, fitted to one object, predicts the other, and a joint fit then holds both.
  shape    a fitted or published orbit has the same plane, ellipse and size as another object's published orbit. For
           catalogues that give orbits but no positions. Weaker: it does not test where the object is on its orbit.
--slides repeats the last two steps with every compared object moved 0.3-1 deg, or its orbit turned: what they find then
is chance. Everything runs on the local copy; nothing is sent anywhere.
A match is a lead: look at the images and the entries before telling anyone.
"""
from __future__ import annotations

import argparse
import json
import os
import re
from concurrent.futures import ProcessPoolExecutor
from dataclasses import dataclass, replace
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
REPO = ROOT / "data" / "surveys" / "skydex"
OUT = ROOT / "data" / "rubin" / "skydex_duplicates.json"
NAMES = ("permID", "provID", "trkSub")
PLACEHOLDERS = {"", "null", "none", "?"}
AU_KM = 149597870.7
SAME_TIME, SAME_PLACE = 300 / 86400, 1.0  # days, arcsec
SPAN = (55100.0, 62900.0)  # MJD covered by the planet positions in rubin_orbit
SIGMA_FLOOR, SIGMA_DEFAULT = 0.1, 0.3  # arcsec; quoted errors are often smaller than the real scatter
EARTH_RADIUS_AT_30_AU = 0.3  # arcsec, extra error when a ground station's place is unknown
FAR_SPACECRAFT = {"258", "273", "274", "275", "289"}  # useless without their own position columns
MAUNAKEA = (-155.47, 19.82, 4200.0)
GROUND = {"X05": (-70.7494, -30.2446, 2694.0), "W84": (-70.8064, -30.1696, 2211.0), "568": MAUNAKEA, "T14": MAUNAKEA,
          "T09": MAUNAKEA, "705": (-105.82, 32.78, 2788.0), "645": (-105.82, 32.78, 2788.0), "309": (-70.40, -24.63, 2635.0),
          "304": (-70.70, -29.01, 2282.0), "G96": (-110.79, 32.44, 2790.0),
          "F51": (-156.256, 20.707, 3055.0), "F52": (-156.256, 20.707, 3055.0)}  # km-level is enough at 20 AU
ELEMENTS = dict(a=("a", "a_au", "a_bary_au", "a_bary", "semimajor_axis_au"), e=("e", "e_bary", "ecc", "eccentricity"),
                incl=("i", "i_deg", "inc", "incl", "inc_deg", "i_bary_deg", "inclination_deg"),
                node=("node", "om", "omega_node", "node_deg", "raan_deg", "Omega", "Omega_deg", "lan_deg", "ascending_node_deg"),
                peri=("peri", "w", "argperi", "omega", "argperi_deg", "peri_deg", "omega_deg", "aop_deg", "w_deg", "arg_peri_deg"))
LABELS = ("trkSub", "designation", "desig", "object", "name", "id", "label")
AXES = (20.0, 2000.0)  # AU
SHAPE_ERROR = np.array([5e-4, 5e-4, 0.003, 0.003, 0.001])  # typical scatter of published orbits against ours (24 December 2026)
SHAPE_USEFUL = np.array([1e-3, 1e-3, 0.02, 0.02, 0.01])  # a fitted orbit less certain than this would match many by chance
CLOSE_STARTS = (30.0, 45.0, 70.0)  # AU, for the few fits that fail from the usual 200 AU and beyond
MAX_REGION = 3600.0  # arcsec, half-length of the 95% prediction beyond which a match would mean nothing
NEAR = 60.0  # arcsec added to the prediction, for errors the linear region leaves out


@dataclass
class Tracked:
    """One object as Skydex has it: its names, the entries that list it, and its detections in time order."""
    entries: frozenset
    names: frozenset
    mjd: np.ndarray  # UTC
    t: np.ndarray  # TDB
    ra: np.ndarray
    dec: np.ndarray
    sigma: np.ndarray
    station: np.ndarray  # barycentric AU, one row per detection

    @property
    def label(self) -> str:
        return "/".join(sorted(self.names))

    @property
    def nights(self) -> int:
        return len(set(np.floor(self.mjd - 0.2).astype(int)))


@dataclass
class Fitted:
    frame: np.ndarray
    model: object
    orbit: object
    count: int

    @property
    def scatter(self) -> float:
        """Reduced chi-square, at least 1."""
        return max(1.0, self.orbit.residual_chi2 / max(1, 2 * self.count - 6))

    @property
    def au(self) -> float:
        return float(1 / self.orbit.state[4])


def psv_rows(text: str) -> list[dict]:
    """Rows of an ADES pipe-separated file. A file may hold several tables, each with its own header."""
    header, rows = None, []
    for line in text.splitlines():
        cells = [c.strip() for c in line.split("|")]
        if "obsTime" in cells and "ra" in cells:
            header = cells
        elif header and len(cells) == len(header):
            rows.append(dict(zip(header, cells)))
    return rows


def number(text: str | None) -> float | None:
    try:
        value = float(text)
    except (TypeError, ValueError):
        return None
    return value if np.isfinite(value) else None


def error(row: dict, station_known: bool) -> float:
    quoted = [v for v in (number(row.get("rmsRA")), number(row.get("rmsDec"))) if v]
    sigma = max(max(quoted, default=SIGMA_DEFAULT), SIGMA_FLOOR)
    return sigma if station_known else float(np.hypot(sigma, EARTH_RADIUS_AT_30_AU))


def offset_km(row: dict) -> np.ndarray | None:
    """A spacecraft's own place relative to the Earth's centre."""
    xyz = [number(row.get(k)) for k in ("pos1", "pos2", "pos3")]
    if None in xyz or row.get("ctr", "399") != "399":
        return None
    return np.array(xyz) * (AU_KM if row.get("sys") == "ICRF_AU" else 1.0)


def stations(mjd_utc: np.ndarray, codes: list[str], offsets: list) -> tuple[np.ndarray, np.ndarray]:
    """TDB and barycentric place (AU) of each observation."""
    from astropy import units as u
    from astropy.coordinates import EarthLocation, get_body_barycentric
    from astropy.time import Time
    from astropy.utils import iers

    time = Time(mjd_utc, format="mjd", scale="utc")
    time.delta_ut1_utc = 0.0
    place = get_body_barycentric("earth", time, ephemeris="builtin").xyz.to_value(u.au).T.copy()
    codes = np.array(codes)
    own = np.array([o is not None for o in offsets])
    if own.any():
        place[own] += np.array([o for o in offsets if o is not None]) / AU_KM
    with iers.conf.set_temp("auto_download", False), iers.conf.set_temp("auto_max_age", None):
        for code in set(codes[~own]) & set(GROUND):
            k = ~own & (codes == code)
            when = time[k]
            when.delta_ut1_utc = 0.0
            lon, lat, height = GROUND[code]
            site = EarthLocation.from_geodetic(lon * u.deg, lat * u.deg, height * u.m)
            place[k] += site.get_gcrs_posvel(when)[0].xyz.to_value(u.au).T
    return time.tdb.mjd, place


def load(repo: Path) -> list[Tracked]:
    """Every object with positions, exact repeats of a detection dropped and copies in several entries merged."""
    from astropy.time import Time

    kept = []
    for path in sorted((repo / "findings").rglob("*.psv")):
        entry = path.relative_to(repo / "findings").parts[1]
        for row in psv_rows(path.read_text(errors="replace")):
            names = frozenset(row.get(k, "") for k in NAMES if row.get(k, "").lower() not in PLACEHOLDERS)
            ra, dec, code, offset = number(row["ra"]), number(row["dec"]), row.get("stn", ""), offset_km(row)
            if not names or ra is None or dec is None or (offset is None and code in FAR_SPACECRAFT):
                continue
            try:
                mjd = Time(row["obsTime"].rstrip("Z"), format="isot", scale="utc").mjd
            except ValueError:
                continue
            if SPAN[0] < mjd < SPAN[1]:
                kept.append((entry, names, mjd, ra, dec, error(row, offset is not None or code in GROUND), code, offset))
    t, place = stations(np.array([k[2] for k in kept]), [k[6] for k in kept], [k[7] for k in kept])
    groups: dict = {}
    for n, k in enumerate(kept):
        groups.setdefault((k[0], best_name(k[1])), {}).setdefault((round(k[2], 5), round(k[3], 5), round(k[4], 5)), n)
    found = []
    for (entry, _), members in sorted(groups.items()):
        n = sorted(members.values(), key=lambda q: kept[q][2])
        mjd, ra, dec, sigma = (np.array([kept[q][c] for q in n]) for c in (2, 3, 4, 5))
        found.append(Tracked(frozenset({entry}), frozenset().union(*(kept[q][1] for q in n)), mjd, t[n], ra, dec, sigma, place[n]))
    return merge_copies(found)


def designation(name: str) -> bool:
    return " " in name or name.isdigit()


def merge_copies(objects: list[Tracked]) -> list[Tracked]:
    """Join objects with a common name, if it is an official designation or they also share a detection."""
    merged: list[Tracked] = []
    for o in objects:
        same = [m for m in merged if any(map(designation, m.names & o.names)) or (m.names & o.names and shared(m, o).any())]
        for m in same:
            merged.remove(m)
            o = join(m, o)
        merged.append(o)
    return merged


def join(a: Tracked, b: Tracked) -> Tracked:
    new = ~shared(a, b)
    order = np.argsort(np.r_[a.mjd, b.mjd[new]])
    arrays = {k: np.concatenate([getattr(a, k), getattr(b, k)[new]])[order] for k in ("mjd", "t", "ra", "dec", "sigma", "station")}
    return Tracked(a.entries | b.entries, a.names | b.names, **arrays)


def best_name(names: frozenset) -> str:
    """The designation where there is one (it holds a space or is a number), else the observer's own label."""
    return min(names, key=lambda n: (not designation(n), n))


def separation(ra1, dec1, ra2, dec2):
    """Arcsec, for small angles."""
    return 3600 * np.hypot(((ra1 - ra2 + 180) % 360 - 180) * np.cos(np.radians(dec1)), dec1 - dec2)


def shared(a: Tracked, b: Tracked) -> np.ndarray:
    """Which detections of b are also listed under a."""
    same = np.abs(a.mjd[:, None] - b.mjd[None]) < SAME_TIME
    return (same & (separation(a.ra[:, None], a.dec[:, None], b.ra[None], b.dec[None]) < SAME_PLACE)).any(0)


def shared_pairs(objects: list[Tracked]) -> dict:
    """{(i, j): number of shared detections}, found through a sort by time."""
    when = np.concatenate([o.mjd for o in objects])
    ra, dec = (np.concatenate([getattr(o, k) for o in objects]) for k in ("ra", "dec"))
    owner = np.repeat(np.arange(len(objects)), [len(o.mjd) for o in objects])
    order = np.argsort(when)
    pairs = set()
    for step in range(1, len(order)):
        a, b = order[:-step], order[step:]
        close = when[b] - when[a] < SAME_TIME
        if not close.any():
            break
        a, b = a[close], b[close]
        hit = (separation(ra[a], dec[a], ra[b], dec[b]) < SAME_PLACE) & (owner[a] != owner[b])
        pairs |= {tuple(sorted(p)) for p in zip(owner[a[hit]].tolist(), owner[b[hit]].tolist())}
    return {(i, j): int(shared(objects[i], objects[j]).sum()) for i, j in sorted(pairs)}


def observations(frame: np.ndarray, o: Tracked, keep=slice(None)) -> list:
    from scripts.common.rubin_orbit import Observation, project
    from scripts.rubin.rubin_link import basis

    return [Observation(t, frame @ s, project(frame @ basis(ra, dec)[2]), np.broadcast_to(sigma, (2,)), f"{int(m - 0.2)}")
            for t, s, ra, dec, sigma, m in zip(o.t[keep], o.station[keep], o.ra[keep], o.dec[keep], o.sigma[keep], o.mjd[keep])]


def fit_alone(a: Tracked) -> Fitted | None:
    """A bound orbit beyond 20 AU through a."""
    from scripts.rubin.rubin_backsearch import fit_observations
    from scripts.rubin.rubin_link import basis

    if a.nights < 3 or np.ptp(a.mjd) < 1.5:
        return None
    frame = basis(a.ra[0], a.dec[0])
    obs = observations(frame, a)
    got = fit_observations(frame, obs, "cpu") or fit_observations(frame, obs, "cpu", starts=CLOSE_STARTS)
    return None if got is None or not got[2].bound else Fitted(frame, got[0], got[2], len(obs))


def fit_both(a: Tracked, alone: Fitted, b: Tracked) -> Fitted | None:
    """One orbit through a and b, starting from a's own. Shared detections count once."""
    from scripts.common.rubin_orbit import correct

    obs = observations(alone.frame, a) + observations(alone.frame, b, ~shared(a, b))
    try:
        orbit = correct(alone.model, obs, alone.orbit.state.copy())
    except (ValueError, RuntimeError):
        return None
    return Fitted(alone.frame, alone.model, orbit, len(obs)) if orbit.bound else None


def predicted(a: Fitted, objects: list[Tracked]) -> list[int]:
    """Objects whose first detection lies where a's orbit puts it, with a region small enough to mean something."""
    from scripts.common.rubin_orbit import Q95, Observation, project
    from scripts.rubin.rubin_link import basis

    seen = np.array([a.frame @ basis(o.ra[0], o.dec[0])[2] for o in objects])
    front = np.flatnonzero(seen[:, 2] > 0.5)  # within 60 deg of a
    if not len(front):
        return []
    epochs = [Observation(objects[k].t[0], a.frame @ objects[k].station[0], np.zeros(2), np.zeros(2), "") for k in front]
    try:
        centre, slope = a.model.evaluate(a.orbit.state, epochs)
    except (ValueError, RuntimeError):
        return []
    cov = slope @ a.orbit.covariance @ slope.transpose(0, 2, 1) * a.scatter
    miss = np.array([project(s) for s in seen[front]]) - centre
    reach = np.sqrt(Q95 * np.linalg.eigvalsh(cov)[:, 1])
    padded = cov + np.eye(2) * NEAR ** 2 / Q95
    inside = np.einsum("ni,nij,nj->n", miss, np.linalg.inv(padded), miss) < 2 * Q95
    return front[inside & (reach < MAX_REGION)].tolist()


def compare(a: Tracked, alone: Fitted, b: Tracked) -> dict | None:
    """Does one orbit hold both? 'excess' is the misfit b adds over what its errors allow (1 = the 99.9% limit)."""
    from scipy.stats import chi2

    new = int((~shared(a, b)).sum())
    if not new:
        return None
    both = fit_both(a, alone, b)
    if both is None:
        return None
    limit = chi2.ppf(0.999, 2 * new) * alone.scatter
    return dict(excess=(both.orbit.residual_chi2 - alone.orbit.residual_chi2) / limit, au=both.au, new=new)


def shape(a, e, incl, node, peri) -> np.ndarray:
    """An orbit without its phase: orbit pole (2 numbers), eccentricity vector (2) and ln a. Smooth for circular orbits."""
    i, n, w = np.radians([incl, node, peri])
    return np.array([np.sin(i) * np.sin(n), -np.sin(i) * np.cos(n), e * np.cos(n + w), e * np.sin(n + w), np.log(a)])


def state_shape(alone: Fitted, state: np.ndarray) -> np.ndarray:
    """shape() of a fitted state: barycentric, J2000 ecliptic."""
    from scripts.common.rubin_orbit import MASSES, initial

    tilt = np.radians(23.4392911)
    ecliptic = np.array([[1, 0, 0], [0, np.cos(tilt), np.sin(tilt)], [0, -np.sin(tilt), np.cos(tilt)]])
    posvel, _ = initial(state)
    x, v = (ecliptic @ alone.frame.T @ q for q in (posvel[:3], posvel[3:]))
    mu, r = MASSES.sum(), np.linalg.norm(x)
    h = np.cross(x, v)
    pole = h / np.linalg.norm(h)
    e = np.cross(v, h) / mu - x / r
    node = np.arctan2(pole[0], -pole[1])
    along = np.array([np.cos(node), np.sin(node), 0])
    peri = np.arctan2(e @ np.cross(pole, along), e @ along)
    return shape(1 / (2 / r - v @ v / mu), np.linalg.norm(e), *np.degrees([np.arccos(pole[2]), node, peri]))


def shape_of(alone: Fitted) -> tuple[np.ndarray, np.ndarray]:
    """Orbit shape and its covariance."""
    x = alone.orbit.state
    step = np.sqrt(np.diag(alone.orbit.covariance)) * 0.1
    slope = np.array([(state_shape(alone, x + d) - state_shape(alone, x - d)) / (2 * s) for s, d in zip(step, np.diag(step))]).T
    return state_shape(alone, x), slope @ alone.orbit.covariance @ slope.T * alone.scatter


@dataclass
class Published:
    """An orbit in one of an entry's tables."""
    entries: frozenset
    names: frozenset
    shape: np.ndarray

    @property
    def label(self) -> str:
        return "/".join(sorted(self.names))


def table_rows(data) -> list[dict]:
    """Every dictionary inside a JSON value."""
    if isinstance(data, list):
        return [r for d in data for r in table_rows(d)]
    return [data] + [r for v in data.values() for r in table_rows(v)] if isinstance(data, dict) else []


def published_orbit(row: dict) -> tuple[str, np.ndarray] | None:
    label = next((str(row[k]).strip() for k in LABELS if row.get(k)), "")
    values = [next((v for v in (number(row.get(k)) for k in keys) if v is not None), None) for keys in ELEMENTS.values()]
    if not label or None in values or not AXES[0] < values[0] < AXES[1] or not 0 <= values[1] < 1:
        return None
    return label, shape(*values)


def published(repo: Path) -> list[Published]:
    """Named distant orbits in the entries' .csv and .json tables, one per name. A name with differing orbits keeps the first."""
    import csv

    found: dict = {}
    for path in sorted((repo / "findings" / "code").rglob("*")):
        if path.suffix not in (".csv", ".json") or path.stat().st_size > 3e6:
            continue
        text = path.read_text(errors="replace")
        try:
            rows = table_rows(json.loads(text)) if path.suffix == ".json" else list(csv.DictReader(q for q in text.splitlines() if q[:1] not in ("", "#")))
        except (ValueError, csv.Error, RecursionError):
            continue
        entry = path.relative_to(repo / "findings" / "code").parts[0]
        for label, orbit in filter(None, map(published_orbit, rows)):
            entries, _ = found.setdefault(plain(label), (set(), (label, orbit)))
            entries.add(entry)
    return [Published(frozenset(e), frozenset({label}), orbit) for e, (label, orbit) in found.values()]


def turned(orbits: np.ndarray, rng: np.random.Generator) -> np.ndarray:
    """Every orbit turned about the ecliptic pole by its own 10-350 deg."""
    angle = np.radians(rng.uniform(10, 350, len(orbits)))
    out = orbits.copy()
    for k in (0, 2):
        out[:, k] = orbits[:, k] * np.cos(angle) - orbits[:, k + 1] * np.sin(angle)
        out[:, k + 1] = orbits[:, k] * np.sin(angle) + orbits[:, k + 1] * np.cos(angle)
    return out


def shape_matches(shapes: np.ndarray, covs: np.ndarray, orbits: np.ndarray) -> list[tuple[int, int, float]]:
    """(fitted, published, misfit) with misfit 1 at the 99.9% limit."""
    from scipy.stats import chi2

    out = []
    for k, (own, cov) in enumerate(zip(shapes, covs)):
        if (np.sqrt(np.diag(cov)) < SHAPE_USEFUL).all():
            d = orbits - own
            misfit = np.einsum("ni,ij,nj->n", d, np.linalg.inv(cov + np.diag(SHAPE_ERROR ** 2)), d) / chi2.ppf(0.999, 5)
            out += [(k, int(j), float(misfit[j])) for j in np.flatnonzero(misfit <= 1)]
    return out


def shape_pairs(objects: list[Tracked], own: dict, orbits: list[Published], slides: int) -> tuple[list[tuple], list[int]]:
    """Objects and published orbits under different names with the same shape, and how many turned skies give by chance."""
    rng = np.random.default_rng(20261224)
    things = [objects[i] for i in own] + orbits
    target = np.array([o.shape for o in orbits])
    shapes = np.concatenate([[v[0] for v in own.values()], target])
    covs = np.concatenate([[v[1] for v in own.values()], np.zeros((len(orbits), 5, 5))])

    def distinct(matches, skip_names):
        best: dict = {}
        for k, j, misfit in matches:
            a, b = things[k], orbits[j]
            if a is b or (skip_names and same_name(a, b)):
                continue
            key = tuple(sorted((a.label, b.label)))
            if key not in best or misfit < best[key][2]:
                best[key] = (a, b, misfit)
        return list(best.values())

    real = distinct(shape_matches(shapes, covs, target), True)
    return real, [len(distinct(shape_matches(shapes, covs, turned(target, rng)), False)) for _ in range(slides)]


def slid(objects: list[Tracked], rng: np.random.Generator) -> list[Tracked]:
    """Every object moved 0.3-1 deg in its own direction: real matches are gone, crowding stays."""
    moved = []
    for o in objects:
        angle, far = rng.uniform(0, 2 * np.pi), rng.uniform(0.3, 1.0)
        dec = np.clip(o.dec + far * np.sin(angle), -89, 89)
        moved.append(replace(o, ra=(o.ra + far * np.cos(angle) / np.cos(np.radians(dec))) % 360, dec=dec))
    return moved


def orbit_job(job: tuple) -> list[tuple]:
    """i's own orbit shape as (-1, i, i, shape), then (slide, i, j, comparison) for every j it reaches on each sky."""
    i, skies = job
    a = skies[0][i]
    alone = fit_alone(a)
    if alone is None:
        return []
    return [(-1, i, i, shape_of(alone))] + [(s, i, j, compare(a, alone, sky[j])) for s, sky in enumerate(skies) for j in predicted(alone, sky) if j != i]


def _start(skies: list) -> None:
    global SKIES
    SKIES = skies
    os.nice(10)


def _run(i: int) -> list[tuple]:
    return orbit_job((i, SKIES))


def orbit_pairs(objects: list[Tracked], slides: int, workers: int) -> tuple[list[dict], dict]:
    """Best comparison of each pair and slide, and {object: orbit shape} for those with an orbit of their own."""
    rng = np.random.default_rng(20261224)
    skies = [objects] + [slid(objects, rng) for _ in range(slides)]
    with ProcessPoolExecutor(workers, initializer=_start, initargs=(skies,)) as pool:
        rows = [r for part in pool.map(_run, range(len(objects)), chunksize=8) for r in part]
    best: dict = {}
    for s, i, j, got in (r for r in rows if r[0] >= 0):
        key = (s, *sorted((i, j)))
        if got and (key not in best or got["excess"] < best[key]["excess"]):
            best[key] = dict(got, slide=s, i=key[1], j=key[2])
    return list(best.values()), {r[1]: r[3] for r in rows if r[0] == -1}


def entry_texts(repo: Path) -> dict[str, str]:
    """plain() text of each entry: its page, follow-ups and catalogue, where cross-identifications are written."""
    pages = {p.stem: p.read_text(errors="replace") for p in (repo / "findings").glob("*.md")}
    for group, pattern in (("followups", "*.md"), ("code", "catalog.csv")):
        for p in sorted((repo / "findings" / group).rglob(pattern)):
            entry = p.relative_to(repo / "findings" / group).parts[0].removesuffix(".md")
            pages[entry] = pages.get(entry, "") + "\n" + p.read_text(errors="replace")
    return {k: plain(v) for k, v in pages.items()}


def plain(text: str) -> str:
    """MC-KBO01 and MCKBO01 are one name, and so are 2026 DW91 and 2026DW91."""
    return re.sub(r"(?<=\b\d{4}) (?=[A-Z]{2}\d*\b)", "", re.sub(r"[-_]", "", text).upper())


def unpacked(name: str) -> str:
    """plain() name, with a packed MPC designation written out: K25MZ1C is 2025 MC351."""
    digits = "0123456789ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz"
    packed = re.fullmatch(r"([IJK])(\d\d)([A-HJ-Y])([0-9A-Za-z])(\d)([A-HJ-Z])", name)
    if not packed:
        return plain(name)
    century, year, half, tens, ones, letter = packed.groups()
    cycle = 10 * digits.index(tens) + int(ones)
    return f"{18 + 'IJK'.index(century)}{year}{half}{letter}{cycle or ''}"


def same_name(a, b) -> bool:
    return bool({unpacked(n) for n in a.names} & {unpacked(n) for n in b.names})


def mentions(text: str, words) -> bool:
    """Does a plain() text hold any of these words?"""
    return any(re.search(rf"(?<!\w){re.escape(w)}(?!\w)", text) for name in words for w in {plain(name), unpacked(name)})


def status(a, b, texts: dict) -> str:
    """What Skydex already says about the pair."""
    if same_name(a, b):
        return "same name"
    if a.entries & b.entries:
        return "one entry, two names"
    sides = [(texts.get(e, ""), y) for x, y in ((a, b), (b, a)) for e in x.entries]
    if any(mentions(text, y.names) for text, y in sides):
        return "mentioned"
    return "only entry mentioned" if any(mentions(text, y.entries) for text, y in sides) else "NOT LINKED"


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--repo", type=Path, default=REPO)
    ap.add_argument("--out", type=Path, default=OUT)
    ap.add_argument("--slides", type=int, default=3)
    ap.add_argument("--workers", type=int, default=6)
    a = ap.parse_args()
    texts = entry_texts(a.repo)
    moving = {k for k, v in texts.items() if re.search(r"^MOVING:\s*TRUE", v, re.M)}
    objects = load(a.repo)
    print(f"{len(objects)} objects with positions; {len(moving & set().union(*(o.entries for o in objects)))} of {len(moving)} moving entries have a position file")
    common = shared_pairs(objects)
    pairs, fitted = orbit_pairs(objects, a.slides, a.workers)
    print(f"{len(fitted)} objects have an orbit of their own beyond 20 AU")
    good = [p for p in pairs if p["excess"] <= 1]
    print("pairs on one orbit:", sum(p["slide"] == 0 for p in good), "| on slid skies:", [sum(p["slide"] == s for p in good) for s in range(1, a.slides + 1)])
    for name, least in (("real", [p for p in pairs if p["slide"] == 0 and p["excess"] > 1]), ("slid", [p for p in pairs if p["slide"]])):
        print(f"closest rejected, {name}: excess", [round(p["excess"], 1) for p in sorted(least, key=lambda p: p["excess"])[:12]])
    orbits = {(p["i"], p["j"]): p for p in good if p["slide"] == 0}
    table = []
    for i, j in sorted(set(common) | set(orbits)):
        x, y, p = objects[i], objects[j], orbits.get((i, j))
        table.append(dict(status=status(x, y, texts), shared=common.get((i, j), 0), excess=p and round(p["excess"], 2), au=p and round(p["au"], 1),
                          objects=[dict(entries=sorted(o.entries), name=o.label, nights=o.nights, first=float(o.mjd[0]), last=float(o.mjd[-1])) for o in (x, y)]))
    table.sort(key=lambda r: (r["status"] != "NOT LINKED", r["status"], -r["shared"]))
    for r in table:
        x, y = r["objects"]
        print(f"{r['status']:<21} shared {r['shared']:>3}  excess {r['excess']}  {r['au']} AU  {x['name']} ({x['entries'][0]}, {x['nights']} n) = {y['name']} ({y['entries'][0]}, {y['nights']} n)")
    orbits = published(a.repo)
    real, chance = shape_pairs(objects, fitted, orbits, a.slides)
    known = {frozenset(o["name"] for o in r["objects"]) for r in table}
    print(f"\n{len(orbits)} published orbits; pairs of one shape: {len(real)} | with orbits turned: {chance}")
    shapes = [dict(status=status(x, y, texts), misfit=round(m, 2), positions=isinstance(x, Tracked), objects=[dict(entries=sorted(o.entries), name=o.label) for o in (x, y)])
              for x, y, m in real if frozenset((x.label, y.label)) not in known]
    shapes.sort(key=lambda r: (r["status"] != "NOT LINKED", r["status"], r["misfit"]))
    for r in shapes:
        x, y = r["objects"]
        print(f"{r['status']:<21} misfit {r['misfit']:<5} {'fitted' if r['positions'] else 'published'}  {x['name']} ({x['entries'][0]}) = {y['name']} ({y['entries'][0]})")
    table = dict(positions=table, shapes=shapes)
    a.out.write_text(json.dumps(table, indent=1))


if __name__ == "__main__":
    main()
