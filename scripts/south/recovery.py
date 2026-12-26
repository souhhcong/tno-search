"""Multi-pass search for watched southern planes.

Run the wide window, remove accepted rows, search the newly opened windows,
then add ecliptic starts, short-arc alternatives and local-density recovery.
All cross-pass fits use the original sky's row numbers and epoch.
"""

from __future__ import annotations

import inspect
from concurrent.futures import ThreadPoolExecutor
from dataclasses import replace
from functools import lru_cache
from itertools import combinations
from pathlib import Path

import numpy as np
from scipy.spatial import cKDTree

from scripts.south import search as L
from scripts.south import triples_gpu as T_GPU
from scripts.south.simulation import POLE
from scripts.south.fit_cache import FitCache

CELLS = 200., 500.       # arcsec
LOCAL_LIMIT = 5          # includes the detection itself
WORKERS = 9
BATCH = 350_000


def _groups(sky):
    repeated = sky.d.repeats.values > 1
    for rows in sky.d.groupby("night").indices.values():
        for group in (rows[repeated[rows]], rows[~repeated[rows]]):
            if len(group):
                yield group


def _features(sky, rows, mag):
    x, y = (sky.pts[k][rows] * L.AS / 600 for k in ("x", "y"))
    return np.column_stack((x, y, mag[rows] / .5))


def neighbours(sky: L.Sky) -> np.ndarray:
    """Count sources of the same repeat class within ±10 arcmin per axis and ±0.5 mag."""
    count = np.empty(len(sky.d), dtype=int)
    mag, _ = L.brightness(sky.d)
    for group in _groups(sky):
        points = _features(sky, group, mag)
        count[group] = cKDTree(points).query_ball_point(points, 1, p=np.inf, return_length=True)
    return count


class SlideCounts:
    """Reuse within-night counts across translations of one control plane."""

    def __init__(self, sky: L.Sky):
        self.catalogue = sky.d
        self.mag, _ = L.brightness(sky.d)
        self.count = np.empty(len(sky.d), dtype=int)
        self.boundary = []
        for group in _groups(sky):
            points = _features(sky, group, self.mag)
            # Translation cancels except for rounding the shift, product and
            # quotient in float32. Enclose both ends of each pair on both skies.
            scale = np.abs(points[:, :2]).max() + max(L.SLIDE) / 600 + 1
            margin = 32 * np.finfo(np.float32).eps * scale
            if margin >= 1:
                self.boundary.append((group, np.arange(len(group))))
                continue
            tree = cKDTree(points)
            low, high = (tree.query_ball_point(points, r, p=np.inf, return_length=True)
                         for r in (1 - margin, 1 + margin))
            self.count[group] = low
            if np.any(low != high):
                self.boundary.append((group, np.flatnonzero(low != high)))

    def shifted(self, sky: L.Sky) -> np.ndarray:
        if sky.d is not self.catalogue:
            raise ValueError("expected a slide of the original catalogue")
        count = self.count.copy()
        for group, edge in self.boundary:
            points = _features(sky, group, self.mag)
            count[group[edge]] = cKDTree(points).query_ball_point(points[edge], 1, p=np.inf, return_length=True)
        return count


def long_starts(sky: L.Sky, keep: np.ndarray, mode: str = "local", *, use_gpu: bool | None = None):
    """Prograde starts. Cross requires a repeated endpoint. Sparse uses two single endpoints.
    Local uses all supplied rows and allows the middle night to be close to either endpoint.
    """
    on_gpu = use_gpu is True or (use_gpu is None and T_GPU.available())
    if use_gpu is True and not T_GPU.available():
        raise RuntimeError("Metal GPU unavailable for triples_gpu")
    if on_gpu:
        yield from T_GPU.long_starts(
            sky, keep, mode,
            packed_fn=L.packed, brightness_fn=L.brightness,
            near_local=L.NEAR, far=L.FAR, error=L.START_ERROR, mag_chi=L.MAG_CHI,
            local_cells=CELLS,
        )
        return
    near, limit, bins = {"cross": (70., 1120, 6), "sparse": (80., 1120, 6), "local": (L.NEAR, 1550, 3)}[mode]
    ids, offset = np.unique(sky.night[keep], return_index=True)
    if len(ids) < 3:
        return
    pole = sky.watch.frame @ POLE
    east = np.array([pole[1], -pole[0]])
    if not np.linalg.norm(east):
        return
    prograde = tuple(east / np.linalg.norm(east))
    rows = np.split(keep, offset[1:])
    points = L.packed(sky.pts, *L.brightness(sky.d))
    cells = CELLS if mode == "local" else (115., 400.)
    nights = [L.Night(points[r], cells) for r in rows]
    first, last = {}, {}
    repeated = sky.d.repeats.values > 1

    def endpoint(i, kind, owned):
        cache = first if owned else last
        if (i, kind) not in cache:
            r = rows[i]
            if owned:
                r = r[sky.first[r]]
            if kind != "all":
                r = r[repeated[r] == (kind == "many")]
            cache[i, kind] = r, nights[i] if r is rows[i] else L.Night(points[r], cells)
        return cache[i, kind]

    kinds = {"cross": [("many", "all"), ("single", "many")],
             "sparse": [("single", "single")], "local": [("all", "all")]}[mode]
    pairs = []
    for left, right in kinds:
        for i, k in combinations(range(len(ids)), 2):
            if k <= i + 1 or not 330 < ids[k] - ids[i] <= limit:
                continue
            if mode == "cross" and min(len(rows[i]), len(rows[k])) > 3200:
                continue
            if mode == "sparse" and max(len(rows[i]), len(rows[k])) > 2500:
                continue
            ia, a = endpoint(i, left, True)
            ic, c = endpoint(k, right, False)
            if len(ia) and len(ic):
                cost = len(ia) * len(ic) if mode == "local" else len(rows[i]) * len(rows[k])
                pairs.append((cost, i, k, ia, a, ic, c))

    def one(pair):
        _, i, k, ia, a, ic, c = pair
        between = np.arange(i + 1, k)
        if mode != "local":
            between = between[(ids[between] - ids[i] > 100) & (ids[k] - ids[between] > 100)]
            if mode == "sparse":
                between = np.array([j for j in between if len(rows[j]) <= 2500], int)
        if not len(between):
            return
        who, g, w = L.starts(a, [nights[j] for j in between], c, most=4_000_000,
                             prograde=prograde, bins=bins, mag_limit=.64, near=near)
        if len(w):
            middle = keep[offset[between[who[:, 1]]] + who[:, 2]]
            return np.column_stack((ia[who[:, 0]], middle, ic[who[:, 3]])), g, w

    pairs.sort(key=lambda p: -p[0])
    with ThreadPoolExecutor(WORKERS) as pool:
        for block in pool.map(one, pairs, buffersize=WORKERS + 1):
            if block is not None:
                yield block


def additional_fits(sky: L.Sky, used: set, count: np.ndarray | None = None, *, mode: str = "local") -> tuple[int, dict]:
    """Restrict the starts, then follow into all nights, even crowded ones."""
    eligible = count <= LOCAL_LIMIT if count is not None else np.ones(len(sky.d), bool)
    eligible[list(used)] = False
    found, total = {}, 0

    def batches():
        batch, size = [], 0
        for block in long_starts(sky, np.flatnonzero(eligible), mode):
            batch.append(block)
            size += len(block[1])
            if size > 250_000:
                yield tuple(np.concatenate(col) for col in zip(*batch))
                batch, size = [], 0
        if batch:
            yield tuple(np.concatenate(col) for col in zip(*batch))

    # Keep one batch in flight while Metal follows its predecessor. Preserve
    # the exact batch boundaries and order used to resolve competing fits.
    blocks = batches()
    with ThreadPoolExecutor(1) as producer:
        pending = producer.submit(next, blocks, None)
        while (block := pending.result()) is not None:
            rows, g, w = block
            total += len(g)
            pending = producer.submit(next, blocks, None)
            for start in range(0, len(g), BATCH):
                part = slice(start, start + BATCH)
                found.update(L.continued(sky, rows[part], g[part], w[part]))
    return total, {r: fit for r, fit in found.items() if used.isdisjoint(r)}


def orbit_penalty(state: np.ndarray, pole: np.ndarray, tilt: float = 25., spread: float = .15) -> float:
    """Soft preferences for modest inclination, near-circular speed and perihelion beyond Neptune."""
    x, y, u, v, g, w = map(float, state)
    position, velocity = np.array([x, y, 1.]) / g, np.array([u, v, w]) / g
    distance, mu = np.linalg.norm(position), L.MASSES.sum()
    h = np.cross(position, velocity)
    if not np.linalg.norm(h):
        return np.inf
    inclination = np.degrees(np.arccos(np.clip(h @ pole / np.linalg.norm(h), -1., 1.)))
    speed = np.linalg.norm(velocity) / np.sqrt(2 * mu / distance)
    eccentricity = np.linalg.norm(np.cross(velocity, h) / mu - position / distance)
    perihelion = (h @ h) / mu / (1 + eccentricity)
    return (inclination / tilt)**2 + ((speed - .70) / spread)**2 + (max(0., 30 - perihelion) / 6)**2


def constraint_penalty(points: np.ndarray, epoch: float, distance: float) -> float:
    """Log determinant of the linearized orbit information, up to a constant.

    A much longer extrapolation admits more accidental matches. Comparing the
    volume of acceptable orbits accounts for this when two fits have similar
    residuals. Scale all three rates by the circular angular speed (∝ d^-1.5).
    """
    x, y = (points[k].astype(float) for k in ("x", "y"))
    dt = points["t"].astype(float) - epoch
    one, zero = np.ones(len(points)), np.zeros(len(points))
    h = np.vstack((np.column_stack((one, zero, dt, zero, x * points["ez"] - points["ex"], -x * dt)),
                   np.column_stack((zero, one, zero, dt, y * points["ez"] - points["ey"], -y * dt))))
    info = h.T @ h
    rates = [2, 3, 5]
    info[rates, rates] += (L.RULE.sigma / L.AS)**2 * distance**3 / L.MASSES.sum()
    sign, logdet = np.linalg.slogdet(info)
    return logdet - 9 * np.log(distance / 70) if sign > 0 else np.inf


def reconsider(sky: L.Sky, selected: list[tuple], fits: dict, count: np.ndarray | None, reserved=frozenset()) -> list[tuple]:
    """Replace at most one fit per short link, with no row shared between links."""
    mag, _ = L.brightness(sky.d)
    repeats = sky.d.repeats.values
    pole = sky.watch.frame @ POLE

    @lru_cache(None)
    def score(r):
        chi, distance, state, epoch = fits[r]
        idx = list(r)
        scatter = np.sum(((mag[idx] - mag[idx].mean()) / .14)**2)
        prior = orbit_penalty(state, pole, 23., .16) if count is None else orbit_penalty(state, pole)
        if np.ptp(sky.night[idx]) < 30:
            prior *= .25  # radial speed is poorly constrained on short arcs
        if count is None:
            return 12 * (len(r) - 5) + 2 * (repeats[idx] > 1).sum() - chi - scatter - prior
        crowding = 2 * np.log(count[idx] / 10.).sum()
        geometry = constraint_penalty(sky.pts[idx], epoch, distance)
        return 26 * (len(r) - 5) + (repeats[idx] > 1).sum() - chi - scatter - prior - crowding - geometry

    chosen = list(selected)
    owner = {row: i for i, r in enumerate(chosen) for row in r}
    changes = []
    for r in fits:
        if len(r) not in (5, 6) or not reserved.isdisjoint(r):
            continue
        shared = {owner[x] for x in r if x in owner}
        if len(shared) != 1:
            continue
        i = shared.pop()
        old = chosen[i]
        if r == old or len(old) not in (5, 6) or old not in fits or len(set(old).intersection(r)) < 3:
            continue
        margin = 1
        if count is None:
            if len(r) != 5:
                continue
            span, before = np.ptp(sky.night[list(r)]), np.ptp(sky.night[list(old)])
            if len(old) == 6:
                if not set(r).issubset(old) or 2 * span >= before:
                    continue
                margin = 0
            elif span > 1.25 * before:
                margin = 6
        gain = score(r) - score(old)
        if gain > margin:
            changes.append((-gain, i, r))

    done = set()
    for _, i, r in sorted(changes):
        if i in done or any(owner.get(x, i) != i for x in r):
            continue
        chi, _, state, epoch = fits[r]
        p = L.steady(sky.d, r)
        if p < L.CHANCE_P or not L.believable(sky, r, chi, state, epoch, p):
            continue
        for x in chosen[i]:
            del owner[x]
        owner.update(dict.fromkeys(r, i))
        chosen[i] = r
        done.add(i)
    return chosen


def combine(sky: L.Sky, links: list[dict], fits: dict, count: np.ndarray, extra: dict) -> list[dict]:
    """Select from the saved fits and long starts without reusing a full link's unlisted nights."""
    selected = [tuple(link["rows"]) for link in links]
    full = [(r, *fits[r][2:]) for r in selected if len(r) >= L.FULL and r in fits]
    reserved = {x for rest in L.on_orbits(sky, full) for x in rest}
    chosen = reconsider(sky, selected, fits, count, reserved)
    swaps = {r: fits[r] for old, r in zip(selected, chosen) if old != r}
    replacements = {tuple(link["rows"]): link for link in L.distinct(sky, swaps)}
    result = [link if r == old else replacements[r] for link, old, r in zip(links, selected, chosen)]
    used = reserved | {x for r in selected + chosen for x in r}
    return result + L.distinct(sky, {r: v for r, v in extra.items() if used.isdisjoint(r)})


def _stage(cache, stage, inputs, compute):
    return compute() if cache is None else cache.run(stage, inputs, compute)


def recover(sky: L.Sky, links: list[dict], fits: dict, *, density: SlideCounts | None = None, cache=None, local: bool = True) -> list[dict]:
    """Revisit competing links and, with `local`, supplement them with long starts. Requires a visibility watch."""
    if sky.watch is None:
        raise ValueError("recovery requires a visibility watch")
    count = neighbours(sky) if density is None else density.shifted(sky)
    used = {x for link in links for x in link["rows"]}
    extra = {}
    if local:
        _, extra = _stage(cache, "local", (sorted(used), count <= LOCAL_LIMIT), lambda: additional_fits(sky, used, count))
    return combine(sky, links, fits, count, extra)


def extend(sky: L.Sky, selected: list[tuple], fits: dict) -> dict:
    """Try dropping a stray sixth night and following less constrained 2–4 day starts."""
    proposals = {}
    six = np.array([r for r in selected if len(r) == 6], int)
    if len(six):
        values = [fits[tuple(r)] for r in six]
        subsets = np.concatenate([np.delete(six, i, axis=1) for i in range(6)])
        states = np.tile([v[2] for v in values], (6, 1))
        epochs = np.tile([v[3] for v in values], 6)
        proposals.update(L.settled(sky, subsets, states, epochs))
    rule = replace(L.RULE, reach=6., match=5., per_dof=7., floor=12.)
    for rows, g, w in L.all_starts(sky, window=(2, 4), error=.85):
        for i in range(0, len(g), BATCH):
            part = slice(i, i + BATCH)
            more = L.continued(sky, rows[part], g[part], w[part], rule)
            proposals.update((r, v) for r, v in more.items() if len(r) == 5)
    return {r: v for r, v in proposals.items() if r not in fits}


def rank(sky: L.Sky, links: list[dict], fits: dict, extended: dict, new: dict) -> list[dict]:
    """Reserve the independent cross-season links, then compete for short links and fill gaps."""
    selected = [tuple(link["rows"]) for link in links]
    additions = L.distinct(sky, new)
    reserved = {x for link in additions for x in link["rows"]}
    candidates = extended | fits
    chosen = reconsider(sky, selected, candidates, None, reserved)
    changes = {r: candidates[r] for old, r in zip(selected, chosen) if old != r}
    replacements = {tuple(link["rows"]): link for link in L.distinct(sky, changes)}
    result = [link if r == old else replacements[r] for link, old, r in zip(links, selected, chosen)]
    used = reserved | {x for r in chosen for x in r}
    remaining = {r: v for r, v in extended.items() if used.isdisjoint(r)}
    return result + additions + L.distinct(sky, remaining)


def second_pass(sky: L.Sky, links: list[dict], *, delta: bool = True, cache=None) -> tuple[list[dict], dict]:
    """Keep the original time origin and projection when removing accepted rows."""
    if not links:
        _, fits = _stage(cache, "longer", ([delta],), lambda: L.links_of(sky, longer=True, delta=delta))
        return L.distinct(sky, fits), fits
    keep = np.ones(len(sky.d), bool)
    for link in links:
        keep[link["rows"]] = False
    ix = np.flatnonzero(keep)
    if len(ix) < L.FEWEST:
        return [], {}
    rest = object.__new__(L.Sky)
    rest.d = sky.d.iloc[ix].reset_index(drop=True)
    rest.pts, rest.night, rest.first = sky.pts[ix], sky.night[ix], sky.first[ix]
    rest.t0, rest.watch = sky.t0, sky.watch
    # A changed epoch, distance grid or season boundary invalidates the doublet skip.
    same = (np.array_equal(np.unique(rest.night), np.unique(sky.night))
            and rest.pts["t"].min() == sky.pts["t"].min() and rest.pts["t"].max() == sky.pts["t"].max())
    _, fits = _stage(cache, "longer", ([delta and same], np.flatnonzero(~keep)),
                     lambda: L.links_of(rest, longer=True, delta=delta and same))
    chosen = [dict(link, rows=ix[link["rows"]].tolist()) for link in L.distinct(rest, fits)]
    return chosen, {tuple(ix[list(r)].tolist()): v for r, v in fits.items()}


def search(sky: L.Sky, report=None, *, density: SlideCounts | None = None, fit_dir: Path | None = None, local: bool = True) -> list[dict]:
    """Run the complete search in order on one watched plane. Without `local`, the slow starts of `recover` are left out."""
    if sky.watch is None:
        raise ValueError("the multi-pass search requires a visibility watch")
    cache = None
    if fit_dir is not None:
        # Only the proposal generators affect saved fits. Ranking is always rerun.
        sources = tuple(inspect.getsource(fn) for fn in (long_starts, additional_fits, recover, extend, second_pass, search))
        cache = FitCache(fit_dir, sky, POLE, (sources, BATCH, CELLS, LOCAL_LIMIT))
    _, fits = _stage(cache, "wide", (), lambda: L.links_of(sky))
    links = L.distinct(sky, fits)
    if report:
        report("wide", len(links))
    wide_rows = sorted(x for link in links for x in link["rows"])
    more, second = second_pass(sky, links, cache=cache)
    links.extend(more)
    fits.update(second)
    if report:
        report("longer", len(links))
    used = {x for link in links for x in link["rows"]}
    new = {}
    for mode in ("cross", "sparse"):
        starts, found = _stage(cache, mode, (sorted(used),), lambda: additional_fits(sky, used, mode=mode))
        new.update(found)
        if report:
            report(mode, starts)
    selected = [tuple(link["rows"]) for link in links]
    six = [r for r in selected if len(r) == 6]
    # The wide mask determines the residual fits. The six-night links
    # determine which subsets get a fresh fit before ranking.
    _, extended = _stage(cache, "extend", (wide_rows, six), lambda: (0, extend(sky, selected, fits)))
    chosen = rank(sky, links, fits, extended, new)
    if report:
        report("rank", len(chosen))
    result = recover(sky, chosen, new | fits, density=density, cache=cache, local=local)
    if report:
        report("local", len(result))
    return result
