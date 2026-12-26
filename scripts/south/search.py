"""Links one-night detections of the southern catalogue into slow distant bodies (docs/south-dwarf-plan.md).

A link starts from three nights (triples.c) or a pair of short within-season doublets in separate observing
seasons (doublets.c). recovery.search coordinates the passes on each watched plane. The GPU step of the Rubin season search then fits one
bound orbit through them and detections of other nights in any year (season_gpu.follow).
"""
from __future__ import annotations

import ctypes as ct
import math
import subprocess
import tempfile
from collections.abc import Iterator
from concurrent.futures import ThreadPoolExecutor
from functools import cached_property, lru_cache
from itertools import combinations
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import chi2

from scripts.common.rubin_orbit import AS, MASSES, MU, basis, project
from scripts.rubin import season_gpu as O
from scripts.rubin.season_search import unit
from scripts.south.catalogue import Patch
from scripts.south.detections import COLOUR
from scripts.south import doublets as D2
from scripts.south import triples_gpu as T_GPU
from scripts.south.visibility import Watch

NEAR, FAR = 35.0, 150.0     # AU
WINDOW = 200.0              # days between the first and last night of a start
SHORTEST = 5.0              # days
WIDE = (SHORTEST, WINDOW)
LONGER = (2., 330.)
FURTHER = 2                 # more nights a link needs
FEWEST = 3 + FURTHER        # nights of the shortest link; `believable` keeps the chance ones out
MIDDLE_LAST_CELLS = 60.0, 300.0     # arcsec, cells in which the middle and the last night are looked up
BINS = 8                    # steps in inverse distance
START_ERROR = 0.4           # arcsec, what a bound orbit may leave of the middle night: 4 sigma of 0.065, times 1.5 for the outer two
RULE = O.Rule(sigma=0.07, floor=5.0, match=3.5, reach=4.0, per_dof=3.0)   # chosen in the pilot; floor: "A narrower strip" (docs/south-dwarf-plan.md)
CHANCE_P = 1e-3
MAG_CHI = chi2.isf(CHANCE_P, 1)
AHEAD = 1000                # full links grown at once
SEEN_P = 0.01               # a link seen this much less often than a real body would be is dropped
DOUBT = 0.1                 # least joint probability of fit, brightness and visibility for a link of FEWEST nights
BRIGHTNESS_SPREAD = 0.2     # mag, colour and rotation
SLIDE = 60.0, 300.0         # arcsec
MOST = 20_000_000           # starts on two nights and those between
BATCH = 850_000             # starts sent to the GPU together
AHEAD_PAIRS = 36            # pairs of nights searched ahead of the GPU
O_HITS = O.FIT["hits"].shape[0]     # further nights one fit reports
FULL = 4 + O_HITS                    # most nights in one link: the start, one more and the hits
NONE = np.iinfo(np.int64).max
DET = np.dtype([(k, "f8") for k in ("x", "y", "t", "px", "py", "ex", "ey", "ez", "mag", "var")])


@lru_cache(None)
def _library():
    with tempfile.TemporaryDirectory() as tmp:
        subprocess.run(["cc", "-O3", "-ffast-math", "-dynamiclib", str(Path(__file__).with_name("triples.c")), "-o", f"{tmp}/t.dylib"], check=True)
        lib = ct.CDLL(f"{tmp}/t.dylib")
    lib.triples.restype, lib.grid_new.restype = ct.c_long, ct.c_void_p
    lib.as_tracks_c.argtypes = [ct.c_void_p, ct.POINTER(ct.c_double), ct.POINTER(ct.c_double), ct.c_long, ct.c_void_p]
    lib.as_tracks_c.restype = None
    return lib


def along_curve(ra: np.ndarray, dec: np.ndarray) -> np.ndarray:
    """Place on a curve that visits the sky cell by cell (Morton order), so that nearby numbers are nearby places."""
    code = np.zeros(len(ra), "u8")
    for shift, v in enumerate((ra, dec)):
        cell = ((v - v.min()) / max(np.ptp(v), 1e-9) * 65535).astype("u8")
        for bit in range(16):
            code |= ((cell >> np.uint64(bit)) & np.uint64(1)) << np.uint64(2 * bit + shift)
    return code


class Sky:
    """Detections on the patch's tangent plane, sorted by night and, within a night, so that neighbours stay together.
    With `watch`, links must have been seen as often as a real body would."""

    def __init__(self, d: pd.DataFrame, patch: Patch, watch: Watch | None = None):
        d = d.iloc[np.lexsort((along_curve(d.ra.values, d.dec.values), d.night.values))].reset_index(drop=True)
        frame = basis(patch.ra, patch.dec)
        self.d, self.t0, self.watch = d, float(d.tdb.mean()), watch
        self.first = np.ones(len(d), bool)      # detections a start may begin with
        self.night = d.night.values
        self.pts = O.points(project(unit(d.ra.values, d.dec.values) @ frame.T), d.tdb.values - self.t0, d[["ox", "oy", "oz"]].values @ frame.T)

    @cached_property
    def night_id(self) -> np.ndarray:
        return (self.night - self.night.min()).astype("u4")

    @cached_property
    def index(self) -> O.FieldIndex:
        return O.FieldIndex(self.pts, self.night_id)

    def __getstate__(self):
        # Metal handles belong to this process, not a serialized sky.
        return {k: v for k, v in vars(self).items() if k not in ("index", "night_id")}

    def slid(self, rng: np.random.Generator) -> "Sky":
        """Every night moved by its own random offset, so no body continues from night to night."""
        out = object.__new__(Sky)
        out.d, out.t0, out.watch, out.first, out.night, out.pts = self.d, self.t0, self.watch, self.first, self.night, self.pts.copy()
        _, k = np.unique(self.night, return_inverse=True)
        angle, size = rng.uniform(0, 2 * np.pi, k.max() + 1), rng.uniform(*SLIDE, k.max() + 1) / AS
        out.pts["x"] += (size * np.cos(angle))[k].astype("f4")
        out.pts["y"] += (size * np.sin(angle))[k].astype("f4")
        return out


def packed(p: np.ndarray, mag=0.0, var=0.0) -> np.ndarray:
    out = np.empty(len(p), DET)
    x, y = p["x"].astype("f8"), p["y"].astype("f8")
    out["x"], out["y"], out["t"] = x * AS, y * AS, p["t"]
    out["ex"], out["ey"], out["ez"] = p["ex"], p["ey"], p["ez"]
    out["mag"], out["var"] = mag, var
    out["px"], out["py"] = AS * (p["ex"] - x * p["ez"]), AS * (p["ey"] - y * p["ez"])
    return out


class Night:
    """One night's detections (from `packed`) with the grids that `starts` looks them up in."""

    def __init__(self, points: np.ndarray, cells: tuple[float, float] | None = None):
        self.middle = self.last = None
        self.points = np.ascontiguousarray(points)
        self.address = self.points.ctypes.data_as(ct.c_void_p)
        self.middle = self._grid((cells or MIDDLE_LAST_CELLS)[0])
        self.last = self._grid((cells or MIDDLE_LAST_CELLS)[1])

    def _grid(self, size: float) -> ct.c_void_p:
        grid = _library().grid_new(*self.passed(), ct.c_double(size))
        if not grid:
            raise MemoryError("could not allocate night grid")
        return ct.c_void_p(grid)

    def passed(self) -> tuple[ct.c_void_p, int]:
        return self.address, len(self.points)

    def __del__(self):
        for grid in (self.middle, self.last):
            if grid:
                _library().grid_free(grid)


def starts(a: Night, between: list[Night], c: Night, most: int = MOST, *,
           prograde: tuple[float, float] | None = None, bins: int = BINS, mag_limit: float = 0.,
           near: float = NEAR, error: float = START_ERROR) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Starts on a, one of the nights `between` and c that fit one body: (row of a, which night between, its row, row of c),
    their inverse distances and radial speeds over distance. For wide gaps, prograde gives ecliptic east on the plane."""
    who, g, w, m = np.empty((most, 4), "i4"), np.empty(most), np.empty(most), len(between)
    n = _library().triples(*a.passed(), *c.passed(), c.last, (ct.c_void_p * m)(*(b.address for b in between)), (ct.c_int * m)(*(len(b.points) for b in between)),
                           (ct.c_void_p * m)(*(b.middle for b in between)), m, ct.c_double(1 / FAR), ct.c_double(1 / near), bins,
                           ct.c_double(AS * math.sqrt(2 * MU)), ct.c_double(error), ct.c_double(MAG_CHI), ct.c_long(most),
                           who.ctypes.data_as(ct.c_void_p), g.ctypes.data_as(ct.c_void_p), w.ctypes.data_as(ct.c_void_p),
                           *map(ct.c_double, prograde or (0., 0.)), ct.c_double(mag_limit))
    if n > most:
        del who, g, w
        return starts(a, between, c, n, prograde=prograde, bins=bins, mag_limit=mag_limit, near=near, error=error)
    return who[:n].copy(), g[:n].copy(), w[:n].copy()


def all_starts(sky: Sky, most: int = BATCH, *, window: tuple = WIDE, skip: tuple | None = None,
               error: float = START_ERROR, use_gpu: bool | None = None) -> Iterator[tuple[np.ndarray, np.ndarray, np.ndarray]]:
    """Starts of every three nights: rows of the sky, inverse distances and radial speeds over distance. In batches of a
    little over `most`; the CPU goes on with the next ones while one is used."""
    on_gpu = use_gpu is True or (use_gpu is None and T_GPU.available())
    if use_gpu is True and not T_GPU.available():
        raise RuntimeError("Metal GPU unavailable for triples_gpu")
    if on_gpu:
        yield from T_GPU.all_starts(
            sky, most, window=window, skip=skip, error=error,
            packed_fn=packed, brightness_fn=brightness,
            near=NEAR, far=FAR, bins=BINS, mag_chi=MAG_CHI, cells=MIDDLE_LAST_CELLS,
        )
        return
    points = packed(sky.pts, *brightness(sky.d))
    ids, offset = np.unique(sky.night, return_index=True)
    if len(ids) < 3:
        return
    rows = np.split(np.arange(len(sky.night)), offset[1:])
    begin = [r[sky.first[r]] for r in rows]
    nights, first = ([Night(points[r]) for r in x] for x in (rows, begin))

    def one(pair):
        i, k = pair
        who, g, w = starts(first[i], nights[i + 1:k], nights[k], most=1_000_000, error=error)
        return np.column_stack([begin[i][who[:, 0]], offset[i + 1 + who[:, 1]] + who[:, 2], offset[k] + who[:, 3]]), g, w

    pairs = [(i, k) for i, k in combinations(range(len(ids)), 2) if k > i + 1 and len(begin[i])
             and window[0] <= ids[k] - ids[i] <= window[1] and not (skip and skip[0] <= ids[k] - ids[i] <= skip[1])]
    ready, size = [], 0
    workers, ahead = (6, 16) if len(points) > 700_000 else (9, AHEAD_PAIRS)
    with ThreadPoolExecutor(workers) as pool:
        for got in pool.map(one, pairs, buffersize=ahead):
            ready.append(got)
            size += len(got[1])
            if size > most:
                yield tuple(np.concatenate(x) for x in zip(*ready))
                ready, size = [], 0
    if size:
        yield tuple(np.concatenate(x) for x in zip(*ready))


def as_tracks(three: np.ndarray, g: np.ndarray, w: np.ndarray) -> np.ndarray:
    """Tracks for season_gpu from triples (n x 3 points)."""
    n = len(g)
    out = np.empty(n, O.TRACK)
    if n:
        three_c = np.ascontiguousarray(three, dtype=O.POINT)
        g_c = np.ascontiguousarray(g, dtype=np.float64)
        w_c = np.ascontiguousarray(w, dtype=np.float64)
        _library().as_tracks_c(
            three_c.ctypes.data,
            g_c.ctypes.data_as(ct.POINTER(ct.c_double)),
            w_c.ctypes.data_as(ct.POINTER(ct.c_double)),
            n,
            out.ctypes.data,
        )
    return out


def brightness(d: pd.DataFrame) -> tuple[np.ndarray, np.ndarray]:
    """V magnitudes of a body of typical colour, and their variances."""
    return d.mag_auto.values - d["filter"].map(COLOUR).values.astype(float), d.magerr_auto.values ** 2 + BRIGHTNESS_SPREAD ** 2


def steady(d: pd.DataFrame, rows) -> float:
    """Probability of the magnitudes' scatter if all belong to one body."""
    m, var = brightness(d.iloc[list(rows)])
    w = 1 / var
    return float(chi2.sf(np.sum(w * (m - np.sum(w * m) / w.sum()) ** 2), len(m) - 1))


def linkable(nights: np.ndarray, distance_au: float, fewest: int = FEWEST) -> bool:
    """Time-only eligibility for the two main passes. Supplemental starts also depend on local density."""
    u = np.sort(np.unique(nights))
    if len(u) < fewest:
        return False
    triplet = any(len(w := u[(u >= n) & (u <= n + LONGER[1])]) >= 3 and w[-1] - w[0] >= LONGER[0] for n in u)
    return triplet or D2.has_cross_season_doublets(u, distance_au)


def links_of(sky: Sky, use_doublets: bool = True, *, longer: bool = False, delta: bool = False) -> tuple[int, dict]:
    """How many starts the sky has, and {rows: (chi, distance, state, epoch)} of those that continue. The GPU is fast only
    with many thousands of starts at a time."""
    count, found = 0, {}
    if delta and not longer:
        raise ValueError("delta requires the longer pass")
    for rows, g, w in all_starts(sky, window=LONGER if longer else WIDE, skip=WIDE if delta else None):
        count += len(rows)
        for start in range(0, len(rows), BATCH):
            block = slice(start, start + BATCH)
            found.update(continued(sky, rows[block], g[block], w[block]))
    if use_doublets:
        n_q, found_d = D2.links_of(
            sky, settled, first_of_each, RULE,
            further=max(0, FURTHER - 2), near=NEAR, far=FAR, chance_p=CHANCE_P,
            mag_fn=brightness, o_hits=O_HITS, none_val=NONE,
            limits=D2.LONGER if longer else D2.WIDE, previous=D2.WIDE if delta else None,
        )
        count += n_q
        for key, val in found_d.items():
            if key not in found or val[0] < found[key][0]:
                found[key] = val
    return count, found


def continued(sky: Sky, rows: np.ndarray, g: np.ndarray, w: np.ndarray, rule: O.Rule = RULE) -> dict:
    three = sky.pts[rows]
    track = as_tracks(three, g, w)
    fit = O.settle(track, three.ravel(), rule)
    ok = fit["chi"] < rule.per_dof * 3
    rows, three, track = rows[ok], three[ok], track[ok]
    track["state"] = fit["state"][ok]
    track["first"] = np.arange(len(track)) * 3
    night = sky.night_id
    k, j, fits = O.follow(track, three.ravel(), sky.pts, night, FURTHER - 1, rule, own=night[rows], index=sky.index)
    if not len(k):
        return {}
    hits = np.where(np.arange(O_HITS) < fits["nights"][:, None], fits["hits"].astype("i8"), NONE)
    sets = np.sort(np.column_stack([rows[k], j.astype("i8"), hits]), axis=1)
    first = first_of_each(np.column_stack([sets, sky.night[rows[k]]]))
    return settled(sky, sets[first], fits["state"][first], track["epoch"][k[first]])


def first_of_each(rows: np.ndarray) -> np.ndarray:
    """Index of the first copy of each distinct row, ascending. Compares 64-bit hashes, much faster than whole rows."""
    weights = np.random.default_rng(0).integers(1, 2 ** 63, rows.shape[1], dtype="u8") | np.uint64(1)
    mixed = rows.astype("u8") * weights
    mixed ^= mixed >> np.uint64(29)
    return np.sort(np.unique((mixed * weights[::-1]).sum(1), return_index=True)[1])


def settled(sky: Sky, sets: np.ndarray, state: np.ndarray, epoch: np.ndarray) -> dict:
    """One orbit through the rows of each set (padded with NONE); keeps the bound, near enough and well fitted.
    A set reached from several starts comes several times; the last good fit counts."""
    size = (sets != NONE).sum(1)
    track = O.tracks(np.zeros((len(sets), 5)), epoch, size)
    track["state"] = state
    fit = O.settle(track, sky.pts[sets[sets != NONE]], RULE)
    s = fit["state"].astype("f8")
    with np.errstate(divide="ignore", invalid="ignore"):
        distance = 1 / s[:, 4]
        slow = (s[:, [2, 3, 5]] ** 2).sum(1) / s[:, 4] ** 2 < 2 * MASSES.sum() * s[:, 4] / np.sqrt(1 + s[:, 0] ** 2 + s[:, 1] ** 2)
    ok = (s[:, 4] > 0) & slow & (distance >= NEAR) & (distance < FAR) & (chi2.sf(fit["chi"].astype("f8"), 2 * size - 6) >= CHANCE_P)
    return {tuple(sets[i, :size[i]].tolist()): (float(fit["chi"][i]), float(distance[i]), fit["state"][i], float(epoch[i])) for i in np.flatnonzero(ok)}


def believable(sky: Sky, r: tuple, chi: float, state: np.ndarray, epoch: float, steadiness: float) -> bool:
    """Was the link seen as often as a real body would be? The shortest links must also be good in fit, brightness and
    visibility taken together (Fisher's method): chance links are often poor in all three."""
    seen = sky.watch.chance(sky.d.iloc[list(r)], state, epoch + sky.t0)
    if seen < SEEN_P or len(r) > FEWEST:
        return seen >= SEEN_P
    fit = float(chi2.sf(chi, 2 * len(r) - 6))
    return float(chi2.sf(-2 * math.log(fit * steadiness * seen), 6)) >= DOUBT


def on_orbits(sky: Sky, links: list[tuple[tuple, np.ndarray, float]]) -> list[set[int]]:
    """Each body's detections beyond those of its full link (rows, state, epoch). Each round refits the orbits through
    detections spread over all nights so far, and adds the best-fitting group of two or more further nights."""
    mine, state, night = [list(x[0]) for x in links], [x[1] for x in links], sky.night_id
    growing = np.arange(len(links))
    while len(growing):
        base = []
        for i in growing:
            b = sorted(mine[i], key=lambda j: sky.pts["t"][j])
            base.append([b[j] for j in np.unique(np.linspace(0, len(b) - 1, O.MOST - 1).astype(int))])
        size = np.array([len(b) for b in base])
        track = O.tracks(np.zeros((len(base), 5)), np.array([links[i][2] for i in growing]), size)
        track["state"] = np.array([state[i] for i in growing])
        own = np.full((len(base), max(len(mine[i]) for i in growing)), -1)
        for n, i in enumerate(growing):
            own[n, :len(mine[i])] = night[mine[i]]
        k, j, fits = O.follow(track, sky.pts[np.concatenate(base)], sky.pts, night, 1, RULE, own=own, index=sky.index)
        good = chi2.sf(fits["chi"].astype("f8"), 2 * (size[k] + 1) - 6) >= CHANCE_P
        k, j, fits = k[good], j[good], fits[good]
        order = np.lexsort((fits["chi"], -fits["nights"].astype(int), k))
        grown, first = np.unique(k[order], return_index=True)
        for n, best in zip(grown, order[first]):
            i = growing[n]
            mine[i] += [int(j[best]), *map(int, fits["hits"][best][:min(fits["nights"][best], O_HITS)])]
            state[i] = fits["state"][best]
        growing = growing[grown]
    return [set(m) - set(x[0]) for m, x in zip(mine, links)]


def distinct(sky: Sky, found: dict) -> list[dict]:
    """Best links first, each detection used once. A full link also claims the rest of its body's detections, which would
    otherwise make a second link. With a watch, shorter ones must be believable."""
    out, used, rest = [], set(), {}
    order = sorted(found, key=lambda r: (-len(r), found[r][0]))
    steadiness = lru_cache(None)(lambda r: steady(sky.d, r))

    def look_ahead(at: int) -> None:
        """The rest of the next full links that share no detection, together because the GPU is slow one by one."""
        batch, taken = [], set(used)
        for r in order[at:]:
            if len(r) < FULL or len(batch) == AHEAD:
                break
            if not taken & set(r) and steadiness(r) >= CHANCE_P:
                batch.append(r)
                taken |= set(r)
        rest.update(zip(batch, on_orbits(sky, [(r, *found[r][2:]) for r in batch])))

    for at, r in enumerate(order):
        chi, distance, state, epoch = found[r]
        if used & set(r) or steadiness(r) < CHANCE_P:
            continue
        if len(r) >= FULL:
            if r not in rest:
                look_ahead(at)
        elif sky.watch and not believable(sky, r, chi, state, epoch, steadiness(r)):
            continue
        whole = set(r) | rest.get(r, set())
        used |= whole
        out.append(dict(rows=list(r), nights=len(set(sky.night[list(whole)])), chi=round(chi, 2), distance_au=round(distance, 2), brightness_p=round(steadiness(r), 4),
                        bodies=sorted({int(b) for b in sky.d.body.values[list(r)]})))
    return out
