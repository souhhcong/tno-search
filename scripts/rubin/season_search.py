"""Join weak tracks of the Rubin alerts across two seasons (exploratory, plans/seasons_1.md and seasons_far_1.md).

    .venv/bin/python -B -m scripts.rubin.season_search pos   --patch 1768    # real alerts
    .venv/bin/python -B -m scripts.rubin.season_search slid  --patch 1768    # the other season's nights slid sideways
    .venv/bin/python -B -m scripts.rubin.season_search fakes --patch 1768    # injected objects
    .venv/bin/python -B -m scripts.rubin.season_search known --patch 1768    # alerts Rubin gave to distant objects, put back
    .venv/bin/python -B -m scripts.rubin.season_search report

1. Asteroids, seen to move within a night, are removed (Metal) and repeats of a night are merged.
2. The season linker makes every track of three nights or more within 20 days, in either season (Metal). Where a night
   is still crowded a detection must repeat to start a track.
3. season_gpu follows each track into the other season and refits one bound orbit per possible partner (Metal).

Add --band far for 130-2000 AU instead of 25-130 AU. Without --patch a step runs on every patch with alerts in both seasons. Finished patches are kept.
"""
from __future__ import annotations

import argparse
import json
import math
import time
from dataclasses import dataclass
from itertools import combinations, product
from pathlib import Path
from unittest.mock import patch as replaced

import numpy as np
from scipy.sparse import coo_matrix
from scipy.sparse.csgraph import connected_components
from scipy.spatial import cKDTree
from scipy.stats import chi2

from scripts.common.rubin_orbit import AS, MASSES, basis, project
from scripts.rubin import inner_search as I
from scripts.rubin import rubin_link_snr as R
from scripts.rubin import season_gpu as O
from scripts.rubin import survey_link as S
from scripts.rubin.night_merge import BASE, RATE_NEAR
from scripts.rubin.survey_merge import windows_all

SPLIT = 61250.0             # MJD, August 2026: no alerts for two months around it
TRACK = 3                   # nights of a track, at least
FURTHER = 2                 # nights in the other season, at least
CROWD = 1000                # detections per square degree and night above which a track needs repeats
REPEATS = 4                 # at most one repeat required per this many visits
ROOM = 4.5                  # deg beyond the patch where the other season is searched
CHANCE_P = 1e-3             # smallest probability of the joint orbit's chi-square
SLIDES = 10
FAKES = 500                 # per distance
FAKE_COLUMNS = ("diaSourceId", "ra", "dec", "midpointMjdTai", "day", "psfFlux", "psfFluxErr", "band", "snr", "reliability", "fake")


@dataclass(frozen=True)
class Band:
    near: float                 # AU, range of joint distances kept
    far: float
    linkers: tuple[bool, ...]   # season linkers used: True for 25-180 AU, False for 180-2000 AU
    fake_distances: tuple[float, ...]
    stream: int                 # seed stream, unused by the earlier searches
    out: Path


BANDS = dict(near=Band(25., 130., (True,), (35., 45., 60., 90.), 40, S.OUT / "season_dev"),
             far=Band(130., 2000., (True, False), (140., 200., 400., 1000.), 41, S.OUT / "season_far"))


# ---------------------------------------------------------------- detections

def unit(ra, dec) -> np.ndarray:
    a, d = np.radians(ra), np.radians(dec)
    return np.c_[np.cos(d) * np.cos(a), np.cos(d) * np.sin(a), np.sin(d)]


def repeats(xyz: np.ndarray, t: np.ndarray) -> np.ndarray:
    """Group label of each detection of one night: as night_merge.groups, on the sphere and without a Python loop."""
    n = len(t)
    if n < 2 or np.ptp(t) == 0:
        return np.arange(n)
    i, j = cKDTree(xyz).query_pairs((BASE + RATE_NEAR * np.ptp(t)) / AS, output_type="ndarray").T
    dt = np.abs(t[i] - t[j])
    ok = (dt > 0) & (np.linalg.norm(xyz[i] - xyz[j], axis=1) * AS <= BASE + RATE_NEAR * dt)
    return connected_components(coo_matrix((np.ones(ok.sum(), bool), (i[ok], j[ok])), (n, n)), directed=False)[1]


def needed(members: np.ndarray, visits: int) -> int:
    """Repeats a detection needs in one square degree and night."""
    k = 1
    while (members >= k).sum() > CROWD and k < visits // REPEATS:
        k += 1
    return k


def one_per_night(col: dict) -> dict:
    """Asteroids removed and repeats merged. Adds each row's number of repeats and whether it may start a track."""
    xyz, t, day = unit(col["ra"], col["dec"]), col["midpointMjdTai"], col["day"]
    cell = S.cell_of(col["ra"], col["dec"])
    order = np.argsort(day, kind="stable")
    keep, size, starts = [], [], []
    for night in np.split(order, np.flatnonzero(np.diff(day[order])) + 1):
        visit = np.unique(np.c_[cell[night], t[night]], axis=0)[:, 0]
        night = night[~O.asteroids(xyz[night], 24 * t[night])]
        lab = repeats(xyz[night], t[night])
        by = np.lexsort((t[night], lab))
        first = np.flatnonzero(np.r_[True, np.diff(lab[by]) > 0])
        members = np.diff(np.r_[first, len(by)])
        middle = night[by[first + (members - 1) // 2]]
        clear = np.zeros(len(middle), bool)
        for c in np.unique(cell[middle]):
            here = np.flatnonzero(cell[middle] == c)
            clear[here] = members[here] >= needed(members[here], int((visit == c).sum()))
        keep.append(middle), size.append(members), starts.append(clear)
    keep = np.concatenate(keep)
    return dict({k: v[keep] for k, v in col.items()}, repeats=np.concatenate(size), clear=np.concatenate(starts))


def telescope(mjd: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Barycentric time and place of the telescope at each detection's visit."""
    v = sorted(json.loads((S.OUT / "visit_stats.json").read_text()).values(), key=lambda v: v["mjd"])
    times = np.array([x["mjd"] for x in v])
    k = np.clip(np.searchsorted(times, mjd), 1, len(times) - 1)
    k -= np.abs(times[k - 1] - mjd) < np.abs(times[k] - mjd)
    if np.any(np.abs(times[k] - mjd) > 1e-7):
        raise ValueError("a detection's time matches no visit")
    return np.array([x["tdb"] for x in v])[k], np.array([x["xyz"] for x in v])[k]


def detections(fakes: dict | None) -> dict:
    col = one_per_night(I.candidates(negative=False, fakes=fakes))
    col["tdb"], col["xyz"] = telescope(col["midpointMjdTai"])
    return col


# ---------------------------------------------------------------- tracks and their continuation

def season_tracks(c: dict, patch: dict, linkers: tuple[bool, ...]) -> list:
    """Every fitted track of TRACK nights or more within 20 days, with its rows in c."""
    if len(c["ra"]) < TRACK:
        return []
    ids = np.arange(len(c["ra"]))
    R.set_sigma(ids, np.full(len(ids), R.FLOOR))
    nights, t0 = S.build_nights(c["ra"], c["dec"], c["midpointMjdTai"], c["day"], ids, patch["ra"], patch["dec"])
    R.G._load()
    found = {}
    for early, _ in windows_all(nights):
        for rest, near in product(combinations(early[1:], TRACK - 1), linkers):
            for f, _ in R._extend_seeds((early[0], *rest), early, near, {}):
                found.setdefault(tuple(sorted(f.ids)), (f, t0))
    return list(found.values())


def on_plane(c: dict, patch: dict, t0: float) -> np.ndarray:
    frame = basis(patch["ra"], patch["dec"])
    return O.points(project(unit(c["ra"], c["dec"]) @ frame.T), c["tdb"] - t0, c["xyz"] @ frame.T)


def beside(col: dict, patch: dict) -> np.ndarray:
    """Rows near enough to the patch for one of its objects a season later."""
    ray = basis(patch["ra"], patch["dec"])[2]
    return np.flatnonzero(unit(col["ra"], col["dec"]) @ ray > math.cos(math.radians(S.PATCH / math.sqrt(2) + ROOM)))


def slid(pts: np.ndarray, night: np.ndarray, rng: np.random.Generator) -> np.ndarray:
    """Every night moved by its own random offset (inner_search.slid): crowding stays, no object continues."""
    out = pts.copy()
    u, k = np.unique(night, return_inverse=True)
    angle, size = rng.uniform(0, 2 * np.pi, len(u)), rng.uniform(*I.SLIDE, len(u)) / AS
    out["x"] += (size * np.cos(angle))[k].astype("f4")
    out["y"] += (size * np.sin(angle))[k].astype("f4")
    return out


def join(tracks: list, own: np.ndarray, dets: np.ndarray, night: np.ndarray, band: Band) -> list[dict]:
    """Joint orbits of tracks (rows of own) and at least FURTHER nights of dets, each detection used once."""
    if not tracks:
        return []
    rows = [sorted(f.ids, key=lambda i: own["t"][i])[:O.MOST] for f, _ in tracks]
    epoch = np.array([own["t"][r].mean() for r in rows])
    state = np.array([f.state for f, _ in tracks])
    state[:, :2] += state[:, 2:4] * epoch[:, None]
    counts = np.array([len(r) for r in rows])
    k, j, fit = O.follow(O.tracks(state, epoch, counts), own[np.concatenate(rows)], dets, night, FURTHER - 1)
    sets = {}
    for a, b, f in zip(k, j, fit):
        extra = [int(b), *map(int, f["hits"][:min(f["nights"], 8)])]
        sets.setdefault((int(a), tuple(sorted(extra))), f)
    if not sets:
        return []
    full, start, when, size = [], [], [], []
    for (a, extra), f in sets.items():
        p = np.concatenate([own[rows[a]], dets[list(extra)]])[:O.MOST]
        full.append(p), size.append(len(p)), when.append(epoch[a])
        start.append(np.r_[f["state"][:4] * AS, f["state"][4]])
    track = O.tracks(np.array(start), np.array(when), np.array(size))
    track["state"][:, 5] = [f["state"][5] for f in sets.values()]
    out = []
    for (a, extra), n, f in zip(sets, size, O.settle(track, np.concatenate(full))):
        p = float(chi2.sf(f["chi"], 2 * n - 6))
        if p >= CHANCE_P and bound(f["state"]) and band.near <= 1 / f["state"][4] < band.far:
            out.append(dict(track=rows[a], extra=list(extra), chi=float(f["chi"]), p=p, distance_au=round(float(1 / f["state"][4]), 2)))
    out.sort(key=lambda x: (-len(x["track"]) - len(x["extra"]), x["chi"]))
    kept, used = [], set()
    for x in out:
        ids = {("own", i) for i in x["track"]} | {("other", i) for i in x["extra"]}
        if not used & ids:
            used |= ids
            kept.append(x)
    return kept


def bound(s: np.ndarray) -> bool:
    x, y, u, v, g, w = map(float, s)
    return (u * u + v * v + w * w) / g ** 2 < 2 * MASSES.sum() * g / math.sqrt(1 + x * x + y * y)


def describe(x: dict, own: dict, other: dict) -> dict:
    both = {k: np.concatenate([own[k][x["track"]], other[k][x["extra"]]]) for k in
            ("diaSourceId", "midpointMjdTai", "psfFlux", "psfFluxErr", "band", "snr", "reliability", "repeats", "fake")}
    return dict(ids=[str(i) for i in both["diaSourceId"]], mjd=[round(float(m), 5) for m in both["midpointMjdTai"]],
                nights=[len(x["track"]), len(x["extra"])], distance_au=x["distance_au"], chi=round(x["chi"], 2), p=round(x["p"], 4),
                brightness_p=S.brightness_p(both["psfFlux"], both["psfFluxErr"], both["band"]), bands="".join(both["band"]),
                snr=[round(float(s), 1) for s in both["snr"]], reliability=[round(float(r), 2) for r in both["reliability"]],
                repeats=[int(r) for r in both["repeats"]], fakes=sorted({int(f) for f in both["fake"]}))


def run_patch(col: dict, patch: dict, step: str, band: Band) -> dict:
    seasons = [col["midpointMjdTai"] < SPLIT, col["midpointMjdTai"] >= SPLIT]
    parts = [{k: v[on] for k, v in col.items()} for on in seasons]
    result = dict(patch, tracks=[], links=[], skies=[[] for _ in range(SLIDES)])
    rng = np.random.default_rng(np.random.SeedSequence([S.SEED, band.stream, patch["index"]]))
    for mine, theirs in (parts, parts[::-1]):
        rows = S.patch_rows(mine, patch["ra"], patch["dec"])
        own = {k: v[rows[mine["clear"][rows]]] for k, v in mine.items()}
        other = {k: v[beside(theirs, patch)] for k, v in theirs.items()}
        order = np.argsort(other["day"], kind="stable")
        other = {k: v[order] for k, v in other.items()}
        found = season_tracks(own, patch, band.linkers) if len(other["ra"]) else []
        result["tracks"].append(len(found))
        if not found:
            continue
        t0 = found[0][1]
        mine_pts, pts = on_plane(own, patch, t0), on_plane(other, patch, t0)
        if step != "slid":
            result["links"] += [describe(x, own, other) for x in join(found, mine_pts, pts, other["day"], band)]
            continue
        for sky in result["skies"]:
            got = (describe(x, own, other) for x in join(found, mine_pts, slid(pts, other["day"], rng), other["day"], band))
            sky += [x["nights"] for x in got if steady(x)]
    return result


def steady(x: dict) -> bool:
    return x["brightness_p"] >= S.P_MIN


# ---------------------------------------------------------------- injected objects

def make_fakes(band: Band) -> dict:
    """Bound objects at the real visits of both seasons, in the cells seen on TRACK nights or more of each."""
    path = band.out / "fakes.json"
    if path.is_file():
        return json.loads(path.read_text())
    from scripts.common.orbits import integrate_gravity

    visits = sorted(S.visit_table(None).values(), key=lambda v: v["mjd"])
    mjd = np.array([v["mjd"] for v in visits])
    day = np.floor(mjd - 0.5).astype(int)
    nights: dict = {}
    for v, d in zip(visits, day):
        for c in v["cells"]:
            nights.setdefault(c, (set(), set()))[v["mjd"] >= SPLIT].add(int(d))
    cells = np.array(sorted(c for c, (a, b) in nights.items() if min(len(a), len(b)) >= TRACK))
    centre = np.array([unit(*S.cell_centre(np.array(v["cells"]))).mean(0) for v in visits])
    centre /= np.linalg.norm(centre, axis=1)[:, None]
    held = [set(v["cells"]) for v in visits]
    tdb, xyz = np.array([v["tdb"] for v in visits]), np.array([v["xyz"] for v in visits])
    rows = {k: [] for k in FAKE_COLUMNS}
    truth = []
    for di, dist in enumerate(band.fake_distances):
        rng = np.random.default_rng(np.random.SeedSequence([S.SEED, band.stream, int(dist)]))
        for j in range(FAKES):
            obj, cell = di * 100000 + j, rng.choice(cells)
            ra, dec = (float(x[0]) + rng.uniform(-.5, .5) for x in S.cell_centre(np.array([cell])))
            ref = rng.choice([i for i in range(len(visits)) if cell in held[i]])
            ray = unit(ra, dec)[0]
            r0 = xyz[ref] + dist * ray
            way = rng.normal(size=3)
            v0 = way / np.linalg.norm(way) * math.sqrt(2 * MASSES.sum() / np.linalg.norm(r0)) * rng.uniform(0, .95) ** (1 / 3)
            near = np.flatnonzero(centre @ ray > math.cos(math.radians(9)))
            a, d = integrate_gravity(r0, v0, tdb[ref], tdb[near], xyz[near])
            mag = rng.uniform(*S.MAG_RANGE)
            colour = {b: S.COLOUR[b] + rng.normal(0, S.COLOUR_SPREAD) for b in S.COLOUR}
            seen = []
            for i, r, q, c in zip(near, a, d, S.cell_of(a, d)):
                v = visits[i]
                if c not in held[i] or rng.random() >= S.KEEP or v["band"] not in colour:
                    continue
                flux = 10 ** (-.4 * (mag + colour[v["band"]] - 31.4))
                snr = flux / v["flux_err"]
                if snr < S.SNR_MIN:
                    continue
                sig = v["sigma_snr"] / snr / 3600
                seen.append(int(day[i]))
                values = (-(obj * 10000 + len(seen)), float(r + rng.normal(0, sig) / math.cos(math.radians(q))), float(q + rng.normal(0, sig)),
                          v["mjd"], int(day[i]), float(flux + rng.normal(0, v["flux_err"])), v["flux_err"], v["band"], float(snr), 1.0, obj)
                for k, x in zip(rows, values):
                    rows[k].append(x)
            split = [sorted({n for n in seen if (n + .5 >= SPLIT) == late}) for late in (False, True)]
            truth.append(dict(obj=obj, distance=dist, ra=ra, dec=dec, mag_r=mag, nights=split, windows=[S.best_window(n) for n in split]))
    made = dict(rows=rows, truth=truth)
    path.write_text(json.dumps(made))
    return made


# ---------------------------------------------------------------- runs

def run(step: str, band: Band, part: int, parts: int, only: list[int] | None) -> None:
    band.out.mkdir(parents=True, exist_ok=True)
    began = time.monotonic()
    col = detections(PLANTED[step](band)["rows"] if step in PLANTED else None)
    second = {k: col[k][(col["midpointMjdTai"] >= SPLIT) & ((col["fake"] >= 0) | (step not in PLANTED))] for k in ("ra", "dec")}
    patches = [p for p in I.patches_with(second) if not only or p["index"] in only][part::parts]
    print(f"{step}: {len(col['ra'])} detections kept, {len(patches)} patches, read in {time.monotonic() - began:.0f} s", flush=True)
    for p in patches:
        path = band.out / f"patch{p['index']:05d}_{step}.json"
        if path.is_file():
            continue
        start = time.monotonic()
        result = run_patch(col, p, step, band)
        result["seconds"] = round(time.monotonic() - start, 1)
        path.write_text(json.dumps(result))
        print(f"patch {p['index']}: tracks {result['tracks']}, links {len(result['links'])}, slid {[len(s) for s in result['skies']]}, {result['seconds']} s", flush=True)
    if not only and parts == 1:
        (band.out / f"{step}_done.json").write_text(json.dumps([p["index"] for p in patches]))


def results(step: str, band: Band) -> list[dict]:
    return [json.loads(p.read_text()) for p in sorted(band.out.glob(f"patch*_{step}.json"))]


def by_nights(counts) -> dict:
    out: dict = {}
    for a, b in counts:
        out[f"{a}+{b}"] = out.get(f"{a}+{b}", 0) + 1
    return dict(sorted(out.items(), key=lambda x: [int(n) for n in x[0].split("+")]))


def known_objects(_: Band) -> dict:
    """Real alerts of the listed distant objects that Rubin recognised, without their labels."""
    import pyarrow.parquet as pq

    with replaced.multiple(S, load_input=lambda _: pq.read_table(S.OUT / "input.parquet")):
        rows, truth = S.known_tnos(0)
    return dict(rows=rows, truth=truth)


PLANTED = dict(fakes=make_fakes, known=known_objects)


def searchable(rows: dict, patches: list[dict]) -> set[int]:
    """Injected objects with a track of TRACK nights inside one of the patches and FURTHER nights in the other season."""
    late = rows["midpointMjdTai"] >= SPLIT
    out = set()
    for p in patches:
        inside = np.zeros(len(late), bool)
        inside[S.patch_rows(rows, p["ra"], p["dec"])] = True
        for season in (late, ~late):
            days: dict = {}
            for o, d in zip(rows["fake"][inside & season], rows["day"][inside & season]):
                days.setdefault(int(o), set()).add(int(d))
            for o, nights in days.items():
                if S.best_window(sorted(nights)) >= TRACK and len(set(rows["day"][~season & (rows["fake"] == o)])) >= FURTHER:
                    out.add(o)
    return out


def strong(x: dict) -> bool:
    """Links that scrambled skies hardly ever make (plans/seasons_1.md)."""
    return steady(x) and min(x["nights"]) >= 3


def recovery(step: str, band: Band) -> dict:
    """Eligible planted objects found in a link of their own detections only, by injected distance."""
    made, patches = PLANTED[step](band), results(step, band)
    rows = {k: np.asarray(v) for k, v in made["rows"].items() if k in ("ra", "dec", "fake", "day", "midpointMjdTai")}
    links = [x for p in patches for x in p["links"] if x["fakes"] != [-1]]
    clean: dict = {}
    for x in links:
        if len(x["fakes"]) == 1:
            clean.setdefault(x["fakes"][0], []).append(x)
    inside = searchable(rows, patches)
    out = dict(mixed=sum(len(x["fakes"]) > 1 for x in links), clean=sum(map(len, clean.values())))
    late = {o: {bool(m >= SPLIT): set() for m in (0, 1e9)} for o in inside}
    for o, d, m in zip(rows["fake"], rows["day"], rows["midpointMjdTai"]):
        if o in late:
            late[o][bool(m >= SPLIT)].add(int(d))
    for d in sorted({o.get("distance", 0) for o in made["truth"]}):
        objects = [o["obj"] for o in made["truth"] if o.get("distance", 0) == d and o["obj"] in inside]
        rich = [o for o in objects if min(map(len, late[o].values())) >= 3]
        out[str(int(d)) if d else "all"] = dict(
            eligible=len(objects), found=sum(o in clean for o in objects), three_each=len(rich),
            three_each_found=sum(o in clean for o in rich), three_each_strong=sum(any(map(strong, clean.get(o, []))) for o in rich))
    return out


def report(band: Band) -> dict:
    links = [dict(x, patch=p["index"]) for p in results("pos", band) for x in p["links"] if steady(x)]
    links = I.unique(links, ids=lambda x: x["ids"], rank=lambda x: (-sum(x["nights"]), x["chi"]))
    skies = [n for p in results("slid", band) for s in p["skies"] for n in s]
    rep = dict(patches={step: len(results(step, band)) for step in ("pos", "slid", *PLANTED)},
               real=by_nights(x["nights"] for x in links), slid_per_sky={k: v / SLIDES for k, v in by_nights(skies).items()},
               **{step: recovery(step, band) for step in PLANTED if results(step, band)})
    (band.out / "links.json").write_text(json.dumps(links, indent=1))
    (band.out / "report.json").write_text(json.dumps(rep, indent=1))
    return rep


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("step", choices=("pos", "slid", *PLANTED, "report"))
    ap.add_argument("--band", choices=tuple(BANDS), default="near")
    ap.add_argument("--patch", type=int, nargs="+", help="only these patches")
    ap.add_argument("--part", type=int, nargs=2, default=(0, 1), metavar=("K", "N"))
    a = ap.parse_args()
    if a.step == "report":
        print(json.dumps(report(BANDS[a.band]), indent=1))
    else:
        run(a.step, BANDS[a.band], *a.part, a.patch)


if __name__ == "__main__":
    main()
