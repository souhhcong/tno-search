"""Link the slow Subaru detections that the MPC could not (rules: plans/unlinked_1.md). Reads local files only.

    .venv/bin/python -B -m scripts.hsc.unlinked_search groups    # slow groups of the MPC's file -> groups.npz
    .venv/bin/python -B -m scripts.hsc.unlinked_search fakes     # artificial objects at the times of real groups
    .venv/bin/python -B -m scripts.hsc.unlinked_search slid      # every night slid sideways: the chance level
    .venv/bin/python -B -m scripts.hsc.unlinked_search real

A group is what one observer reported under one name in one night. It plays the part of a full night in
deep_search.link, which finds the orbits.
"""
from __future__ import annotations

import argparse
import gzip
import json
import math
from datetime import date

import numpy as np
from scipy.spatial import cKDTree

from scripts.common.orbits import MU, integrate_gravity
from scripts.common.rubin_orbit import AS, basis, project
from scripts.hsc import deep_search as D
from scripts.planet_x2.ssp_bright import observer_xyz
from scripts.rubin.season_gpu import Rule

FILE = D.ROOT / "data/rubin/mpc/itf.txt.gz"
OUT = D.ROOT / "data/planet_x2/hsc/unlinked"
STATIONS = {"T09", "568"}   # both on Maunakea
LEAST = 0.2                 # hours between the first and last detection of a group
SPEED = 6.5                 # arcsec per hour (5.9 at 25 AU at most)
RULE = Rule(sigma=0.15, floor=20.0)
SEASON = 150.0              # days
LONGEST = 40.0              # days between the two nights of a first orbit
PATCH, STEP = 5.0, 2.5      # deg, side of a patch and distance between patches
SLIDES, SLIDE = 10, (600.0, 1800.0)     # arcsec
SEED = 20261224
FAKE_DISTANCES = (30.0, 40.0, 50.0, 80.0, 150.0, 400.0)
FAKES = 1                   # per distance, patch and season; more would crowd the sky
FAKE_FROM = 54100          # MJD: the planets' places in orbits.py start in 2006
FAKE_ERROR = 0.1            # arcsec, one detection
SEEN = 0.6                  # deg: a night covers a place this near one of its groups


# ---------------------------------------------------------------- the MPC's file

def detection(line: str) -> tuple | None:
    """MJD, RA, Dec (deg) and magnitude of an 80-column line."""
    try:
        day = float(line[23:32])
        mjd = date(int(line[15:19]), int(line[20:22]), int(day)).toordinal() - 678576 + day % 1
        ra = 15 * (int(line[32:34]) + int(line[35:37]) / 60 + float(line[38:44]) / 3600)
        dec = (int(line[45:47]) + int(line[48:50]) / 60 + float(line[51:56]) / 3600) * (-1 if line[44] == "-" else 1)
    except ValueError:
        return None
    mag = line[65:70].strip()
    return mjd, ra, dec, float(mag) if mag else np.nan


def drift(rows: np.ndarray) -> float:
    """Arcsec per hour along a straight line through (MJD, RA, Dec)."""
    hours = 24 * (rows[:, 0] - rows[0, 0])
    east = ((rows[:, 1] - rows[0, 1] + 180) % 360 - 180) * np.cos(np.radians(rows[0, 2])) * 3600
    return math.hypot(np.polyfit(hours, east, 1)[0], np.polyfit(hours, (rows[:, 2] - rows[0, 2]) * 3600, 1)[0])


def groups() -> None:
    found: dict = {}
    with gzip.open(FILE, "rt", errors="replace") as f:
        for line in f:
            if line[77:80] in STATIONS and line[14] not in "sSrRvVxX" and (d := detection(line)):
                found.setdefault((line[5:12].strip(), int(d[0])), []).append((*d, line[70]))
    rows, names, bands, group = [], [], [], 0
    for (name, _), seen in found.items():
        seen.sort()
        a = np.array([x[:4] for x in seen])
        if len(a) > 1 and 24 * np.ptp(a[:, 0]) >= LEAST and drift(a) < SPEED:
            rows += [(*x[:4], group) for x in seen]
            names.append(name), bands.append(seen[0][4])
            group += 1
    OUT.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(OUT / "groups.npz", rows=np.array(rows), names=np.array(names), bands=np.array(bands))
    print(group, "slow groups,", len(rows), "detections")


# ---------------------------------------------------------------- groups as full nights

def summary(rows: np.ndarray, observer: np.ndarray, group: np.ndarray) -> dict:
    """Mean, and both halves, of each group: (unit vector, MJD, observer) as columns, not yet on a plane."""
    ray, t = D.unit(rows[:, 1], rows[:, 2]), rows[:, 0]
    count = np.bincount(group)
    first, last = np.full(len(count), np.inf), np.full(len(count), -np.inf)
    np.minimum.at(first, group, t), np.maximum.at(last, group, t)
    late = t > ((first + last) / 2)[group]
    def mean(m):
        n = np.bincount(group[m], minlength=len(count))
        return np.stack([np.bincount(group[m], x[m], len(count)) / n for x in (*ray.T, t, *observer.T)], -1)
    mag = np.array([np.nanmedian(x) if np.isfinite(x).any() else np.nan for x in np.split(rows[:, 3], np.cumsum(count)[:-1])])
    return dict(all=mean(np.ones(len(t), bool)), first=mean(~late), second=mean(late), count=count, mag=mag)


def load() -> dict:
    z = np.load(OUT / "groups.npz")
    g = summary(z["rows"], observer_xyz(z["rows"][:, 0])[0], z["rows"][:, 4].astype(int))
    return dict(g, names=z["names"], bands=z["bands"], fake=np.full(len(z["names"]), -1), id=np.arange(len(z["names"])))


def on_plane(x: np.ndarray, frame: np.ndarray) -> np.ndarray:
    return np.c_[project(x[:, :3] @ frame.T), x[:, 3], x[:, 4:] @ frame.T]


def sightings(g: dict, k: np.ndarray, frame: np.ndarray) -> dict:
    """Groups k in the form deep_search.link takes."""
    first, second = on_plane(g["first"][k], frame), on_plane(g["second"][k], frame)
    flux = 10 ** (-.4 * (g["mag"][k] - 31.4))
    band = np.where(np.isin(g["bands"][k], list("grizy")), g["bands"][k], "r")
    return dict(mean=on_plane(g["all"][k], frame), halves=np.stack([first, second], 1), night=g["all"][k, 3].astype(int),
                rate=(second[:, :2] - first[:, :2]) / (second[:, 2] - first[:, 2])[:, None], flux=flux, err=.15 * flux, band=band,
                fake=g["fake"][k], count=g["count"][k], full=np.ones(len(k), bool), id=g["id"][k])


def patches(g: dict) -> list[tuple[np.ndarray, np.ndarray]]:
    """Overlapping patches of sky and season that hold three nights or more: (frame, groups)."""
    ray, t = g["all"][:, :3], g["all"][:, 3]
    ra, dec = np.degrees(np.arctan2(ray[:, 1], ray[:, 0])) % 360, np.degrees(np.arcsin(ray[:, 2]))
    tree, out, done = cKDTree(ray), [], set()
    for d in np.arange(-40, 80, STEP):
        for r in np.arange(0, 360, STEP / math.cos(math.radians(d))):
            if not ((np.abs(dec - d) < PATCH / 2) & (np.abs((ra - r + 180) % 360 - 180) < PATCH)).any():
                continue
            frame = basis(r, d)
            near = np.array(tree.query_ball_point(frame[2], 2 * math.sin(math.radians(PATCH * .72) / 2)), int)
            near = near[np.argsort(t[near])]
            for start in np.unique(t[near].astype(int)):
                k = near[(t[near] >= start) & (t[near] < start + SEASON)]
                if len(np.unique(t[k].astype(int))) >= D.NIGHTS and tuple(k) not in done:
                    if out and set(k) <= set(out[-1][1]):
                        continue
                    done.add(tuple(k))
                    out.append((frame, k))
    return out


def search(g: dict, sky: list, rng: np.random.Generator | None = None) -> list[dict]:
    """Links of all patches, each group used once. With rng, the nights of each patch are slid first."""
    found = {}
    for frame, k in sky:
        s = sightings(g, k, frame)
        if rng is not None:
            nights, at = np.unique(s["night"], return_inverse=True)
            way, size = rng.uniform(0, 2 * np.pi, len(nights)), rng.uniform(*SLIDE, len(nights))
            shift = np.c_[size * np.cos(way), size * np.sin(way)][at]
            s["mean"][:, :2] += shift
            s["halves"][:, :, :2] += shift[:, None]
        order = np.argsort(s["night"], kind="stable")
        ids = s["id"][order]
        for x in D.link(s, float(s["mean"][:, 2].min()), RULE, LONGEST, tile=PATCH, margin=3600 * PATCH, keeps=D.may_be_bound, starts=D.TWO_STARTS):
            x["groups"] = sorted(int(ids[r]) for r in x["rows"])
            found.setdefault(tuple(x["groups"]), x)
    kept, used = [], set()
    for x in sorted(found.values(), key=lambda x: (-x["nights"], x["chi"])):
        if not used & set(x["groups"]):
            used |= set(x["groups"])
            kept.append(x)
    return kept


# ---------------------------------------------------------------- artificial objects

def with_fakes(g: dict, sky: list) -> tuple[dict, list[dict]]:
    """Bound objects near real groups, seen at the times of the nearest group of each night."""
    rng, t = np.random.default_rng(SEED), g["all"][:, 3]
    rows_of = np.split(np.load(OUT / "groups.npz")["rows"], np.cumsum(g["count"])[:-1])
    rows, truth = [], []
    for frame, k in sky:
        if t[k[0]] < FAKE_FROM:
            continue
        nights = [k[t[k].astype(int) == n] for n in np.unique(t[k].astype(int))]
        for distance in np.repeat(FAKE_DISTANCES, FAKES):
            start = rng.choice(k)
            ray, ref, eye = g["all"][start, :3], g["all"][start, 3], g["all"][start, 4:]
            ray = ray + rng.normal(size=3) * math.radians(.3)
            r0, way = eye + distance * ray / np.linalg.norm(ray), rng.normal(size=3)
            v0 = way / np.linalg.norm(way) * math.sqrt(2 * MU / np.linalg.norm(r0)) * rng.uniform(0, .95) ** (1 / 3)
            when, seen = g["all"][[n[0] for n in nights], 3], g["all"][[n[0] for n in nights], 4:]
            path = D.unit(*integrate_gravity(r0, v0, ref, when, seen))
            away = [np.linalg.norm(g["all"][n, :3] - at, axis=1) for n, at in zip(nights, path)]
            near = [rows_of[n[x.argmin()]][:, 0] for n, x in zip(nights, away) if x.min() < math.radians(SEEN)]
            if near:
                times = np.concatenate(near)
                ra, dec = integrate_gravity(r0, v0, ref, times, observer_xyz(times)[0])
                noise = rng.normal(size=(2, len(times))) * FAKE_ERROR / 3600
                flat = np.c_[times, ra + noise[0] / np.cos(np.radians(dec)), dec + noise[1], np.full(len(times), 24.), np.full(len(times), len(truth))]
                rows += np.split(flat, np.cumsum([len(x) for x in near])[:-1])
            truth.append(dict(distance=float(distance), nights=len(near)))
    size, flat = [len(r) for r in rows], np.concatenate(rows)
    f = summary(flat, observer_xyz(flat[:, 0])[0], np.repeat(np.arange(len(rows)), size))
    f.update(names=np.full(len(rows), "fake"), bands=np.full(len(rows), "r"), fake=np.array([int(r[0, 4]) for r in rows]),
             id=len(g["id"]) + np.arange(len(rows)))
    return {k: np.concatenate([g[k], f[k]]) for k in g}, truth


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("step", choices=("groups", "fakes", "slid", "real"))
    step = ap.parse_args().step
    if step == "groups":
        return groups()
    g = load()
    sky = patches(g)
    by_nights = lambda links: {n: sum(x["nights"] == n for x in links) for n in range(3, 9)}
    print(len(g["id"]), "groups,", len(sky), "patches", flush=True)
    if step == "fakes":
        both, truth = with_fakes(g, sky)
        whole = {x["fakes"][0] for x in search(both, patches(both)) if len(x["fakes"]) == 1 and x["fakes"][0] >= 0}
        result = {f"{d:.0f} AU": [sum(t["nights"] >= 3 and t["distance"] == d for t in truth),
                                  sum(t["nights"] >= 3 and t["distance"] == d and q in whole for q, t in enumerate(truth))] for d in FAKE_DISTANCES}
        print("on three nights, found:", result)
    elif step == "slid":
        rng = np.random.default_rng(SEED + 1)
        result = [by_nights(search(g, sky, rng)) for _ in range(SLIDES)]
        print(*result, sep="\n")
    else:
        result = search(g, sky)
        for x in result:
            x["names"] = [str(g["names"][i]) for i in x["groups"]]
        print(by_nights(result))
    (OUT / f"{step}.json").write_text(json.dumps(result))


if __name__ == "__main__":
    main()
