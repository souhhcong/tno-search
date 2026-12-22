"""Match the separate 2016 and 2017 searches of a DES field over real maps. See docs/season-match-plan.md.

    season_match_test.py MAPS all|north|south OUTPUT.json [--field e1|c1] [--shuffles N] [--seed N]

MAPS: the folder that season_match_maps.py filled for both years, clean and fake. Tiles belong to a half by their row, fakes
by their tile in 2016. Only the chosen half is opened. The field's nightly maps are shared, because objects cross the halves.
"""
import argparse
from copy import copy
import json
from pathlib import Path
import time

import numpy as np

import season_match_maps as S
import season_match as M
import season_match_gpu
import sky_grid
from common import orbits as O
from controls import make_derangements

OTHER_FLOOR = 4.
SAME_PEAK, SAME_ORBIT = 8., 3.  # RMS pixels from the true path, in one season and over both
TRIALS = 5000


def half_of(tile):
    return "north" if tile[-3] == "+" else "south"


def in_half(tile, half):
    return half in ("all", half_of(tile))


def night_ids(mjd):
    return np.floor(np.asarray(mjd) - .625).astype(int)


def rms(a, b):
    return float(np.sqrt(np.mean(np.sum((a-b)**2, -1))))


def matcher(folder, kind, centre):
    return M.Matcher([M.FieldMaps(folder/f"maps_{kind}_{y}") for y in S.YEARS], centre)


def load(folder, kind, tiles):
    """The search of each year, by tile."""
    return [{t: S.read(folder/f"peaks_{kind}_{y}"/f"{t}.json") for t in sorted(tiles)} for y in S.YEARS]


def follow(jobs, normals, paths=False):
    """Follow each (matcher, season, peak), from south to north: the maps are stored by row and may not fit in memory."""
    order = np.argsort([np.mean([north for _, north in peak["path"]]) for *_, peak in jobs], kind="stable")
    out = [None]*len(jobs)
    for i, o in zip(order, season_match_gpu.follow([jobs[i] for i in order], normals)):
        match, season, peak = jobs[i]
        there = match.seasons[1-season]
        out[i] = dict(start=season, peak=peak["score"], total=o["total"], other=o["other"],
                      steady=o["other"] >= OTHER_FLOOR and M.steady(o["psi"][there], o["phi"][there]),
                      nights=[int((o["phi"][n] > 0).sum()) for n in match.seasons], **({"path": o["path"]} if paths else {}))
    return out


def brief(o, **more):
    return dict({k: o[k] for k in ("start", "peak", "total", "other", "steady", "nights")}, **more)


def noise_pairs(match, peaks, shuffles, normals, seed, only=None):
    """Follow every peak of the shuffled searches into `shuffles` orders of the other season. only: just these of them."""
    jobs, places = [], []
    for season, tiles in enumerate(peaks):
        for i, (tile, found) in enumerate(tiles.items()):
            others = make_derangements(match.maps[1-season].mjd, shuffles, seed=seed+1000*season+i)
            for k, order in enumerate(others):
                if only is not None and k not in only:
                    continue
                shuffled = copy(match).reorder([found["order"], order] if season == 0 else [order, found["order"]])
                jobs += [(shuffled, season, peak) for peak in found["shuffled"]]
                places += [dict(tile=tile, shuffle=k)]*len(found["shuffled"])
    return len(jobs), [brief(o, **place) for o, place in zip(follow(jobs, normals), places) if o["steady"]]


def true_paths(field, match, fakes):
    """Map pixels (east, north) of each fake from the field centre on every night, averaged over the night's exposures."""
    when = {p[0]: int(night_ids(p[1]["mjd_obs"])) for y in S.YEARS for _, plan, _ in S.exposures(field, y) for p in plan}
    out = []
    for fake in fakes:
        by = {}
        for key, (ra, dec, _) in fake["exposures"].items():
            by.setdefault(when[key], []).append((ra, dec))
        a, d = np.radians([np.mean(by[n], 0) for n in night_ids(match.mjd)]).T
        ray = np.column_stack((np.cos(d)*np.cos(a), np.cos(d)*np.sin(a), np.sin(d))) @ match.frame.T
        out.append(ray[:, :2]/ray[:, 2:]*O.ARC/M.PIX)
    return out


def fake_pairs(field, match, tiles, searched, rows, normals):
    """What the single searches and the match make of every fake of these tiles. searched: from load, for the fakes' searches."""
    fakes = [(t, f) for t, made in S.draw_fakes(field, rows, tiles).items() for f in made]
    paths = true_paths(field, match, [f for _, f in fakes])
    peaks = [[p for z in tiles.values() for p in z["peaks"]] for tiles in searched]
    listed = [np.array([p["path"] for p in found]) for found in peaks]
    results, jobs, owners = [], [], []
    for (tile, fake), path in zip(fakes, paths):
        out = dict(tile=tile, mag=fake["mag_r"], dist=fake["dist_au"], alone=[0., 0.], pairs=[])
        x, y = np.rint([(match.width-1)/2-path[:, 0], (match.height-1)/2+path[:, 1]]).astype(int)
        inside = (x >= 0) & (y >= 0) & (x < match.width) & (y < match.height)
        out["nights"] = [int(sum(inside[k] and match.maps[s].sn[i, y[k], x[k]] > 0 for i, k in enumerate(n)))
                         for s, n in enumerate(match.seasons)]
        for season, nights in enumerate(match.seasons):
            miss = np.sqrt(np.mean(np.sum((listed[season]-path[nights])**2, -1), -1))
            for i in np.flatnonzero(miss < SAME_PEAK):
                peak = peaks[season][i]
                out["alone"][season] = max(out["alone"][season], peak["score"])
                jobs.append((match, season, peak))
                owners.append((out, path))
        results.append(out)
    for o, (out, path) in zip(follow(jobs, normals, paths=True), owners):
        out["pairs"].append(brief(o, miss=rms(o["path"], path)))
    return results


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("maps", type=Path)
    parser.add_argument("half", choices=("all", "north", "south"))
    parser.add_argument("output", type=Path)
    parser.add_argument("--field", choices=S.FIELDS, default="e1")
    parser.add_argument("--shuffles", type=int, default=10)
    parser.add_argument("--seed", type=int, default=1)
    args = parser.parse_args()
    if args.output.exists():
        raise FileExistsError(args.output)
    started = time.monotonic()
    rows = S.tiles(args.field)
    centre, _ = sky_grid.layout([(r["ra"], r["dec"]) for r in rows])
    normals = np.random.default_rng(args.seed).standard_normal((TRIALS, 6))
    every = [r["tile"] for r in rows]
    tiles = [t for t in every if in_half(t, args.half)]
    clean = load(args.maps, "clean", tiles)
    area = [sum(z["covered"] for z in tiles.values())*S.night.BOX_AREA_DEG2 for tiles in clean]
    seconds = {}
    match = matcher(args.maps, "clean", centre)
    tic = time.monotonic()
    tried, noise = noise_pairs(match, clean, args.shuffles, normals, args.seed)
    seconds["noise"] = time.monotonic()-tic
    tic = time.monotonic()
    real = [(s, t, p) for s, tiles in enumerate(clean) for t, z in tiles.items() for p in z["peaks"]]
    sky = [brief(o, tile=t, path=o["path"].round(2).tolist())
           for o, (_, t, _) in zip(follow([(match, s, p) for s, _, p in real], normals, paths=True), real)]
    seconds["sky"] = time.monotonic()-tic
    tic = time.monotonic()
    fakes = fake_pairs(args.field, matcher(args.maps, "fake", centre), tiles, load(args.maps, "fake", every), rows, normals)
    seconds["fakes"] = time.monotonic()-tic
    seconds["all"] = time.monotonic()-started
    result = dict(field=args.field, half=args.half, seed=args.seed, shuffles=args.shuffles, area_deg2=area, followed=tried, noise=noise,
                  shuffled=[[p["score"] for z in tiles.values() for p in z["shuffled"]] for tiles in clean],
                  sky=[p for p in sky if p["steady"]], real_peaks=len(real), fakes=fakes, seconds=seconds)
    with args.output.open("x") as f:
        json.dump(result, f)
    print("followed", tried, "noise peaks and", len(real), "real peaks;", len(fakes), "fakes;", {k: round(v) for k, v in seconds.items()})


if __name__ == "__main__":
    main()
