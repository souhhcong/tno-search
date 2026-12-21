"""Evaluate frozen E1 trajectory scores after both signs have been scanned."""

import argparse

import numpy as np
import sys
from pathlib import Path
sys.path.insert(0, str(next(p for p in Path(__file__).resolve().parents if p.name == "scripts")))
import codepaths; codepaths.add()  # noqa: E401,E402
from cross_archive import save
from v9_motion import Projection
from v10_joint import combine, load, project, sample_trials
from v10_prepare import FIELDS, OUT, discovery, read


def coverage(tile, seed, truth):
    """Compare only injected tracks with adequate weight in every required year."""
    if not truth:
        return {k: set() for k in "135"}
    groups, _ = load(tile, seed)
    q = np.array([[f[k] for k in ("e0", "n0", "ve", "vn", "inv_d")] for f in truth])
    base, velocity = project(groups[0][0], q)
    good = np.ones(len(q), bool)
    result = {}
    for i, g in enumerate(groups):
        sn = sample_trials(g, q, base, velocity)
        good &= combine(sn, g[0].dt[:, 0], 1, i == 0)[2]
        result[str(2 * i + 1)] = set(map(int, np.flatnonzero(good)))
    return result


def select(rows, key, threshold):
    return [
        r for r in rows if r["sign"] == 1 and key in r and r[key]["score"] > threshold
    ]


def identify(rows, key, truth, proj):
    if not truth:
        return {}, [r["index"] for r in rows]
    q = np.array([[f[k] for k in ("e0", "n0", "ve", "vn", "inv_d")] for f in truth])
    paths = np.array([proj.track(t) for t in q])
    found = {}
    unmatched = []
    for r in sorted(rows, key=lambda r: -r[key]["score"]):
        track = np.array(r[key]["q"])
        rms = np.sqrt(
            np.mean(np.sum((proj.track(track) - paths) ** 2, axis=-1), axis=1)
        )
        rms[np.linalg.norm(q[:, :2] - track[:2], axis=1) >= 2] = np.inf
        if rms.min() < 2:
            found.setdefault(int(rms.argmin()), r["index"])
        else:
            unmatched.append(r["index"])
    return found, unmatched


def evaluate(tile, seed, filename):
    folder = discovery(tile, seed)
    if filename == "auto":
        filename = read(folder / "auto.json")["filename"]
    data = read(folder / filename)
    rows = data["rows"]
    truth = read(folder / "fakes.json")
    point = read(folder / "input.json")["config"][:2]
    available = coverage(tile, seed, truth)
    accepted = {}
    details = {}
    for i, key in enumerate(("1", "3", "5")):
        projection = Projection(np.concatenate(data["times"][: i + 1]), 57702.0, point)
        neg = [r[key]["score"] for r in rows if r["sign"] == -1 and key in r]
        if not neg:
            raise ValueError("no negative controls")
        cut = max(7.1, max(neg))
        if key == "1" and cut != data["threshold"]:
            raise ValueError("baseline mismatch")
        candidates = select(rows, key, cut)
        hits, others = identify(candidates, key, truth, projection)
        accepted[key] = set(hits)
        floor = accepted["1"]
        eligible = [r for r in rows if r["sign"] == 1 and key in r]
        possible, _ = identify(eligible, key, truth, projection)
        eligible_truth = available[key]
        details[key] = dict(
            covered=len(eligible_truth),
            covered_hits=len(eligible_truth & set(hits)),
            covered_baseline=len(eligible_truth & floor),
            cut=cut,
            positive_seeds=len(eligible),
            negative_seeds=len(neg),
            possible=len(possible),
            matches=sorted(hits),
            new=sorted(set(hits) - floor),
            lost=sorted(floor - set(hits)),
            unmatched=others,
            above=len(candidates),
        )
        print(
            tile,
            seed,
            key,
            "covered",
            len(eligible_truth),
            "baseline vs joint",
            len(eligible_truth & floor),
            len(eligible_truth & set(hits)),
            "cut",
            round(cut, 3),
            "hits",
            len(hits),
            "new",
            len(set(hits) - floor),
            "lost",
            len(floor - set(hits)),
            "other",
            len(others),
            "seeds",
            len(eligible),
        )
    return details


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--tile", choices=FIELDS)
    p.add_argument("--device", choices=["auto", "metal", "cpu"], default="auto")
    args = p.parse_args()
    report = {}
    filename = (
        "joint_metal_v3.json"
        if args.device == "metal"
        else ("joint.json" if args.device == "cpu" else "auto")
    )
    for tile, seed in FIELDS.items():
        if args.tile and tile != args.tile:
            continue
        report[tile] = {str(s): evaluate(tile, s, filename) for s in [seed, 0]}
    save(OUT / f"evaluation_{args.tile or 'all'}_{args.device}.json", report)


if __name__ == "__main__":
    main()
