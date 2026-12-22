"""Pass or fail of a season_match_test result, by the rules of stage 1 in docs/season-match-plan.md.

    season_match_report.py RESULT.json NOISE_FOLDER [--maps FOLDER]

An object is found by a pair of joint score PAIR or more, or by a 2016 peak of STRONG or more.
NOISE_FOLDER: noise_2016 from season_match_maps.py. --maps: the folder given to season_match_test.py.
"""
import argparse
from collections import Counter
from pathlib import Path

import numpy as np
from scipy.optimize import minimize

import season_match_maps as S
from season_match_test import SAME_ORBIT, half_of

PAIR, STRONG = 9., 7.4
LIVE = 6.768  # the live 2016 cutoff, for 5 false alarms per square degree
MOST_FALSE = .5  # per square degree, for the upper 95% limit
DRAWS = 20_000


def false_alarms(parts, seed=1):
    """Rate and upper end of its 95% interval, summed over searches. parts: for each, [count, area] of every tile.

    The limit is the larger of two: from resampled tiles, and from the counts alone, which still holds when they are zero."""
    rng = np.random.default_rng(seed)
    rate, tiles, counts = 0., np.zeros(DRAWS), np.zeros(DRAWS)
    for part in parts:
        part = np.asarray(part, float)
        n, area = part.sum(0)
        rate += n/area
        drawn = part[rng.integers(len(part), size=(DRAWS, len(part)))].sum(1)
        tiles += drawn[:, 0]/drawn[:, 1]
        counts += rng.gamma(n+1, size=DRAWS)/area
    return rate, max(np.quantile(tiles, .975), np.quantile(counts, .975))


def best_pairs(fakes, starts=(0, 1)):
    """Highest joint score of each fake on its true path."""
    return np.array([max((p["total"] for p in f["pairs"] if p["steady"] and p["miss"] < SAME_ORBIT and p["start"] in starts), default=0.)
                     for f in fakes])


def half_depth(mag, found):
    """Magnitude at which half of the fakes are found, from a smooth fit."""
    def share(x):
        return x[0]/(1+np.exp((mag-x[1])/x[2]))

    def loss(x):
        p = np.clip(share(x), 1e-6, 1-1e-6)
        return -np.log(np.where(found, p, 1-p)).sum()

    top, middle, width = minimize(loss, [.9, 25., .2], bounds=[(.05, 1), (22, 27), (.02, 2)]).x
    return float(middle+width*np.log(2*top-1)) if top > .5 else float("nan")


def verdict(found, live, limit):
    return bool(found >= live and limit <= MOST_FALSE)


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("result", type=Path)
    parser.add_argument("noise", type=Path)
    parser.add_argument("--maps", type=Path, default=Path("work/season-match/e1"))
    args = parser.parse_args()
    r = S.read(args.result)
    tiles = {p.stem: S.read(p) for p in sorted((args.maps/"peaks_clean_2016").glob("*.json")) if half_of(p.stem) == r["half"]}
    square = S.night.BOX_AREA_DEG2
    false = Counter(p["tile"] for p in r["noise"] if p["total"] >= PAIR)
    pairs = [(false[t], z["covered"]*square*r["shuffles"]) for t, z in tiles.items()]
    shuffled = {p.stem: S.read(p) for p in args.noise.glob("*.json")}
    if shuffled.keys() != tiles.keys():
        raise ValueError("the 2016 noise must cover the same tiles")
    strong = [(sum(s >= STRONG for run in z["scores"] for s in run), z["covered"]*square*len(z["scores"])) for z in shuffled.values()]
    rate, limit = false_alarms([pairs, strong])
    for name, part in (("pairs", pairs), ("strong 2016 peaks", strong)):
        n, area = np.sum(part, 0)
        print(f"{name}: {n:.0f} false in {area:.1f} deg2, {n/area:.3f} per deg2, limit {false_alarms([part])[1]:.3f}")
    print(f"false alarms: {rate:.3f} per deg2, upper 95% limit {limit:.3f}")

    fakes = r["fakes"]
    alone = np.array([f["alone"][0] for f in fakes])
    pair, mag = best_pairs(fakes), np.array([f["mag"] for f in fakes])
    found, live = (pair >= PAIR) | (alone >= STRONG), alone >= LIVE
    left = np.array([f["nights"][1] < 5 for f in fakes])
    print(f"fakes: {len(fakes)}, found {found.sum()}, by 2016 alone {live.sum()}, gained {(found & ~live).sum()}, lost {(live & ~found).sum()}")
    print(f"by pairs {(pair >= PAIR).sum()}, by pairs from a 2016 peak {(best_pairs(fakes, (0,)) >= PAIR).sum()}, by strong 2016 peaks {(alone >= STRONG).sum()}")
    print(f"fewer than 5 nights in 2017: {left.sum()}, of these found {(found & left).sum()}, by 2016 alone {(live & left).sum()}")
    print("50% depth: {:.2f}, 2016 alone {:.2f}, 2016 alone at {} {:.2f}".format(
        half_depth(mag, found), half_depth(mag, live), STRONG, half_depth(mag, alone >= STRONG)))
    print("real sky, unverified:", sum(p["total"] >= PAIR for p in r["sky"]), "pairs and",
          sum(p["score"] >= STRONG for z in tiles.values() for p in z["peaks"]), "strong 2016 peaks")
    print("seconds:", {k: round(v) for k, v in r["seconds"].items()})
    print("PASS" if verdict(found.sum(), live.sum(), limit) else "FAIL")


if __name__ == "__main__":
    main()
