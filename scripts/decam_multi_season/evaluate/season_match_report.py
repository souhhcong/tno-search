"""Pass or fail of a season_match_test result, by the rules in docs/season-match-plan.md.

    season_match_report.py RESULT.json NOISE_FOLDER [--maps FOLDER] [--record STAGE SECONDS_2016 SECONDS_2017]

An object is found by a pair, or by a 2016 peak, above the field's own cutoffs. The first shuffles, until ENOUGH scores lie
in the tail, set each of them: for 2016 peaks that is the shuffle saved by the clean search. Both
aim at TARGET false alarms per square degree each. Only the other shuffles measure the false alarms.
NOISE_FOLDER: noise_2016 from season_match_maps.py --shuffles. --maps: the folder given to season_match_test.py.
--record adds the result to docs/results.csv. The seconds are those of the two clean searches of the whole field.
"""
import argparse
from collections import Counter
from datetime import date
from pathlib import Path

import numpy as np
from scipy.optimize import minimize

import season_match_maps as S
import results
from search_near import tail_cutoff
from season_match_test import SAME_ORBIT, in_half

ENOUGH, TARGET = 100, .05
PAIR_TAIL, PEAK_TAIL = 8., 6.  # noise above these is fitted
MOST_FALSE = .5  # per square degree, for the upper 95% limit
DRAWS = 20_000


def cutoff_from(shuffles, area, start):
    """Cutoff from the first shuffles that hold ENOUGH scores above start, and how many those are. None: too few.

    shuffles: the scores of each, over `area` square degrees. On E1 and C1 the cutoff from 1 to 4 shuffles let through
    at most 0.1 false pairs per square degree of the other shuffles, in 97.5% of random choices."""
    scores = []
    for n, more in enumerate(shuffles, 1):
        scores += more
        if sum(s > start for s in scores) >= ENOUGH:
            return tail_cutoff(scores, n*area, TARGET, start), n
    return None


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


def result_rows(r, stage, clean_seconds, tiles, live, both):
    """Rows for docs/results.csv. live and both: found, depth50, false_alarms, shuffled_deg2, false_upper95, result."""
    field, half = r.get("field", "e1"), r["half"]
    whole = len(S.tiles(field))
    shared = {"test": f"Season matching, {field.upper()}" + ("" if half == "all" else f" {half}"), "date": date.today().isoformat(),
              "stage": stage, "field": field.upper(), "tiles": tiles, "au": "130-180", "mag": "{:g}-{:g}".format(*S.MAGNITUDES),
              "fakes": len(r["fakes"]), "false_basis": "measured", "machine": "Mac M5", "source": "status.md"}  # add the commit and the section by hand
    return [shared | live | {"method": "near search, live", "nights": "16 of 2016", "seconds": round(clean_seconds[0]/whole, 1),
                             "timed": "clean maps and search"},
            shared | both | {"method": "season matching", "nights": "16 of 2016, 16 of 2017",
                             "seconds": round(sum(clean_seconds)/whole+r["seconds"]["sky"]/tiles, 1),
                             "timed": "clean maps, searches and matching"}]


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("result", type=Path)
    parser.add_argument("noise", type=Path)
    parser.add_argument("--maps", type=Path, default=Path("work/season-match/e1"))
    parser.add_argument("--record", nargs=3, metavar=("STAGE", "SECONDS_2016", "SECONDS_2017"))
    args = parser.parse_args()
    r = S.read(args.result)
    tiles = {p.stem: S.read(p) for p in sorted((args.maps/"peaks_clean_2016").glob("*.json")) if in_half(p.stem, r["half"])}
    shuffled = {p.stem: S.read(p) for p in args.noise.glob("*.json")}
    if shuffled.keys() != tiles.keys():
        raise ValueError("the 2016 noise must cover the same tiles")
    areas = {t: z["covered"]*S.night.BOX_AREA_DEG2 for t, z in tiles.items()}
    area = sum(areas.values())
    joint = [[] for _ in range(r["shuffles"])]
    for p in r["noise"]:
        joint[p["shuffle"]].append(p["total"])
    pair_cutoff, used = cutoff_from(joint, area, PAIR_TAIL) or parser.error("too few noise pairs for a cutoff")
    peak_cutoff, _ = cutoff_from([[p["score"] for z in tiles.values() for p in z["shuffled"]]], area, PEAK_TAIL) or parser.error("too few 2016 peaks")
    if used == r["shuffles"]:
        parser.error("no shuffles are left to measure the false alarms")
    false = Counter(p["tile"] for p in r["noise"] if p["shuffle"] >= used and p["total"] >= pair_cutoff)
    pairs = [(false[t], a*(r["shuffles"]-used)) for t, a in areas.items()]
    strong = [(sum(s >= peak_cutoff for run in shuffled[t]["scores"] for s in run), a*len(shuffled[t]["scores"])) for t, a in areas.items()]
    print(f"cutoffs: pairs {pair_cutoff:.2f} from {used} shuffles, 2016 peaks {peak_cutoff:.2f}")
    rate, limit = false_alarms([pairs, strong])
    for name, part in (("pairs", pairs), ("strong 2016 peaks", strong)):
        n, area = np.sum(part, 0)
        print(f"{name}: {n:.0f} false in {area:.1f} deg2, {n/area:.3f} per deg2, limit {false_alarms([part])[1]:.3f}")
    print(f"false alarms: {rate:.3f} per deg2, upper 95% limit {limit:.3f}")

    fakes, cutoff = r["fakes"], S.FIELDS[r.get("field", "e1")].live
    alone = np.array([f["alone"][0] for f in fakes])
    pair, mag = best_pairs(fakes), np.array([f["mag"] for f in fakes])
    found, live = (pair >= pair_cutoff) | (alone >= peak_cutoff), alone >= cutoff
    left = np.array([f["nights"][1] < 5 for f in fakes])
    print(f"fakes: {len(fakes)}, found {found.sum()}, by 2016 alone {live.sum()}, gained {(found & ~live).sum()}, lost {(live & ~found).sum()}")
    print(f"by pairs {(pair >= pair_cutoff).sum()}, by pairs from a 2016 peak {(best_pairs(fakes, (0,)) >= pair_cutoff).sum()}, by strong 2016 peaks {(alone >= peak_cutoff).sum()}")
    print(f"fewer than 5 nights in 2017: {left.sum()}, of these found {(found & left).sum()}, by 2016 alone {(live & left).sum()}")
    print("50% depth: {:.2f}, 2016 alone {:.2f}, 2016 alone at {:.2f} {:.2f}".format(
        half_depth(mag, found), half_depth(mag, live), peak_cutoff, half_depth(mag, alone >= peak_cutoff)))
    print("real sky, unverified:", sum(p["total"] >= pair_cutoff for p in r["sky"]), "pairs and",
          sum(p["score"] >= peak_cutoff for z in tiles.values() for p in z["peaks"]), "strong 2016 peaks")
    print("seconds:", {k: round(v) for k, v in r["seconds"].items()})
    passed = verdict(found.sum(), live.sum(), limit)
    print("PASS" if passed else "FAIL")
    if args.record:
        stage, *seconds = args.record
        area = min(sum(a for _, a in part) for part in (pairs, strong))
        results.record(result_rows(
            r, stage, [float(s) for s in seconds], len(tiles),
            {"found": live.sum(), "depth50": round(half_depth(mag, live), 2), "shuffled_deg2": round(area, 1),
             "false_alarms": sum(s >= cutoff for z in shuffled.values() for run in z["scores"] for s in run)},
            {"found": found.sum(), "depth50": round(half_depth(mag, found), 2), "shuffled_deg2": round(area, 1),
             "false_alarms": sum(n for n, _ in pairs+strong), "false_upper95": round(limit, 3), "result": "pass" if passed else "fail"}))


if __name__ == "__main__":
    main()
