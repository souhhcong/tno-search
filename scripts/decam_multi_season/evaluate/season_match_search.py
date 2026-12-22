"""Search a DES field at 130-180 AU for objects seen in 2016 and in 2017. For real searches, without fakes.

    season_match_search.py OUTPUT_FOLDER [--field e1|c1]

Searches each year unless OUTPUT_FOLDER already holds it, sets both cutoffs from as few shuffles as they need, and writes
leads.json. Its false alarm rate is the target of the cutoffs, not measured here: see season_match_test.py. Every lead is
unverified.
"""
import argparse
import json
from pathlib import Path
import time

import numpy as np

import season_match_maps as S
import season_match_report as R
import season_match_test as T
import sky_grid

MOST_SHUFFLES, SEED = 10, 1


def pair_cutoff(match, clean, normals, area):
    """Shuffle the other season once more until the noise pairs are enough for a cutoff."""
    shuffles = []
    for k in range(MOST_SHUFFLES):
        _, noise = T.noise_pairs(match, clean, MOST_SHUFFLES, normals, SEED, only=(k,))
        shuffles.append([p["total"] for p in noise])
        if found := R.cutoff_from(shuffles, area, R.PAIR_TAIL):
            return found
    raise ValueError(f"too few noise pairs in {MOST_SHUFFLES} shuffles")


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("output", type=Path)
    parser.add_argument("--field", choices=S.FIELDS, default="e1")
    args = parser.parse_args()
    leads = args.output/"leads.json"
    if leads.exists():
        raise FileExistsError(leads)
    rows = S.tiles(args.field)
    names = [r["tile"] for r in rows]
    seconds, tic = {}, time.monotonic()

    def lap(step):
        nonlocal tic
        seconds[step], tic = round(time.monotonic()-tic, 1), time.monotonic()
        print(step, seconds[step], "s", flush=True)

    for year in S.YEARS:
        if not (args.output/f"peaks_clean_{year}").exists():
            S.search(args.field, year, "clean", args.output, names)
        lap(f"search {year}")
    clean = T.load(args.output, "clean", names)
    area = sum(z["covered"] for z in clean[0].values())*S.night.BOX_AREA_DEG2
    centre, _ = sky_grid.layout([(r["ra"], r["dec"]) for r in rows])
    match = T.matcher(args.output, "clean", centre)
    normals = np.random.default_rng(SEED).standard_normal((T.TRIALS, 6))
    pair, shuffles = pair_cutoff(match, clean, normals, area)
    peak, _ = R.cutoff_from([[p["score"] for z in clean[0].values() for p in z["shuffled"]]], area, R.PEAK_TAIL)
    lap("cutoffs")
    real = [(s, t, p) for s, tiles in enumerate(clean) for t, z in tiles.items() for p in z["peaks"]]
    pairs = [T.brief(o, tile=t, path=o["path"].round(2).tolist())
             for o, (_, t, _) in zip(T.follow([(match, s, p) for s, _, p in real], normals, paths=True), real)
             if o["steady"] and o["total"] >= pair]
    strong = [dict(tile=t, score=p["score"], path=p["path"]) for t, z in clean[0].items() for p in z["peaks"] if p["score"] >= peak]
    lap("matching")
    leads.write_text(json.dumps(dict(field=args.field, area_deg2=area, pair_cutoff=pair, shuffles=shuffles, peak_cutoff=peak,
                                     pairs=pairs, strong_2016=strong, seconds=seconds)))
    print(f"cutoffs: pairs {pair:.2f} from {shuffles} shuffles, 2016 peaks {peak:.2f}")
    print(f"unverified leads: {len(pairs)} pairs and {len(strong)} strong 2016 peaks; noise alone gives about {2*R.TARGET*area:.1f}")


if __name__ == "__main__":
    main()
