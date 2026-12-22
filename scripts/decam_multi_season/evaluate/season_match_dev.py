"""Quick look at a change to season matching: 12 tiles of E1 and C1, compared with an earlier run on the same fakes.

    season_match_dev.py NAME [--against live] [--search] [--shuffles 20]

Edit the code, run it under a new NAME, and read what was gained and lost. Without --search only the matching runs, on the
peaks of the full searches. With --search both years are searched again on these tiles first, so compare with another run
that used --search. The maps on which pairs are scored are always the saved ones.

The cutoff of each field comes from its noise pairs above TAIL, fitted down to RATE. That ranks versions; it does not
measure false alarms, for which there is too little sky here. A version worth keeping goes to a frozen full-field test.
"""
import argparse
import json
from pathlib import Path
import time

import numpy as np

import season_match_maps as S
import season_match_test as T
import sky_grid
from metrics import paired
from search_near import tail_cutoff
from season_match_report import best_pairs

OUT = Path("work/season-match/dev")
MAPS = {"e1": Path("work/season-match/e1"), "c1": Path("work/season-match/c1")}
TILES = "t-03+01", "t-01+01", "t+01+01", "t+03+01", "t-02+00", "t+02+00"  # well covered in both fields, in two rows to share strips
TAIL, RATE, SEED = 7.5, .05, 71000


def search(field, folder):
    for year in S.YEARS:
        for kind in ("clean", "fake"):
            S.search(field, year, kind, folder, TILES, peaks_only=True)
    return folder


def run(field, peaks, shuffles):
    """Noise pairs and fakes of the tiles of one field. peaks: folder of the two searches."""
    rows = S.tiles(field)
    centre, _ = sky_grid.layout([(r["ra"], r["dec"]) for r in rows])
    normals = np.random.default_rng(SEED).standard_normal((T.TRIALS, 6))
    clean = T.load(peaks, "clean", TILES)
    tic = time.monotonic()
    followed, noise = T.noise_pairs(T.matcher(MAPS[field], "clean", centre), clean, shuffles, normals, SEED)
    seconds = time.monotonic()-tic
    fakes = T.fake_pairs(field, T.matcher(MAPS[field], "fake", centre), TILES, T.load(peaks, "fake", TILES), rows, normals)
    return dict(area=shuffles*S.night.BOX_AREA_DEG2*sum(z["covered"] for z in clean[0].values()), followed=followed,
                noise=[p["total"] for p in noise], fakes=fakes, matching=seconds/shuffles/len(TILES))


def score(field, r):
    """Cutoff, noise pairs above 8 per square degree, and which fakes are found by a pair or by 2016 alone."""
    cutoff = tail_cutoff(r["noise"], r["area"], RATE, TAIL)
    return dict(cutoff=cutoff, noise=sum(t >= 8 for t in r["noise"])/r["area"], found=best_pairs(r["fakes"]) >= cutoff,
                alone=np.array([f["alone"][0] for f in r["fakes"]]) >= S.FIELDS[field].live, mag=np.array([f["mag"] for f in r["fakes"]]))


def compare(new, old=None):
    """Lines of a table for each field, and for both together."""
    scores = {f: (score(f, new[f]), score(f, old[f]) if old else None) for f in new}
    for f, (a, b) in scores.items():
        if b and not np.array_equal(a["mag"], b["mag"]):
            raise ValueError(f"{f}: the two runs used different fakes")
        yield (f"{f}: {a['found'].sum()} of {len(a['mag'])} fakes by pairs, {a['alone'].sum()} by 2016 alone; cutoff {a['cutoff']:.2f}; "
               f"{a['noise']:.0f} noise pairs above 8 per deg2; {new[f]['matching']:.2f} s of matching per tile")
        if b:
            yield (f"    before: {b['found'].sum()} by pairs, {b['alone'].sum()} by 2016 alone; cutoff {b['cutoff']:.2f}; "
                   f"{b['noise']:.0f} noise pairs; {old[f]['matching']:.2f} s")
    if old:
        one, two, mag = (np.concatenate([s[i][k] for s in scores.values()]) for i, k in ((1, "found"), (0, "found"), (0, "mag")))
        p = paired(one, two, mag)
        yield f"both fields: {p['base']} -> {p['new']} of {p['fakes']}, gained {p['gained']}, lost {p['lost']}, p better {p['p']:.3f}, p worse {p['p_worse']:.3f}"


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("name")
    parser.add_argument("--against", default="live")
    parser.add_argument("--search", action="store_true")
    parser.add_argument("--shuffles", type=int, default=20)
    args = parser.parse_args()
    folder = OUT/args.name
    folder.mkdir(parents=True)
    result = {}
    for field, maps in MAPS.items():
        tic = time.monotonic()
        peaks = search(field, folder/field) if args.search else maps
        searched = time.monotonic()-tic
        result[field] = run(field, peaks, args.shuffles)
        print(f"{field}: searching {searched:.0f} s, all {time.monotonic()-tic:.0f} s", flush=True)
    (folder/"result.json").write_text(json.dumps(result))
    before = OUT/args.against/"result.json"
    print(*compare(result, S.read(before) if before.exists() and args.against != args.name else None), sep="\n")


if __name__ == "__main__":
    main()
