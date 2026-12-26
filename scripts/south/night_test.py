"""One-shot test of the linking rule on fresh patches; its limits must be in docs/south-dwarf-plan.md first.

    .venv/bin/python -B -m scripts.south.night_test joined

Links simulated bodies planted in each patch's real detections, and scrambled copies of the patch. Links made only of
real detections in the unscrambled sky are neither counted nor written: they belong to the single search of the west.
"""
from __future__ import annotations

import argparse
import json
import time
from concurrent.futures import ThreadPoolExecutor

import numpy as np
import pandas as pd
from scipy.stats import chi2

from scripts.south import coverage as V
from scripts.south import detections as D
from scripts.south import search as L
from scripts.south import simulation as M
from scripts.south.catalogue import GROUPS, OUT, Patch
from scripts.south.visibility import Watch

SKIES = 60                  # scrambled copies of each patch
STREAM = 3                  # random stream of the bodies and scrambles, a new one for each test
LINKED, REACH, MIXED, CHANCE, SECONDS = 0.90, 0.60, 0.02, 1.0, 60.0     # limits set in the plan


def enough_nights(nights: np.ndarray) -> bool:
    """As many nights as a link needs, three of them spanning SHORTEST to WINDOW days."""
    near = [nights[(nights >= n) & (nights <= n + L.WINDOW)] for n in nights]
    return len(nights) >= L.FEWEST and any(len(u) >= 3 and u[-1] - u[0] >= L.SHORTEST for u in near)


def linked(sky: L.Sky) -> list[dict]:
    return L.distinct(sky, L.links_of(sky)[1])


def planted(patch: Patch) -> tuple[pd.DataFrame, dict]:
    """Each simulated body with whether it has enough nights and was linked, and how many links mix sources."""
    rows, bodies = M.simulate(patch, STREAM)
    nights = D.load(patch, rows, real=False).groupby("body").night.unique()
    links = [x for x in linked(L.Sky(D.load(patch, rows), patch, Watch(patch, beyond=True))) if x["bodies"] != [-1]]
    pure = {x["bodies"][0] for x in links if len(x["bodies"]) == 1}
    bodies["enough"] = [b in nights.index and enough_nights(np.sort(nights[b])) for b in bodies.body]
    bodies["linked"] = bodies.body.isin(pure)
    return bodies.assign(patch=patch.name), dict(links=len(links), mixed=sum(len(x["bodies"]) > 1 for x in links))


def scrambled(patch: Patch) -> list[list[int]]:
    """Nights of each chance link in every scrambled sky."""
    sky = L.Sky(D.load(patch), patch, Watch(patch))
    rng = np.random.default_rng([D.SEED, 100 + STREAM, int(patch.ra * 100)])
    skies = [sky.slid(rng) for _ in range(SKIES)]
    out = []
    with ThreadPoolExecutor(2) as pool:     # one sky's starts on the CPU while the GPU follows the other's
        for links in pool.map(linked, skies):
            out.append([x["nights"] for x in links])
            if len(out) % 20 == 0:
                print(f"{patch.name}: {len(out)} scrambled skies done", flush=True)
    return out


def verdict(bodies: pd.DataFrame, mixing: list[dict], skies: dict, area: float, seconds: float) -> dict:
    """`area`: deg2 of one scrambled sky. `seconds`: time to link one."""
    share = bodies[bodies.enough].groupby("distance").linked.agg(["mean", "size"])
    reach = bodies.groupby("distance").linked.mean()
    mixed = sum(m["mixed"] for m in mixing) / max(1, sum(m["links"] for m in mixing))
    chance, copies = sum(len(s) for x in skies.values() for s in x), SKIES * len(skies)
    scale = V.searched_area() / area / copies
    most = float(chi2.ppf(.95, 2 * chance + 2) / 2 * scale)
    return dict(linked_of_enough={int(d): [round(float(m), 3), int(n)] for d, m, n in share.itertuples()},
                linked_of_all={int(d): round(float(m), 3) for d, m in reach.items()},
                mixed=round(mixed, 4), chance_links={k: sum(map(len, v)) for k, v in skies.items()}, scrambled_skies=copies,
                chance_per_search=round(chance * scale, 2), chance_per_search_95=round(most, 2), seconds_per_sky=round(seconds, 1),
                passes=dict(linked=bool((share["mean"] >= LINKED).all()), reach=bool((reach >= REACH).all()), mixed=mixed <= MIXED, chance=most < CHANCE, runtime=seconds <= SECONDS))


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("group", choices=tuple(GROUPS))
    group = ap.parse_args().group
    bodies, mixing, skies, seconds = [], [], {}, 0.0
    for patch in GROUPS[group]:
        b, m = planted(patch)
        bodies.append(b), mixing.append(dict(m, patch=patch.name))
        start = time.monotonic()
        skies[patch.name] = scrambled(patch)
        seconds += (time.monotonic() - start) / SKIES / len(GROUPS[group])
        print(patch.name, m, "chance links", sum(map(len, skies[patch.name])), b[b.enough].groupby("distance").linked.mean().round(3).to_dict(), flush=True)
    bodies = pd.concat(bodies)
    result = verdict(bodies, mixing, skies, float(np.mean([p.size ** 2 for p in GROUPS[group]])), seconds)
    bodies.to_parquet(OUT / f"night_test_{group}.parquet")
    (OUT / f"night_test_{group}.json").write_text(json.dumps(dict(result, mixing=mixing, skies=skies), indent=1))
    print(json.dumps(result, indent=1))


if __name__ == "__main__":
    main()
