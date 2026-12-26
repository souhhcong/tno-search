"""Join the pilot's sightings with the MPC's unlinked groups of other nights in the same field (plans/deep23_joined_1.md).

    .venv/bin/python -B -m scripts.hsc.joined_search        # ten slid skies, then the real one -> joined.json
"""
from __future__ import annotations

import json
from collections import Counter

import numpy as np

from scripts.common.rubin_orbit import basis
from scripts.hsc import deep_search as D, unlinked_search as U
from scripts.rubin.season_gpu import Rule

RULE = Rule(sigma=0.12, floor=20.0)
FROM, TO = 58727, 58880     # MJD, 1 September 2019 to 31 January 2020
WIDE = 2.6                  # deg from the field's centre
SLIDES = 10


def groups_near(nights: list[int], frame: np.ndarray) -> tuple[dict, np.ndarray]:
    """Unlinked groups of the season as sightings, without the pilot's nights, and their names."""
    g = U.load()
    t = g["all"][:, 3]
    k = np.flatnonzero((t > FROM) & (t < TO) & ~np.isin(t.astype(int), nights) & (g["all"][:, :3] @ frame[2] > np.cos(np.radians(WIDE))))
    s = U.sightings(g, k, frame)
    return {key: s[key] for key in ("mean", "halves", "rate", "night", "flux", "err", "band", "fake", "count", "full")}, g["names"][k]


def join(pilot: dict, other: dict, t0: float) -> list[dict]:
    """Links that hold a group of `other` and a full night of the pilot."""
    s = {k: np.concatenate([other[k], pilot[k]]) for k in other}
    source = np.r_[np.arange(len(other["night"])), np.full(len(pilot["night"]), -1)]
    order = np.argsort(s["night"], kind="stable")
    out = []
    for x in D.link(s, t0, RULE, U.LONGEST, tile=10.0, margin=36000.0):
        rows = order[x["rows"]]
        x["groups"] = [int(source[r]) for r in rows if source[r] >= 0]
        if x["groups"] and any(source[r] < 0 and s["full"][r] for r in rows) and (x["full"] > 2 or x["nights"] > 3):
            out.append(x)
    return out


def kinds(links: list[dict]) -> dict:
    return dict(sorted(Counter(f"{x['full']}+{x['nights'] - x['full']}" for x in links).items()))


def main() -> None:
    frame = basis(*D.CENTRE)
    pilot, t0, info = D.prepare(False)
    other, names = groups_near(info["nights"], frame)
    t0 = min(t0, float(other["mean"][:, 2].min()))
    print(len(names), "groups on", len(np.unique(other["night"])), "other nights", flush=True)
    rng, chance = np.random.default_rng(U.SEED), []
    for _ in range(SLIDES):
        nights, at = np.unique(other["night"], return_inverse=True)
        way, size = rng.uniform(0, 2 * np.pi, len(nights)), rng.uniform(*U.SLIDE, len(nights))
        shift = np.c_[size * np.cos(way), size * np.sin(way)][at]
        mean, halves = other["mean"].copy(), other["halves"].copy()
        mean[:, :2] += shift
        halves[:, :, :2] += shift[:, None]
        chance.append(kinds(join(pilot, dict(other, mean=mean, halves=halves), t0)))
        print("slid", chance[-1], flush=True)
    links = join(pilot, other, t0)
    for x in links:
        x["names"] = [str(names[g]) for g in x["groups"]]
    (D.OUT / "joined.json").write_text(json.dumps(dict(chance=chance, links=links)))
    print("real", kinds(links))
    for x in links:
        print(f"  {x['full']}+{x['nights'] - x['full']} {x['band']} {x['distance_au']} AU p {x['p']} mag {x['mag']} {x['names']}")


if __name__ == "__main__":
    main()
