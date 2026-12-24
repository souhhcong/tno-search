"""Search the historical Rubin alerts for objects at 130-180 AU (exploratory, plans/inner_1.md).

    .venv/bin/python -B -m scripts.rubin.inner_search fakes     # injected objects, then the patches they are in
    .venv/bin/python -B -m scripts.rubin.inner_search neg       # sign-flipped alerts, a population without movers
    .venv/bin/python -B -m scripts.rubin.inner_search pos       # real alerts and 20 night shuffles
    .venv/bin/python -B -m scripts.rubin.inner_search slid      # real alerts with every night slid sideways
    .venv/bin/python -B -m scripts.rubin.inner_search report

Judge chance links by the slid nights. Shuffling deals crowded nights out to other dates, but in deep fields crowded
nights come in runs, so shuffles undercount: 2 late-fourth links in COSMOS against 34 slid and 25 real.

The survey_3 linker covers 180-2000 AU and its files are locked by hash, so it is used as it is, on rescaled nights.
Multiplying lengths by SCALE and times by SCALE^1.5 keeps Kepler's third law, so a bound orbit stays bound and an
object at INNER looks exactly like one at 180 AU. Angles, and so position errors, do not change.

Finished patches are kept, so a stopped step continues where it left off.
"""
from __future__ import annotations

import argparse
import json
import math
import time
from unittest.mock import patch as replaced

import numpy as np

from scripts.rubin import survey_link as S
from scripts.rubin.brightness import colour_p
from scripts.rubin.fink_fields import shuffled
from scripts.rubin.night_merge import merge
from scripts.rubin.rubin_link import Night
from scripts.rubin.survey_merge import windows_all

INNER = 130.0                   # AU, near edge of the search
SCALE = 180.0 / INNER           # 180 AU is the linker's own near edge
TIME = SCALE ** 1.5
OUTER = 200.0                   # AU, links fitted beyond this belong to the earlier 180-2000 AU search
FAKE_DISTANCES = (130.0, 150.0, 180.0)
FAKES = 600                     # per distance
STREAM = 20                     # seed stream, unused by the earlier searches (0-3, 10, 11)
SHUFFLES = 20
SLIDES = 10
SLIDE = (60.0, 300.0)           # arcsec, far beyond the linker's tolerance and small beside a patch
SIGMA = 0.14                    # arcsec
OUT = S.OUT / "inner_dev"


def scaled(nights: list) -> list:
    return [Night(n.xy, n.t * TIME, n.earth * SCALE, n.ids) for n in nights]


def search(nights: list, min_nights: int) -> list:
    """Links of scaled nights, each detection used once: longest first, then lowest chi-square."""
    from scripts.rubin.rubin_link_snr import link

    found = {}
    for early, late in windows_all(nights, span=20 * TIME, late_span=150 * TIME):
        if len(early) >= min_nights:
            for _, best in link(early, late, device="metal", min_nights=min_nights, anchored=True):
                found.setdefault(tuple(sorted(best.ids)), best)
    return unique(found.values(), ids=lambda f: f.ids, rank=lambda f: (-len(f.ids), f.chi))


def unique(links, ids, rank) -> list:
    out, used = [], set()
    for x in sorted(links, key=rank):
        if not used.intersection(ids(x)):
            used.update(ids(x))
            out.append(x)
    return out


def describe(f, col: dict, row: dict, members: dict) -> dict:
    k = [row[i] for i in f.ids]
    everyone = [row[j] for i in f.ids for j in members.get(int(i), [int(i)])]
    return dict(ids=[str(i) for i in f.ids], nights=len(f.ids), distance_au=round(f.distance / SCALE, 1),
                distance_sigma=round(math.sqrt(f.cov[4, 4]) / f.state[4] * f.distance / SCALE, 1), chi=round(f.chi, 2),
                brightness_p=colour_p(col["psfFlux"][k], col["psfFluxErr"][k], col["band"][k], math.inf),
                bands="".join(col["band"][k]), snr=[round(float(s), 1) for s in col["snr"][k]],
                reliability=[round(float(r), 2) for r in col["reliability"][k]],
                members=len(everyone), fakes=sorted({int(x) for x in col["fake"][everyone]}))


def slid(nights: list, rng: np.random.Generator) -> list:
    """Every night moved by its own random offset: no mover survives, but dates and crowding do."""
    out = []
    for n in nights:
        angle, size = rng.uniform(0, 2 * np.pi), rng.uniform(*SLIDE)
        out.append(Night(n.xy + size * np.array([np.cos(angle), np.sin(angle)]), n.t, n.earth, n.ids))
    return out


CONTROLS = {"pos": (shuffled, SHUFFLES), "slid": (slid, SLIDES)}


def run_patch(col: dict, patch: dict, step: str) -> dict:
    from scripts.rubin.rubin_link_snr import set_sigma

    index = S.patch_rows(col, patch["ra"], patch["dec"])
    c = {k: v[index] for k, v in col.items()}
    result = dict(patch, detections=len(index))
    if len(index) < 10:
        return result
    set_sigma(c["diaSourceId"], np.full(len(index), SIGMA))
    nights, _ = S.build_nights(c["ra"], c["dec"], c["midpointMjdTai"], c["day"], c["diaSourceId"], patch["ra"], patch["dec"])
    nights, members = merge(nights)
    nights = scaled(nights)
    row = {int(s): k for k, s in enumerate(c["diaSourceId"])}
    scramble, draws = CONTROLS.get(step, (None, 0))
    for m in (3, 4):
        def kept_nights(sky):
            return [x["nights"] for x in (describe(f, c, row, members) for f in search(sky, m)) if kept_inner(x)]

        links = [] if step == "slid" else [describe(f, c, row, members) for f in search(nights, m)]
        rng = np.random.default_rng(np.random.SeedSequence([S.SEED, STREAM, 99, patch["index"], m]))
        controls = [kept_nights(scramble(nights, rng)) for _ in range(draws)]
        result[f"min{m}"] = dict(links=links, controls=[len(x) for x in controls],
                                 controls_late=[sum(n > m for n in x) for x in controls])
    return result


def kept_inner(link: dict) -> bool:
    return bool(link["distance_au"] < OUTER and link["brightness_p"] >= S.P_MIN)


# ---------------------------------------------------------------- input: all historical sky

def candidates(*, negative: bool, fakes: dict | None = None) -> dict:
    parts = [S.candidates(split, negative=negative) for split in range(len(S.SPLITS))]
    parts += [{k: np.asarray(fakes[k], dtype=v.dtype) for k, v in parts[0].items()}] if fakes else []
    return {k: np.concatenate([p[k] for p in parts]) for k in parts[0]}


def all_cells(_split: int):
    import pyarrow.parquet as pq

    return pq.read_table(S.OUT / "input.parquet", columns=["cell"])


def make_fakes() -> dict:
    """survey_link's injections at FAKE_DISTANCES over all cells. Its file is locked, so its two inputs are swapped."""
    path = OUT / "fakes.json"
    if not path.is_file():
        with replaced.multiple(S, DISTANCES=FAKE_DISTANCES, load_input=all_cells):
            rows, truth = S.make_fakes(STREAM, FAKES)
        path.write_text(json.dumps(dict(rows=rows, truth=truth)))
    return json.loads(path.read_text())


def patches_with(col: dict) -> list[dict]:
    out = []
    for i, (ra, dec) in enumerate(S.patch_centres()):
        if len(S.patch_rows(col, ra, dec)):
            out.append(dict(index=i, ra=ra, dec=dec))
    return out


def run(step: str, only: list[int] | None = None, part: int = 0, parts: int = 1) -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    fakes = make_fakes()["rows"] if step == "fakes" else None
    col = candidates(negative=step == "neg", fakes=fakes)
    injected = col["fake"] >= 0
    patches = patches_with({k: col[k][injected] for k in ("ra", "dec")} if fakes else col)
    if only:
        patches = [p for p in patches if p["index"] in only]
    patches = patches[part::parts]
    print(f"{step}: {len(col['ra'])} detections, {len(patches)} patches", flush=True)
    start = time.monotonic()
    for done, p in enumerate(patches, 1):
        path = OUT / f"patch{p['index']:05d}_{step}.json"
        if not path.is_file():
            began = time.monotonic()
            result = run_patch(col, p, step)
            result["seconds"] = round(time.monotonic() - began, 1)
            path.write_text(json.dumps(result))
            if result["seconds"] > 30:
                print(f"patch {p['index']}: {result['detections']} detections, {result['seconds']} s", flush=True)
        if done % 50 == 0 or done == len(patches):
            print(f"{done}/{len(patches)} patches, {time.monotonic() - start:.0f} s", flush=True)
    if not only and parts == 1:
        (OUT / f"{step}_done.json").write_text(json.dumps([p["index"] for p in patches]))


# ---------------------------------------------------------------- report

def results(step: str) -> list[dict]:
    done = json.loads((OUT / f"{step}_done.json").read_text())
    return [json.loads((OUT / f"patch{i:05d}_{step}.json").read_text()) for i in done]


def links_of(patches: list[dict], m: int) -> list[dict]:
    """Links of all patches, with those found twice in overlaps removed."""
    links = [dict(x, patch=p["index"]) for p in patches for x in p.get(f"min{m}", {}).get("links", [])]
    return unique(links, ids=lambda x: x["ids"], rank=lambda x: (-x["nights"], x["chi"]))


def recovery(truth: list[dict], links: list[dict], m: int) -> dict:
    clean = {}
    for x in links:
        if len(x["fakes"]) == 1 and x["fakes"] != [-1]:
            clean.setdefault(x["fakes"][0], x)
    mixed = sum(len(x["fakes"]) > 1 for x in links)
    rep = dict(clean=len(clean), mixed=mixed)
    for d in FAKE_DISTANCES:
        eligible = [o["obj"] for o in truth if o["distance"] == d and o["best_window"] >= m]
        got = [clean[o] for o in eligible if o in clean]
        fitted = np.array([x["distance_au"] for x in got])
        rep[str(int(d))] = dict(eligible=len(eligible), recovered=len(got),
                                fraction=round(len(got) / max(1, len(eligible)), 3),
                                kept_by_brightness=sum(x["brightness_p"] >= S.P_MIN for x in got),
                                fitted_under_outer=int((fitted < OUTER).sum()),
                                fitted_16_50_84=np.percentile(fitted, [16, 50, 84]).round(1).tolist() if got else None)
    return rep


def chance(patches: list[dict], m: int, area: float) -> dict:
    """Kept inner links per scrambled sky. Overlaps are counted twice: compare with real_kept_by_patch."""
    skies = np.sum([p[f"min{m}"]["controls"] for p in patches if f"min{m}" in p], axis=0)
    return dict(skies=skies.tolist(), mean=float(skies.mean()), per_1000_deg2=round(float(skies.mean()) / area * 1000, 3))


def report() -> dict:
    area = sum(S.searched_area(split) for split in range(len(S.SPLITS)))
    truth = make_fakes()["truth"]
    steps = {step: results(step) for step in ("fakes", "neg", "pos", "slid")}
    rep = dict(area_deg2=round(area, 1), inner_au=INNER, outer_au=OUTER)
    for m in (4, 3):
        real = links_of(steps["pos"], m)
        rep[f"min{m}"] = dict(
            fakes=recovery(truth, links_of(steps["fakes"], m), m),
            real_all_distances=len(real), real_inner=sum(x["distance_au"] < OUTER for x in real),
            real_kept=sum(map(kept_inner, real)),
            negative_kept=sum(map(kept_inner, links_of(steps["neg"], m))),
            real_kept_by_patch=sum(kept_inner(x) for p in steps["pos"] for x in p.get(f"min{m}", {}).get("links", [])),
            shuffles=chance(steps["pos"], m, area), slid=chance(steps["slid"], m, area))
        (OUT / f"links_min{m}.json").write_text(json.dumps([x for x in real if x["distance_au"] < OUTER], indent=1))
    (OUT / "report.json").write_text(json.dumps(rep, indent=1))
    return rep


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("step", choices=("fakes", "neg", "pos", "slid", "report"))
    ap.add_argument("--patch", type=int, nargs="+", help="only these patches, as a trial")
    ap.add_argument("--part", type=int, nargs=2, default=(0, 1), metavar=("K", "N"),
                    help="only every Nth patch from the Kth, to run N processes at once; then run the step once without it")
    a = ap.parse_args()
    if a.step == "report":
        print(json.dumps(report(), indent=1))
    else:
        run(a.step, a.patch, *a.part)


if __name__ == "__main__":
    main()
