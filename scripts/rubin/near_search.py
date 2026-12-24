"""Search the Rubin alerts at 25-130 AU where only the far search has looked (exploratory, plans/near_1.md).

    .venv/bin/python -B -m scripts.rubin.near_search pos      # real alerts
    .venv/bin/python -B -m scripts.rubin.near_search fakes    # injected objects, then the patches they are in
    .venv/bin/python -B -m scripts.rubin.near_search slid     # real alerts with every night slid sideways
    .venv/bin/python -B -m scripts.rubin.near_search report

Add --part K N to run every Nth patch from the Kth in its own process, then run the step once without it.
Finished patches are kept, so a stopped step continues where it left off.
"""
from __future__ import annotations

import argparse
import json
import time
from unittest.mock import patch as replaced

import numpy as np

from scripts.rubin import inner_search as I
from scripts.rubin import survey_link as S
from scripts.rubin import survey_merge as M
from scripts.rubin.night_merge import merge
from scripts.rubin.rubin_link_snr import FLOOR, set_sigma

SEARCHED = S.OUT / "merge_win_gpu_dev"      # its patch*_known.json files are the 72 patches already searched
OUT = S.OUT / "near_dev"
NEAR, FAR = 25.0, 130.0                     # AU, fitted distance of a kept link
NIGHTS = 4
FAKE_DISTANCES = (40.0, 60.0, 100.0)
FAKES = 600                                 # per distance
STREAM = 30                                 # seed stream, unused by the earlier searches
SLIDES = 10


def make_fakes() -> dict:
    path = OUT / "fakes.json"
    if not path.is_file():
        with replaced.multiple(S, DISTANCES=FAKE_DISTANCES, load_input=I.all_cells):
            rows, truth = S.make_fakes(STREAM, FAKES)
        path.write_text(json.dumps(dict(rows=rows, truth=truth)))
    return json.loads(path.read_text())


def unsearched(patches: list[dict]) -> list[dict]:
    return [p for p in patches if not (SEARCHED / f"patch{p['index']:05d}_known.json").is_file()]


def link(nights: list) -> list:
    return M.search(nights, "metal", NIGHTS, True, "fixed", "all")


def describe(f, col: dict, row: dict, members: dict) -> dict:
    k = [row[i] for i in f.ids]
    everyone = [row[j] for i in f.ids for j in members.get(int(i), [int(i)])]
    return dict(ids=[str(i) for i in f.ids], nights=len(f.ids), distance_au=round(float(f.distance), 1), chi=round(float(f.chi), 2),
                brightness_p=float(S.brightness_p(col["psfFlux"][k], col["psfFluxErr"][k], col["band"][k])),
                bands="".join(col["band"][k]), snr=[round(float(s), 1) for s in col["snr"][k]],
                reliability=[round(float(r), 2) for r in col["reliability"][k]],
                members=len(everyone), fakes=sorted({int(x) for x in col["fake"][everyone]}))


def kept(x: dict) -> bool:
    return bool(NEAR <= x["distance_au"] < FAR and x["brightness_p"] >= S.P_MIN)


def run_patch(col: dict, patch: dict, step: str) -> dict:
    index = S.patch_rows(col, patch["ra"], patch["dec"])
    c = {k: v[index] for k, v in col.items()}
    result = dict(patch, patch=patch["index"], detections=len(index))
    if len(index) < 10:
        return result
    set_sigma(c["diaSourceId"], np.full(len(index), FLOOR))
    nights, _ = S.build_nights(c["ra"], c["dec"], c["midpointMjdTai"], c["day"], c["diaSourceId"], patch["ra"], patch["dec"])
    nights, members = merge(nights, near=True)
    row = {int(s): k for k, s in enumerate(c["diaSourceId"])}

    def links(sky):
        return [describe(f, c, row, members) for f in link(sky)]

    if step != "slid":
        return dict(result, min4=dict(links=links(nights)))
    rng = np.random.default_rng(np.random.SeedSequence([S.SEED, STREAM, patch["index"]]))
    return dict(result, skies=[[x["nights"] for x in links(I.slid(nights, rng)) if kept(x)] for _ in range(SLIDES)])


def run(step: str, part: int, parts: int, only: list[int] | None) -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    fakes = make_fakes()["rows"] if step == "fakes" else None
    col = I.candidates(negative=False, fakes=fakes)
    injected = col["fake"] >= 0
    patches = unsearched(I.patches_with({k: col[k][injected] for k in ("ra", "dec")} if fakes else col))
    patches = [p for p in patches if not only or p["index"] in only][part::parts]
    print(f"{step}: {len(patches)} patches", flush=True)
    start = time.monotonic()
    for p in patches:
        path = OUT / f"patch{p['index']:05d}_{step}.json"
        if not path.is_file():
            began = time.monotonic()
            result = run_patch(col, p, step)
            result["seconds"] = round(time.monotonic() - began, 1)
            path.write_text(json.dumps(result))
            if result["seconds"] > 30:
                print(f"patch {p['index']}: {result['detections']} detections, {result['seconds']} s", flush=True)
    print(f"done in {time.monotonic() - start:.0f} s", flush=True)
    if not only and parts == 1:
        (OUT / f"{step}_done.json").write_text(json.dumps([p["index"] for p in patches]))


def results(step: str) -> list[dict]:
    return [json.loads((OUT / f"patch{i:05d}_{step}.json").read_text()) for i in json.loads((OUT / f"{step}_done.json").read_text())]


def recovery(truth: list[dict], patches: list[dict]) -> dict:
    """Fakes with four nights in one window, counted only where they fall in a searched patch."""
    links = I.links_of(patches, NIGHTS)
    clean = {x["fakes"][0]: x for x in links if len(x["fakes"]) == 1 and x["fakes"] != [-1]}
    mixed = sum(len(x["fakes"]) > 1 for x in links)
    rows = {k: np.asarray(v) for k, v in make_fakes()["rows"].items() if k in ("ra", "dec", "fake")}
    count = np.bincount(rows["fake"])
    inside = [np.bincount(rows["fake"][S.patch_rows(rows, p["ra"], p["dec"])], minlength=len(count)) for p in patches]
    whole = {int(o) for n in inside for o in np.flatnonzero((n == count) & (n > 0))}
    out = dict(mixed=mixed, clean=len(clean))
    for d in FAKE_DISTANCES:
        eligible = [o["obj"] for o in truth if o["distance"] == d and o["best_window"] >= NIGHTS and o["obj"] in whole]
        got = [clean[o] for o in eligible if o in clean]
        out[str(int(d))] = dict(eligible=len(eligible), recovered=len(got), kept=sum(map(kept, got)))
    return out


def report() -> dict:
    real = I.links_of(results("pos"), NIGHTS)
    slid = [p for p in results("slid") if "skies" in p]
    skies = [[n for p in slid for n in p["skies"][k]] for k in range(SLIDES)]
    chosen = [x for x in real if kept(x)]
    rep = dict(patches=len(results("pos")), real=len(real), kept=len(chosen), kept_five=sum(x["nights"] >= 5 for x in chosen),
               slid=[len(s) for s in skies], slid_five=[sum(n >= 5 for n in s) for s in skies],
               fakes=recovery(make_fakes()["truth"], results("fakes")))
    (OUT / "links.json").write_text(json.dumps(chosen, indent=1))
    (OUT / "report.json").write_text(json.dumps(rep, indent=1))
    return rep


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("step", choices=("pos", "fakes", "slid", "report"))
    ap.add_argument("--patch", type=int, nargs="+", help="only these patches, as a trial")
    ap.add_argument("--part", type=int, nargs=2, default=(0, 1), metavar=("K", "N"))
    a = ap.parse_args()
    if a.step == "report":
        print(json.dumps(report(), indent=1))
    else:
        run(a.step, *a.part, a.patch)


if __name__ == "__main__":
    main()
