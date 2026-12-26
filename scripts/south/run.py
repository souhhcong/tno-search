"""A search of one area, step by step (docs/south-dwarf-plan.md).

    .venv/bin/python -B -m scripts.south.run AREA clean      # detections ready for linking; AREA is west or milky_way
    .venv/bin/python -B -m scripts.south.run AREA bodies     # simulated bodies
    .venv/bin/python -B -m scripts.south.run AREA chance     # scrambled skies
    .venv/bin/python -B -m scripts.south.run AREA link       # links of the real sky into links.json; says only that it is done
    .venv/bin/python -B -m scripts.south.run AREA known      # were the known test bodies linked?

Everything lies in the area's folder of data/south_dwarf/. `known` asks JPL Horizons where public, numbered or named
bodies were.
"""
from __future__ import annotations

import argparse
import gc
import json
import subprocess
import time
import urllib.parse
from pathlib import Path

import numpy as np
import pandas as pd
import pyarrow as pa
from scipy.stats import chi2

from scripts.common import memory_guard
from scripts.south import area as A
from scripts.south import coverage as V
from scripts.south import detections as D
from scripts.south import night_test as N
from scripts.south import search as L
from scripts.south import simulation as M
from scripts.south.catalogue import OUT
from scripts.south.visibility import Watch

STREAM = 30                 # random stream of the bodies and scrambles
SKIES = dict(west=10, east=10, milky_way=10, milky_way_both=10, ra80=5, west_fields=10)     # scrambled copies of the whole area
FEWEST = dict(west=5, east=5, milky_way=6, milky_way_both=6, ra80=5, west_fields=5)      # nights of a lead
AREAS = dict(west=A.west_area, east=A.east_area, milky_way=A.plane_area, milky_way_both=lambda: A.plane_area("both"),
             ra80=lambda: A.sparse_area("ra80"), west_fields=lambda: A.sparse_area("west_fields"))
SAME = 2.0                  # arcsec, a known body's place and a detection
BLIND_LINKED = 0.8          # share of the blind bodies with enough nights that must be linked


def folder(area: A.Area) -> Path:
    return OUT / area.name


def cleaned(area: A.Area) -> pd.DataFrame:
    return pd.read_parquet(folder(area) / "clean.parquet")


def links_of(area: A.Area) -> list[dict]:
    return json.loads((folder(area) / "links.json").read_text())


def clean(name: str) -> None:
    area = AREAS[name]()
    d = D.load(area)
    d.to_parquet(folder(area) / "clean.parquet")
    print(f"{len(d)} detections on {d.night.nunique()} nights")


def bodies(name: str) -> None:
    """How many simulated bodies are in a link with nearly all of the nights a lead needs."""
    area, start, fewest = AREAS[name](), time.monotonic(), FEWEST[name]
    rows, drawn = M.simulate(area, STREAM)
    d = D.load(area, rows)
    del rows
    nights = d[d.body >= 0].groupby("body").night.unique()
    whose = d.body.values.copy()
    parts = A.skies(d, Watch(area), area.centres)
    del d
    D.listed.cache_clear()
    pa.default_memory_pool().release_unused()
    gc.collect()
    links = [x for x in A.links(parts, report=reporter(), local=area.local) if x["bodies"] != [-1]]
    del parts
    gc.collect()
    found = {b for x in links for b in x["bodies"] if b >= 0 and (whose[x["rows"]] == b).sum() >= 5}
    drawn["enough"] = [
        b in nights.index and L.linkable(np.sort(nights[b]), float(d_au), fewest)
        for b, d_au in zip(drawn.body, drawn.distance)
    ]
    drawn["linked"] = drawn.body.isin(found)
    drawn.to_parquet(folder(area) / "control.parquet")
    share = drawn.groupby("distance")[["enough", "linked"]].mean()
    share["linked_of_enough"] = drawn[drawn.enough].groupby("distance").linked.mean()
    result = dict(share=share.round(3).to_dict(), mixed=sum(len(x["bodies"]) > 1 for x in links), links=len(links))
    (folder(area) / "bodies.json").write_text(json.dumps(result))
    print(share.round(3).to_string(), f"\n{result['mixed']} of {len(links)} links mixed, {time.monotonic() - start:.0f} s")


def write_json(path: Path, value) -> None:
    temporary = path.with_suffix(".json.tmp")
    temporary.write_text(json.dumps(value))
    temporary.replace(path)


def reporter():
    start = time.monotonic()

    def report(stage, n):
        print(f"{time.monotonic() - start:.1f}s {stage} {n}", flush=True)

    return report


def chance(name: str, resume: bool = False, stop_after: int | None = None, reuse_fits: bool = False) -> None:
    """Checkpoint complete skies and the planes of the next sky independently."""
    goal = SKIES[name] if stop_after is None else stop_after
    if not 1 <= goal <= SKIES[name]:
        raise ValueError(f"stop_after must be between 1 and {SKIES[name]}")
    area, fewest = AREAS[name](), FEWEST[name]
    watch = Watch(area)
    D.listed.cache_clear()
    gc.collect()
    parts = A.skies(cleaned(area), watch, area.centres)
    pa.default_memory_pool().release_unused()
    checkpoint = folder(area) / "chance.partial.json"
    found = json.loads(checkpoint.read_text()) if resume else []
    planes = folder(area) / "chance.planes.json"
    if not resume:
        planes.unlink(missing_ok=True)
        write_json(checkpoint, found)
    report = reporter()
    densities = {} if goal - len(found) >= 3 else None
    for k in range(len(found), goal):
        seed = [D.SEED, STREAM, k]
        completed = []
        if planes.exists():
            saved = json.loads(planes.read_text())
            if saved["seed"] == seed:
                completed = saved["completed"]
            elif saved["seed"] != [D.SEED, STREAM, k - 1]:
                raise ValueError("plane checkpoint has a different scramble seed")

        def save(current):
            completed.append(current)
            write_json(planes, dict(seed=seed, completed=completed))

        fit_dir = folder(area) / "fits" / f"chance-{k}" if reuse_fits else None
        result = A.links(parts, seed, report=report, completed=completed, save=save, densities=densities, fit_dir=fit_dir, local=area.local)
        found.append([x["nights"] for x in result])
        write_json(checkpoint, found)
        planes.unlink(missing_ok=True)
        print(f"scrambled sky {k + 1}: {found[-1]}", flush=True)
    if len(found) < SKIES[name]:
        return
    count = sum(n >= fewest for x in found for n in x)
    result = dict(chance=found, per_search=count / len(found), per_search_95=round(float(chi2.ppf(.95, 2 * count + 2) / 2 / len(found)), 2))
    write_json(folder(area) / "chance.json", result)
    planes.unlink(missing_ok=True)
    checkpoint.unlink(missing_ok=True)
    print({k: result[k] for k in ("per_search", "per_search_95")}, flush=True)


def link(name: str, reuse_fits: bool = False) -> None:
    area = AREAS[name]()
    watch = Watch(area)
    D.listed.cache_clear()
    gc.collect()
    fit_dir = folder(area) / "fits" / "link" if reuse_fits else None
    parts = A.skies(cleaned(area), watch, area.centres)
    pa.default_memory_pool().release_unused()
    found = A.links(parts, report=reporter(), fit_dir=fit_dir, local=area.local)
    write_json(folder(area) / "links.json", [{k: v for k, v in x.items() if k != "bodies"} for x in found])
    print("done")


def horizons(name: str, tdb: np.ndarray) -> np.ndarray:
    """RA, Dec (deg) and V of a known body seen from Cerro Tololo."""
    out, command = [], f"{name[1:name.index(')')]};" if name.startswith("(") else f"DES={name};"
    for lo in range(0, len(tdb), 40):
        q = dict(format="text", COMMAND=f"'{command}'", OBJ_DATA="'NO'", EPHEM_TYPE="'OBSERVER'", CENTER="'W84'", TIME_TYPE="'TT'", TLIST_TYPE="'JD'",
                 TLIST=" ".join(f"'{t + 2400000.5:.6f}'" for t in tdb[lo:lo + 40]), QUANTITIES="'1,9'", ANG_FORMAT="'DEG'", CSV_FORMAT="'YES'", EXTRA_PREC="'YES'")
        text = subprocess.run(["curl", "-sf", "-m", "120", "https://ssd.jpl.nasa.gov/api/horizons.api?" + urllib.parse.urlencode(q)],
                              capture_output=True, check=True, text=True).stdout
        if "$$SOE" not in text:
            raise RuntimeError(f"{name}: {text[-300:]}")
        for line in text.split("$$SOE")[1].split("$$EOE")[0].strip().splitlines():
            p = [x.strip() for x in line.split(",")]
            out.append([float(p[3]), float(p[4]), float(p[5]) if p[5] not in ("", "n.a.") else np.nan])
        time.sleep(1)
    return np.array(out)


def detected(name: str, d: pd.DataFrame, area: A.Area) -> np.ndarray:
    """Rows of the cleaned detections that are the known body."""
    e = V.exposures(area)
    day = np.arange(e.tdb.min() - 5, e.tdb.max() + 10, 20.0)
    rough = horizons(name, day)
    ra, dec = (np.interp(e.tdb, day, np.unwrap(v, period=360)) for v in rough[:, :2].T)
    e = e[V.apart(ra, dec, e.ra.values, e.dec.values) < V.FIELD + 0.2]
    if not len(e):
        return np.empty(0, int)
    place = pd.DataFrame(horizons(name, e.tdb.values)[:, :2], columns=["at_ra", "at_dec"]).assign(exposure=e.exposure.values)
    m = d[["exposure", "ra", "dec"]].reset_index(names="row").merge(place, on="exposure")
    return np.sort(m.row[V.apart(m.ra, m.dec, m.at_ra, m.at_dec) * 3600 < SAME].values)


def known(name: str) -> None:
    area = AREAS[name]()
    d, links = cleaned(area), [set(x["rows"]) for x in links_of(area)]
    out = []
    for role in ("tune", "blind"):
        for name in json.loads((OUT / "test_bodies.json").read_text())[role]:
            rows = set(detected(name, d, area).tolist())
            nights = np.sort(d.night.values[list(rows)])
            best = max((x for x in links if x & rows), key=lambda x: len(x & rows), default=set())
            out.append(dict(name=name, role=role, nights=len(nights), enough=bool(N.enough_nights(nights)), link=len(best), others=len(best - rows),
                            linked=bool(best) and best <= rows))
            print(out[-1], flush=True)
    (folder(area) / "known.json").write_text(json.dumps(out))
    able = [x for x in out if x["role"] == "blind" and x["enough"]]
    share = np.mean([x["linked"] for x in able]) if able else float("nan")
    print(f"blind bodies with enough nights: {len(able)}, linked {share:.0%}, passes: {bool(able) and bool(share >= BLIND_LINKED)}")


def main() -> None:
    steps = dict(clean=clean, bodies=bodies, chance=chance, link=link, known=known)
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("area", choices=tuple(AREAS))
    ap.add_argument("step", choices=tuple(steps))
    ap.add_argument("--resume", action="store_true", help="resume chance.partial.json with the same inputs and code")
    ap.add_argument("--stop-after", type=int, help="pause chance after this many total skies, leaving resumable checkpoints")
    ap.add_argument("--reuse-fits", action="store_true", help="save candidate fits and reuse compatible stages on subsequent runs")
    a = ap.parse_args()
    if a.reuse_fits and a.step not in ("chance", "link"):
        ap.error("--reuse-fits applies only to chance and link")
    if (a.resume or a.stop_after is not None) and a.step != "chance":
        ap.error("--resume and --stop-after apply only to chance")
    if a.stop_after is not None and not 1 <= a.stop_after <= SKIES[a.area]:
        ap.error(f"--stop-after must be between 1 and {SKIES[a.area]}")
    memory_guard.start()
    if a.step == "chance":
        chance(a.area, resume=a.resume, stop_after=a.stop_after, reuse_fits=a.reuse_fits)
    elif a.step == "link":
        link(a.area, reuse_fits=a.reuse_fits)
    else:
        steps[a.step](a.area)


if __name__ == "__main__":
    main()
