"""Do measured marks help to link slow bodies? Compares an area linked with the catalogue alone and with its marks.

    PYTHONPATH=scripts/common .venv/bin/python -B -m scripts.south.mark_links develop_a table       # marks as catalogue rows
    PYTHONPATH=scripts/common .venv/bin/python -B -m scripts.south.mark_links develop_a bodies 0    # simulated bodies; 0 is their random stream
    PYTHONPATH=scripts/common .venv/bin/python -B -m scripts.south.mark_links develop_a chance 150  # that many scrambled skies
    PYTHONPATH=scripts/common .venv/bin/python -B -m scripts.south.mark_links develop_a real        # links of the real sky

Needs what marks_modal.py brought back and SkyBoT's answers kept by mark_results.py. Works on this Mac alone.
"""
from __future__ import annotations

import json
import sys
import time
from concurrent.futures import ThreadPoolExecutor
from dataclasses import replace

import numpy as np
import pandas as pd

from scripts.south import area as A
from scripts.south import detections as D
from scripts.south import kept_asteroids as K
from scripts.south import mark_results as R
from scripts.south import night_test as N
from scripts.south import simulation as M
from scripts.south import coverage as V
from scripts.south.catalogue import JOINED, OUT
from scripts.south.mark_jobs import FOLDER, area_named, chip_names
from scripts.south.visibility import Watch

NIGHTS = 6                  # of a lead near the Milky Way
OWN = 5                     # detections of a body that make a link its own
DEPTH_TIE = 3.52            # depth95 is this much brighter than noise x width: 0.12 mag of scatter in 19 exposures
TIE_ERROR = 0.12            # mag
PLACE_ERROR = 0.06          # arcsec per axis, offsets of whole exposures from the catalogue
FAINTEST = 21.5             # V, asteroids fainter than this can miss the catalogue query's own cut
ALIKE = 10                  # known asteroids to draw a simulated detection's fate from
ELSEWHERE = 0.5, 1.0        # mag that another exposure of the same night, and another night, count as


def table(area: A.Area) -> pd.DataFrame:
    """Starlike marks of the new masks in the columns of the area's detections."""
    chips, marks = R.brought_back(FOLDER / area.name)
    e = V.exposures(area)
    e = e.assign(key=e.exposure.str[:17])[["key", "exposure", "depth95", "fwhm_exposure"]]
    m = marks[marks.starlike & (marks.key.str[4:10] >= R.OLD_MASKS)]
    m = m[area.holds(m.ra.values, m.dec.values)].merge(chips[["key", "chip", "width", "noise"]], on=["key", "chip"]).merge(e, on="key")
    number = {name: k for k, name in chip_names().items()}
    return pd.DataFrame(dict(exposure=m.exposure, ccdnum=m.chip.map(number), ra=m.ra, dec=m.dec,
                             mag_auto=m.depth95 + DEPTH_TIE - 2.5 * np.log10(m.flux / m.noise / m.width),
                             magerr_auto=np.hypot(TIE_ERROR, 1.09 / m.snr), fwhm=m.wide * m.fwhm_exposure, flags=0))


def fates(area: A.Area) -> pd.DataFrame:
    """Known asteroids on each exposure that came back: how far above its limit, in the catalogue, a starlike mark."""
    folder = FOLDER / area.name
    chips, marks = R.brought_back(folder)
    good = dict(list(marks[marks.starlike].groupby("key")))
    raw = pd.read_parquet(OUT / area.name / "tile00.parquet", columns=["exposure", "ra", "dec"])
    listed, ccds, rows = dict(list(raw.groupby("exposure"))), V.layout(JOINED[0]), []
    e = V.exposures(area)
    for x in e[e.exposure.str[:17].isin(chips.key)].itertuples():
        key = x.exposure[:17]
        found = pd.read_parquet(folder / "known" / f"{key}.parquet").query("V < @FAINTEST")
        found = found[area.holds(found.ra.values, found.dec.values)]
        if len(found):
            found = found[V.on_layout(ccds, np.full(len(found), x.ra), np.full(len(found), x.dec), found.ra.values, found.dec.values)]
        for a in found.itertuples():
            rows.append((x.exposure, x.night, key[4:10] >= R.OLD_MASKS, a.V + D.COLOUR[x.filter] - x.depth95,
                         K.nearest(listed.get(x.exposure, raw[:0]), a) < K.SAME, K.nearest(good.get(key, marks[:0]), a) < K.SAME))
    return pd.DataFrame(rows, columns=["exposure", "night", "new", "margin", "catalogue", "marked"])


def drawn(rows: pd.DataFrame, exposures: pd.DataFrame, known: pd.DataFrame, rng: np.random.Generator) -> tuple[np.ndarray, np.ndarray]:
    """Whether each simulated detection is in the catalogue, and whether it is a mark: the fate of a known asteroid of the
    same period of masks, about as far above the limit, best from the same exposure or night."""
    e = exposures.set_index("exposure").loc[rows.exposure]
    margin, night, new = rows.mag_auto.values - e.depth95.values, e.night.values, (rows.exposure.str[4:10] >= R.OLD_MASKS).to_numpy()
    number = {name: i for i, name in enumerate(exposures.exposure)}
    exposure = rows.exposure.map(number).to_numpy()
    listed, marked = np.zeros((2, len(rows)), bool)
    for period in (False, True):
        k = known[known.new == period]
        its_exposure = k.exposure.map(number).to_numpy()
        for part in np.array_split(np.flatnonzero(new == period), max(1, len(rows) // 5000)):
            away = np.abs(margin[part, None] - k.margin.values)
            away += np.where(exposure[part, None] == its_exposure, 0,
                             np.where(night[part, None] == k.night.values, *ELSEWHERE))
            nearest = np.argpartition(away, ALIKE, axis=1)[:, :ALIKE]
            fate = nearest[np.arange(len(part)), rng.integers(0, ALIKE, len(part))]
            listed[part], marked[part] = k.catalogue.values[fate], k.marked.values[fate] & period
    return listed, marked & ~listed


def with_marks(area: A.Area, rows: pd.DataFrame, marked: np.ndarray, rng: np.random.Generator) -> pd.DataFrame:
    """Simulated detections with the larger errors of marks where they are marks."""
    out = rows.copy()
    east, north, mag = rng.normal(0, 1, (3, len(rows))) * marked
    out["ra"] += east * PLACE_ERROR / 3600 / np.cos(np.radians(rows.dec))
    out["dec"] += north * PLACE_ERROR / 3600
    out["mag_auto"] += mag * TIE_ERROR
    out["magerr_auto"] = np.where(marked, np.hypot(rows.magerr_auto, TIE_ERROR), rows.magerr_auto)
    return out


def linked(area: A.Area, rows: pd.DataFrame, bodies: pd.DataFrame) -> tuple[pd.DataFrame, dict]:
    """Which bodies have enough nights, and which are in a link of NIGHTS nights or more."""
    d = D.load(area, rows)
    nights = d[d.body >= 0].groupby("body").night.unique()
    links = [x for x in A.links(A.skies(d, Watch(area), area.centres)) if x["bodies"] != [-1] and x["nights"] >= NIGHTS]
    whose = d.body.values
    found = {b for x in links for b in x["bodies"] if b >= 0 and (whose[x["rows"]] == b).sum() >= OWN}
    enough = [b in nights.index and len(nights[b]) >= NIGHTS and N.enough_nights(np.sort(nights[b])) for b in bodies.body]
    return bodies.assign(enough=enough, linked=bodies.body.isin(found)), dict(links=len(links), mixed=sum(len(x["bodies"]) > 1 for x in links))


def save(area: A.Area, name: str, result: dict) -> None:
    (FOLDER / area.name / f"links_{name}.json").write_text(json.dumps(result))
    print(json.dumps(result), flush=True)


def bodies(area: A.Area, stream: int) -> None:
    rows, drawn_bodies = M.simulate(area, stream, losses=False)
    rng = np.random.default_rng([D.SEED, stream, 77])
    listed, marked = drawn(rows, V.exposures(area), fates(area), rng)
    marked &= ~rows.exposure.isin(D.noisy(area)).values
    rows = with_marks(area, rows, marked, rng)
    for name, a, kept in (("catalogue", area, listed), ("both", replace(area, marks=True), listed | marked)):
        out, counts = linked(a, rows[kept], drawn_bodies)
        out.to_parquet(FOLDER / area.name / f"links_bodies_{name}_{stream}.parquet")
        share = out.groupby("distance")[["enough", "linked"]].mean().round(3)
        share["linked_of_enough"] = out[out.enough].groupby("distance").linked.mean().round(3)
        save(area, f"bodies_{name}_{stream}", dict(share=share.to_dict(), mean_linked=round(float(out.linked.mean()), 4), detections=int(kept.sum()), **counts))


def chance(area: A.Area, skies: int) -> None:
    for name, a in (("catalogue", area), ("both", replace(area, marks=True))):
        d, start = D.load(a), time.monotonic()
        parts = A.skies(d, Watch(a), a.centres)
        with ThreadPoolExecutor(2) as pool:
            found = [[x["nights"] for x in links] for links in pool.map(lambda k: A.links(parts, [D.SEED, 88, k]), range(skies))]
        nights = pd.Series([n for sky in found for n in sky], dtype=int).value_counts().sort_index()
        save(area, f"chance_{name}", dict(detections=len(d), skies=skies, links={int(k): int(v) for k, v in nights.items()},
                                          seconds_per_sky=round((time.monotonic() - start) / skies, 2)))


def real(area: A.Area) -> None:
    for name, a in (("catalogue", area), ("both", replace(area, marks=True))):
        d = D.load(a)
        links = A.links(A.skies(d, Watch(a), a.centres))
        for x in links:
            x["exposures"], x["ra"], x["dec"] = (d[c].values[x["rows"]].tolist() for c in ("exposure", "ra", "dec"))
        (FOLDER / area.name / f"links_real_{name}.json").write_text(json.dumps(links))
        print(name, "links by nights:", pd.Series([x["nights"] for x in links], dtype=int).value_counts().to_dict())


def main(name: str, step: str, count: str = "0") -> None:
    area = area_named(name)
    if step == "table":
        out = table(area)
        out.to_parquet(OUT / area.name / "marks.parquet")
        print(f"{len(out)} marks of {out.exposure.nunique()} exposures")
    else:
        dict(bodies=lambda: bodies(area, int(count)), chance=lambda: chance(area, int(count)), real=lambda: real(area))[step]()


if __name__ == "__main__":
    main(*sys.argv[1:])
