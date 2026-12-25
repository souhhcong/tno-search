"""The catalogue's one-night detections made ready for linking. Simulated ones (simulation.py) go through the same steps.

`load` keeps detections shaped like a star, drops what moves like an asteroid within a night and merges a night's
repeats.
"""
from __future__ import annotations

from functools import lru_cache

import numpy as np
import pandas as pd

from scripts.rubin import season_gpu as O
from scripts.rubin.season_search import repeats, unit
from scripts.south import coverage as V
from scripts.south.catalogue import OUT, Patch

COLOUR = dict(g=0.4, r=-0.2, i=-0.5, z=-0.6, VR=-0.1)   # band minus V of a typical TNO, as in the catalogue query
MAG_COLUMN = dict(g="gmag", r="rmag", i="imag", z="zmag", VR="vrmag")
WIDTH = 0.6, 2.0            # detection's FWHM over its exposure's: keeps 84-93% of faint stars, 42-61% of one-night junk
CHANCES, SEEN = 4, 2        # a source that this many exposures of a night could show must be in SEEN of them
EASY = 0.3                  # mag brighter than an exposure's depth95 for it to count as a chance
SEED = 20261224


def shaped(d: pd.DataFrame) -> pd.Series:
    return (d["flags"] < 4) & (d["fwhm"] / d["fwhm_exposure"]).between(*WIDTH)


def with_exposure(d: pd.DataFrame, patch: Patch) -> pd.DataFrame:
    return d.merge(V.all_exposures(patch)[["exposure", "filter", "fwhm_exposure", "depth95", "night", "tai", "tdb", "ox", "oy", "oz"]], on="exposure")


def one_per_night(d: pd.DataFrame) -> pd.DataFrame:
    kept = []
    for _, night in d.groupby("night"):
        xyz = unit(night.ra.values, night.dec.values)
        still = ~O.asteroids(xyz, 24 * night.tai.values)
        night, xyz = night[still], xyz[still]
        order = np.argsort(night.tai.values, kind="stable")
        night, xyz = night.iloc[order], xyz[order]
        label = repeats(xyz, night.tai.values)
        groups = pd.Series(np.arange(len(night))).groupby(label)
        middle = groups.apply(lambda k: k.iloc[(len(k) - 1) // 2])
        kept.append(night.iloc[middle.values].assign(repeats=groups.size().values))
    return pd.concat(kept, ignore_index=True)


@lru_cache(None)
def listed(patch: Patch) -> pd.DataFrame:
    """The patch's one-night detections shaped like a star, with the measured marks if it has them."""
    files = sorted((OUT / patch.name).glob("tile*.parquet")) + [OUT / patch.name / "marks.parquet"] * patch.marks
    raw = with_exposure(pd.concat([pd.read_parquet(p) for p in files]), patch)
    assert not raw.duplicated(["exposure", "ra", "dec"]).any(), f"the files of {patch.name} overlap"
    return raw[shaped(raw) & bright(raw, patch)]


def bright(d: pd.DataFrame, patch: Patch) -> np.ndarray:
    return d.mag_auto.values - d["filter"].map(COLOUR).values.astype(float) < patch.faintest


@lru_cache(None)
def noisy(patch: Patch) -> set[str]:
    """Exposures that leave far too many one-night sources, such as deep ones of a galaxy or star cluster."""
    by = listed(patch).groupby("exposure")
    per_ccd = by.size() / by.ccdnum.nunique()
    return set(per_ccd[per_ccd > patch.noisy].index)


def chances(d: pd.DataFrame, patch: Patch) -> np.ndarray:
    """How many exposures of its night cover each source and are deep enough to show it easily. Simulated bodies
    beyond the patch meet DECam's fixed layout, all else the catalogue's own CCD outlines."""
    chips = pd.read_parquet(OUT / patch.name / "chips.parquet")
    chips = chips[~chips.exposure.isin(noisy(patch))]
    by_exposure = dict(list(chips.groupby("exposure")))
    v = d.mag_auto.values - d["filter"].map(COLOUR).values.astype(float)
    count = np.zeros(len(d), int)
    beyond = (d.body.values >= 0) & ~patch.holds(d.ra.values, d.dec.values)
    if beyond.any():
        every = dict(list(V.all_exposures(patch).groupby("night")))
        for night, rows in d[beyond].groupby("night").indices.items():
            rows, e = np.flatnonzero(beyond)[rows], every[night]
            shows = v[rows, None] + e["filter"].map(COLOUR).values.astype(float) < e.depth95.values - EASY
            count[rows] = (shows & V.on_layout(V.layout(patch), e.ra.values, e.dec.values, d.ra.values[rows, None], d.dec.values[rows, None])).sum(1)
    rows_of = d[~beyond].groupby("night").indices
    rows_of = {night: np.flatnonzero(~beyond)[rows] for night, rows in rows_of.items()}
    for e in V.exposures(patch).itertuples():
        rows = rows_of.get(e.night)
        if rows is None or e.exposure not in by_exposure:
            continue
        rows = rows[v[rows] + COLOUR[e.filter] < e.depth95 - EASY]
        count[rows] += V.on_chips(by_exposure[e.exposure], d.ra.values[rows], d.dec.values[rows])
    return count


def load(patch: Patch, bodies: pd.DataFrame | None = None, real: bool = True) -> pd.DataFrame:
    """One row per source and night, in time order. `body` is a simulated body's number, or -1. A source that many
    exposures of its night should have shown, but only one did, is left out."""
    parts = []
    if real:
        parts.append(listed(patch).assign(body=-1))
    if bodies is not None:
        bodies = with_exposure(bodies, patch)
        parts.append(bodies[bright(bodies, patch)])
    every = pd.concat(parts, ignore_index=True)
    d = one_per_night(every[~every.exposure.isin(noisy(patch))])
    d = d[(d.repeats >= SEEN) | (chances(d, patch) < CHANCES)]
    return d.sort_values("tdb").reset_index(drop=True)
