"""Which exposures cover a place: from the catalogue's own CCD outlines inside a patch, from DECam's fixed layout beyond it.

Beyond the patch only the sky to be searched counts: the cells of west_cells.csv with `searched` 1, sparse enough
and with at least half of the bodies at 40 and 60 AU `expected` to have five usable nights (docs/south-dwarf-plan.md, "Joined test").
"""
from __future__ import annotations

from functools import lru_cache
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.spatial import cKDTree

from scripts.common.rubin_orbit import site_position
from scripts.rubin.season_search import unit
from scripts.south import catalogue as C
from scripts.south.catalogue import OUT, Patch

UTC_TO_TAI = 37 / 86400
REACH = 12.0                # deg from the patch's centre; a body at 40 AU moves about 1.4 deg a year
FIELD = 1.15                # deg from an exposure's centre to its farthest CCD corner, rounded up
CELL = 0.75                 # deg, a place farther than this from every cell lies outside the west
CORNERS = range(1, 5)


def telescope(tai) -> tuple[np.ndarray, np.ndarray]:
    """TDB and the barycentric place (AU) of Cerro Tololo at each time."""
    at = [site_position("W84", t) for t in tai]
    return np.array([float(t) for t, _ in at]), np.array([x for _, x in at])


def timed(e: pd.DataFrame) -> pd.DataFrame:
    """Exposures in time order with their mid-times, nights and the telescope's place."""
    e = e.rename(columns=dict(fwhm="fwhm_exposure")).sort_values("mjd").reset_index(drop=True)
    e["tai"] = e.mjd + e.exptime / 2 / 86400 + UTC_TO_TAI
    e["night"] = np.floor(e.mjd - 0.5).astype(int)
    e["tdb"], e[["ox", "oy", "oz"]] = telescope(e.tai)
    return e


@lru_cache(None)
def exposures(patch: Patch) -> pd.DataFrame:
    """Exposures that can touch the patch."""
    return timed(pd.read_parquet(OUT / patch.name / "exposures.parquet").drop_duplicates("exposure"))


@lru_cache(None)
def all_exposures(patch: Patch) -> pd.DataFrame:
    """The patch's exposures and all others within REACH. `own` marks the patch's."""
    own, west = exposures(patch), C.west_exposures()
    others = west[(apart(west.ra, west.dec, patch.ra, patch.dec) < REACH) & ~west.exposure.isin(own.exposure)]
    if not len(others):
        return own.assign(own=True)
    return pd.concat([own.assign(own=True), timed(others).assign(own=False)]).sort_values("mjd", kind="stable").reset_index(drop=True)


def apart(ra, dec, ra0, dec0):
    """Degrees between places, any shapes that broadcast."""
    a, d, a0, d0 = (np.radians(np.asarray(v, float)) for v in (ra, dec, ra0, dec0))
    h = np.sin((d - d0) / 2) ** 2 + np.cos(d) * np.cos(d0) * np.sin((a - a0) / 2) ** 2
    return np.degrees(2 * np.arcsin(np.sqrt(h)))


def offsets(ra, dec, ra0, dec0) -> tuple[np.ndarray, np.ndarray]:
    """Degrees east and north on the tangent plane at (ra0, dec0)."""
    a, d, a0, d0 = (np.radians(np.asarray(v, float)) for v in (ra, dec, ra0, dec0))
    q = np.sin(d) * np.sin(d0) + np.cos(d) * np.cos(d0) * np.cos(a - a0)
    return np.degrees(np.cos(d) * np.sin(a - a0) / q), np.degrees((np.sin(d) * np.cos(d0) - np.cos(d) * np.sin(d0) * np.cos(a - a0)) / q)


@lru_cache(None)
def layout(patch: Patch) -> np.ndarray:
    """Corners of every CCD from the exposure's centre (CCD, corner, east/north), medians over the patch's exposures.
    Single exposures differ by 1 arcsec, 5 at most in 99% (24 December 2026)."""
    chips = pd.read_parquet(OUT / patch.name / "chips.parquet").merge(exposures(patch)[["exposure", "ra", "dec"]], on="exposure", suffixes=("", "_centre"))
    for k in CORNERS:
        chips[f"x{k}"], chips[f"y{k}"] = offsets(chips[f"vertex_ra{k}"], chips[f"vertex_dec{k}"], chips.ra_centre, chips.dec_centre)
    return chips.groupby("ccdnum")[[f"{v}{k}" for k in CORNERS for v in "xy"]].median().values.reshape(-1, 4, 2)


def on_layout(ccds: np.ndarray, ra0, dec0, ra, dec) -> np.ndarray:
    """Whether an exposure centred at (ra0, dec0) has a CCD at (ra, dec). The shapes broadcast."""
    x, y = offsets(ra, dec, ra0, dec0)
    return inside_any(ccds[:, :, 0], ccds[:, :, 1], x, y) & (apart(ra, dec, ra0, dec0) < FIELD)


def inside_any(corners_x: np.ndarray, corners_y: np.ndarray, x: np.ndarray, y: np.ndarray) -> np.ndarray:
    """Which points lie inside one of the four-cornered outlines (outline, corner)."""
    found = np.zeros(x.shape, bool)
    for cx, cy in zip(corners_x, corners_y):
        dx, dy = np.subtract.outer(cx, x), np.subtract.outer(cy, y)
        turn = dx * np.roll(dy, -1, 0) - dy * np.roll(dx, -1, 0)
        found |= (turn > 0).all(0) | (turn < 0).all(0)
    return found


def on_chips(chips: pd.DataFrame, ra: np.ndarray, dec: np.ndarray) -> np.ndarray:
    """Which points lie on any of the chips."""
    found = np.zeros(len(ra), bool)
    for corners in chips[[f"vertex_{x}{k}" for k in CORNERS for x in ("ra", "dec")]].values.reshape(-1, 4, 2):
        x = ((corners[:, 0, None] - ra + 180) % 360 - 180) * np.cos(np.radians(corners[:, 1].mean()))
        y = corners[:, 1, None] - dec
        turn = x * np.roll(y, -1, 0) - y * np.roll(x, -1, 0)
        found |= (turn > 0).all(0) | (turn < 0).all(0)
    return found


@lru_cache(None)
def cells() -> pd.DataFrame:
    return pd.read_csv(Path(__file__).with_name("west_cells.csv"))


@lru_cache(None)
def _cell_tree() -> cKDTree:
    return cKDTree(unit(cells().ra.values, cells().dec.values))


def searched_area() -> float:
    """Square degrees to be searched; each cell stands for one."""
    return float((cells().searched == 1).sum())


def searched(ra: np.ndarray, dec: np.ndarray) -> np.ndarray:
    """Whether each place lies in the sky to be searched."""
    if not len(ra):
        return np.zeros(0, bool)
    far, which = _cell_tree().query(unit(ra, dec))
    return (cells().searched.values[which] == 1) & (far < 2 * np.sin(np.radians(CELL) / 2))


@lru_cache(None)
def outlines(patch: Patch) -> dict[str, pd.DataFrame]:
    """The catalogue's CCD outlines of each exposure inside the patch."""
    return dict(list(pd.read_parquet(OUT / patch.name / "chips.parquet").groupby("exposure")))


def covered(patch: Patch, which: np.ndarray, ra: np.ndarray, dec: np.ndarray) -> np.ndarray:
    """Whether exposure number `which` of all_exposures has a CCD at each place, inside the patch or in other sky to be searched."""
    e, inside, found = all_exposures(patch), patch.holds(ra, dec), np.zeros(len(ra), bool)
    chips = outlines(patch)
    for i, rows in pd.Series(np.flatnonzero(inside)).groupby(which[inside]):
        own = chips.get(e.exposure.values[i])
        if own is not None:
            found[rows] = on_chips(own, ra[rows], dec[rows])
    if not patch.goes_on:
        return found
    out = np.flatnonzero(~inside)
    out = out[searched(ra[out], dec[out])]
    found[out] = on_layout(layout(patch), e.ra.values[which[out]], e.dec.values[which[out]], ra[out], dec[out])
    return found
