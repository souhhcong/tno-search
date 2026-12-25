"""Should a link have been seen more often? A body bright enough for the catalogue turns up on most nights whose
exposures cover its path. Detections that line up by chance do not: at five nights they were typically seen on 5 of 15
(docs/south-dwarf-plan.md, "Five nights and the visibility check").
"""
from __future__ import annotations

from copy import copy
from dataclasses import dataclass

import numpy as np
import pandas as pd

from scripts.common.orbits import CL
from scripts.common.rubin_orbit import MASSES, basis
from scripts.south import coverage as V
from scripts.south.catalogue import Patch
from scripts.south.detections import CHANCES, COLOUR, EASY, noisy

MISSING = 0.30      # nights the catalogue may miss whole; known bodies and asteroids say about 0.2
KEPT = 0.88         # share of easy detections the catalogue keeps, as measured on stars


def sight_lines(state: np.ndarray, dt: np.ndarray, earth: np.ndarray) -> np.ndarray:
    """Vectors (AU) from the telescope to a body with the state of season_gpu.metal, dt days from its epoch."""
    x, y, u, v, g, w = state.astype("f8")
    place, moving = np.array([x, y, 1.0]), np.array([u, v, w])
    n2 = place @ place
    pull = MASSES.sum() * g ** 3 / n2 ** 1.5
    t = dt
    for _ in range(3):
        a = 1 - pull * t ** 2 / 2 + pull * t ** 3 * (place @ moving) / n2 / 2
        out = a[:, None] * place + (t - pull * t ** 3 / 6)[:, None] * moving - g * earth
        t = dt - np.linalg.norm(out, axis=1) / g / CL
    return out / g


def probability(due: np.ndarray, seen: np.ndarray) -> float:
    """Chance that a real body is seen on no more nights than this. `due`: exposures of each night that should show it."""
    lost = 1 - KEPT
    night = (1 - MISSING) * np.where(due < CHANCES, 1 - lost ** due, 1 - lost ** due - due * KEPT * lost ** (due - 1.0))
    total = np.ones(1)
    for p in night:
        total = np.convolve(total, [1 - p, p])
    return float(total[:int(seen.sum()) + 1].sum())


@dataclass
class Watch:
    """The exposures a link is held against. Beyond the patch they count only if its detections there are loaded."""

    patch: Patch
    beyond: bool = False

    def __post_init__(self):
        e = V.all_exposures(self.patch) if self.beyond else V.exposures(self.patch)
        e = e[~e.exposure.isin(noisy(self.patch))]
        self.frame, self.ccds = basis(self.patch.ra, self.patch.dec), V.layout(self.patch)
        self.tdb, self.night, self.ra, self.dec = (e[k].values for k in ("tdb", "night", "ra", "dec"))
        self.earth = e[["ox", "oy", "oz"]].values @ self.frame.T
        self.faintest = e.depth95.values - EASY - e["filter"].map(COLOUR).values.astype(float)     # V

    def centred(self, ra: float, dec: float) -> "Watch":
        """The same exposures for links on the tangent plane of another place."""
        out, telescope = copy(self), self.earth @ self.frame
        out.frame = basis(ra, dec)
        out.earth = telescope @ out.frame.T
        return out

    def due(self, state: np.ndarray, epoch: float, v: float) -> tuple[np.ndarray, np.ndarray]:
        """Nights that should show a body of V magnitude v, and on how many exposures. `epoch` in TDB days."""
        line = sight_lines(state, self.tdb - epoch, self.earth) @ self.frame
        ra, dec = np.degrees(np.arctan2(line[:, 1], line[:, 0])) % 360, np.degrees(np.arcsin(line[:, 2] / np.linalg.norm(line, axis=1)))
        i = np.flatnonzero((v < self.faintest) & (V.apart(ra, dec, self.ra, self.dec) < V.FIELD))
        here = self.patch.holds(ra[i], dec[i])
        i = i[here | V.searched(ra[i], dec[i])] if self.beyond else i[here]
        i = i[V.on_layout(self.ccds, self.ra[i], self.dec[i], ra[i], dec[i])]
        return np.unique(self.night[i], return_counts=True)

    def chance(self, link: pd.DataFrame, state: np.ndarray, epoch: float) -> float:
        """Chance that a real body on this orbit is seen on no more nights than the link's detections."""
        v = float(np.mean(link.mag_auto.values - link["filter"].map(COLOUR).values.astype(float)))
        nights, exposures = self.due(state, epoch, v)
        return probability(exposures, np.isin(nights, link.night.values))
