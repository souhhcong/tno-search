"""Many boxes of sky linked as one: the searched west, and the tiles around the Milky Way.

    .venv/bin/python -B -m scripts.south.area west        # joins the files into data/south_dwarf/NAME/, links nothing
    .venv/bin/python -B -m scripts.south.area develop_a   # or develop_b, milky_way, milky_way_both, east, ra80, west_fields

An Area works wherever a Patch does. It is too wide for one tangent plane, where distances and errors grow off the
centre, so `links` works on several. Each holds all detections within WIDE of its centre, far enough to follow a body for
seven years, but only starts links with the detections nearest to its own centre.
"""
from __future__ import annotations

import gc
import sys
from dataclasses import dataclass
from functools import cached_property, lru_cache
from pathlib import Path

import numpy as np
import pandas as pd

from scripts.south import catalogue as C
from scripts.south import coverage as V
from scripts.south import east as E
from scripts.south import plane as P
from scripts.south import recovery
from scripts.south import search as L
from scripts.south import sparse_south as S
from scripts.south import west as W
from scripts.south.catalogue import OUT, Patch
from scripts.south.visibility import Watch

WIDE = 17.0                 # deg
LEFT_OUT = "crowded",       # patches too full of stars for the search of the west
WITHOUT_LOCAL = "ra80",     # there the local starts took most of the time and added nothing on the first plane
PLANE_STARS = 0.08          # deg, side of the box of fixed stars near the Milky Way


@dataclass(frozen=True)
class Area(Patch):
    boxes: tuple = ()
    centres: tuple = ()             # of the tangent planes
    stars: Patch | None = None      # whose star table to use, if not its own
    marks: bool = False             # link the measured marks of marks.parquet too (mark_links.py)
    local: bool = True              # also start links on uncrowded rows 1-4 years apart (recovery.recover)

    @property
    def goes_on(self) -> bool:
        return False                # nothing beyond the boxes is loaded

    @property
    def stars_from(self) -> Patch:
        return self.stars or self

    @cached_property
    def _footprint(self):
        """The union is constant between consecutive tile edges, including the lower edge."""
        if not self.boxes:
            return None
        bounds = np.asarray(self.boxes)
        x, y = np.unique(bounds[:, :2]), np.unique(bounds[:, 2:])
        if x.size * y.size > 8_000_000:
            return None
        inside = np.zeros((x.size + 1, y.size + 1), bool)
        for r0, r1, d0, d1 in self.boxes:
            i, j = np.searchsorted(x, [r0, r1]) + 1
            k, l = np.searchsorted(y, [d0, d1]) + 1
            inside[i:j, k:l] = True
        return x, y, inside

    def holds(self, ra: np.ndarray, dec: np.ndarray) -> np.ndarray:
        if self._footprint is not None:
            x, y, inside = self._footprint
            return inside[np.searchsorted(x, ra, "right"), np.searchsorted(y, dec, "right")]
        found = np.zeros(np.shape(ra), bool)
        for r0, r1, d0, d1 in self.boxes:
            found |= (ra >= r0) & (ra < r1) & (dec >= d0) & (dec < d1)
        return found

    def box(self, pad: float = 0.0) -> tuple[float, float, float, float]:
        b = np.array(self.boxes)
        return b[:, 0].min() - pad, b[:, 1].max() + pad, b[:, 2].min() - pad, b[:, 3].max() + pad


def west_patches() -> list[Patch]:
    return [p for group in C.GROUPS.values() for p in group if p.name not in LEFT_OUT]


ROLES = dict(both=["search", "second"])


@lru_cache(None)
def west_area() -> Area:
    return Area("area", 205.0, -37.0, 0.0, boxes=tuple(p.box() for p in west_patches()) + tuple(W.missing_tiles().values()),
                centres=((187.0, -37.0), (201.0, -37.0), (215.0, -36.0), (229.0, -34.0)), stars=C.JOINED[0])


def west_files() -> list[Path]:
    return sorted(W.FOLDER.glob("tile_*.parquet")) + [f for p in west_patches() for f in sorted((OUT / p.name).glob("tile*.parquet"))]


@lru_cache(None)
def plane_area(role: str = "search") -> Area:
    """The downloaded tiles around the Milky Way: a development block, the first search, or that with the second tiles."""
    t = P.tiles()
    t = t[t.role.isin(ROLES.get(role, [role])) & t.path.map(Path.is_file)]
    boxes = tuple(map(tuple, t[["ra0", "ra1", "dec0", "dec1"]].values))
    middle = float(((t.ra0 + t.ra1) / 2).mean()), float(((t.dec0 + t.dec1) / 2).mean())
    if role.startswith("develop"):
        return Area(role, *middle, 0.0, P.FAINTEST, P.NOISY, boxes, (middle,))
    centres = P.CENTRES + (P.MORE_CENTRES if role == "both" else ())
    return Area("milky_way_both" if role == "both" else "milky_way", *middle, 0.0, P.FAINTEST, P.NOISY, boxes, centres, plane_area("develop_a"))


def outlines_of(e: pd.DataFrame, ccds: np.ndarray) -> pd.DataFrame:
    """CCD corners of each exposure from DECam's fixed layout, in the columns of the catalogue's chip table."""
    x, y = np.radians(ccds[None, :, :, 0]), np.radians(ccds[None, :, :, 1])
    a, d = (np.radians(e[k].values)[:, None, None] for k in ("ra", "dec"))
    down = np.cos(d) - y * np.sin(d)
    ra, dec = np.degrees(a + np.arctan2(x, down)), np.degrees(np.arctan2(np.sin(d) + y * np.cos(d), np.hypot(x, down)))
    n, m = len(e), len(ccds)
    out = dict(exposure=np.repeat(e.exposure.values, m), ccdnum=np.tile(np.arange(m), n), ra=ra.mean(2).ravel(), dec=dec.mean(2).ravel())
    for k in V.CORNERS:
        out[f"vertex_ra{k}"], out[f"vertex_dec{k}"] = (np.broadcast_to(v, (n, m, 4))[:, :, k - 1].ravel() for v in (ra, dec))
    return pd.DataFrame(out)


def join(area: Area, files: list[Path], exposures: pd.DataFrame) -> None:
    """Writes the area's files. Nothing is linked."""
    folder = OUT / area.name
    folder.mkdir(exist_ok=True)
    rows = pd.concat([pd.read_parquet(f) for f in files], ignore_index=True).drop_duplicates(["exposure", "ra", "dec"])
    rows.to_parquet(folder / "tile00.parquet")
    e = exposures
    corners = np.array([(r, d) for r0, r1, d0, d1 in area.boxes for r in np.linspace(r0, r1, 5) for d in np.linspace(d0, d1, 5)])
    near = np.array([(V.apart(r, d, corners[:, 0], corners[:, 1]) < V.FIELD + 0.2).any() for r, d in zip(e.ra, e.dec)])
    e[near].to_parquet(folder / "exposures.parquet")
    outlines_of(e[near], V.layout(C.JOINED[0])).merge(e[["exposure", "filter", "depth95"]], on="exposure").to_parquet(folder / "chips.parquet")
    print(f"{area.name}: {len(area.boxes)} boxes, {len(rows)} detections, {near.sum()} exposures")


@lru_cache(None)
def east_area() -> Area:
    """The downloaded sparse, non-DES East tiles."""
    t = E.tiles()
    t = t[t.path.map(Path.is_file)]
    boxes = tuple(map(tuple, t[["ra0", "ra1", "dec0", "dec1"]].values))
    middle = float(((t.ra0 + t.ra1) / 2).mean()), float(((t.dec0 + t.dec1) / 2).mean())
    return Area("east", *middle, 0.0, E.FAINTEST, E.NOISY, boxes, E.CENTRES, stars=C.JOINED[0])


def join_east() -> None:
    join(east_area(), [p for p in E.tiles().path if p.is_file()], P.exposures())


@lru_cache(None)
def sparse_area(field: str) -> Area:
    """One of the sparse southern fields, as deep as the west and the east."""
    t = S.tiles_of(field)
    boxes = tuple(map(tuple, t[["ra0", "ra1", "dec0", "dec1"]].values))
    return Area(field, float(t.ra.mean()), float(t.dec.mean()), 0.0, boxes=boxes, centres=S.FIELDS[field].centres, stars=C.JOINED[0],
                local=field not in WITHOUT_LOCAL)


def join_sparse(field: str) -> None:
    join(sparse_area(field), list(S.tiles_of(field).path), P.exposures())


def join_plane(role: str) -> None:
    area, t = plane_area(role), P.tiles()
    join(area, [p for p in t.path[t.role.isin(ROLES.get(role, [role]))] if p.is_file()], P.exposures())
    if area.stars_from is area:
        C.keep(OUT / area.name / "stars.parquet", lambda: C.stars(area, PLANE_STARS))


def skies(d: pd.DataFrame, watch: Watch, centres: tuple) -> list[L.Sky]:
    """One Sky per centre that has detections to start from."""
    away = np.array([V.apart(d.ra.values, d.dec.values, *c) for c in centres])
    nearest, out = away.argmin(0), []
    for k in np.unique(nearest):
        ra, dec = centres[k]
        part = d[away[k] < WIDE].assign(row=np.flatnonzero(away[k] < WIDE), first=nearest[away[k] < WIDE] == k)
        sky = L.Sky(part, Patch(f"centre{k}", ra, dec), watch.centred(ra, dec))
        sky.first = sky.d["first"].values
        out.append(sky)
    return out


def links(parts: list[L.Sky], seed: list[int] | None = None, *, recover: bool = True, report=None,
          completed=(), save=None, densities=None, fit_dir: Path | None = None, local: bool = True) -> list[dict]:
    """Merge planes by original row. Watched skies use the complete search by default."""
    # Each saved plane already uses original catalogue rows. Merge only after
    # all planes are present so ties and shared detections resolve as usual.
    if len(completed) > len(parts):
        raise ValueError("more saved planes than sky planes")
    out = [link for plane in completed for link in plane]
    used = set()
    for plane, sky in enumerate(parts[len(completed):], len(completed)):
        density = None
        if seed is not None:
            if recover and sky.watch is not None and densities is not None:
                if plane not in densities:
                    densities[plane] = recovery.SlideCounts(sky)
                density = densities[plane]
            sky = sky.slid(np.random.default_rng(seed))
        if report:
            report("plane", plane)
        if recover and sky.watch is not None:
            folder = fit_dir / str(plane) if fit_dir is not None else None
            chosen = recovery.search(sky, report, density=density, fit_dir=folder, local=local)
        else:
            chosen = L.distinct(sky, L.links_of(sky)[1])
        current = [dict(x, rows=sky.d.row.values[x["rows"]].tolist()) for x in chosen]
        out.extend(current)
        if save:
            save(current)
        if seed is None:
            sky.__dict__.pop("index", None)
            sky.__dict__.pop("night_id", None)
        gc.collect()
    kept = []
    for x in sorted(out, key=lambda x: (-len(x["rows"]), x["chi"])):
        if not used & set(x["rows"]):
            used |= set(x["rows"])
            kept.append(x)
    return kept


if __name__ == "__main__":
    name = sys.argv[1]
    if name == "west":
        join(west_area(), west_files(), C.west_exposures())
    elif name == "east":
        join_east()
    elif name in S.FIELDS:
        join_sparse(name)
    else:
        join_plane(dict(milky_way="search", milky_way_both="both").get(name, name))
