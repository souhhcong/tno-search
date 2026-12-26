"""Lists the links of a search and compares them with known objects. All on this Mac; no position leaves it.

    .venv/bin/python -B -m scripts.south.leads AREA         # west or milky_way; reads links.json, writes leads.json

Each link gets a bound orbit through its detections, the catalogue orbits that move with it (the MPC's, beyond 1.5 AU),
the MPC's unlinked detections on its path, and Skydex detections on its path. `look_alikes` lists Skydex objects with nearly
the same plane and size. Each has a verdict from its posted positions: the same object, a different one, or not settled when
the entry gives none. Only the first makes a lead known. Run only after the search passed its test.
"""
from __future__ import annotations

import gzip
import json
import sys
from dataclasses import dataclass

import numpy as np
import pandas as pd

from scripts.common.orbits import MU, sun_posvel
from scripts.common.rubin_orbit import Observation, basis, initial
from scripts.hsc.unlinked_search import detection
from scripts.rubin import known_catalogue as K
from scripts.rubin import skydex_duplicates as X
from scripts.rubin.rubin_backsearch import fit_observations, predict
from scripts.south import coverage as V
from scripts.south.detections import COLOUR
from scripts.south.run import AREAS, cleaned, folder, links_of

SKYDEX = X.ROOT / "data" / "surveys" / "skydex_1225"
UNLINKED = K.CATALOGUE.with_name("itf.txt.gz")
STARTS = 40.0, 60.0, 90.0, 130.0        # AU
SIGMA = 0.07                            # arcsec, one catalogue detection
DRIFT = 100.0                           # arcsec, change of a catalogue object's offset over the years: 21 for Dziewanna, whose orbit is well known
FARTHEST = 60.0                         # arcsec, largest error of a prediction still compared
ALIKE = 0.5, 0.05                       # deg between orbit planes, relative difference of the semi-major axis
SAME = 2.0                              # arcsec, beyond the orbit's error
ELSEWHERE = 3.0                         # times the prediction's error: farther off is another object
SAME_OBJECT, DIFFERENT, UNSETTLED = "same object", "different object", "not settled: check by hand, do not skip"
SHOWN = "nights", "chi2", "freedom", "days", "au", "V", "H", "bound", "brightness_p", "elements", "unlinked", "skydex", "look_alikes"
SPAN = 55200.0, 62800.0                 # MJD for which the planets' places are known


@dataclass
class Lead:
    model: object
    frame: np.ndarray
    orbit: object

    @classmethod
    def of(cls, d: pd.DataFrame) -> "Lead | None":
        """None when no bound orbit fits."""
        frame = basis(d.ra.values[0], d.dec.values[0])
        obs = [Observation.make(frame, "W84", r.tai, r.ra, r.dec, SIGMA, str(r.night)) for r in d.itertuples()]
        fit = fit_observations(frame, obs, "cpu", starts=STARTS)
        return fit and cls(*fit)

    def elements(self) -> dict:
        """Heliocentric distance, a and q (AU), e, inclination and node (deg)."""
        now, moving = np.split(initial(self.orbit.state)[0], 2)
        sun, drift = sun_posvel(self.model.epoch)
        r, v = now @ self.frame - sun, moving @ self.frame - drift
        size, h, tilt = np.linalg.norm(r), np.cross(r, v), K.OBLIQUITY
        a, e = 1 / (2 / size - v @ v / MU), np.linalg.norm(np.cross(v, h) / MU - r / size)
        pole = np.array([h[0], h[1] * np.cos(tilt) + h[2] * np.sin(tilt), h[2] * np.cos(tilt) - h[1] * np.sin(tilt)]) / np.linalg.norm(h)
        out = dict(r=size, a=a, e=e, q=a * (1 - e), i=np.degrees(np.arccos(pole[2])), node=np.degrees(np.arctan2(pole[0], -pole[1])) % 360)
        return {k: round(float(x), 3) for k, x in out.items()}

    def at(self, tai: np.ndarray) -> pd.DataFrame:
        """Predicted places (deg) and the half-axes of their 95% regions (arcsec)."""
        return pd.DataFrame(predict(self.model, self.frame, self.orbit, np.atleast_1d(tai), SIGMA))

    def on_path(self, seen: np.ndarray) -> np.ndarray:
        """Which rows (MJD, RA, Dec) lie on the orbit."""
        days = np.arange(seen[:, 0].min() - 20, seen[:, 0].max() + 20, 10.0)
        path = self.at(days)
        ra, dec = np.interp(seen[:, 0], days, np.unwrap(path.ra, period=360)), np.interp(seen[:, 0], days, path.dec)
        near = np.flatnonzero(V.apart(ra, dec, seen[:, 1], seen[:, 2]) < .05)
        if not len(near):
            return near
        p = self.at(seen[near, 0])
        off = 3600 * V.apart(p.ra.values, p.dec.values, seen[near, 1], seen[near, 2])
        return near[off < np.minimum(p.major.values, FARTHEST) + SAME]


def within(rows: np.ndarray, names: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    ok = (rows[:, 0] > SPAN[0]) & (rows[:, 0] < SPAN[1])
    return rows[ok], names[ok]


def unlinked(area: tuple[float, float, float, float]) -> tuple[np.ndarray, np.ndarray]:
    """The MPC's unlinked detections in an RA/Dec box: (MJD, RA, Dec) and their names with the station."""
    rows, names = [], []
    with gzip.open(UNLINKED, "rt", errors="replace") as f:
        for line in f:
            if line[44:45] != "-" or not (area[2] - 1 < -float(line[45:47] or 0) < area[3] + 1) or line[14] in "sSrRvVxX":
                continue
            got = detection(line)
            if got and area[0] < got[1] < area[1] and area[2] < got[2] < area[3]:
                rows.append(got[:3])
                names.append(line[5:12].strip() + "@" + line[77:80])
    return within(np.array(rows), np.array(names))


def posted(objects: list[X.Tracked]) -> tuple[np.ndarray, np.ndarray]:
    """Every detection posted to Skydex: (MJD, RA, Dec) and its object's names."""
    return within(np.concatenate([np.c_[o.mjd, o.ra, o.dec] for o in objects]), np.repeat([o.label for o in objects], [len(o.mjd) for o in objects]))


def tables() -> pd.DataFrame:
    """Orbits in the tables of Skydex entries: entry, name, a, inclination, node, and e where given."""
    columns = dict(a=("a", "a_au"), i=("i", "inc", "incl", "inclination", "i_deg", "inc_deg", "inclination_deg"),
                   node=("node", "om", "node_deg", "raan", "ascending_node", "node_ecl_deg", "omega_deg"), e=("e", "ecc", "eccentricity"))
    labels = [k.lower() for k in X.LABELS]
    out = []
    code = SKYDEX / "findings" / "code"
    for path in sorted(code.rglob("*")):
        if path.suffix not in (".csv", ".json") or path.stat().st_size > 2e7:
            continue
        try:
            rows = X.table_rows(json.loads(path.read_text(errors="replace"))) if path.suffix == ".json" else pd.read_csv(path, comment="#", low_memory=False).to_dict("records")
        except (ValueError, RecursionError):
            continue
        for row in rows:
            low = {str(k).lower(): v for k, v in row.items()}
            values = [X.number(next((low[k] for k in keys if k in low), None)) for keys in columns.values()]
            if None not in values[:3]:
                name = next((low[k] for k in labels if low.get(k)), next(iter(row.values())))
                out.append((path.relative_to(code).parts[0], str(name), *values))
    return pd.DataFrame(out, columns=["entry", "name", *columns])


def similar_orbits(elements: dict, orbits: pd.DataFrame) -> pd.DataFrame:
    """Orbits with nearly this plane and size. Unrelated objects share these too, so this alone never makes a lead known."""
    pole = lambda i, node: np.stack([np.sin(np.radians(i)) * np.sin(np.radians(node)), -np.sin(np.radians(i)) * np.cos(np.radians(node)), np.cos(np.radians(i))], -1)
    apart = np.degrees(np.arccos(np.clip(pole(orbits.i.values, orbits.node.values) @ pole(elements["i"], elements["node"]), -1, 1)))
    return orbits[(apart < ALIKE[0]) & (np.abs(orbits.a / elements["a"] - 1) < ALIKE[1])]


def verdict(lead: Lead, seen: np.ndarray) -> tuple[str, float | None]:
    """Whether an object posted at these (MJD, RA, Dec) is the lead, and how far from its path it was (deg, median)."""
    seen = seen[(seen[:, 0] > SPAN[0]) & (seen[:, 0] < SPAN[1])]
    if not len(seen):
        return UNSETTLED, None
    p = lead.at(seen[:, 0])
    off, region = 3600 * V.apart(p.ra.values, p.dec.values, seen[:, 1], seen[:, 2]), p.major.values + SAME
    middle = round(float(np.median(off)) / 3600, 3)
    if np.mean(off < np.minimum(region, FARTHEST + SAME)) > .5:
        return SAME_OBJECT, middle
    return (DIFFERENT if np.mean(off > ELSEWHERE * region) > .5 else UNSETTLED), middle


def look_alikes(lead: Lead, elements: dict, orbits: pd.DataFrame, objects: list[X.Tracked]) -> list[dict]:
    """Posted objects with a similar orbit, each settled by where it was seen, not by its orbit."""
    near = similar_orbits(elements, orbits)
    out = []
    for name, rows in near.groupby(near["name"].map(X.plain)):
        entries = set(rows.entry)
        seen = [np.c_[o.mjd, o.ra, o.dec] for o in objects if o.entries & entries and name in map(X.plain, o.names)]
        answer, apart = verdict(lead, np.concatenate(seen) if seen else np.empty((0, 3)))
        e = rows.e.dropna()
        out.append(dict(name=rows["name"].iloc[0], entries=sorted(entries), verdict=answer, degrees_from_path=apart, e=float(e.iloc[0]) if len(e) else None))
    return out


def compared(x: dict, d: pd.DataFrame, cat: dict, others: dict, orbits: pd.DataFrame, objects: list[X.Tracked]) -> dict:
    lead = Lead.of(d)
    if lead is None:
        return dict(x, bound=False, known=[])
    v = float(np.mean(d.mag_auto - d["filter"].map(COLOUR).astype(float)))
    au = float(1 / lead.orbit.state[4])
    near = [m for m in K.matches(cat, d.tai.values, d.ra.values, d.dec.values, count=3) if m["drift"] < DRIFT]
    elements = lead.elements()
    on = {}
    for source, (seen, names) in others.items():
        got, count = np.unique(names[lead.on_path(seen)], return_counts=True)
        on[source] = dict(zip(got.tolist(), count.tolist()))
    return dict(x, au=round(au, 2), H=round(v - 10 * np.log10(au), 2), V=round(v, 2), bound=bool(lead.orbit.bound), chi2=round(float(lead.orbit.residual_chi2), 1),
                freedom=2 * len(d) - 6, days=round(float(np.ptp(d.tai)), 1), known=near, elements=elements, look_alikes=look_alikes(lead, elements, orbits, objects), **on)


def main(name: str) -> None:
    area = AREAS[name]()
    d, links = cleaned(area), links_of(area)
    cat, orbits, objects = K.catalogue(least=1.5), tables(), X.load(SKYDEX)
    box = d.ra.min() - 5, d.ra.max() + 5, d.dec.min() - 5, d.dec.max() + 5
    others = dict(unlinked=unlinked(box), skydex=posted(objects))
    out = []
    for x in links:
        out.append(compared(x, d.iloc[x["rows"]].sort_values("tai"), cat, others, orbits, objects))
        shown = {k: out[-1][k] for k in SHOWN if k in out[-1]}
        print(len(out) - 1, shown, [(m["name"], m["offset"], m["drift"]) for m in out[-1]["known"]], flush=True)
    (folder(area) / "leads.json").write_text(json.dumps(out))


if __name__ == "__main__":
    main(sys.argv[1])
