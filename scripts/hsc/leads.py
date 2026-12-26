"""Compare the links of deep_search with known objects and with Subaru detections the MPC could not link. All local.

    .venv/bin/python -B -m scripts.hsc.leads [NIGHTS]      # links of NIGHTS nights or more (4)

Reads the MPC catalogue (every orbit beyond 1.5 AU, so slow-looking asteroids are caught too) and
data/planet_x2/hsc/deep23/itf_t09.txt, Subaru's lines of the MPC's unlinked file. A catalogue orbit is carried back seven
years by the Sun's pull alone, so its offset can be large, but a true match hardly drifts from night to night.
"""
from __future__ import annotations

import json
import sys

import numpy as np

from scripts.common.rubin_orbit import AS, basis
from scripts.hsc import deep_search as D
from scripts.rubin import known_catalogue as C

UNLINKED = D.OUT / "itf_t09.txt"
SAME = 2.0          # arcsec, a link's path and an unlinked detection
DRIFT = 2.0         # arcsec, change of a catalogue object's offset over the nights


def sky(place) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Time, RA and Dec (deg) of a link's nights."""
    p = np.array(place)
    ray = np.c_[p[:, :2] / AS, np.ones(len(p))] @ basis(*D.CENTRE)
    ray /= np.linalg.norm(ray, axis=1)[:, None]
    return p[:, 2], np.degrees(np.arctan2(ray[:, 1], ray[:, 0])) % 360, np.degrees(np.arcsin(ray[:, 2]))


def unlinked() -> tuple[np.ndarray, np.ndarray]:
    """Subaru's unlinked detections: (MJD, x, y) on the field's tangent plane in arcsec, and their names."""
    from astropy.time import Time

    rows, names = [], []
    with open(UNLINKED, errors="replace") as f:
        for line in f:
            if line[15:19] != "2019":
                continue
            try:
                day = float(line[23:32])
                ra = 15 * (int(line[32:34]) + int(line[35:37]) / 60 + float(line[38:44]) / 3600)
                dec = (int(line[45:47]) + int(line[48:50]) / 60 + float(line[51:56]) / 3600) * (-1 if line[44] == "-" else 1)
            except ValueError:
                continue
            if abs(ra - D.CENTRE[0]) < 2 and abs(dec - D.CENTRE[1]) < 2:
                rows.append((Time(f"2019-{line[20:22]}-{int(day):02d}").mjd + day % 1, ra, dec))
                names.append(line[5:12].strip())
    rows = np.array(rows)
    return np.c_[rows[:, 0], D.project(D.unit(rows[:, 1], rows[:, 2]) @ basis(*D.CENTRE).T)], np.array(names)


def reported(place, seen: np.ndarray, names: np.ndarray) -> dict:
    """Unlinked detections on the link's path, by name: how many."""
    p = np.array(place)
    ok = (seen[:, 0] > p[0, 2] - .5) & (seen[:, 0] < p[-1, 2] + .5)
    at = np.c_[[np.interp(seen[ok, 0], p[:, 2], p[:, c]) for c in (0, 1)]].T
    near = (np.abs(seen[ok, 0][:, None] - p[:, 2]).min(1) < .3) & (np.linalg.norm(at - seen[ok, 1:], axis=1) < SAME)
    got, count = np.unique(names[ok][near], return_counts=True)
    return dict(zip(got.tolist(), count.tolist()))


def main(nights: int = 4) -> None:
    links = [x for x in json.loads((D.OUT / "real.json").read_text())["links"] if x["nights"] >= nights]
    known = {n for k in D.known(D.visits(), links) for n in k["links"]}
    cat, (seen, names) = C.catalogue(least=1.5), unlinked()
    out = []
    for n, x in enumerate(links):
        near = [m for m in C.matches(cat, *sky(x["place"]), count=2) if m["drift"] < DRIFT]
        out.append(dict(x, horizons=n in known, catalogue=near, unlinked=reported(x["place"], seen, names)))
        print(f"{n}: {x['nights']} nights {x['band']} {x['count']} mag {x['mag']} {x['distance_au']} AU p {x['p']}",
              "KNOWN" if n in known else "", [(m["name"], m["offset"], m["drift"]) for m in near], out[-1]["unlinked"], flush=True)
    (D.OUT / f"leads_{nights}.json").write_text(json.dumps(out))


if __name__ == "__main__":
    main(*map(int, sys.argv[1:]))
