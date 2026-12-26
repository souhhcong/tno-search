"""Compare linked Rubin alerts with every distant object in a local copy of the MPC orbit catalogue.

    .venv/bin/python -B -m scripts.rubin.known_catalogue [known | near]     # near: the links of near_search

Reads data/rubin/mpc/MPCORB.DAT.gz (public, minorplanetcenter.net/iau/MPCORB). No position leaves this machine.
Links are the four-night ones at 40-130 AU from survey_merge's near-band run, with steady brightness. Links of known
TNOs from the same run, whose designation Rubin gives, test the matching.

Catalogue orbits are carried from their epoch by the Sun's pull alone, about an arcsecond over a year for a TNO.
A match must follow the object: the offset may be large for an old, uncertain orbit, but it must barely change from
night to night (`drift`). For an object seen for a few weeks only, that is not enough: `joint_chi2` fits one bound orbit
to the link and to three positions from the object's own observed arc. Right pairs give under 6, wrong ones thousands.
"""
from __future__ import annotations

import gzip
import json
import sys
from pathlib import Path

import numpy as np

from scripts.rubin import survey_link as S

CATALOGUE = S.ROOT / "data" / "rubin" / "mpc" / "MPCORB.DAT.gz"
RUN = S.OUT / "merge_win_gpu_dev"
OUT = S.OUT / "inner_dev" / "known_catalogue.json"
NEAR, FAR = 40.0, 130.0         # AU, links compared
MIN_AXIS = 20.0                 # AU, semi-major axis of catalogue objects kept
REACH = 3600.0                  # arcsec, farthest offset listed
OBLIQUITY = np.radians(84381.448 / 3600)
GM = 0.0002959122082855911      # AU^3 / day^2
LIGHT = 173.1446326847          # AU / day


def packed_date(text: str) -> float:
    """MJD (TT) of an MPC packed date such as K26CL = 2026 December 21."""
    from astropy.time import Time

    digit = lambda c: int(c) if c.isdigit() else ord(c) - 55
    return Time(f"{digit(text[0])}{text[1:3]}-{digit(text[3]):02d}-{digit(text[4]):02d}", scale="tt").mjd


def catalogue(path: Path = CATALOGUE, least: float = MIN_AXIS) -> dict:
    rows, dates = [], {}
    with gzip.open(path, "rt", errors="replace") as f:
        for line in f:
            if line.startswith("-----"):
                break
        for line in f:
            try:
                axis = float(line[92:103])
            except ValueError:
                continue
            if axis < least:
                continue
            day = dates.setdefault(line[20:25], None) or packed_date(line[20:25])
            dates[line[20:25]] = day
            rows.append((line[166:194].strip(), line[:7].strip(), float(line[8:13].strip() or "nan"), day,
                         *(float(line[a:b]) for a, b in ((26, 35), (37, 46), (48, 57), (59, 68), (70, 79))), axis,
                         line[123:126].strip(), line[127:136].strip(), line[194:202].strip()))
    names = ("name", "packed", "H", "epoch", "M", "peri", "node", "incl", "e", "a", "oppositions", "arc", "last")
    return {k: np.array(v) for k, v in zip(names, zip(*rows))}


def heliocentric(cat: dict, mjd) -> np.ndarray:
    """Equatorial J2000 positions (AU) of catalogue objects at mjd (one time, or one per object)."""
    mean = np.radians(cat["M"]) + np.sqrt(GM / cat["a"] ** 3) * (mjd - cat["epoch"])
    mean, e = np.mod(mean + np.pi, 2 * np.pi) - np.pi, cat["e"]
    E = np.where(e > .8, np.pi * np.sign(mean), mean)
    for _ in range(60):
        E = E - (E - e * np.sin(E) - mean) / (1 - e * np.cos(E))
    x, y = cat["a"] * (np.cos(E) - e), cat["a"] * np.sqrt(1 - e * e) * np.sin(E)
    w, o, i = (np.radians(cat[k]) for k in ("peri", "node", "incl"))
    cw, sw, co, so, ci, si = np.cos(w), np.sin(w), np.cos(o), np.sin(o), np.cos(i), np.sin(i)
    X = x * (co * cw - so * sw * ci) - y * (co * sw + so * cw * ci)
    Y = x * (so * cw + co * sw * ci) - y * (so * sw - co * cw * ci)
    Z = x * sw * si + y * cw * si
    c, s = np.cos(OBLIQUITY), np.sin(OBLIQUITY)
    return np.stack([X, c * Y - s * Z, s * Y + c * Z], axis=-1)


def offsets(cat: dict, mjd_tai: float, ra: float, dec: float) -> tuple[np.ndarray, np.ndarray]:
    """Arcsec east and north from the detection to each catalogue object, and its distance from Rubin (AU)."""
    from astropy.coordinates import get_body_barycentric
    from astropy.time import Time

    from scripts.common.rubin_orbit import site_position
    from scripts.rubin.rubin_link import AS, basis

    tdb, site = site_position("X05", mjd_tai)
    sun = get_body_barycentric("sun", Time(tdb, format="mjd", scale="tdb"), ephemeris="builtin").xyz.to_value("AU")
    at = heliocentric(cat, tdb) + sun - site
    for _ in range(2):
        at = heliocentric(cat, tdb - np.linalg.norm(at, axis=1) / LIGHT) + sun - site
    local = at @ basis(ra, dec).T
    front = np.where(local[:, 2] > 0, local[:, 2], np.nan)
    return AS * local[:, :2] / front[:, None], np.linalg.norm(at, axis=1)


def matches(cat: dict, mjd: np.ndarray, ra: np.ndarray, dec: np.ndarray, count: int = 3) -> list[dict]:
    """Catalogue objects near the first detection, steadiest offset first."""
    first, _ = offsets(cat, mjd[0], ra[0], dec[0])
    near = np.flatnonzero(np.linalg.norm(first, axis=1) < REACH)
    part = {k: v[near] for k, v in cat.items()}
    if not len(near):
        return []
    path, away = zip(*(offsets(part, *d) for d in zip(mjd, ra, dec)))
    path = np.array(path)
    drift = np.linalg.norm(path - path.mean(axis=0), axis=2).max(axis=0)
    size = np.linalg.norm(path, axis=2).mean(axis=0)
    return [dict(name=str(part["name"][k]), offset=round(float(size[k]), 1), drift=round(float(drift[k]), 2),
                 distance_au=round(float(away[0][k]), 1), a=round(float(part["a"][k]), 1),
                 mag=round(float(part["H"][k] + 10 * np.log10(away[0][k])), 1), oppositions=str(part["oppositions"][k]),
                 arc=str(part["arc"][k]), last=str(part["last"][k])) for k in np.argsort(drift)[:count]]


def own_arc(cat: dict, name: str) -> list:
    """Start, middle and end of a one-season object's observed arc, as positions seen from Rubin (0.2 arcsec)."""
    from astropy.time import Time

    from scripts.rubin.rubin_backsearch import Detection

    k = int(np.flatnonzero(cat["name"] == name)[0])
    part = {key: v[k:k + 1] for key, v in cat.items()}
    last, days = str(part["last"][0]), float(str(part["arc"][0]).removesuffix(" days"))
    end = Time(f"{last[:4]}-{last[4:6]}-{last[6:]}").mjd + .3
    return [Detection(t, *direction(part, t), .2, f"mpc{t:.0f}") for t in end - np.array([1., .5, 0.]) * days]


def direction(one: dict, mjd_tai: float) -> tuple[float, float]:
    """RA and Dec (deg) of a one-object catalogue seen from Rubin."""
    from astropy.coordinates import get_body_barycentric
    from astropy.time import Time

    from scripts.common.rubin_orbit import site_position

    tdb, site = site_position("X05", mjd_tai)
    sun = get_body_barycentric("sun", Time(tdb, format="mjd", scale="tdb"), ephemeris="builtin").xyz.to_value("AU")
    away = 0.
    for _ in range(4):
        at = (heliocentric(one, tdb - away / LIGHT) + sun - site)[0]
        away = np.linalg.norm(at)
    x, y, z = at / away
    return float(np.degrees(np.arctan2(y, x)) % 360), float(np.degrees(np.arcsin(z)))


def joint_chi2(cat: dict, name: str, detections: list) -> float | None:
    """Chi-square of one orbit through a link's detections and a one-season catalogue object's own arc."""
    from scripts.rubin.rubin_backsearch import fit

    got = fit(own_arc(cat, name) + detections, "cpu")
    return None if got is None else float(got[2].residual_chi2)


def links(files: list[Path], nearest: float) -> list[dict]:
    from scripts.rubin.inner_search import links_of

    patches = [dict(p, index=p["patch"]) for p in (json.loads(f.read_text()) for f in files)]
    return [x for x in links_of(patches, 4) if nearest <= x["distance_au"] < FAR and x["brightness_p"] >= S.P_MIN]


RUNS = dict(known=(sorted(RUN.glob("patch*_known.json")), NEAR, OUT),
            near=(sorted((S.OUT / "near_dev").glob("patch*_pos.json")), 25.0, S.OUT / "near_dev" / "known_catalogue.json"))


def main(run: str = "known") -> None:
    import pyarrow.compute as pc
    import pyarrow.parquet as pq

    files, nearest, path = RUNS[run]
    found = links(files, nearest)
    ids = [int(i) for x in found for i in x["ids"]]
    t = pq.read_table(S.OUT / "input.parquet", columns=["diaSourceId", "midpointMjdTai", "ra", "dec", "psfFlux", "band", "ssObjectId"],
                      filters=pc.field("diaSourceId").isin(ids)).to_pydict()
    row = {s: k for k, s in enumerate(t["diaSourceId"])}
    cat = catalogue()
    print(len(cat["a"]), "catalogue objects with a >=", MIN_AXIS, "AU", flush=True)
    out = []
    for x in found:
        k = sorted((row[int(i)] for i in x["ids"]), key=lambda k: t["midpointMjdTai"][k])
        mjd, ra, dec = (np.array([t[c][j] for j in k]) for c in ("midpointMjdTai", "ra", "dec"))
        rubin = sorted({S.unpack_id(t["ssObjectId"][j]) for j in k if t["ssObjectId"][j]})
        mag = float(np.median([31.4 - 2.5 * np.log10(t["psfFlux"][j]) - S.COLOUR.get(t["band"][j], 0) for j in k]))
        out.append(dict(x, rubin_name=rubin, days=round(float(np.ptp(mjd)), 1), mjd=round(float(mjd[0]), 3), r_mag=round(mag, 1),
                        matches=matches(cat, mjd, ra, dec)))
    path.write_text(json.dumps(out, indent=1))
    for x in sorted(out, key=lambda x: (not x["rubin_name"], -x["nights"])):
        best = "; ".join(f"{m['name']} off {m['offset']}\" drift {m['drift']}\" {m['distance_au']} AU V{m['mag']} opp {m['oppositions']} arc {m['arc']} last {m['last']}"
                         for m in x["matches"][:2])
        print(x["patch"], ",".join(x["rubin_name"]) or "-", f"{x['nights']}n {x['days']}d {x['distance_au']} AU r{x['r_mag']} chi {x['chi']} |", best)


if __name__ == "__main__":
    main(*sys.argv[1:])
