"""Rubin alerts along the ecliptic from Fink's public cone search, then a search for slow movers in them.

    .venv/bin/python -B -m scripts.rubin.fink_fields fetch               # 2 deg cones, one request at a time, resumable
    .venv/bin/python -B -m scripts.rubin.fink_fields link --device cpu   # faint alerts, 180-2000 AU, with night-shuffle controls

The cone search returns one row per Rubin object. An object beyond 180 AU moves less than 1 arcsec between
the two visits of one night, so it shows up as one new object per night (one or two detections). Rows with
more than two detections are fixed sources and are dropped. No login and no images. Responses are kept
gzipped in data/rubin/fink_fields/.
"""
from __future__ import annotations

import argparse
import gzip
import json
import math
import time
from collections import defaultdict
from itertools import combinations
from pathlib import Path

import numpy as np

API = "https://api.lsst.fink-portal.org/api/v1/conesearch"
OUT = Path(__file__).resolve().parents[2] / "data" / "rubin" / "fink_fields"
COLUMNS = ",".join("r:" + k for k in ("diaObjectId diaSourceId nDiaSources visit midpointMjdTai ra dec raErr decErr band "
                                      "psfFlux psfFluxErr snr reliability isNegative ssObjectId").split())
RADIUS = 7200  # arcsec; 2 deg cones answer in about 15 s
EPS = math.radians(23.4393)
FAINT_SNR = 10.0
SEED = 20261215


def fields() -> list[tuple[str, float, float]]:
    """Cone centres on the ecliptic every 3.5 deg of RA from 270 to 60 deg (night sky June-December 2026)."""
    out = []
    for ra in np.arange(270.0, 420.0 + 1e-9, 3.5):
        a = ra % 360
        dec = math.degrees(math.atan(math.sin(math.radians(a)) * math.tan(EPS)))
        out.append((f"ecl{a:05.1f}", float(a), round(dec, 4)))
    return out


def fetch() -> None:
    import requests

    OUT.mkdir(parents=True, exist_ok=True)
    s = requests.Session()
    s.trust_env = False
    log = OUT / "log.jsonl"
    for name, ra, dec in fields():
        path = OUT / f"{name}.json.gz"
        if path.is_file():
            continue
        t = time.perf_counter()
        resp = s.get(API, params=dict(ra=ra, dec=dec, radius=RADIUS, columns=COLUMNS, **{"output-format": "json"}),
                     timeout=(10, 600))
        sec = time.perf_counter() - t
        if not resp.ok or not resp.text.startswith("["):
            print(name, resp.status_code, resp.text[:200], flush=True)
            time.sleep(10)
            continue
        rows = resp.json()
        path.write_bytes(gzip.compress(resp.content))
        with log.open("a") as f:
            print(json.dumps(dict(name=name, ra=ra, dec=dec, radius=RADIUS, rows=len(rows), seconds=round(sec, 2),
                                  date=resp.headers.get("Date"))), file=f)
        print(f"{name} ({ra:.1f}, {dec:+.2f}): {len(rows)} objects, {sec:.1f} s", flush=True)
        time.sleep(2)


def load(name: str) -> list[dict]:
    return json.loads(gzip.decompress((OUT / f"{name}.json.gz").read_bytes()))


def movers(rows: list[dict], faint: bool) -> list[dict]:
    keep = []
    for r in rows:
        if r["r:psfFlux"] <= 0 or r["r:isNegative"] or r["r:nDiaSources"] > 2:
            continue
        if faint and r["r:snr"] >= FAINT_SNR:
            continue
        keep.append(r)
    return keep


def night_of(r: dict) -> str:
    return str(r["r:visit"])[:8]


def build(rows: list[dict], ra: float, dec: float):
    """Nights in time order on a gnomonic plane about the cone centre."""
    from scripts.rubin.rubin_link import Night, basis, observer, project

    frame = basis(ra, dec)
    groups = defaultdict(list)
    for r in rows:
        groups[night_of(r)].append(r)
    t0 = min(r["r:midpointMjdTai"] for r in rows)
    nights = []
    for day in sorted(groups):
        rr = groups[day]
        t = np.array([r["r:midpointMjdTai"] for r in rr])
        u, ix = np.unique(t, return_inverse=True)
        xy = project(np.array([basis(r["r:ra"], r["r:dec"])[2] for r in rr]) @ frame.T)
        nights.append(Night(xy, t - t0, observer(u, frame)[ix], np.array([r["r:diaSourceId"] for r in rr], dtype=np.int64)))
    return frame, t0, nights


def windows(nights: list, span: float = 20.0, late_span: float = 150.0, most: int = 6):
    """Early: up to `most` nights within `span` days, starting at each night. Late: the nights after, within late_span."""
    for i, first in enumerate(nights):
        early = [n for n in nights[i:] if n.t.min() - first.t.min() <= span][:most]
        if len(early) < 3:
            continue
        end = early[-1].t.max()
        late = [n for n in nights[i + len(early):] if n.t.min() - first.t.min() <= late_span][:most]
        yield early, late


def shuffled(nights: list, rng: np.random.Generator) -> list:
    """Whole nights reassigned to other nights' times and observer positions: no real mover survives."""
    from scripts.rubin.rubin_link import Night

    order = rng.permutation(len(nights))
    while len(nights) > 1 and np.any(order == np.arange(len(nights))):
        order = rng.permutation(len(nights))
    out = []
    for n, j in zip(nights, order):
        o = nights[j]
        out.append(Night(o.xy, np.full(len(o.t), np.median(n.t)), np.tile(np.median(n.earth, axis=0), (len(o.t), 1)), o.ids))
    return out


def search(nights: list, device: str, min_nights: int) -> dict:
    from scripts.rubin.rubin_link import link

    found = {}
    for early, late in windows(nights):
        if len(early) < min_nights:
            continue
        try:
            for seed, best in link(early, late or [], device=device, min_nights=min_nights):
                key = tuple(sorted(best.ids))
                if key not in found or len(best.ids) > len(found[key].ids):
                    found[key] = best
        except ValueError:
            continue
    # keep links that share no detection with a longer or better link
    out, used = [], set()
    for f in sorted(found.values(), key=lambda f: (-len(f.ids), f.chi)):
        if used.intersection(f.ids):
            continue
        used.update(f.ids)
        out.append(f)
    return out


def link_all(device: str, shuffles: int) -> None:
    rng = np.random.default_rng(SEED)
    report = dict(seed=SEED, faint_snr=FAINT_SNR, shuffles=shuffles, fields={})
    for name, ra, dec in fields():
        if not (OUT / f"{name}.json.gz").is_file():
            continue
        rows = load(name)
        cell = dict(objects=len(rows))
        for label, faint in (("faint", True), ("all", False)):
            mv = movers(rows, faint)
            if len(mv) < 10:
                continue
            frame, t0, nights = build(mv, ra, dec)
            cell[label] = dict(detections=len(mv), nights=len(nights),
                               night_list=[night_of_t(n, t0) for n in nights])
            for m in (3, 4):
                links = search(nights, device, m)
                ctrl = [len(search(shuffled(nights, rng), device, m)) for _ in range(shuffles)]
                cell[label][f"min{m}"] = dict(
                    links=[dict(ids=[str(i) for i in f.ids], nights=len(f.ids), distance_au=round(f.distance, 1),
                                chi=round(f.chi, 2), t0=t0) for f in links],
                    control_links=ctrl)
        report["fields"][name] = cell
        f, a = cell.get("faint", {}), cell.get("all", {})
        print(f"{name}: {len(rows)} objects | faint {f.get('detections', 0)} on {f.get('nights', 0)} nights, links "
              f"{len(f.get('min3', {}).get('links', []))}/{len(f.get('min4', {}).get('links', []))} (3/4 nights), controls "
              f"{sum(f.get('min3', {}).get('control_links', []))}/{sum(f.get('min4', {}).get('control_links', []))} | all "
              f"{a.get('detections', 0)}, links {len(a.get('min3', {}).get('links', []))}/{len(a.get('min4', {}).get('links', []))}, "
              f"controls {sum(a.get('min3', {}).get('control_links', []))}/{sum(a.get('min4', {}).get('control_links', []))}",
              flush=True)
        (OUT / "links.json").write_text(json.dumps(report, indent=1))


def night_of_t(n, t0: float) -> str:
    from astropy.time import Time

    return Time(t0 + float(np.median(n.t)), format="mjd", scale="tai").utc.iso[:10]


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("what", choices=("fetch", "link"))
    ap.add_argument("--device", choices=["cpu"])
    ap.add_argument("--shuffles", type=int, default=10)
    a = ap.parse_args()
    if a.what == "fetch":
        fetch()
    else:
        if a.device != "cpu":
            raise SystemExit("the catalogue linker runs on the CPU; pass --device cpu")
        link_all(a.device, a.shuffles)
