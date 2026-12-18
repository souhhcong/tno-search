"""Link a synthetic deep-drilling patch with and without night_merge (exploratory, docs/rubin.md).

    .venv/bin/python -B -m scripts.rubin.ddf_bench --patch 382 --device metal [--timeout 600]

Only metadata of the patch is read: the times of its candidate detections (as survey_bench) and the times, observer
positions and footprints of the visits. Background positions are uniform random, so no real sky is linked. Movers
are bound objects at 180, 500 and 2000 AU (scripts.common.orbits.integrate_gravity), seen with probability 0.7 at
every visit whose footprint holds them, with 0.1" noise per axis. Each variant runs in its own process with a time
limit. Writes data/rubin/survey_link/ddf_bench/patch<N>.json.
"""
from __future__ import annotations

import argparse
import json
import math
import subprocess
import sys
import time

import numpy as np

from scripts.rubin import survey_link as S
from scripts.rubin.survey_bench import cadence, synthetic

DIST = (180.0, 500.0, 2000.0)
OUTDIR = S.OUT / "ddf_bench"


def movers(r0, d0, t_lo, t_hi, per, rng):
    from scripts.common.orbits import MU, PULLS, integrate_gravity

    vs = json.loads((S.OUT / "visit_stats.json").read_text())
    keys = [k for k in vs if t_lo <= vs[k]["mjd"] <= t_hi]
    gm = MU * sum(PULLS.values())
    ra, dec, mjd, ids, obj = [], [], [], [], []
    for di, dist in enumerate(DIST):
        for j in range(per):
            o = di * 1000 + j
            # Within 1 deg of the centre, so the whole track stays in the patch; redraw where no visit looks.
            cover = []
            while not cover:
                a0 = r0 + rng.uniform(-1, 1) / math.cos(math.radians(d0))
                b0 = d0 + rng.uniform(-1, 1)
                cell = int(S.cell_of(np.array([a0]), np.array([b0]))[0])
                cover = [k for k in keys if cell in vs[k]["cells"]]
            ref = cover[rng.integers(len(cover))]
            u0 = np.array([math.cos(math.radians(b0)) * math.cos(math.radians(a0)),
                           math.cos(math.radians(b0)) * math.sin(math.radians(a0)), math.sin(math.radians(b0))])
            p0 = np.array(vs[ref]["xyz"]) + dist * u0
            vdir = rng.normal(size=3)
            v0 = vdir / np.linalg.norm(vdir) * math.sqrt(2 * gm / np.linalg.norm(p0)) * rng.uniform(0, .95) ** (1 / 3)
            r, d = integrate_gravity(p0, v0, vs[ref]["tdb"], np.array([vs[k]["tdb"] for k in cover]),
                                     np.array([vs[k]["xyz"] for k in cover]))
            n = 0
            for k, rr, dd in zip(cover, r, d):
                if rng.random() >= S.KEEP or int(S.cell_of(np.array([rr]), np.array([dd]))[0]) not in vs[k]["cells"]:
                    continue
                n += 1
                ra.append(rr + rng.normal(0, .1 / 3600) / math.cos(math.radians(dd)))
                dec.append(dd + rng.normal(0, .1 / 3600))
                mjd.append(vs[k]["mjd"])
                ids.append(-(o * 100000 + n))
                obj.append(o)
    return np.array(ra), np.array(dec), np.array(mjd), np.array(ids, dtype=np.int64), np.array(obj)


def one(patch: int, device: str, merge: bool, per: int) -> dict:
    from scripts.rubin.fink_fields import windows
    from scripts.rubin.night_merge import merge as night_merge

    r0, d0, mjd, day = cadence(patch)
    rng = np.random.default_rng(np.random.SeedSequence([S.SEED, patch, 382382]))
    bra, bdec, bmjd, bday, bids = synthetic(r0, d0, mjd, day, 1.0, rng)
    mra, mdec, mmjd, mids, mobj = movers(r0, d0, mjd.min(), mjd.max(), per, rng)
    ra, dec = np.r_[bra, mra], np.r_[bdec, mdec]
    t = np.r_[bmjd, mmjd]
    nights, _ = S.build_nights(ra, dec, t, np.floor(t - 0.5).astype(np.int64), np.r_[bids, mids], r0, d0)
    per_night = {}
    for i in np.unique(mobj):
        days = np.floor(mmjd[mobj == i] - .5)
        per_night[int(i)] = dict(nights=len(np.unique(days)), most=int(np.unique(days, return_counts=True)[1].max()),
                                 best_window=S.best_window(sorted({int(x) for x in days})))
    start = time.time()
    members = {}
    if merge:
        nights, members = night_merge(nights)
    merge_s = time.time() - start
    links = S.search(nights, device, 4)
    sec = time.time() - start
    owner = {int(i): int(o) for i, o in zip(mids, mobj)}
    got = {}
    for f in links:
        ids = [x for i in f.ids for x in members.get(int(i), [int(i)])]
        objs = {owner.get(i, -1) for i in ids}
        if len(objs) == 1 and -1 not in objs and len(f.ids) >= 4:
            o = objs.pop()
            got[o] = max(got.get(o, 0), len(f.ids))
        elif objs - {-1}:
            got["mixed"] = got.get("mixed", 0) + 1
        elif len(f.ids) >= 4:
            got["chance"] = got.get("chance", 0) + 1
    eligible = [o for o, v in per_night.items() if v["best_window"] >= 4]
    return dict(patch=patch, merge=merge, device=device, detections=len(ra), mover_detections=len(mra),
                nights=len(nights), seconds=round(sec, 1), merge_seconds=round(merge_s, 2), links=len(links),
                eligible=len(eligible), recovered=sum(o in got for o in eligible), mixed=got.get("mixed", 0), chance=got.get("chance", 0),
                movers=per_night, found={str(k): v for k, v in got.items()},
                windows=sum(1 for _ in windows(nights)))


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--patch", type=int, default=382)
    ap.add_argument("--device", choices=["cpu", "metal"], required=True)
    ap.add_argument("--per", type=int, default=4, help="movers per distance")
    ap.add_argument("--timeout", type=float, default=600)
    ap.add_argument("--only", choices=["on", "off"], help=argparse.SUPPRESS)
    a = ap.parse_args()
    if a.only:
        print(json.dumps(one(a.patch, a.device, a.only == "on", a.per)))
        return
    OUTDIR.mkdir(parents=True, exist_ok=True)
    rows = []
    for m in ("on", "off"):
        cmd = [sys.executable, "-B", "-m", "scripts.rubin.ddf_bench", "--patch", str(a.patch), "--device", a.device,
               "--per", str(a.per), "--only", m]
        start = time.time()
        try:
            p = subprocess.run(cmd, capture_output=True, text=True, timeout=a.timeout, cwd=S.ROOT)
            if p.returncode:
                raise SystemExit(f"merge {m} failed:\n{p.stderr[-3000:]}")
            rows.append(json.loads(p.stdout.strip().splitlines()[-1]))
        except subprocess.TimeoutExpired:
            rows.append(dict(patch=a.patch, merge=m == "on", device=a.device, timed_out=True,
                             seconds=round(time.time() - start, 1)))
        print({k: v for k, v in rows[-1].items() if k not in ("movers", "found")}, flush=True)
        (OUTDIR / f"patch{a.patch}.json").write_text(json.dumps(rows, indent=1))


if __name__ == "__main__":
    main()
