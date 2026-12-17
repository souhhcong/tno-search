"""Time the 180-2000 AU linker on a synthetic copy of a dense patch: real detection times, random positions.

    .venv/bin/python -B -m scripts.rubin.survey_bench --patch 1768 --fractions 0.02 0.05 0.1 0.2 --device cpu

Only the times and nightly counts of the patch's candidate detections are read. Positions are uniform random in
the patch square, so no real sky is linked and nothing about real links is learned. Writes
data/rubin/survey_link/bench_<device>/patch<N>_min<M>[_near].json.
"""
from __future__ import annotations

import argparse
import json
import time

import numpy as np

from scripts.rubin import survey_link as S


def cadence(index: int) -> tuple[float, float, np.ndarray, np.ndarray]:
    """Patch centre, and the MJD and dayObs of every candidate detection inside it (any split)."""
    import pyarrow.parquet as pq

    r0, d0 = S.patch_centres()[index]
    t = pq.read_table(S.OUT / "input.parquet", columns=["ra", "dec", "midpointMjdTai", "day", "one_night", "flagged",
                                                         "ssObjectId", "isNegative"])
    c = t["one_night"].to_numpy(zero_copy_only=False) & ~t["flagged"].to_numpy(zero_copy_only=False) & \
        (t["ssObjectId"].to_numpy() == 0) & ~t["isNegative"].to_numpy(zero_copy_only=False)
    col = {"ra": t["ra"].to_numpy()[c], "dec": t["dec"].to_numpy()[c]}
    idx = S.patch_rows(col, r0, d0)
    return r0, d0, t["midpointMjdTai"].to_numpy()[c][idx], t["day"].to_numpy()[c][idx]


def synthetic(r0, d0, mjd, day, fraction, rng):
    """Keep `fraction` of the detections at random; give each a uniform random position in the patch."""
    keep = rng.random(len(mjd)) < fraction
    n = int(keep.sum())
    x, y = rng.uniform(-S.PATCH / 2, S.PATCH / 2, (2, n))
    # Tangent plane (deg) back to RA/Dec about the patch centre.
    a0, dd0 = np.radians(r0), np.radians(d0)
    xr, yr = np.radians(x), np.radians(y)
    rho = np.hypot(xr, yr)
    c = np.arctan(rho)
    dec = np.arcsin(np.cos(c) * np.sin(dd0) + np.where(rho > 0, yr * np.sin(c) * np.cos(dd0) / np.maximum(rho, 1e-300), 0))
    ra = a0 + np.arctan2(xr * np.sin(c), rho * np.cos(dd0) * np.cos(c) - yr * np.sin(dd0) * np.sin(c))
    ids = np.arange(n, dtype=np.int64) + 1
    return np.degrees(ra) % 360, np.degrees(dec), mjd[keep], day[keep], ids


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--patch", type=int, default=1768)
    ap.add_argument("--fractions", type=float, nargs="+", default=[0.02, 0.05, 0.1, 0.2])
    ap.add_argument("--min-nights", type=int, default=4)
    ap.add_argument("--near", action="store_true", help="25-180 AU band, as the known-TNO control")
    ap.add_argument("--limit", type=float, default=1800, help="seconds; stop raising the density after a run this long")
    ap.add_argument("--device", choices=["cpu", "metal"], required=True)
    a = ap.parse_args()
    (S.OUT / f"bench_{a.device}").mkdir(parents=True, exist_ok=True)
    r0, d0, mjd, day = cadence(a.patch)
    print(f"patch {a.patch} ({r0:.1f}, {d0:+.1f}): {len(mjd)} detections on {len(np.unique(day))} nights", flush=True)
    rows = []
    for f in a.fractions:
        rng = np.random.default_rng(np.random.SeedSequence([S.SEED, a.patch, int(f * 1e6)]))
        ra, dec, m, d, ids = synthetic(r0, d0, mjd, day, f, rng)
        nights, _ = S.build_nights(ra, dec, m, d, ids, r0, d0)
        start = time.time()
        links = S.search(nights, a.device, a.min_nights, a.near)
        sec = time.time() - start
        rows.append(dict(fraction=f, detections=len(ra), nights=len(nights), seconds=round(sec, 1), links=len(links),
                         per_deg2_night=round(len(ra) / len(nights) / S.PATCH ** 2, 1)))
        print(rows[-1], flush=True)
        (S.OUT / f"bench_{a.device}" / f"patch{a.patch}_min{a.min_nights}{'_near' if a.near else ''}.json").write_text(json.dumps(dict(patch=a.patch, min_nights=a.min_nights, near=a.near,
                                                                           rows=rows), indent=1))
        if sec > a.limit:
            break


if __name__ == "__main__":
    main()
