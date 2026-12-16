"""Find real KBOs in the images on this Mac, in 2016 and other seasons, and measure where they really are.

    .venv/bin/python -B scripts/decam_multi_season/kbo_images.py
    .venv/bin/python -B scripts/decam_multi_season/kbo_images.py fetch LIST   # download the images named in LIST; ask first

For each object and season it stacks small cutouts centred on the full-gravity position (path_check.py),
then compares the place of the source with that position and with the fake simulator's. Nothing is
re-centred on the source. It uses only images already here and prints how many, so a thin row means
missing images. Objects and limits are chosen from the catalogue and headers, never from the pixels.
"""

from __future__ import annotations

import json
import os
import sys
from collections import defaultdict
from pathlib import Path

import numpy as np
sys.path.insert(0, str(next(p for p in Path(__file__).resolve().parents if p.name == "scripts")))
import codepaths; codepaths.add()  # noqa: E401,E402

REPO_ROOT = Path(__file__).resolve().parents[2]
sys.path[:0] = [str(REPO_ROOT / "scripts"), str(REPO_ROOT)]

from astropy.io import fits  # noqa: E402
from scipy import ndimage  # noqa: E402

from decam_multi_season import path_check as pc# noqa: E402
from known_query import ccd_wcs  # noqa: E402

DATA = REPO_ROOT / "data"
OUT = DATA / "decam_multi_season" / "bench" / "kbo_images.json"
E2 = (9.5, -43.998)  # sealed
HALF, STEP = 12.0, 0.25  # cutout half-size and pixel, arcsec
REACH = 5.0  # search radius for the source, arcsec
MIN_SNR = 7.0  # on one night
AGREE = 1.0  # arcsec between nights
FETCHED = DATA / "decam_multi_season" / "bench" / "kbo_raw"  # images only, no masks, so kept away from the folders that searches read
season = lambda mjd: int(np.floor((mjd - 56800.0) / 365.25)) + 2014  # noqa: E731


def local_images() -> dict[str, tuple[list, dict[str, Path]]]:
    """Exposure -> (headers of every CCD, CCDs on disk)."""
    chips, headers = defaultdict(dict), {}
    for folder, _, names in os.walk(DATA):
        for n in names:
            if n.endswith("_img.fits"):
                key, ccd = n[: -len("_img.fits")].rsplit("_", 1)
                if not (p := chips[key].get(ccd)) or not p.exists():
                    chips[key][ccd] = Path(folder) / n
            elif n.endswith("_hdr.json"):
                headers.setdefault(n[: -len("_hdr.json")], Path(folder) / n)
    here = {k: {c: p for c, p in v.items() if p.exists()} for k, v in chips.items()}  # links can point to files moved to Drive
    gone = sum(len(v) for v in chips.values()) - sum(len(v) for v in here.values())
    print(f"{gone} CCD images are links to files that are not on this Mac, skipped")
    return {k: (json.loads(headers[k].read_text()), v) for k, v in here.items() if v and k in headers}


def fetch(listing: Path, dry: bool = False) -> None:
    """Download the listed CCD images from the public archive into FETCHED."""
    from concurrent.futures import ThreadPoolExecutor

    import cross_archive as ca
    from archive_pool import ArchivePool
    from field_search import Field
    from image_cache import Cache

    cache, plan, kept = Cache(), {}, {}
    for line in dict.fromkeys(listing.read_text().split()):
        link = REPO_ROOT / line
        real = Path(cache.target(link)) if link.is_symlink() else Path(line)
        if any(part.lower() == "e2" for part in real.parts):
            raise SystemExit("E2 is sealed")
        key, ccd = real.name[: -len("_img.fits")].rsplit("_", 1)
        rows = kept.setdefault(str(real.parent), None)
        if rows is None:
            try:
                rows = cache.archive_plan(str(real.parent))
            except KeyError:
                rows = []
            kept[str(real.parent)] = rows
        if not any(r[0] == key for r in rows) and (near := link.parent / "plan.json").is_file():
            rows = json.loads(near.read_text())
        row = next((r for r in rows if r[0] == key), None)
        want = next((w for w in row[3] if w[1] == ccd), None) if row else None
        if want is None:
            print(f"no archive record for {line}, left out")
            continue
        plan.setdefault(key, [key, row[1], row[2], []])[3].append(want)
    jobs = [j for j in ca.build_jobs(list(plan.values()), FETCHED) if j[1] == "img"]
    print(f"{sum(len(j[3]) for j in jobs)} images of {len(plan)} exposures to download into {FETCHED.relative_to(REPO_ROOT)}", flush=True)
    if dry or not jobs:
        return
    field = Field.__new__(Field)
    field.root, field.raw = FETCHED, FETCHED
    with ArchivePool(per_host=ca.PER_HOST) as pool, ThreadPoolExecutor(6) as run:
        list(run.map(lambda j: field.retrieve(*j, pool=pool), jobs))


def find_objects(images: dict) -> dict[str, dict]:
    """Catalogue objects whose full-gravity position lands well inside a CCD on disk."""
    cat = fits.open(pc.CATALOGUE / "des_orbits.fits")[1].data
    keys = list(images)
    mjd = np.array([h["MJD-OBS"] + 0.5 * float(h["EXPTIME"]) / 86400.0 for h in (images[k][0][0] for k in keys)])
    wcs = {}
    for k in keys:
        for h in images[k][0][1:]:
            if h.get("EXTNAME") in images[k][1] and h.get("NAXIS1"):
                w, nx, ny = ccd_wcs(h)
                wcs[k, h["EXTNAME"]] = w, nx, ny, w.all_pix2world([[nx / 2, ny / 2]], 0)[0]
    centre = {k: np.mean([v[3] for (kk, _), v in wcs.items() if kk == k], axis=0) for k in keys}
    if any(np.hypot((c[0] - E2[0]) * 0.72, c[1] - E2[1]) < 0.4 for c in centre.values()):
        raise SystemExit("an E2 image is on this Mac, stopping: E2 is sealed")
    mid = np.array([centre[k] for k in keys])
    coarse = np.unique(np.round(mjd / 20.0) * 20.0)
    when = np.abs(mjd[:, None] - coarse[None]).argmin(1)
    out = {}
    for c in cat:
        state = [float(c[q]) for q in ("x", "y", "z")] + [float(c[q]) / 365.25 for q in ("vx", "vy", "vz")]
        ra, dec = pc.full_gravity(state, pc.EPOCH, coarse)
        east = ((ra[when] - mid[:, 0] + 180.0) % 360.0 - 180.0) * np.cos(np.radians(dec[when]))
        near = np.flatnonzero(np.hypot(east, dec[when] - mid[:, 1]) < 1.8)
        if not len(near):
            continue
        ra, dec = pc.full_gravity(state, pc.EPOCH, mjd[near])
        hits = []
        for i, a, d in zip(near, ra, dec):
            for ccd in images[keys[i]][1]:
                if (keys[i], ccd) not in wcs:
                    continue
                w, nx, ny, mid_ccd = wcs[keys[i], ccd]
                if np.hypot((a - mid_ccd[0]) * np.cos(np.radians(d)), d - mid_ccd[1]) > 0.2:
                    continue
                x, y = (float(v[0]) for v in w.all_world2pix([a], [d], 0, quiet=True))
                if 60 < x < nx - 60 and 60 < y < ny - 60:
                    hits.append((keys[i], ccd, float(mjd[i]), float(a), float(d)))
        if hits:
            out[str(c["MPC"]).strip()] = dict(state=state, dist_au=float(c["d"]), mag_r=float(c["m_r"]), hits=hits, wcs=wcs)
    return out


def stack(hits: list, images: dict, wcs: dict) -> tuple[np.ndarray, int]:
    """Signal-to-noise map around the predicted position, north up, east right."""
    axis = np.arange(-HALF, HALF + STEP / 2, STEP)
    east, north = np.meshgrid(axis, axis)
    cuts, weights = [], []
    for key, ccd, _, ra, dec in hits:
        w = wcs[key, ccd][0]
        x, y = w.all_world2pix(ra + east / 3600.0 / np.cos(np.radians(dec)), dec + north / 3600.0, 0, quiet=True)
        with fits.open(images[key][1][ccd]) as f:
            hdu = next(h for h in f if h.data is not None)
            x0, y0 = int(x.min()) - 8, int(y.min()) - 8
            data = hdu.data[y0 : int(y.max()) + 9, x0 : int(x.max()) + 9].astype(float)
        sky = np.median(data)
        noise = 1.4826 * np.median(np.abs(data - sky))
        if not noise > 0:
            continue
        smooth = ndimage.gaussian_filter(np.clip(data - sky, -8 * noise, 50 * noise), 1.6)
        cuts.append(ndimage.map_coordinates(smooth, [y - y0, x - x0], order=1) / noise)
        weights.append(1.0)
    cuts = np.array(cuts)
    total = np.median(cuts, axis=0) if len(cuts) >= 5 else cuts.mean(0)  # the median removes stars it passes
    edge = np.hypot(east, north) > REACH + 2.0
    level = np.median(total[edge])
    return (total - level) / (1.4826 * np.median(np.abs(total[edge] - level))), len(cuts)


def place(snr: np.ndarray) -> tuple[float, float, float]:
    """(peak, east, north) of the brightest source within REACH of the prediction."""
    axis = np.arange(-HALF, HALF + STEP / 2, STEP)
    east, north = np.meshgrid(axis, axis)
    inside = np.hypot(east, north) <= REACH
    j = np.argmax(np.where(inside, snr, -np.inf))
    e, n = east.flat[j], north.flat[j]
    box = np.where(np.hypot(east - e, north - n) <= 1.0, np.clip(snr - 0.3 * snr.flat[j], 0, None), 0.0)
    return float(snr.flat[j]), float((box * east).sum() / box.sum()), float((box * north).sum() / box.sum())


def measure(hits: list, images: dict, wcs: dict) -> dict:
    """Where the source is, from nights that agree with each other. A star does not move along with the object,
    so it cannot sit at the same distance from the prediction on two nights. The prediction itself plays no part."""
    nights = defaultdict(list)
    for h in hits:
        nights[int(h[2] - 0.625)].append(h)
    spots = [place(stack(h, images, wcs)[0]) for h in nights.values()]
    spots = [s for s in spots if s[0] >= MIN_SNR]
    agree = max(([b for b in spots if np.hypot(a[1] - b[1], a[2] - b[2]) <= AGREE] for a in spots), key=len, default=[])
    if len(agree) < 2 or 2 * len(agree) <= len(spots):
        return dict(nights=len(nights), agree=len(agree))
    w = np.array([s[0] for s in agree])
    return dict(nights=len(nights), agree=len(agree), east=float(np.average([s[1] for s in agree], weights=w**2)),
                north=float(np.average([s[2] for s in agree], weights=w**2)))


def main() -> None:
    if sys.argv[1:2] == ["fetch"]:
        return fetch(Path(sys.argv[2]), dry="--dry-run" in sys.argv)
    images = local_images()
    found = find_objects(images)
    both = {n: o for n, o in found.items() if len({season(h[2]) for h in o["hits"]}) > 1}
    print(f"{len(images)} exposures with CCDs on this Mac, {len(found)} real KBOs on them, {len(both)} in more than one season\n")
    print(f"{'object':12s} {'AU':>4s} {'r':>5s} {'season':>6s} {'images':>6s} {'nights that agree':>17s}   arcsec from the source: {'full gravity':>12s} {'simulator':>10s} {'old simulator':>13s}")
    rows = []
    for name, o in sorted(both.items(), key=lambda kv: kv[1]["mag_r"]):
        for s in sorted({season(h[2]) for h in o["hits"]}):
            hits = [h for h in o["hits"] if season(h[2]) == s]
            m = measure(hits, images, o["wcs"])
            shift = {}
            for label, mode in (("simulator", "gravity"), ("old_simulator", "sun")):
                ra, dec = pc.simulator(o["state"], pc.EPOCH, np.array([h[2] for h in hits]), mode=mode)
                shift[label] = np.array([[((a - h[3] + 180) % 360 - 180) * np.cos(np.radians(h[4])), b - h[4]] for a, b, h in zip(ra, dec, hits)]).mean(0) * 3600.0
            row = dict(name=name, dist_au=round(o["dist_au"], 1), mag_r=round(o["mag_r"], 2), season=s, images=len(hits), **m,
                       old_simulator_shift=round(float(np.hypot(*shift["old_simulator"])), 2))
            where = f"not measured (old simulator is {row['old_simulator_shift']:.1f} from full gravity)"
            if "east" in m:
                row |= dict(gravity=round(float(np.hypot(m["east"], m["north"])), 2),
                            **{k: round(float(np.hypot(m["east"] - v[0], m["north"] - v[1])), 2) for k, v in shift.items()})
                where = f"{row['gravity']:12.2f} {row['simulator']:10.2f} {row['old_simulator']:13.2f}"
            rows.append(row)
            print(f"{name:12s} {o['dist_au']:4.0f} {o['mag_r']:5.1f} {s:6d} {len(hits):6d} {m['agree']:10d} of {m['nights']:<4d}                          {where}")
    OUT.write_text(json.dumps(rows, indent=1) + "\n")
    for label, pick in (("2016", lambda r: r["season"] == 2016), ("other seasons", lambda r: r["season"] != 2016)):
        if r := [x for x in rows if pick(x) and "gravity" in x]:
            print(f"{label}: {len(r)} measured, largest miss {max(x['gravity'] for x in r):.2f} arcsec from full gravity, {max(x['simulator'] for x in r):.2f} from the simulator, {max(x['old_simulator'] for x in r):.2f} from the old one")


if __name__ == "__main__":
    main()
