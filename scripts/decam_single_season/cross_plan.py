"""Freeze the E1 review queue before consulting the other seasons."""

import numpy as np
from astropy.coordinates import SkyCoord
import sys
from pathlib import Path
sys.path.insert(0, str(next(p for p in Path(__file__).resolve().parents if p.name == "scripts")))
import codepaths; codepaths.add()  # noqa: E401,E402
from cross_archive import CACHE, RAW, ROOT, fetch, read, save
from known_query import ccd_wcs
from v9_motion import Projection, refine_candidates, start
from v9_search import ROOT as STRICT


def tier(rank, score):
    if rank >= 0.85 or (score is not None and score >= 2):
        return 0
    if rank >= 0.70 or (score is not None and score >= 1):
        return 1
    return 2


def duplicates(a, b):
    if abs(a["ref"] - b["ref"]) > 1.0e-6:
        return False
    t = np.array([a["ref"] + dt for dt in (-18, 0, 18)])

    def path(item):
        m = Projection(t, item["ref"], item["point"])
        return SkyCoord(
            *m.w.pixel_to_world_values(*m.track(np.array(item["q"])).T), unit="deg"
        )

    return max(path(a).separation(path(b)).arcsec) < 2


def queue():
    jobs = []
    for r in read(STRICT.parent / "accuracy/review.json"):
        tile = r["field"]
        folder = STRICT / ("replay_" + tile) / "seed_0"
        point = read(folder / "input.json")["config"][:2]
        c = read(folder / "candidates_wide_nightly.json")["candidates"][r["index"]]
        with np.load(folder / "nightly.npz") as z:
            ref = float(z["ref"])
            times = z["mjd"]
            a = next(refine_candidates(z, point, [c]))
        score = r.get("scores", [None, None])[1]
        job = dict(
            name=tile + "_" + str(r["index"]),
            point=point,
            ref=ref,
            times=times.tolist(),
            q=start(a, Projection(times, ref, point).w).tolist(),
            rank=r["rank"],
            score=score,
            tier=tier(r["rank"], score),
            aliases=[],
        )
        jobs.append(job)
    return merge(jobs)


def merge(jobs):
    kept = []
    for item in sorted(
        jobs,
        key=lambda a: (
            a["tier"],
            -(a["score"] if a["score"] is not None else -100),
            -a["rank"],
        ),
    ):
        match = next((a for a in kept if duplicates(item, a)), None)
        if match:
            match["aliases"].append(item["name"])
        else:
            kept.append(item)
    return kept


def schedule(jobs, rows, hold, trajectories=None, write=True, names=None):
    # Include a whole trajectory corridor for every epoch and template.
    # By default (trajectories=None), uses the full 50"/yr + 38" corridor.
    # When hold=True and trajectories is provided (--narrow-reserve), uses a 38" box
    # around the fixed trajectory.
    times = np.array([r[1]["mjd_obs"] for r in rows])
    name_set = set(names) if names is not None else None
    targets = {}
    for job in jobs:
        if name_set is not None and job["name"] not in name_set:
            continue
        if hold and trajectories is not None:
            if job["name"] not in trajectories:
                continue
            q = np.array(trajectories[job["name"]])
            radius = np.full(len(times), 38.0)
        else:
            if hold and job["tier"] != 0:
                continue
            q = np.array(job["q"])
            radius = 50 * np.abs(times - job["ref"]) / 365.25 + 38
        m = Projection(times, job["ref"], job["point"])
        tr = m.track(q)
        targets[job["name"]] = (m, tr, radius)
    groups = {name: [] for name in targets}
    allrows = []
    for k, (key, im, mk, _) in enumerate(rows):
        hdr = read(RAW / f"{key}_hdr.json")
        union = []
        wants = {name: [] for name in targets}
        for idx, h in enumerate(hdr[1:], 1):
            w, nx, ny = ccd_wcs(h)
            ra, dec = w.all_pix2world([0, nx, 0, nx, nx / 2], [0, 0, ny, ny, ny / 2], 0)
            used = False
            for name, (m, tr, radius) in targets.items():
                box = np.array(m.w.world_to_pixel_values(ra, dec)).T
                # Include any detector needed for a prediction at another date too.
                if (
                    (
                        (box.max(0) > tr - radius[:, None])
                        & (box.min(0) < tr + radius[:, None])
                    ).all(1)
                ).any():
                    wants[name].append([idx, h["EXTNAME"]])
                    used = True
            if used:
                union.append([idx, h["EXTNAME"]])
        for name, want in wants.items():
            if want:
                groups[name].append([key, im, mk, want])
        if union:
            allrows.append([key, im, mk, union])
    name = "reserve" if hold else "adjacent"
    if write:
        for target, group in groups.items():
            _, tr, radius = targets[target]
            lo = (tr - radius[:, None]).min(0)
            hi = (tr + radius[:, None]).max(0)
            save(
                ROOT / f"{target}_{name}.json",
                dict(
                    origin=((hi + lo) / 2).tolist(),
                    extent=np.ceil((hi - lo) / 2 + 20).astype(int).tolist(),
                    plan=group,
                ),
            )
        save(ROOT / f"{name}.json", allrows)
    print(
        name,
        len(rows),
        "exposures",
        sum(len(r[3]) for r in allrows),
        "CCDs",
        flush=True,
    )
    return allrows


def prepare(hold, trajectories=None, write=True, names=None):
    jobs = queue()
    if (ROOT / "queue.json").exists():
        if read(ROOT / "queue.json") != jobs:
            raise RuntimeError("queue has changed, use a new output directory")
    elif write:
        save(ROOT / "queue.json", jobs)
    if hold:
        rows = [r for r in read(ROOT / "inventory.json") if r[0][4:6] in ("14", "18")]
    else:
        rows = sorted(
            sum((read(CACHE / d / "plan.json") for d in ("seasons", "august")), [])
        )
        rows = [
            r
            for r in rows
            if np.median(
                [
                    h["FWHM"]
                    for h in read(RAW / (r[0] + "_hdr.json"))[1:]
                    if h.get("FWHM")
                ]
            )
            * 0.263
            <= 1.6
        ]
    return schedule(jobs, rows, hold, trajectories=trajectories, write=write, names=names)


if __name__ == "__main__":
    import sys

    name = "reserve" if "--reserve" in sys.argv else "adjacent"
    plan = ROOT / (name + ".json")
    rows = read(plan) if plan.exists() else prepare(name == "reserve")
    if "--fetch" in sys.argv:
        fetch(rows)
