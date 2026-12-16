"""Offline end-to-end E1 run with the current V10 drivers. Writes only under data/e1_v10_3.

    .venv/bin/python -B scripts/decam_single_season/overnight/e1.py field [--limit N]   # blind discovery, all tiles
    .venv/bin/python -B scripts/decam_single_season/overnight/e1.py pilot               # injections and joint scoring, two tiles
    .venv/bin/python -B scripts/decam_single_season/overnight/e1.py cross               # cross-season follow-up of the frozen queue
"""
import argparse
import json
import os
import shutil
import sys
import time
from pathlib import Path
sys.path.insert(0, str(next(p for p in Path(__file__).resolve().parents if p.name == "scripts")))
import codepaths  # noqa: E402

HERE = Path("data/decam_single_season/e1_v10_3")
SCRIPTS = Path("scripts").resolve()
codepaths.add()
os.environ["TMPDIR"] = str((HERE / "tmp").resolve())
os.environ.setdefault("V10_DEVICE", "metal")  # stop if the GPU fails, never fall back to the CPU


def offline():
    import requests

    def refuse(*a, **k):
        raise RuntimeError("offline run, network disabled")

    requests.sessions.Session.request = refuse


def field(limit):
    from v10_field import FastField

    FastField("e1", HERE / "field", limit).run()


def redirect():
    """Fresh cross-season root so every follow-up map is rebuilt. Raw images stay shared."""
    import cross_archive

    old, new = cross_archive.ROOT, HERE / "cross_season"
    if not new.exists():
        new.mkdir()
        for p in old.glob("*.json"):
            if p.name not in ("results.json", "adjacent_results.json"):
                shutil.copyfile(p, new / p.name)
    cross_archive.ROOT = new


def pilot():
    redirect()
    import v10_prepare

    old = v10_prepare.OUT
    v10_prepare.OUT = out = HERE / "pilot"
    out.mkdir(exist_ok=True)
    for p in old.glob("*_v3_b*.json"):  # device timing profiles only
        shutil.copyfile(p, out / p.name)
    import v10_evaluate
    import v10_joint

    for tile, seed in v10_prepare.FIELDS.items():
        v10_prepare.prepare(tile, seed)
    for tile, seed in v10_prepare.FIELDS.items():
        for s in (seed, 0):
            v10_joint.run(tile, s)
    sys.argv = ["v10_evaluate"]
    v10_evaluate.main()


def cross():
    redirect()
    import cross_season

    sys.argv = ["cross_season"]
    cross_season.main()


def extra(tile, root, fetch):
    """Same follow-up for the best-ranked compact detection of a newly searched tile, in its own root."""
    import numpy as np
    import cross_archive

    cross_archive.ROOT = root = HERE / root
    cross_archive.WORKERS = int(os.getenv("ARCHIVE_WORKERS", cross_archive.WORKERS))
    root.mkdir(exist_ok=True)
    if not (root / "inventory.json").exists():
        shutil.copyfile("data/decam_single_season/cross_season/inventory.json", root / "inventory.json")
    import cross_plan
    import cross_season
    from v9_motion import Projection, refine_candidates, start

    # An accepted link reads the discovery maps from STRICT/replay_<tile>.
    strict = root / "discovery"
    strict.mkdir(exist_ok=True)
    cross_plan.STRICT = cross_season.STRICT = strict
    tiles = [t.strip() for t in tile.split(",") if t.strip()]
    jobs = []
    for tname in tiles:
        link = strict / ("replay_" + tname)
        if not link.exists():
            link.symlink_to((HERE / "field/tiles" / tname).resolve())
        folder = link / "seed_0"
        r = max((c for c in json.loads((folder / "review.json").read_text()) if not c["extended"]), key=lambda c: c["rank"])
        point = json.loads((folder / "input.json").read_text())["config"][:2]
        c = json.loads((folder / "candidates_wide_nightly.json").read_text())["candidates"][r["index"]]
        with np.load(folder / "nightly.npz") as z:
            ref, times = float(z["ref"]), z["mjd"]
            a = next(refine_candidates(z, point, [c]))
        # No extra 2016 dates were measured, so score stays empty. Tier 0 includes the reserve stage.
        jobs.append(dict(name=f"{tname}_{r['index']}", point=point, ref=ref, times=times.tolist(),
                         q=start(a, Projection(times, ref, point).w).tolist(), rank=r["rank"], score=None,
                         tier=cross_plan.tier(r["rank"], None), aliases=[]))
    cross_plan.queue = cross_season.queue = lambda: jobs
    sys.argv = ["cross_season"] + ["--fetch"] * fetch
    cross_season.main()


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("stage", choices=["field", "pilot", "cross", "extra"])
    p.add_argument("--tile")
    p.add_argument("--fetch", action="store_true", help="extra stage only: download missing public CCDs")
    p.add_argument("--root", default="cross_new")
    p.add_argument("--limit", type=int, default=0)
    a = p.parse_args()
    if not (a.fetch and a.stage == "extra"):
        offline()
    t0 = time.time()
    if a.stage == "extra":
        extra(a.tile, a.root, a.fetch)
    else:
        field(a.limit) if a.stage == "field" else {"pilot": pilot, "cross": cross}[a.stage]()
    print(a.stage, "finished in", round((time.time() - t0) / 60, 2), "min", flush=True)
