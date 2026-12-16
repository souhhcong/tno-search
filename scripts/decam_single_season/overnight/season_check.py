"""2015/2017 check of one overnight detection, with the same scoring and link rule as E1.

    season_check.py FIELD TILE INDEX

Nights: within 45 days of one year before or after the discovery midpoint, with r, i and z, seeing <= 1.6 arcsec.
The seven sharpest nights per year are used, with the sharpest 1 r, 1 i and 2 z of each. Candidates play no part."""
import concurrent.futures as cf, json, sys, time
from collections import defaultdict
from pathlib import Path
import numpy as np
sys.path.insert(0, str(next(p for p in Path(__file__).resolve().parents if p.name == "scripts")))
import codepaths  # noqa: E402
codepaths.add(); sys.path.insert(0, str(Path(__file__).resolve().parent))
import requests
import cross_archive as ca
from season_lists import choose
field, tile, index = sys.argv[1], sys.argv[2], int(sys.argv[3])
HERE = Path("data/decam_single_season/overnight/seasons")
ca.RAW = raw = (HERE/field/"raw"); ca.ROOT = root = HERE/f"{field}_{tile}_{index}"
raw.mkdir(parents=True, exist_ok=True); root.mkdir(exist_ok=True)
import validation_data as vd
from astropy.time import Time
folder = Path(f"data/decam_single_season/overnight/{field}/field/tiles/{tile}/seed_0")
with np.load(folder/"nightly.npz") as z: ref, times = float(z["ref"]), z["mjd"]

rows = choose(field, ref, raw)
ca.save(root/"inventory.json", rows)
import cross_plan, cross_season
from v9_motion import Projection, refine_candidates, start
strict = root/"discovery"; strict.mkdir(exist_ok=True)
link = strict/f"replay_{tile}"
if not link.exists(): link.symlink_to(folder.parent.resolve())
cross_plan.STRICT = cross_season.STRICT = strict
point = json.loads((folder/"input.json").read_text())["config"][:2]
c = json.loads((folder/"candidates_wide_nightly.json").read_text())["candidates"][index]
rank = next(r for r in json.loads((folder/"review.json").read_text()) if r["index"] == index)["rank"]
with np.load(folder/"nightly.npz") as z: a = next(refine_candidates(z, point, [c]))
jobs = [dict(name=f"{tile}_{index}", point=point, ref=ref, times=times.tolist(), q=start(a, Projection(times, ref, point).w).tolist(),
             rank=rank, score=None, tier=cross_plan.tier(rank, None), aliases=[])]
cross_plan.queue = cross_season.queue = lambda: jobs
if not (root/"queue.json").exists(): ca.save(root/"queue.json", jobs)
if not (root/"adjacent.json").exists(): cross_plan.schedule(jobs, rows, False)
sys.argv = ["cross_season", "--fetch", "--adjacent-only"]
cross_season.main()
