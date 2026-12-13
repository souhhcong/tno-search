"""2015/2017 check of one overnight detection, with the same scoring and link rule as E1.

    season_check.py FIELD TILE INDEX

Nights: within 45 days of one year before or after the discovery midpoint, with r, i and z, seeing <= 1.6 arcsec.
The seven sharpest nights per year are used, with the sharpest 1 r, 1 i and 2 z of each. Candidates play no part."""
import concurrent.futures as cf, json, sys, time
from collections import defaultdict
from pathlib import Path
import numpy as np
sys.path.insert(0, str(Path("scripts").resolve())); sys.path.insert(0, str(Path(__file__).resolve().parent))
import requests
import cross_archive as ca
from season_lists import pairs
field, tile, index = sys.argv[1], sys.argv[2], int(sys.argv[3])
HERE = Path("data/overnight/seasons")
ca.RAW = raw = (HERE/field/"raw"); ca.ROOT = root = HERE/f"{field}_{tile}_{index}"
raw.mkdir(parents=True, exist_ok=True); root.mkdir(exist_ok=True)
import validation_data as vd
from astropy.time import Time
folder = Path(f"data/overnight/{field}/field/tiles/{tile}/seed_0")
with np.load(folder/"nightly.npz") as z: ref, times = float(z["ref"]), z["mjd"]

def choose():
    out = HERE/field/"chosen.json"
    if out.exists(): return json.loads(out.read_text())
    vd.RAW = raw; rows = []
    for year, sign in (("2015", -1), ("2017", 1)):
        nights = defaultdict(list)
        for e in pairs(field, year).values():
            t = Time(e[1]["dateobs_center"].rstrip("Z")).mjd
            if abs(t - ref - sign*365.25) <= 45: nights[int(t - .625)].append(e)
        nights = {n: v for n, v in nights.items() if {e[1]["ifilter"][0] for e in v} >= set("riz")}
        todo = [e for v in nights.values() for e in v]
        def header(e):
            p = raw/f"{e[0]}_hdr.json"
            for k in range(8):
                if p.exists(): break
                try:
                    r = requests.get(f"{vd.API}/header/{e[1]['md5sum']}/?format=json", timeout=(15, 90))
                    if r.status_code == 400 and "BADFFILE" in r.text:
                        print("archive copy damaged, skipped:", e[0], flush=True)
                        return e[0], 99.
                    r.raise_for_status(); d = r.json(); p.write_text(json.dumps(d)); break
                except (requests.RequestException, ValueError) as ex:
                    if k == 7: raise
                    time.sleep(5*(k+1))
            h = json.loads((raw/f"{e[0]}_hdr.json").read_text())
            e[1]["mjd_obs"] = float(h[0]["MJD-OBS"]) + .5*float(h[0]["EXPTIME"])/86400
            return e[0], float(np.median([x["FWHM"] for x in h[1:] if x.get("FWHM")])*.263)
        with cf.ThreadPoolExecutor(9) as pool: see = dict(pool.map(header, todo))
        got = []
        for n, v in nights.items():
            v = sorted(v, key=lambda e: see[e[0]]); pick = []
            for b, c in (("r", 1), ("i", 1), ("z", 2)):
                pick += [e for e in v if e[1]["ifilter"][0] == b and see[e[0]] <= 1.6][:c]
            if len(pick) == 4: got.append((np.mean([see[e[0]] for e in pick]), n, pick))
        got = sorted(got, key=lambda g: g[:2])[:7]
        print(field, year, len(nights), "nights considered,", len(got), "used, seeing", [round(g[0], 2) for g in got], flush=True)
        rows += [[*e[:3], []] for g in got for e in g[2]]
    out.write_text(json.dumps(sorted(rows, key=lambda r: r[0]))); return json.loads(out.read_text())

rows = choose()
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
