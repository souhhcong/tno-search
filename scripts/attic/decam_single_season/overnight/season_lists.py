"""Other-season exposure lists of the overnight fields, 2014 to early 2019."""
import concurrent.futures as cf, json, sys, time, collections
from collections import defaultdict
from pathlib import Path
import numpy as np, requests
from astropy.time import Time
sys.path.insert(0, str(next(p for p in Path(__file__).resolve().parents if p.name == "scripts")))
import codepaths  # noqa: E402
codepaths.add()
import validation_data as vd
from plan import CENTRES
CENTRES = dict(CENTRES, e1=(7.8744, -43.0096))
API = "https://astroarchive.noirlab.edu/api"
HERE = Path("data/decam_single_season/overnight/seasons")
SPAN = {"2014": ("2014-08-01", "2015-02-28"), "2015": ("2015-08-01", "2016-02-28"), "2017": ("2017-08-01", "2018-02-28"), "2018": ("2018-08-01", "2019-02-28")}

def query(name, year, prod):
    p = HERE/name/f"{year}_{prod}.json"
    p.parent.mkdir(parents=True, exist_ok=True)
    if not p.exists():
        ra, dec = CENTRES[name]
        body = dict(outfields=["md5sum", "archive_filename", "ifilter", "exposure", "dateobs_center", "ra_center", "dec_center", "filesize"],
            search=[["instrument", "decam"], ["proc_type", "instcal"], ["prod_type", prod], ["ra_center", ra-.08, ra+.08], ["dec_center", dec-.06, dec+.06],
                    ["caldat", *SPAN[year]], ["exposure", 89, 1000]])
        for k in range(6):
            try:
                r = requests.post(f"{API}/adv_search/find/?limit=4000", json=body, timeout=120); r.raise_for_status(); break
            except requests.RequestException as e:
                print("retry", repr(e)[:80]); time.sleep(10)
        p.write_text(json.dumps(r.json()[1:]))
    return json.loads(p.read_text())

def pairs(name, year):
    masks = {Path(m["archive_filename"]).name.replace("_ood_", "_ooi_"): m for m in query(name, year, "dqmask")}
    out = {}
    for im in sorted(query(name, year, "image"), key=lambda i: i["archive_filename"]):
        n = Path(im["archive_filename"]).name
        if im["ifilter"][0] in "riz" and n in masks:
            out[n.split("_ooi_")[0]] = (n.split("_ooi_")[0], im, masks[n])
    return out

def choose(field, ref, raw):
    """The seven sharpest nights a year, 2015 and 2017, within 45 days of the discovery season. Each gives 1 r, 1 i, 2 z."""
    vd.RAW = raw
    out = HERE/field/"chosen.json"
    if out.exists(): return json.loads(out.read_text())
    rows = []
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

if __name__ == "__main__":
    for f in ("x1", "x2", "c3", "x3"):
        for y in SPAN:
            d = pairs(f, y); n = collections.defaultdict(list)
            for k, im, _ in d.values(): n[k[4:10]].append(im["ifilter"][0])
            print(f, y, len(d), "exposures", len(n), "nights", {k: "".join(sorted(v)) for k, v in sorted(n.items())}, sorted({round(im["exposure"]) for _, im, _ in d.values()}))
