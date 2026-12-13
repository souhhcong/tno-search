"""Other-season exposure lists of the overnight fields, 2014 to early 2019."""
import json, sys, time, collections
from pathlib import Path
import requests
from plan import CENTRES
API = "https://astroarchive.noirlab.edu/api"
HERE = Path("data/overnight/seasons")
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

if __name__ == "__main__":
    for f in ("x1", "x2", "c3", "x3"):
        for y in SPAN:
            d = pairs(f, y); n = collections.defaultdict(list)
            for k, im, _ in d.values(): n[k[4:10]].append(im["ifilter"][0])
            print(f, y, len(d), "exposures", len(n), "nights", {k: "".join(sorted(v)) for k, v in sorted(n.items())}, sorted({round(im["exposure"]) for _, im, _ in d.values()}))
