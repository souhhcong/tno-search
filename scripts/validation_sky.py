"""Inventory known solar system objects in the independent field."""
import concurrent.futures as cf
import json
import sys
from pathlib import Path
from astropy.time import Time

sys.path.insert(0, str(Path(__file__).resolve().parent))
import known_query as query
from validation_data import RAW, ROOT

query.RAW = str(RAW)
query.OUT = str(ROOT)
(ROOT/"skybot").mkdir(exist_ok=True)

if __name__ == "__main__":
    if "--cache" in sys.argv:
        images = sorted(json.loads((RAW/"image.json").read_text()), key=lambda x: x["archive_filename"])
        exps = {Path(im["archive_filename"]).name.split("_ooi_")[0]: im for im in images
                if im["ifilter"][0] in "riz"}
        def cache(item):
            key, im = item
            return query.skybot(key, Time(im["dateobs_center"].rstrip("Z")).mjd, im["ra_center"], im["dec_center"])
        with cf.ThreadPoolExecutor(4) as pool:
            print("SkyBoT caches", len(list(pool.map(cache, sorted(exps.items())))))
    elif "--preview" in sys.argv:
        by_date = {im["dateobs_center"][:10]: im for im in json.loads((RAW/"image.json").read_text())}
        def preview(item):
            date, im = item
            rows = query.skybot(date, Time(im["dateobs_center"].rstrip("Z")).mjd, im["ra_center"], im["dec_center"])
            print(date, [(v["name"], v["mv"], round(v["dg"])) for v in rows], flush=True)
        with cf.ThreadPoolExecutor(4) as pool:
            list(pool.map(preview, sorted(by_date.items())))
    else:
        query.main()
