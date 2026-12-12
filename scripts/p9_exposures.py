"""List public DECam instcal exposures over the Planet Nine target region. Metadata only."""
import json
from pathlib import Path
import time
import numpy as np
import requests
OUT = Path("data/p9_coverage")
API = "https://astroarchive.noirlab.edu/api/adv_search/find/"
FIELDS = ["archive_filename", "ifilter", "exposure", "dateobs_center", "ra_center", "dec_center", "release_date", "proposal", "md5sum"]
t = json.loads((OUT/"target.json").read_text())
ra, dec = np.array(t["ra"]), np.array(t["dec"])
# 10 x 10 degree boxes holding any target cell, padded by the DECam radius plus a cell
boxes = {}
for a, d in zip(ra, dec):
    for da in (-2.2, 0, 2.2):
        for dd in (-2.2, 0, 2.2):
            x = (a + da/np.cos(np.radians(d))) % 360
            boxes[(int(x//10)*10, int(np.floor((d+dd)/10))*10)] = 1
cache = OUT/"boxes"
cache.mkdir(exist_ok=True)
print(len(boxes), "boxes", flush=True)
total = 0
for a, d in sorted(boxes):
    path = cache/f"{a}_{d}.json"
    if not path.exists():
        rows, offset = [], 0
        while True:
            for attempt in range(5):
                try:
                    r = requests.post(API, params=dict(limit=10000, offset=offset, sort="md5sum"), timeout=240, json=dict(
                        outfields=FIELDS, search=[["instrument", "decam"], ["proc_type", "instcal"], ["prod_type", "image"],
                                                  ["ra_center", a, a+10], ["dec_center", d, d+10], ["exposure", 20, 2000]]))
                    r.raise_for_status()
                    page = r.json()[1:]
                    break
                except (requests.RequestException, ValueError) as ex:
                    print(a, d, repr(ex)[:150], flush=True)
                    if attempt == 4:
                        raise
                    time.sleep(10)
            rows += [[p[k] for k in FIELDS] for p in page]
            offset += len(page)
            if len(page) < 10000:
                break
        path.write_text(json.dumps(rows))
        time.sleep(.5)
    total += len(json.loads(path.read_text()))
print(total, "rows")
