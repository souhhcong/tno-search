"""Search NSC DR2 for slow single-night movers in the predicted Planet Nine region.

Strategy: NSC DR2 links same-night detections of a source into one "object" and
fits a proper motion. A body at 200-1500 AU moves ~0.05-1"/hr from Earth's
reflex motion, so it shows up as an object whose detections all fall within
one night (deltamjd < 1 d) with a large, significant proper motion. We only
search field-nights where the survey revisited a field over >1 hr, since
shorter baselines cannot measure such slow motion.
"""
import collections
import concurrent.futures as cf
import sys
import time

import numpy as np
import pyvo
from astropy.table import Table, vstack

TAP = "https://datalab.noirlab.edu/tap"
MAS_PER_YR_PER_ARCSEC_PER_HR = 8.766e6

exp = Table.read("data/attic/exposures_p9region.ecsv")
night = np.floor(exp["mjd"] - 0.3).astype(int)

# Cluster exposures into field-nights: same night, centres within 0.6 deg.
fields = []  # (night, ra, dec, mjd_min, mjd_max, nexp)
for n in np.unique(night):
    sel = exp[night == n]
    used = np.zeros(len(sel), bool)
    for i in range(len(sel)):
        if used[i]:
            continue
        d = np.hypot((sel["ra"] - sel["ra"][i]) * np.cos(np.radians(sel["dec"][i])),
                     sel["dec"] - sel["dec"][i])
        m = (d < 0.6) & ~used
        used |= m
        g = sel[m]
        span_h = (g["mjd"].max() - g["mjd"].min()) * 24
        if len(g) >= 3 and span_h > 1.0:
            fields.append((n, float(np.mean(g["ra"])), float(np.mean(g["dec"])),
                           float(g["mjd"].min()), float(g["mjd"].max()), len(g)))
print(f"{len(fields)} field-nights with >=3 exposures spanning >1 h", flush=True)

QUERY = """
SELECT id, ra, dec, elon, elat, glat, pmra, pmdec, pmraerr, pmdecerr, raerr, decerr,
       mjd, deltamjd, ndet, gmag, rmag, imag, zmag, ymag, class_star, fwhm, flags
FROM nsc_dr2.object
WHERE 't' = q3c_radial_query(ra, dec, {ra}, {dec}, 1.2)
  AND mjd BETWEEN {m0} AND {m1}
  AND ndet >= 3 AND deltamjd > 0.03 AND deltamjd < 1
  AND (pmra*pmra + pmdec*pmdec) BETWEEN {pmlo} AND {pmhi}
"""
PMLO = (0.04 * MAS_PER_YR_PER_ARCSEC_PER_HR) ** 2   # 0.04"/hr  (~3700 AU at opposition)
PMHI = (2.0 * MAS_PER_YR_PER_ARCSEC_PER_HR) ** 2    # 2"/hr     (~70 AU)


def run(f):
    n, ra, dec, m0, m1, nexp = f
    svc = pyvo.dal.TAPService(TAP)
    q = QUERY.format(ra=ra, dec=dec, m0=m0 - 0.01, m1=m1 + 0.01, pmlo=PMLO, pmhi=PMHI)
    for attempt in range(3):
        try:
            t = svc.run_sync(q, maxrec=200000).to_table()
            t["field_night"] = n
            t["field_ra"] = ra
            t["field_dec"] = dec
            return t
        except Exception as e:  # transient TAP errors
            err = e
            time.sleep(5 * (attempt + 1))
    print(f"FAILED {f}: {err}", flush=True)
    return None


out = []
with cf.ThreadPoolExecutor(max_workers=4) as ex:
    for i, t in enumerate(ex.map(run, fields)):
        if t is not None and len(t):
            out.append(t)
        if i % 10 == 0:
            print(f"{i + 1}/{len(fields)} done, {sum(len(x) for x in out)} rows", flush=True)

allt = vstack(out) if out else Table()
allt.write("data/attic/slow_movers_raw.ecsv", overwrite=True)
print("wrote", len(allt), "rows to data/attic/slow_movers_raw.ecsv")
