"""Triage of the non-COSMOS three-night links from the retired-sky search (exploratory, local only).

    .venv/bin/python -B -m scripts.rubin.retired_leads

Takes the kept three-night links (brightness p >= 0.001) of every retired_348_dev patch more than 3.5 deg from
COSMOS, from the positive search and, as a chance baseline, the negative-flux search. For each link:
1. Known-object proxy: a Rubin alert associated with a known solar-system object (ssObjectId != 0, which the search
   excluded) within 10" and half a day of a member. Rubin missed associating such a link; no ephemeris is queried.
2. Orbit: rubin_backsearch.fit (prior scaled to the fitted distance) on the members' real astrometric errors.
3. DECam: local 2024-25 exposure metadata; deep nights hold the nominal position with depth >= the link's
   colour-corrected magnitude + 0.3 (known_decam's rule).
Writes data/rubin/survey_link/retired_348_dev/followup.json.
"""
import glob
import json
import warnings
from multiprocessing import Pool

import numpy as np

from scripts.rubin import known_decam as K
from scripts.rubin import rubin_backsearch as B

DIR = K.ROOT / "data" / "rubin" / "survey_link" / "retired_348_dev"
COSMOS = (150.1, 2.2)
AWAY = 3.5          # deg from COSMOS
NEAR = 10.0         # arcsec, known-object proxy
SINGLE_NIGHT = 23.5  # r mag: roughly the per-night DECam linking limit (known_link3)


def unit(ra, dec):
    ra, dec = np.radians(ra), np.radians(dec)
    return np.c_[np.cos(dec) * np.cos(ra), np.cos(dec) * np.sin(ra), np.sin(dec)]


def links(kind):
    out = {}
    for f in sorted(glob.glob(str(DIR / f"patch*_{kind}.json"))):
        p = json.load(open(f))
        if "min3" not in p or B.separation(p["ra"], p["dec"], *COSMOS) < AWAY:
            continue
        for l in p["min3"]["links"]:
            if l["brightness_p"] >= 0.001:
                out.setdefault(tuple(sorted(l["ids"])), dict(l, patch=p["patch"], kind=kind))
    return list(out.values())


def table():
    import pyarrow.parquet as pq
    return pq.read_table(K.ROOT / "data/rubin/survey_link/input.parquet",
                         columns=["diaSourceId", "ssObjectId", "midpointMjdTai", "ra", "dec", "raErr", "decErr",
                                  "band", "psfFlux", "day"]).to_pandas()


_DF = None


def _init():
    global _DF
    warnings.filterwarnings("ignore")
    _DF = K.exposure_table()


def follow(job):
    link, rows = job
    import pandas as pd
    g = pd.DataFrame(rows).sort_values("midpointMjdTai")
    res = dict(ids=link["ids"], patch=link["patch"], kind=link["kind"], linker_au=link["distance_au"],
               bands=link["bands"], known=link["known"])
    got = B.fit(K.detections(g), "cpu", scaled=True)
    if got is None:
        return dict(res, fit=False)
    model, frame, orbit = got
    flux = np.abs(g.psfFlux.values)
    rmag = float(np.median(31.4 - 2.5 * np.log10(flux) - np.array([K.COLOUR.get(b, 0.0) for b in g.band])))
    res.update(fit=True, bound=bool(orbit.bound), distance_au=float(1 / orbit.state[4]), chi2=float(orbit.residual_chi2),
               r_mag=rmag)
    local = _DF[B.separation(_DF.ra_center.values, _DF.dec_center.values, float(g.ra.iloc[0]), float(g.dec.iloc[0])) < 8]
    near, pred = K.path_near(local, model, frame, orbit)
    deep = {}
    for e, p in zip(near.itertuples(), pred):
        if not np.isnan(e.depth) and e.depth >= rmag + K.COLOUR[e.band] + K.DEPTH_MARGIN:
            deep.setdefault(str(e.caldat), []).append(float(np.pi * p["major"] * p["minor"]))
    res.update(decam_exposures=len(near), deep_nights=len(deep),
               region_arcsec2=float(np.median([min(v) for v in deep.values()])) if deep else None)
    return res


def main():
    t = table()
    known = t[t.ssObjectId != 0]
    kv = unit(known.ra.values, known.dec.values)
    from scipy.spatial import cKDTree
    tree = cKDTree(kv)
    all_links = links("pos") + links("neg")
    want = {int(i) for l in all_links for i in l["ids"]}
    rows = t[t.diaSourceId.isin(want)].set_index("diaSourceId")
    jobs = []
    for l in all_links:
        g = rows.loc[[int(i) for i in l["ids"]]].reset_index()
        hits = tree.query_ball_point(unit(g.ra.values, g.dec.values), np.radians(NEAR / 3600))
        l["known"] = any(abs(known.midpointMjdTai.values[j] - m) < 0.5 for h, m in zip(hits, g.midpointMjdTai.values)
                         for j in h)
        jobs.append((l, g.to_dict("records")))
    print(len(jobs), "links:", sum(l["kind"] == "pos" for l in all_links), "positive,",
          sum(l["kind"] == "neg" for l in all_links), "negative", flush=True)
    with Pool(8, initializer=_init) as pool:
        res = pool.map(follow, jobs, chunksize=4)
    K.write(DIR / "followup.json", res)
    summary(res)


def summary(res):
    for kind in ("pos", "neg"):
        r = [x for x in res if x["kind"] == kind]
        unk = [x for x in r if not x["known"]]
        bound = [x for x in unk if x.get("bound")]
        far = [x for x in bound if x["distance_au"] >= 50]
        dec3 = [x for x in far if x["deep_nights"] >= 3]
        bright = [x for x in dec3 if x["r_mag"] <= SINGLE_NIGHT]
        print(f"{kind}: links {len(r)}, not known {len(unk)}, bound {len(bound)}, >= 50 AU {len(far)}, "
              f">= 3 deep DECam nights {len(dec3)}, of which r <= {SINGLE_NIGHT} {len(bright)}")
        if kind == "pos":
            print("  known-object proxy hits", sum(x["known"] for x in r))
            print("  bound distances (AU):", np.round(sorted(x["distance_au"] for x in bound), 1).tolist())
            for x in sorted(dec3, key=lambda x: x["r_mag"]):
                print("  ", x["patch"], x["bands"], "d %.0f AU" % x["distance_au"], "r %.2f" % x["r_mag"],
                      "deep nights", x["deep_nights"], "region %.0f arcsec2" % x["region_arcsec2"])


if __name__ == "__main__":
    warnings.filterwarnings("ignore")
    main()
