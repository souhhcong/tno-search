"""Known TNOs seen by Rubin, predicted from Rubin alone into 2024-2025 DECam images (protocol: plans/known_decam.md).

    Every command takes --run 1 (the fit as frozen, data/rubin/known_decam/) or --run 2 (prior scaled to the fitted
    distance, data/rubin/known_decam/v2/; plans/known_decam_2.md).

    .venv/bin/python -B -m scripts.rubin.known_decam select            # sample, Rubin-only fits, exposures (no network)
    .venv/bin/python -B -m scripts.rubin.known_decam truth --fetch     # JPL Horizons W84 positions at exposure midpoints
    .venv/bin/python -B -m scripts.rubin.known_decam predict           # criterion 1: is the truth inside the region?
    .venv/bin/python -B -m scripts.rubin.known_decam meta --fetch      # NOIRLab headers and mask/weight md5s
    .venv/bin/python -B -m scripts.rubin.known_decam choose            # CCDs holding each region (search) or its sky (template)
    .venv/bin/python -B -m scripts.rubin.known_decam get --fetch       # CCD HDUs, under the 3 GB transfer cap
    .venv/bin/python -B -m scripts.rubin.known_decam measure           # blind pixel search of each region, then truth
    .venv/bin/python -B -m scripts.rubin.known_decam report

Each object is fitted twice with rubin_backsearch.fit: on its first three Rubin nights (what a new link gives) and on
all its Rubin nights. Exposures and CCDs are chosen from the three-night fit and archive metadata only. Horizons is
used only for scoring. Network calls send public object designations, exposure times and archive md5s, nothing else.
Everything stays in data/rubin/known_decam/.
"""
import argparse
import concurrent.futures as cf
import csv
import fcntl
import json
import shutil
import threading
import time
from pathlib import Path

import numpy as np

from scripts.rubin import rubin_backsearch as B

ROOT = Path(__file__).resolve().parents[2]
OUT = ROOT / "data" / "rubin" / "known_decam"
API = "https://astroarchive.noirlab.edu/api"
HORIZONS = "https://ssd.jpl.nasa.gov/api/horizons.api"
SEED = 20261218
LIMIT = 3_000_000_000           # bytes, the approved transfer cap (Horizons + NOIRLab)
PLAN_BYTES = 2_700_000_000      # projected bytes the selection may plan for, leaving room for retries
RERUN_BYTES = 2_900_000_000     # run 2: total bytes (run 1 included) the CCD choice may reach
# Run 1 (plans/known_decam.md): the fit as it was. Run 2 (plans/known_decam_2.md): the prior scaled to the fitted
# distance, everything else unchanged. Shared: the byte log, Horizons, archive metadata, headers and CCD files.
RUN = OUT
SCALED = False
BUDGET = PLAN_BYTES
CCD_BYTES = 10_500_000          # image + mask + weight HDU of one CCD, from the COSMOS check
HEADER_BYTES = 200_000
DRAWS = 2048
NIGHTS_MAX = 2                  # search nights per object, newest first
PER_NIGHT = 2                   # search exposures per night, deepest first
COLOUR = {"g": 0.65, "r": 0.0, "i": -0.30, "z": -0.45}  # band minus r for a typical KBO
DEPTH_MARGIN = 0.3
TEMPLATE_GAP = 2.0              # days between a template and its search night
TEMPLATE_SHIFT = 10.0           # arcsec the predicted object must move between template and search
PIX = 0.263
LOCK = threading.Lock()


def read(p):
    return json.loads(Path(p).read_text())


def write(p, obj):
    Path(p).parent.mkdir(parents=True, exist_ok=True)
    Path(p).write_text(json.dumps(obj, indent=1, default=float))


# ---------------------------------------------------------------- transfers

def charge(n, note):
    # Threads share LOCK; concurrent processes (truth, meta, get) share an exclusive lock on the log file.
    with LOCK, (OUT / "bytes.lock").open("a") as guard:
        fcntl.flock(guard, fcntl.LOCK_EX)
        log = OUT / "bytes.jsonl"
        total = sum(json.loads(l)[0] for l in log.read_text().splitlines()) if log.exists() else 0
        if n > 0 and (total + n > LIMIT or shutil.disk_usage(OUT).free < 22e9 + n):
            raise RuntimeError(f"transfer or storage budget: {total} bytes used")
        with log.open("a") as f:
            print(json.dumps([n, note]), file=f)
        return total + n


def fetch(path, url, *, params=None, payload=None, ceiling=3_000_000, check=None):
    """Streamed GET/POST with a byte ceiling charged before and settled after. Keeps the file only if `check` passes."""
    import requests

    if path.exists():
        return path
    path.parent.mkdir(parents=True, exist_ok=True)
    temp = path.with_suffix(path.suffix + ".part")
    for attempt in range(3):
        charge(ceiling, path.name)
        size = 0
        try:
            with requests.request("GET" if payload is None else "POST", url, params=params, json=payload,
                                  headers={"Accept-Encoding": "identity"}, timeout=(12, 120),
                                  allow_redirects=False, stream=True) as r:
                with temp.open("wb") as f:
                    while size < ceiling:
                        b = r.raw.read(min(65536, ceiling - size))
                        if not b:
                            break
                        size += len(b)
                        f.write(b)
                if size == ceiling or r.status_code != 200:
                    raise ValueError(f"HTTP {r.status_code}, {size} bytes")
            if check:
                check(temp)
            temp.rename(path)
            return path
        except (requests.RequestException, OSError, ValueError) as e:
            print("retry" if attempt < 2 else "FAILED", path.name, e, flush=True)
            if attempt == 2:
                raise
            time.sleep(3 * (attempt + 1))
        finally:
            charge(size - ceiling, path.name)


def is_json(p):
    json.loads(p.read_text())


def is_fits(p):
    size = p.stat().st_size
    if size < 5760 or size % 2880 or p.open("rb").read(6) != b"SIMPLE":
        raise ValueError("truncated FITS")


# ---------------------------------------------------------------- select (no network)

def objects():
    """Listed objects with a > 30 AU and positive, unflagged Rubin detections on at least three nights."""
    import pyarrow.parquet as pq
    from scripts.rubin.survey_link import RECALL, pack, unpack_id

    listed = {}
    for r in csv.DictReader(open(RECALL)):
        d = r["designation"]
        prov = d[d.index("(") + 1:d.index(")")] if "(" in d else d
        k = pack(prov)
        if k and float(r["a_au"]) > 30:
            listed[k] = dict(designation=d, provisional=prov, a=float(r["a_au"]), H=r["H"])
    t = pq.read_table(ROOT / "data/rubin/survey_link/input.parquet",
                      columns=["diaSourceId", "ssObjectId", "midpointMjdTai", "ra", "dec", "raErr", "decErr", "band",
                               "psfFlux", "snr", "isNegative", "flagged", "day"]).to_pandas()
    t = t[(t.ssObjectId != 0) & ~t.isNegative & ~t.flagged & (t.psfFlux > 0)]
    t["key"] = [unpack_id(x) for x in t.ssObjectId]
    t = t[t.key.isin(list(listed))]
    out = []
    for k, g in sorted(t.groupby("key"), key=lambda kg: kg[0]):
        g = g.sort_values("midpointMjdTai")
        if g.day.nunique() >= 3:
            out.append(dict(key=k, **listed[k], rows=g))
    return out


def detections(g):
    sig = np.hypot(g.raErr * np.cos(np.radians(g.dec)), g.decErr) / np.sqrt(2) * 3600
    return [B.Detection(float(r.midpointMjdTai), float(r.ra), float(r.dec), float(s), str(int(r.day)))
            for r, s in zip(g.itertuples(), sig)]


def exposure_table():
    import pandas as pd
    from astropy.time import Time

    df = pd.read_csv(B.RECENT, low_memory=False)
    df = df[df.ra_center.notna() & df.dec_center.notna() & (df.exposure >= 30)].copy()
    df["band"] = df.ifilter.fillna("?").astype(str).str[0]
    df = df[df.band.isin(list("griz"))]
    df["key"] = df.archive_filename.map(lambda s: Path(s).name.split("_ooi_")[0])
    df = df.sort_values("archive_filename").drop_duplicates("key", keep="last")
    df = df[pd.to_datetime(df.release_date.str[:10]) <= pd.Timestamp("2026-12-15")]
    df["mjd_tai"] = Time(list(df.dateobs_center.str.rstrip("Z")), format="isot", scale="utc").tai.mjd
    df["jd_utc"] = Time(list(df.dateobs_center.str.rstrip("Z")), format="isot", scale="utc").jd
    return df.reset_index(drop=True)


def epoch(frame, mjd):
    from scripts.common.rubin_orbit import Observation
    return Observation.make(frame, "W84", float(mjd), 0.0, 0.0, 0.1, "decam")


def path_near(df, model, frame, orbit):
    """Exposures whose disc holds the nominal position, with that position."""
    if not len(df):
        return df.iloc[:0], []
    grid = np.arange(df.mjd_tai.min() - 10, df.mjd_tai.max() + 10, 10.0)
    path = B.predict(model, frame, orbit, grid)
    pra = np.unwrap(np.radians([p["ra"] for p in path]))
    nra = np.degrees(np.interp(df.mjd_tai.values, grid, pra)) % 360
    ndec = np.interp(df.mjd_tai.values, grid, [p["dec"] for p in path])
    near = df[B.separation(df.ra_center.values, df.dec_center.values, nra, ndec) < B.FOV + 0.3]
    if not len(near):
        return near, []
    pred = B.predict(model, frame, orbit, near.mjd_tai.values)
    keep = [i for i, (e, p) in enumerate(zip(near.itertuples(), pred))
            if B.separation(e.ra_center, e.dec_center, p["ra"], p["dec"]) <= B.FOV]
    return near.iloc[keep], [pred[i] for i in keep]


def select_one(o, df):
    from scripts.common.rubin_orbit import sample_directions

    g = o["rows"]
    nights = sorted(g.day.unique())
    rmag = float(np.median(31.4 - 2.5 * np.log10(g.psfFlux) - np.array([COLOUR[b] for b in g.band])))
    res = dict(key=o["key"], designation=o["designation"], provisional=o["provisional"], a=o["a"], H=o["H"],
               rubin_nights=len(nights), rubin_rows=len(g), r_mag=rmag,
               rubin_span_days=float(g.midpointMjdTai.max() - g.midpointMjdTai.min()))
    fits = {}
    for tag, sub in (("first3", g[g.day.isin(nights[:3])]), ("all", g)):
        got = B.fit(detections(sub), "cpu", scaled=SCALED)
        fits[tag] = got
        res[tag] = dict(ok=got is not None, rows=len(sub),
                        **({} if got is None else dict(bound=got[2].bound, chi2=got[2].residual_chi2,
                                                       distance_au=1 / got[2].state[4])))
    if fits["first3"] is None:
        return res, None
    model, frame, orbit = fits["first3"]
    local = df[B.separation(df.ra_center.values, df.dec_center.values, float(g.ra.iloc[0]), float(g.dec.iloc[0])) < 8]
    near, pred = path_near(local, model, frame, orbit)
    exps = []
    for e, p in zip(near.itertuples(), pred):
        need = rmag + COLOUR[e.band] + DEPTH_MARGIN
        exps.append(dict(key=e.key, file=e.archive_filename, md5=e.md5sum, date=str(e.caldat), band=e.band,
                         exposure=float(e.exposure), depth=None if np.isnan(e.depth) else float(e.depth),
                         seeing=None if np.isnan(e.seeing) else float(e.seeing), proposal=e.proposal,
                         ra_center=float(e.ra_center), dec_center=float(e.dec_center), mjd_tai=float(e.mjd_tai),
                         jd_utc=float(e.jd_utc), nominal=dict(ra=p["ra"], dec=p["dec"], major=p["major"],
                                                              minor=p["minor"], pa=p["pa"]),
                         deep=bool(not np.isnan(e.depth) and e.depth >= need and not np.isnan(e.seeing))))
    exps.sort(key=lambda x: x["mjd_tai"], reverse=True)
    res["exposures"] = exps
    # Search nights: newest first, each with up to PER_NIGHT deepest exposures deep enough.
    by = {}
    for x in exps:
        if x["deep"]:
            by.setdefault(x["date"], []).append(x)
    search = []
    for date in sorted(by, reverse=True)[:NIGHTS_MAX]:
        rows = sorted(by[date], key=lambda x: -x["depth"])[:PER_NIGHT]
        # Template: deepest exposure of another night that holds the same sky, same band preferred.
        sky = rows[0]["nominal"]
        cand = local[(np.abs(local.mjd_tai.values - rows[0]["mjd_tai"]) >= TEMPLATE_GAP)
                     & (B.separation(local.ra_center.values, local.dec_center.values, sky["ra"], sky["dec"]) <= B.FOV - 0.1)]
        tmpl = None
        if len(cand):
            moved = B.predict(model, frame, orbit, cand.mjd_tai.values)
            ok = [i for i, p in enumerate(moved)
                  if B.separation(p["ra"], p["dec"], sky["ra"], sky["dec"]) * 3600 >= TEMPLATE_SHIFT + sky["major"]]
            cand = cand.iloc[ok]
            cand = cand[cand.depth.notna() & cand.seeing.notna()]
            if len(cand):
                cand = cand.assign(same=(cand.band == rows[0]["band"]))
                t = cand.sort_values(["same", "depth"], ascending=False).iloc[0]
                tmpl = dict(key=t.key, file=t.archive_filename, md5=t.md5sum, date=str(t.caldat), band=t.band,
                            exposure=float(t.exposure), depth=float(t.depth), seeing=float(t.seeing),
                            proposal=t.proposal, ra_center=float(t.ra_center), dec_center=float(t.dec_center),
                            mjd_tai=float(t.mjd_tai), jd_utc=float(t.jd_utc))
        search.append(dict(date=date, exposures=[x["key"] for x in rows], template=tmpl))
    res["search"] = search
    # Bound draws at every listed exposure (prediction test) and the template epochs.
    mjds = sorted({x["mjd_tai"] for x in exps})
    draws = {}
    if mjds:
        rng = np.random.default_rng(np.random.SeedSequence([SEED, int.from_bytes(o["key"].encode(), "big")]))
        try:
            for m, dirs in zip(mjds, sample_directions(model, orbit, [epoch(frame, m) for m in mjds], rng, count=DRAWS),
                               strict=True):
                xyz = dirs @ frame
                draws[f"{m:.8f}"] = np.stack([np.degrees(np.arctan2(xyz[:, 1], xyz[:, 0])) % 360,
                                              np.degrees(np.arcsin(xyz[:, 2]))]).astype("f8")
            res["draws"] = True
        except ValueError as e:
            res["draws"] = False
            res["draws_error"] = str(e)
    # The all-nights fit, for comparison only.
    if fits["all"] is not None and exps:
        ma, fa, oa = fits["all"]
        res["all_nominal"] = [dict(ra=p["ra"], dec=p["dec"], major=p["major"], minor=p["minor"], pa=p["pa"])
                              for p in B.predict(ma, fa, oa, np.array([x["mjd_tai"] for x in exps]))]
    return res, draws


_DF = None


def _init(run, scaled):
    global _DF, RUN, SCALED
    RUN, SCALED = run, scaled
    _DF = exposure_table()


def _select_worker(o):
    res, draws = select_one(o, _DF)
    if draws:
        np.savez(RUN / "draws" / f"{o['key']}.npz", **draws)
    return res


def select():
    from multiprocessing import Pool

    objs = objects()
    (RUN / "draws").mkdir(parents=True, exist_ok=True)
    with Pool(8, initializer=_init, initargs=(RUN, SCALED)) as pool:
        rows = pool.map(_select_worker, objs, chunksize=1)
    # Budget: objects in a seeded random order until the projected bytes reach PLAN_BYTES.
    order = np.random.default_rng(SEED).permutation(len(rows))
    used = 0
    for i in order:
        r = rows[i]
        nights = r.get("search", [])
        ccds = sum(len(n["exposures"]) + (n["template"] is not None) for n in nights)
        cost = ccds * CCD_BYTES + ccds * HEADER_BYTES
        r["pixel_test"] = bool(nights) and used + cost <= PLAN_BYTES
        r["budget_skipped"] = bool(nights) and not r["pixel_test"]
        if r["pixel_test"]:
            used += cost
    write(RUN / "plan.json", dict(seed=SEED, projected_bytes=used, objects=rows))
    print(len(rows), "objects;", sum(r["first3"].get("bound", False) for r in rows), "bound three-night fits;",
          sum(r["pixel_test"] for r in rows), "pixel tests;", sum(r["budget_skipped"] for r in rows),
          "skipped for budget; projected", round(used / 1e9, 2), "GB")


# ---------------------------------------------------------------- truth (Horizons)

def horizons_command(o):
    num = o["designation"].split("(")[0].strip()
    if num.isdigit():
        return f"{num};"
    return f"DES={o['provisional']};"


def truth():
    plan = read(RUN / "plan.json")
    for o in plan["objects"]:
        jds = sorted({x["jd_utc"] for x in o.get("exposures", [])} |
                     {n["template"]["jd_utc"] for n in o.get("search", []) if n["template"]})
        have = horizons(o) or {}
        jds = [jd for jd in jds if round(jd, 6) not in have]
        # Long time lists get HTTP 502 for some objects; 20 epochs per request always worked.
        for part in range(0, len(jds), 20):
            _horizons_part(o, jds[part:part + 20], OUT / "horizons" / f"{o['key']}_{jds[part]:.6f}.txt")


def _horizons_part(o, jds, dest):
    def check(p, n=len(jds)):
        text = p.read_text()
        if "$$SOE" not in text or "Cerro Tololo-DECam" not in text:
            raise ValueError(text[:300])
        if len(text.split("$$SOE")[1].split("$$EOE")[0].strip().splitlines()) != n:
            raise ValueError("row count")

    params = dict(format="text", COMMAND=f"'{horizons_command(o)}'", CENTER="'W84'", MAKE_EPHEM="'YES'",
                  EPHEM_TYPE="'OBSERVER'", TLIST_TYPE="'JD'", TIME_TYPE="'UT'",
                  TLIST=" ".join(f"'{jd:.8f}'" for jd in jds), QUANTITIES="'1,9,20,36'", CSV_FORMAT="'YES'",
                  ANG_FORMAT="'DEG'", EXTRA_PREC="'YES'", CAL_FORMAT="'JD'")
    try:
        fetch(dest, HORIZONS, params=params, ceiling=2_000_000, check=check)
        print(o["key"], o["designation"], len(jds), flush=True)
    except Exception as e:  # noqa: BLE001 - recorded, scored as missing truth
        print("NO TRUTH", o["key"], o["designation"], e, flush=True)
    time.sleep(0.5)


def horizons(o):
    parts = sorted((OUT / "horizons").glob(f"{o['key']}_*.txt"))
    if not parts:
        return None
    out = {}
    for p in parts:
        out.update(_horizons_file(o, p.read_text()))
    return out


def _horizons_file(o, text):
    name = o["provisional"].replace(" ", "")
    target = text.split("Target body name:")[1].splitlines()[0].replace(" ", "")
    if name not in target and o["designation"].split("(")[0].strip() not in target:
        raise ValueError(f"wrong target {target} for {o['designation']}")
    head = [h.strip() for h in text.split("$$SOE")[0].strip().splitlines()[-2].split(",")]
    col = {h: i for i, h in enumerate(head)}

    def num(f, name):
        v = f[col[name]] if name in col else ""
        return float(v) if v not in ("", "n.a.") else None

    out = {}
    for line in csv.reader(text.split("$$SOE")[1].split("$$EOE")[0].strip().splitlines()):
        f = [x.strip() for x in line]
        out[round(float(f[0]), 6)] = dict(ra=float(f[3]), dec=float(f[4]), vmag=num(f, "APmag"), delta=num(f, "delta"),
                                          sigma3=float(np.hypot(num(f, "RA_3sigma") or 0, num(f, "DEC_3sigma") or 0)))
    return out


def at(truthmap, jd):
    k = round(jd, 6)
    if k in truthmap:
        return truthmap[k]
    best = min(truthmap, key=lambda j: abs(j - jd))
    if abs(best - jd) * 86400 > 0.2:
        raise KeyError(jd)
    return truthmap[best]


# ---------------------------------------------------------------- criterion 1: prediction

def tangent(ra, dec, ra0, dec0):
    """Gnomonic offsets (arcsec) of (ra, dec) about (ra0, dec0)."""
    a, d, a0, d0 = map(np.radians, (ra, dec, ra0, dec0))
    c = np.sin(d0) * np.sin(d) + np.cos(d0) * np.cos(d) * np.cos(a - a0)
    x = np.cos(d) * np.sin(a - a0) / c
    y = (np.cos(d0) * np.sin(d) - np.sin(d0) * np.cos(d) * np.cos(a - a0)) / c
    return np.degrees(x) * 3600, np.degrees(y) * 3600


def in_hull(points, query, widen):
    """Is `query` inside the convex hull of `points` widened by `widen` (same units)?"""
    from scipy.spatial import ConvexHull

    hull = ConvexHull(points)
    eq = hull.equations  # n.x + b <= 0 inside
    return bool(np.all(eq[:, :2] @ query + eq[:, 2] <= widen))


def ellipse_d(dx, dy, r):
    """Distance in units of the 95% ellipse (<= 1 inside)."""
    pa = np.radians(r["pa"])
    u = np.array([np.sin(pa), np.cos(pa)])  # major axis, east of north
    v = np.array([np.cos(pa), -np.sin(pa)])
    a = dx * u[0] + dy * u[1]
    b = dx * v[0] + dy * v[1]
    return float(np.hypot(a / r["major"], b / r["minor"]))


def predict():
    plan = read(RUN / "plan.json")
    rows = []
    for o in plan["objects"]:
        exps = o.get("exposures", [])
        if not exps:
            continue
        tm = horizons(o)
        draws = np.load(RUN / "draws" / f"{o['key']}.npz") if o.get("draws") else None
        for i, x in enumerate(exps):
            r = dict(key=o["key"], designation=o["designation"], date=x["date"], file=Path(x["file"]).name,
                     years_back=None, truth=tm is not None, in_region=None)
            if tm is None:
                rows.append(r)
                continue
            t = at(tm, x["jd_utc"])
            n = x["nominal"]
            dx, dy = tangent(t["ra"], t["dec"], n["ra"], n["dec"])
            r.update(miss_arcsec=float(np.hypot(dx, dy)), ellipse_d=ellipse_d(dx, dy, n),
                     major=n["major"], minor=n["minor"], vmag=t["vmag"])
            if o.get("all_nominal"):
                m = o["all_nominal"][i]
                ax, ay = tangent(t["ra"], t["dec"], m["ra"], m["dec"])
                r.update(all_miss_arcsec=float(np.hypot(ax, ay)), all_ellipse_d=ellipse_d(ax, ay, m))
            if draws is not None:
                ra, dec = draws[f"{x['mjd_tai']:.8f}"]
                px, py = tangent(ra, dec, n["ra"], n["dec"])
                r["in_region"] = in_hull(np.c_[px, py], np.array([dx, dy]), 1.0)
            rows.append(r)
    write(RUN / "predict.json", rows)
    ok = [r for r in rows if r["truth"]]
    inside = [r for r in ok if r["in_region"]]
    miss = np.array([r["miss_arcsec"] for r in ok])
    print(f"{len(ok)} exposures with truth ({len({r['key'] for r in ok})} objects); inside bound region "
          f"{len(inside)}/{len(ok)} = {len(inside) / max(len(ok), 1):.3f}; inside linear 95% ellipse "
          f"{sum(r['ellipse_d'] <= 1 for r in ok)}; miss median {np.median(miss):.1f}\" p90 {np.percentile(miss, 90):.1f}\"")


# ---------------------------------------------------------------- archive metadata and CCDs

def needed():
    """Every exposure the pixel test needs: (row, role, object key, night date)."""
    plan = read(RUN / "plan.json")
    out = []
    for o in plan["objects"]:
        if not o.get("pixel_test"):
            continue
        exps = {x["key"]: x for x in o["exposures"]}
        for n in o["search"]:
            for k in n["exposures"]:
                out.append((exps[k], "search", o["key"], n["date"]))
            if n["template"]:
                out.append((n["template"], "template", o["key"], n["date"]))
    return out


def meta():
    rows = {r["key"]: r for r, *_ in needed()}
    # Mask and weight md5s: one archive query per night, within the pointings' own bounding box.
    by = {}
    for r in rows.values():
        by.setdefault(r["date"], []).append(r)
    jobs = []
    for date, rs in by.items():
        ra = [x["ra_center"] for x in rs]
        dec = [x["dec_center"] for x in rs]
        for prod in ("dqmask", "wtmap"):
            payload = dict(outfields=["md5sum", "archive_filename"],
                           search=[["instrument", "decam"], ["proc_type", "instcal"], ["prod_type", prod],
                                   ["caldat", date, date], ["ra_center", min(ra) - 0.02, max(ra) + 0.02],
                                   ["dec_center", min(dec) - 0.02, max(dec) + 0.02]])
            jobs.append((OUT / "meta" / f"{prod}_{date}.json", API + "/adv_search/find/?limit=5000", payload))
    with cf.ThreadPoolExecutor(5) as pool:
        list(pool.map(lambda j: fetch(j[0], j[1], payload=j[2], ceiling=5_000_000, check=is_json), jobs))
        list(pool.map(lambda r: fetch(OUT / "headers" / f"{r['key']}.json", f"{API}/header/{r['md5']}/?format=json",
                                      ceiling=5_000_000, check=is_json), rows.values()))
    print("metadata for", len(rows), "exposures; bytes so far", charge(0, "meta"))


def products(row):
    names = {}
    for prod, tag in (("dqmask", "_ood_"), ("wtmap", "_oow_")):
        want = Path(row["file"]).name.replace("_ooi_", tag)
        hits = [x for x in read(OUT / "meta" / f"{prod}_{row['date']}.json")[1:] if Path(x["archive_filename"]).name == want]
        if len(hits) != 1:
            raise ValueError(f"{len(hits)} {prod} for {want}")
        names[prod] = hits[0]["md5sum"]
    return {"img": row["md5"], "dqm": names["dqmask"], "wt": names["wtmap"]}


def ccd_files(key, ext):
    base = OUT / "ccd" / f"{key}_{ext}"
    return {"img": base.with_name(base.name + "_img.fits"), "dqm": base.with_name(base.name + "_dqm.fits"),
            "wt": OUT / "weight" / f"{key}_{ext}_img.fits"}  # the image cache's naming, as in cosmos_decam/weight


def choose():
    """For a search exposure, CCDs holding draws of its own epoch; for a template, CCDs holding the search night's draws."""
    from astropy.wcs import WCS
    from scripts.common.decam_download import hdr_from_json

    plan = {o["key"]: o for o in read(RUN / "plan.json")["objects"]}
    out = []
    for row, role, okey, date in needed():
        o = plan[okey]
        night = next(n for n in o["search"] if n["date"] == date)
        first = next(x for x in o["exposures"] if x["key"] == night["exposures"][0])
        target = row if role == "search" else first
        ra, dec = np.load(RUN / "draws" / f"{okey}.npz")[f"{target['mjd_tai']:.8f}"]
        h = read(OUT / "headers" / f"{row['key']}.json")
        try:
            prods = products(row)
        except ValueError as e:
            out.append(dict(object=okey, night=date, role=role, key=row["key"], error=str(e)))
            continue
        for i, head in enumerate(h[1:], 1):
            if "CRVAL1" not in head:
                continue
            w = WCS(hdr_from_json(head))
            c = w.all_pix2world([[1023, 2047]], 0)[0]
            if B.separation(c[0], c[1], ra.mean(), dec.mean()) > 0.4:
                continue
            x, y = w.all_world2pix(ra, dec, 0)
            cover = float(((x > 15) & (x < head["NAXIS1"] - 16) & (y > 15) & (y < head["NAXIS2"] - 16)).mean())
            if cover >= 0.005:
                out.append(dict(object=okey, night=date, role=role, key=row["key"], hdu=i, ext=head["EXTNAME"],
                                expnum=h[0]["EXPNUM"], coverage=cover, products=prods, band=row["band"],
                                seeing=row["seeing"], mjd_tai=row["mjd_tai"], jd_utc=row["jd_utc"],
                                epoch_mjd=target["mjd_tai"]))
    # The plan's budget rule again, on the actual CCDs: whole objects in the seeded order until BUDGET, counting
    # bytes already transferred plus CCDs not yet on disk.
    objs = read(RUN / "plan.json")["objects"]
    order = [objs[i]["key"] for i in np.random.default_rng(SEED).permutation(len(objs))]
    used, take = charge(0, "choose"), set()
    for k in order:
        mine = {(c["key"], c["ext"]) for c in out if c["object"] == k and "ext" in c}
        if not mine:
            continue
        new = {m for m in mine - take if not all(p.exists() for p in ccd_files(*m).values())}
        cost = len(new) * CCD_BYTES
        if used + cost > BUDGET:
            continue
        take |= mine
        used += cost
    keep = {c["object"] for c in out if (c.get("key"), c.get("ext")) in take}
    for c in out:
        c["fetch"] = c["object"] in keep
    write(RUN / "ccds.json", out)
    print("objects fetched", len(keep), "of", len({c["object"] for c in out}), "; projected total", round(used / 1e9, 2), "GB")
    ok = [c for c in out if "ext" in c and c["fetch"]]
    print(len(ok), "CCDs;", len({(c["key"], c["ext"]) for c in ok}), "distinct;",
          sum("error" in c for c in out), "exposures without mask/weight;",
          f"projected {len({(c['key'], c['ext']) for c in ok}) * CCD_BYTES / 1e9:.2f} GB")


def get():
    ccds = [c for c in read(RUN / "ccds.json") if "ext" in c and c["fetch"]]
    jobs = {}
    for c in ccds:
        for t, p in ccd_files(c["key"], c["ext"]).items():
            jobs[p] = (f"{API}/retrieve/{c['products'][t]}/?hdus={c['hdu']}", p)

    def pull(job):
        url, p = job
        try:
            fetch(p, url, ceiling=36_000_000, check=is_fits)
        except Exception as e:  # noqa: BLE001
            print("FAILED", p.name, e, flush=True)

    with (OUT / ".lock").open("a") as f, cf.ThreadPoolExecutor(8) as pool:
        fcntl.flock(f, fcntl.LOCK_EX | fcntl.LOCK_NB)
        list(pool.map(pull, jobs.values()))
    print("files", sum(p.exists() for p in jobs), "/", len(jobs), "bytes so far", charge(0, "get"))


# ---------------------------------------------------------------- pixels

def verify(c):
    from astropy.io import fits
    from scripts.planet_x2.colab_worker import Reader, data_span, datasum, read_header

    for kind, p in ccd_files(c["key"], c["ext"]).items():
        with p.open("rb") as f:
            stream = Reader(iter(lambda: f.read(1 << 20), b""))
            _, primary = read_header(stream)
            stream.copy_summed(data_span(primary))
            hdr, m = read_header(stream)
            got = stream.copy_summed(data_span(m))
            if not stream.at_end() or datasum(hdr) != got or m.get("EXTNAME") != c["ext"]:
                raise ValueError((p.name, kind, m.get("EXTNAME")))
        with fits.open(p) as h:
            if len(h) != 2 or h[0].header["EXPNUM"] != c["expnum"]:
                raise ValueError((p.name, "EXPNUM"))


def snr_map(c):
    """Matched-filter S/N image (2.65 px Gaussian, broad background removed, as cosmos_measure), its WCS and FWHM (px)."""
    from astropy.io import fits
    from astropy.wcs import WCS
    from scipy.ndimage import gaussian_filter

    p = ccd_files(c["key"], c["ext"])
    with fits.open(p["img"]) as h:
        w = WCS(h[1].header)
        img = h[1].data.astype("f4")
    fwhm = c["seeing"] / PIX
    with fits.open(p["dqm"]) as h:
        good = h[1].data == 0
    with fits.open(p["wt"]) as h:
        good &= h[1].data > 0
    good &= np.isfinite(img)
    med = np.nanmedian(np.where(good[::8, ::8], img[::8, ::8], np.nan))
    psf = fwhm / 2.35482
    sigma = max(2.65, psf * 1.05)
    broad = 7.0
    image = np.where(good, img - med, 0.0)
    sm = gaussian_filter(image, np.sqrt(sigma ** 2 - psf ** 2)) - gaussian_filter(image, np.sqrt(broad ** 2 - psf ** 2))
    cover = gaussian_filter(good.astype("f8"), np.sqrt(sigma ** 2 - psf ** 2))
    sm[(cover < 0.9) | ~good] = np.nan
    v = sm[::4, ::4]
    v = v[np.isfinite(v)]
    m = np.median(v)
    s = 1.4826 * np.median(np.abs(v - m))
    return ((sm - m) / s).astype("f4"), w, fwhm


def peaks(z, mask, floor):
    from scipy.ndimage import maximum_filter

    zz = np.where(np.isfinite(z), z, -np.inf)
    pk = (zz == maximum_filter(zz, size=5)) & (zz >= floor) & mask
    y, x = np.nonzero(pk)
    return x, y, zz[y, x]


def near_max(z, w, ra, dec, radius_px):
    x, y = w.all_world2pix([[ra, dec]], 0)[0]
    if not (0 <= x < z.shape[1] and 0 <= y < z.shape[0]):
        return None
    r = int(np.ceil(radius_px))
    xi, yi = int(round(x)), int(round(y))
    y0, y1 = max(yi - r, 0), min(yi + r + 1, z.shape[0])
    x0, x1 = max(xi - r, 0), min(xi + r + 1, z.shape[1])
    sub = z[y0:y1, x0:x1]
    gy, gx = np.mgrid[y0:y1, x0:x1]
    sel = np.hypot(gx - x, gy - y) <= radius_px
    vals = sub[sel]
    vals = vals[np.isfinite(vals)]
    return float(vals.max()) if len(vals) else None


def region_mask(shape, w, ra, dec, widen_px):
    """Convex hull of the draws' pixels, widened by `widen_px`."""
    from scipy.spatial import ConvexHull

    x, y = w.all_world2pix(ra, dec, 0)
    pts = np.c_[x, y]
    eq = ConvexHull(pts).equations
    x0, x1 = int(max(x.min() - widen_px - 2, 0)), int(min(x.max() + widen_px + 2, shape[1] - 1))
    y0, y1 = int(max(y.min() - widen_px - 2, 0)), int(min(y.max() + widen_px + 2, shape[0] - 1))
    mask = np.zeros(shape, bool)
    if x1 < x0 or y1 < y0:
        return mask
    gy, gx = np.mgrid[y0:y1 + 1, x0:x1 + 1]
    inside = np.all(eq[:, 0, None, None] * gx + eq[:, 1, None, None] * gy + eq[:, 2, None, None] <= widen_px, axis=0)
    mask[y0:y1 + 1, x0:x1 + 1] = inside
    return mask


def measure():
    """Blind search of each night's region (no truth), then the truth position, then a chance rate."""
    from scripts.common.image_cache import Cache

    plan = {o["key"]: o for o in read(RUN / "plan.json")["objects"]}
    ccds = [c for c in read(RUN / "ccds.json") if "ext" in c and c["fetch"]]
    have = [c for c in ccds if all(p.exists() for p in ccd_files(c["key"], c["ext"]).values())]
    paths = sorted({str(p) for c in have for p in ccd_files(c["key"], c["ext"]).values()})
    cache = Cache()
    cache.need(paths, dry=True)
    results = []
    with cache.images(*paths):
        bad = []
        for c in have:
            try:
                verify(c)
            except (ValueError, OSError) as e:
                bad.append(dict(key=c["key"], ext=c["ext"], error=repr(e)))
        have = [c for c in have if not any(b["key"] == c["key"] and b["ext"] == c["ext"] for b in bad)]
        maps = {}

        def load(c):
            k = (c["key"], c["ext"])
            if k not in maps:
                maps[k] = snr_map(c)
            return maps[k]

        nights = {}
        for c in have:
            nights.setdefault((c["object"], c["night"]), []).append(c)
        for (okey, date), cs in sorted(nights.items()):
            maps.clear()
            o = plan[okey]
            draws = np.load(RUN / "draws" / f"{okey}.npz")
            tm = horizons(o)
            search = [c for c in cs if c["role"] == "search"]
            tmpl = [c for c in cs if c["role"] == "template"]
            res = dict(object=okey, designation=o["designation"], night=date, r_mag=o["r_mag"], a=o["a"],
                       exposures=len({c["key"] for c in search}), template=bool(tmpl), candidates=[])
            cand = []      # (z, ra, dec, key)
            area = 0.0
            chance_n = chance_area = 0.0
            truth_z = []
            for c in search:
                z, w, fwhm = load(c)
                ra, dec = draws[f"{c['epoch_mjd']:.8f}"]
                mask = region_mask(z.shape, w, ra, dec, fwhm) & np.isfinite(z)
                area += mask.sum() * PIX ** 2
                x, y, v = peaks(z, mask, 5.0)
                if len(x):
                    sky = w.all_pix2world(np.c_[x, y], 0)
                    cand += [(float(vv), float(s[0]), float(s[1]), c["key"]) for vv, s in zip(v, sky)]
                # Chance rate: peaks on the rest of the CCD, away from the region, under the same tests.
                far = ~region_mask(z.shape, w, ra, dec, fwhm + 30 / PIX) & np.isfinite(z)
                cx, cy, cv = peaks(z, far, 5.0)
                csky = w.all_pix2world(np.c_[cx, cy], 0) if len(cx) else np.zeros((0, 2))
                kept = sum(_passes(cs, load, c, s[0], s[1]) for s in csky[:4000])
                chance_n += kept * (len(cx) / max(min(len(cx), 4000), 1))
                chance_area += far.sum() * PIX ** 2
                if tm is not None:
                    t = at(tm, c["jd_utc"])
                    truth_z.append(near_max(z, w, t["ra"], t["dec"], match_radius(t) / PIX))
            res["region_arcsec2"] = area / max(len(search), 1)
            res["chance_per_region"] = chance_n / max(chance_area, 1) * res["region_arcsec2"]
            res["truth_z"] = truth_z
            vis = [v for v in truth_z if v is not None]
            res["visible"] = bool(vis) and max(vis) >= 5
            kept = [k for k in cand if _passes(cs, load, next(c for c in search if c["key"] == k[3]), k[1], k[2])]
            kept.sort(reverse=True)
            res["candidates"] = [dict(z=k[0], ra=k[1], dec=k[2], exposure=k[3]) for k in kept[:10]]
            res["kept"] = len(kept)
            res["truth_rank"] = None
            if tm is not None:
                for rank, k in enumerate(kept):
                    t = at(tm, next(c for c in search if c["key"] == k[3])["jd_utc"])
                    if np.hypot(*tangent(k[1], k[2], t["ra"], t["dec"])) <= match_radius(t):
                        res["truth_rank"] = rank
                        break
            res["raw_peaks"] = len(cand)
            if kept and tm is not None:
                top = kept[0]
                c = next(c for c in search if c["key"] == top[3])
                t = at(tm, c["jd_utc"])
                dx, dy = tangent(top[1], top[2], t["ra"], t["dec"])
                res["top_sep_arcsec"] = float(np.hypot(dx, dy))
                res["match_radius"] = match_radius(t)
                res["recovered"] = res["top_sep_arcsec"] <= res["match_radius"]
            else:
                res["recovered"] = False
            results.append(res)
            print(okey, o["designation"], date, "visible" if res["visible"] else "not visible",
                  "recovered" if res["recovered"] else "missed", "peaks", len(cand), "kept", len(kept),
                  "top sep", round(res.get("top_sep_arcsec", np.nan), 2), "truth z", truth_z, flush=True)
    write(RUN / "pixels.json", results)
    write(RUN / "pixels_excluded.json", bad)


def match_radius(t):
    """1", or the Horizons 3-sigma position uncertainty if larger."""
    return max(1.0, t.get("sigma3") or 0.0)


def _passes(cs, load, c, ra, dec):
    """A peak counts unless another search exposure of the night covers it with z < 3 within 1" on every CCD that holds
    it, or a template CCD shows z >= 3 within 1.3". A position no other exposure covers is not tested."""
    for key in {o["key"] for o in cs if o["role"] == "search"} - {c["key"]}:
        vals = [near_max(*load(o)[:2], ra, dec, 1.0 / PIX) for o in cs if o["role"] == "search" and o["key"] == key]
        vals = [v for v in vals if v is not None]
        if vals and max(vals) < 3:
            return False
    for t in cs:
        if t["role"] != "template":
            continue
        z, w, _ = load(t)
        v = near_max(z, w, ra, dec, 1.3 / PIX)
        if v is not None and v >= 3:
            return False
    return True


def report():
    plan = read(RUN / "plan.json")
    pred = read(RUN / "predict.json")
    pix = read(RUN / "pixels.json") if (RUN / "pixels.json").exists() else []
    ok = [r for r in pred if r["truth"]]
    by_obj = {}
    for r in pix:
        by_obj.setdefault(r["object"], []).append(r)
    tested = sorted({c["object"] for c in read(RUN / "ccds.json") if c.get("fetch")})
    visible = [k for k in tested if any(r["visible"] for r in by_obj.get(k, []))]
    recovered = [k for k in visible if any(r["visible"] and r["recovered"] for r in by_obj[k])]
    out = dict(
        objects=len(plan["objects"]),
        prediction=dict(exposures=len(ok), objects=len({r["key"] for r in ok}),
                        inside_region=sum(bool(r["in_region"]) for r in ok),
                        inside_fraction=sum(bool(r["in_region"]) for r in ok) / max(len(ok), 1),
                        inside_linear_ellipse=sum(r["ellipse_d"] <= 1 for r in ok),
                        miss_median=float(np.median([r["miss_arcsec"] for r in ok])) if ok else None,
                        miss_p90=float(np.percentile([r["miss_arcsec"] for r in ok], 90)) if ok else None,
                        all_miss_median=float(np.median([r["all_miss_arcsec"] for r in ok if "all_miss_arcsec" in r]))
                        if ok else None),
        pixels=dict(tested=len(tested), with_ccds=len(by_obj), visible=len(visible), recovered=len(recovered),
                    recovery_fraction=len(recovered) / max(len(visible), 1),
                    any_night_recovered=len([k for k in tested if any(r["recovered"] for r in by_obj.get(k, []))]),
                    nights=len(pix), chance_per_region_mean=float(np.mean([r["chance_per_region"] for r in pix])) if pix else None,
                    wrong_top=len([r for r in pix if r["candidates"] and not r["recovered"]])),
        bytes=charge(0, "report"))
    out["criteria"] = dict(prediction=out["prediction"]["inside_fraction"] >= 0.9,
                           recovery=out["pixels"]["recovery_fraction"] >= 0.8)
    write(RUN / "report.json", out)
    print(json.dumps(out, indent=1))


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("what", choices=("select", "truth", "predict", "meta", "choose", "get", "measure", "report"))
    ap.add_argument("--fetch", action="store_true", help="allow network access (truth, meta, get)")
    ap.add_argument("--run", type=int, choices=(1, 2), required=True, help="1: fit as frozen; 2: scaled prior")
    a = ap.parse_args()
    if a.run == 2:
        RUN, SCALED, BUDGET = OUT / "v2", True, RERUN_BYTES
    RUN.mkdir(parents=True, exist_ok=True)
    if a.what in ("truth", "meta", "get") and not a.fetch:
        raise SystemExit(f"{a.what} downloads; pass --fetch")
    globals()[a.what]()
