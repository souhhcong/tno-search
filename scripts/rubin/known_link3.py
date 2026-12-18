"""Three-or-more-night DECam linking of known TNOs from their Rubin orbits (protocol: plans/known_link3.md).

    .venv/bin/python -B -m scripts.rubin.known_link3 plan                 # extra nights to fetch (no network)
    .venv/bin/python -B -m scripts.rubin.known_link3 meta --fetch         # mask/weight md5s, headers, Horizons
    .venv/bin/python -B -m scripts.rubin.known_link3 choose               # CCDs, whole objects in seeded order
    .venv/bin/python -B -m scripts.rubin.known_link3 get --fetch          # CCD image, mask, weight
    .venv/bin/python -B -m scripts.rubin.known_link3 candidates [--veto soft]
    .venv/bin/python -B -m scripts.rubin.known_link3 link [--veto soft]
    .venv/bin/python -B -m scripts.rubin.known_link3 report [--veto soft]

Objects: the 22 known TNOs with >= 3 deep DECam nights in the run-2 plan. Up to two extra deep nights each, not yet on
disk, the smallest predicted run-2 regions first. Each night: up to two deepest exposures and one template, chosen as
in known_decam. Linking extends every two-night link (known_link's gates) to the object's other nights, adding the
lowest-chi2 candidate inside each night's 95% ellipse while the total added chi2 stays within the 99.73% gate.
Writes data/rubin/known_decam/link3/ (link3_soft/ with --veto soft). Transfers: 2 GB on top of the first 3 GB.
"""
import concurrent.futures as cf
import json
import sys
import warnings
from itertools import combinations
from multiprocessing import Pool

import numpy as np
from scipy.stats import chi2 as CHI2

from scripts.common.rubin_orbit import Observation, regions
from scripts.rubin import known_decam as K
from scripts.rubin import known_link as L
from scripts.rubin import rubin_backsearch as B

OUT = K.OUT / "link3"
SEED = 20261220
EXTRA = 2                    # extra nights per object
LIMIT = 5_000_000_000        # total approved transfer (first 3 GB + 2 GB), checked by known_decam.charge
BUDGET = 4_900_000_000       # total the CCD choice may project, leaving room for retries
SHIFTS = L.SHIFTS


def gate(points):
    """99.73% chi2 added by `points` DECam positions (2 dof each)."""
    return float(CHI2.ppf(0.9973, 2 * points))


# ---------------------------------------------------------------- plan (no network)

def plan():
    objs = [o for o in K.read(K.OUT / "v2" / "plan.json")["objects"]
            if len({x["date"] for x in o.get("exposures", []) if x["deep"]}) >= 3]
    disk = L.nights_on_disk()
    rubin = {o["key"]: o for o in K.objects() if o["key"] in {x["key"] for x in objs}}
    df = K.exposure_table()
    out = []
    for o in objs:
        model, frame, orbit, _ = L.rubin_fit(rubin[o["key"]])
        by = {}
        for x in o["exposures"]:
            if x["deep"] and x["date"] not in disk.get(o["key"], {}):
                by.setdefault(x["date"], []).append(x)
        ranked = sorted(by, key=lambda d: (min(x["nominal"]["major"] for x in by[d]), d))[:EXTRA]
        g = rubin[o["key"]]["rows"]
        local = df[B.separation(df.ra_center.values, df.dec_center.values, float(g.ra.iloc[0]), float(g.dec.iloc[0])) < 8]
        nights = []
        for date in ranked:
            rows = sorted(by[date], key=lambda x: -x["depth"])[:K.PER_NIGHT]
            nights.append(dict(date=date, exposures=[x["key"] for x in rows], template=template(local, model, frame, orbit, rows[0])))
        out.append(dict(key=o["key"], designation=o["designation"], nights=nights))
        print(o["designation"], [(n["date"], len(n["exposures"]), bool(n["template"])) for n in nights], flush=True)
    K.write(OUT / "plan.json", out)


def template(local, model, frame, orbit, first):
    """known_decam.select_one's rule: deepest exposure of another night holding the same sky, same band preferred."""
    sky = first["nominal"]
    cand = local[(np.abs(local.mjd_tai.values - first["mjd_tai"]) >= K.TEMPLATE_GAP)
                 & (B.separation(local.ra_center.values, local.dec_center.values, sky["ra"], sky["dec"]) <= B.FOV - 0.1)]
    if not len(cand):
        return None
    moved = B.predict(model, frame, orbit, cand.mjd_tai.values)
    ok = [i for i, p in enumerate(moved)
          if B.separation(p["ra"], p["dec"], sky["ra"], sky["dec"]) * 3600 >= K.TEMPLATE_SHIFT + sky["major"]]
    cand = cand.iloc[ok]
    cand = cand[cand.depth.notna() & cand.seeing.notna()]
    if not len(cand):
        return None
    t = cand.assign(same=(cand.band == first["band"])).sort_values(["same", "depth"], ascending=False).iloc[0]
    return dict(key=t.key, file=t.archive_filename, md5=t.md5sum, date=str(t.caldat), band=t.band,
                exposure=float(t.exposure), depth=float(t.depth), seeing=float(t.seeing), proposal=t.proposal,
                ra_center=float(t.ra_center), dec_center=float(t.dec_center), mjd_tai=float(t.mjd_tai),
                jd_utc=float(t.jd_utc))


def needed():
    base = {o["key"]: o for o in K.read(K.OUT / "v2" / "plan.json")["objects"]}
    out = []
    for o in K.read(OUT / "plan.json"):
        exps = {x["key"]: x for x in base[o["key"]]["exposures"]}
        for n in o["nights"]:
            for k in n["exposures"]:
                out.append((exps[k], "search", o["key"], n["date"]))
            if n["template"]:
                out.append((n["template"], "template", o["key"], n["date"]))
    return out


# ---------------------------------------------------------------- transfers

def meta():
    """Mask/weight md5s per (object, night), FITS headers per exposure, Horizons at the new templates."""
    rows = needed()
    jobs = []
    for (okey, date) in sorted({(r[2], r[3]) for r in rows}):
        rs = [r[0] for r in rows if r[2] == okey and r[3] == date]
        dates = sorted({x["date"] for x in rs})
        for d in dates:
            ra = [x["ra_center"] for x in rs if x["date"] == d]
            dec = [x["dec_center"] for x in rs if x["date"] == d]
            for prod in ("dqmask", "wtmap"):
                payload = dict(outfields=["md5sum", "archive_filename"],
                               search=[["instrument", "decam"], ["proc_type", "instcal"], ["prod_type", prod],
                                       ["caldat", d, d], ["ra_center", min(ra) - 0.02, max(ra) + 0.02],
                                       ["dec_center", min(dec) - 0.02, max(dec) + 0.02]])
                jobs.append((OUT / "meta" / f"{prod}_{d}_{okey}.json", K.API + "/adv_search/find/?limit=5000", payload))
    with cf.ThreadPoolExecutor(4) as pool:
        list(pool.map(lambda j: K.fetch(j[0], j[1], payload=j[2], ceiling=5_000_000, check=K.is_json), jobs))
        list(pool.map(lambda r: K.fetch(K.OUT / "headers" / f"{r['key']}.json",
                                        f"{K.API}/header/{r['md5']}/?format=json", ceiling=5_000_000, check=K.is_json),
                      {r[0]["key"]: r[0] for r in rows}.values()))
    base = {o["key"]: o for o in K.read(K.OUT / "v2" / "plan.json")["objects"]}
    for okey in sorted({r[2] for r in rows}):
        o = base[okey]
        have = K.horizons(o) or {}
        jds = sorted({r[0]["jd_utc"] for r in rows if r[2] == okey})
        jds = [jd for jd in jds if round(jd, 6) not in have]
        for part in range(0, len(jds), 20):
            K._horizons_part(o, jds[part:part + 20], K.OUT / "horizons" / f"{okey}_{jds[part]:.6f}.txt")
    print("metadata for", len(rows), "exposures; bytes so far", K.charge(0, "link3 meta"))


def products(row, okey):
    names = {}
    for prod, tag in (("dqmask", "_ood_"), ("wtmap", "_oow_")):
        want = K.Path(row["file"]).name.replace("_ooi_", tag)
        hits = [x for x in K.read(OUT / "meta" / f"{prod}_{row['date']}_{okey}.json")[1:]
                if K.Path(x["archive_filename"]).name == want]
        if len(hits) != 1:
            raise ValueError(f"{len(hits)} {prod} for {want}")
        names[prod] = hits[0]["md5sum"]
    return {"img": row["md5"], "dqm": names["dqmask"], "wt": names["wtmap"]}


def choose():
    """known_decam.choose's coverage rule on the extra nights; whole objects in seeded order within BUDGET."""
    from astropy.wcs import WCS
    from scripts.common.decam_download import hdr_from_json

    base = {o["key"]: o for o in K.read(K.OUT / "v2" / "plan.json")["objects"]}
    extra = {o["key"]: o for o in K.read(OUT / "plan.json")}
    out = []
    for row, role, okey, date in needed():
        night = next(n for n in extra[okey]["nights"] if n["date"] == date)
        first = next(x for x in base[okey]["exposures"] if x["key"] == night["exposures"][0])
        target = row if role == "search" else first
        ra, dec = np.load(K.OUT / "v2" / "draws" / f"{okey}.npz")[f"{target['mjd_tai']:.8f}"]
        h = K.read(K.OUT / "headers" / f"{row['key']}.json")
        try:
            prods = products(row, okey)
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
    order = [k for k in np.array(sorted(extra))[np.random.default_rng(SEED).permutation(len(extra))]]
    used, take = K.charge(0, "link3 choose"), set()
    for k in order:
        mine = {(c["key"], c["ext"]) for c in out if c["object"] == k and "ext" in c}
        new = {m for m in mine - take if not all(p.exists() for p in K.ccd_files(*m).values())}
        if not mine or used + len(new) * K.CCD_BYTES > BUDGET:
            continue
        take |= mine
        used += len(new) * K.CCD_BYTES
    keep = {c["object"] for c in out if (c.get("key"), c.get("ext")) in take}
    for c in out:
        c["fetch"] = c["object"] in keep
    K.write(OUT / "ccds.json", out)
    ok = [c for c in out if "ext" in c and c["fetch"]]
    print("objects", len(keep), "of", len(extra), ";", len({(c["key"], c["ext"]) for c in ok}), "distinct CCDs;",
          sum("error" in c for c in out), "exposures without mask/weight; projected total", round(used / 1e9, 2), "GB")


def get():
    ccds = [c for c in K.read(OUT / "ccds.json") if "ext" in c and c["fetch"]]
    jobs = {}
    for c in ccds:
        for t, p in K.ccd_files(c["key"], c["ext"]).items():
            jobs[p] = f"{K.API}/retrieve/{c['products'][t]}/?hdus={c['hdu']}"

    def pull(item):
        p, url = item
        try:
            K.fetch(p, url, ceiling=36_000_000, check=K.is_fits)
        except Exception as e:  # noqa: BLE001
            print("FAILED", p.name, e, flush=True)

    # Four threads reserve at most 144 MB at once; stay serial near the cap.
    items = sorted(jobs.items(), key=lambda kv: str(kv[0]))
    with cf.ThreadPoolExecutor(4) as pool:
        list(pool.map(pull, items))
    print("files", sum(p.exists() for p in jobs), "/", len(jobs), "bytes so far", K.charge(0, "link3 get"))


# ---------------------------------------------------------------- linking (no network)

def nights_on_disk():
    """known_link.nights_on_disk plus the extra nights."""
    out = L.nights_on_disk()
    for c in K.read(OUT / "ccds.json"):
        if "ext" not in c or not c.get("fetch"):
            continue
        if not all(p.exists() for p in K.ccd_files(c["key"], c["ext"]).values()):
            continue
        night = out.setdefault(c["object"], {}).setdefault(c["night"], [])
        if not any((x["role"], x["key"], x["ext"]) == (c["role"], c["key"], c["ext"]) for x in night):
            night.append(c)
    return out


def candidates(soft):
    from scripts.common.image_cache import Cache

    keys = {o["key"] for o in K.read(OUT / "plan.json")}
    nights = nights_on_disk()
    objs = [o for o in K.objects() if o["key"] in keys and len(nights.get(o["key"], {})) >= 2]
    print(len(objs), "objects with two or more nights on disk", flush=True)
    paths = sorted({str(p) for k in keys for cs in nights.get(k, {}).values() for c in cs
                    for p in K.ccd_files(c["key"], c["ext"]).values()})
    cache = Cache()
    cache.need(paths, dry=True)
    RUN.mkdir(parents=True, exist_ok=True)
    with cache.images(*paths), Pool(6) as pool:
        res = dict(pool.map(L.candidates_one, [(o, nights[o["key"]], soft) for o in objs], chunksize=1))
    K.write(RUN / "candidates.json", res)


def ellipses(model, frame, orb, cands):
    return {m: next(regions(model, orb, [Observation.make(frame, "W84", m, 0., 0., L.SIGMA_DECAM, "decam")]))
            for m in {c["mjd_tai"] for c in cands}}


def inside(c, r):
    return K.ellipse_d(*K.tangent(c["ra"], c["dec"], r["ra"], r["dec"]), r) <= 1


def extend(model, frame, base, robs, track, orb, nights):
    """Add, night by night in time order, the lowest-chi2 candidate the current orbit predicts; returns the track."""
    added = None
    for date in sorted(nights):
        if date in track:
            continue
        cs = nights[date]
        ell = ellipses(model, frame, orb, cs)
        best = None
        for c in cs:
            if not inside(c, ell[c["mjd_tai"]]):
                continue
            got = L.refit(model, frame, base, robs, list(track.values()) + [c])
            if got and got[0].bound and got[1] <= gate(len(track) + 1) and (best is None or got[1] < best[1][1]):
                best = (c, got)
        if best:
            track = dict(track, **{date: best[0]})
            orb, added = best[1][0], best[1][1]
    return track, added


def link_one(job):
    o, cand = job
    model, frame, base, robs = L.rubin_fit(o)
    nights = {d: n["candidates"] for d, n in cand.items()}
    dates = sorted(nights)

    # The anchor night is never shifted, so its one-point refits and their ellipses (which depend only on exposure
    # times, not positions) are the same for the real run and every control: computed once per anchor night.
    ones, ells = {}, {}

    def run(shifted, anchor):
        tracks = []
        for i, a in enumerate(shifted[anchor]):
            if (anchor, i) not in ones:
                ones[anchor, i] = L.refit(model, frame, base, robs, [a])
            one = ones[anchor, i]
            if one is None or not one[0].bound or one[1] > gate(1):
                continue
            for older in [d for d in dates if d < anchor]:
                if (anchor, i, older) not in ells:
                    ells[anchor, i, older] = ellipses(model, frame, one[0], shifted[older])
                ell = ells[anchor, i, older]
                for b in shifted[older]:
                    if not inside(b, ell[b["mjd_tai"]]):
                        continue
                    two = L.refit(model, frame, base, robs, [a, b])
                    if two is None or not two[0].bound or two[1] > gate(2):
                        continue
                    track, added = extend(model, frame, base, robs, {anchor: a, older: b}, two[0], shifted)
                    tracks.append(dict(nights=sorted(track), points=[track[d] for d in sorted(track)],
                                       chi2_added=float(two[1] if added is None else added)))
        return tracks

    out = dict(tracks=[], controls=[])
    for anchor in dates[1:]:
        out["tracks"] += run(nights, anchor)
        for s in SHIFTS:
            moved = {d: (cs if d == anchor else [dict(c, **dict(zip(("ra", "dec"), L.offset(c["ra"], c["dec"], *s)))) for c in cs])
                     for d, cs in nights.items()}
            out["controls"].append(dict(anchor=anchor, shift=s, lengths=[len(t["nights"]) for t in run(moved, anchor)]))
    print(o["designation"], "tracks", len(out["tracks"]), "longest", max([len(t["nights"]) for t in out["tracks"]] or [0]),
          "control tracks", sum(len(c["lengths"]) for c in out["controls"]), flush=True)
    return o["key"], out


def link():
    cand = K.read(RUN / "candidates.json")
    objs = [o for o in K.objects() if o["key"] in cand]
    with Pool(8) as pool:
        res = dict(pool.map(link_one, [(o, cand[o["key"]]) for o in objs], chunksize=1))
    K.write(RUN / "links.json", res)


def report():
    cand = K.read(RUN / "candidates.json")
    links = K.read(RUN / "links.json")
    plan = {x["key"]: x for x in K.read(K.OUT / "v2" / "plan.json")["objects"]}
    rows = []
    for key, nights in cand.items():
        tm = K.horizons(plan[key])
        vis = [d for d, n in nights.items() if n["visible"]]
        tracks = links[key]["tracks"]
        best = min(tracks, key=lambda t: (-len(t["nights"]), t["chi2_added"])) if tracks else None
        right = lambda t: all(L.is_truth(tm, p) for p in t["points"])  # noqa: E731
        rows.append(dict(key=key, designation=plan[key]["designation"], nights=len(nights), visible_nights=len(vis),
                         truth_kept_nights=sum(any(L.is_truth(tm, c) for c in n["candidates"]) for n in nights.values()),
                         candidates={d: len(n["candidates"]) for d, n in nights.items()},
                         tracks=len(tracks), best_nights=len(best["nights"]) if best else 0,
                         best_correct=bool(best and right(best)),
                         any_correct=any(right(t) for t in tracks),
                         wrong_long=sum(len(t["nights"]) >= 3 and not right(t) for t in tracks),
                         controls=[len(c["lengths"]) for c in links[key]["controls"]],
                         controls_long=[sum(n >= 3 for n in c["lengths"]) for c in links[key]["controls"]]))
    el2 = [r for r in rows if r["visible_nights"] >= 2]
    el3 = [r for r in rows if r["visible_nights"] >= 3]
    trials = sum(len(r["controls"]) for r in rows)
    out = dict(objects=len(rows), eligible=len(el2), best_correct=sum(r["best_correct"] for r in el2),
               fraction=sum(r["best_correct"] for r in el2) / max(len(el2), 1),
               criterion=sum(r["best_correct"] for r in el2) / max(len(el2), 1) >= 0.8,
               eligible_three=len(el3),
               best_correct_three_nights=sum(r["best_correct"] and r["best_nights"] >= 3 for r in el3),
               control_tracks_per_trial=sum(sum(r["controls"]) for r in rows) / max(trials, 1),
               control_long_per_trial=sum(sum(r["controls_long"]) for r in rows) / max(trials, 1),
               wrong_long_per_object=float(np.mean([r["wrong_long"] for r in rows])) if rows else None, rows=rows)
    K.write(RUN / "report.json", out)
    for r in rows:
        print(r["designation"], "visible", r["visible_nights"], "/", r["nights"], "kept", r["truth_kept_nights"],
              "tracks", r["tracks"], "best", r["best_nights"], "nights correct", r["best_correct"], "any", r["any_correct"],
              "controls", sum(r["controls"]), "long", sum(r["controls_long"]))
    print({k: v for k, v in out.items() if k != "rows"})


RUN = OUT

if __name__ == "__main__":
    args = sys.argv[1:]
    soft = "--veto" in args and args[args.index("--veto") + 1] == "soft"
    RUN = K.OUT / ("link3_soft" if soft else "link3")
    K.LIMIT = LIMIT
    if args[0] in ("meta", "get") and "--fetch" not in args:
        sys.exit("transfers need --fetch")
    with warnings.catch_warnings():
        warnings.filterwarnings("ignore")
        {"plan": plan, "meta": meta, "choose": choose, "get": get, "candidates": lambda: candidates(soft),
         "link": link, "report": report}[args[0]]()
