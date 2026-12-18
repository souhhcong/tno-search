"""Two-night DECam linking of known TNOs from their Rubin three-night orbits (protocol: plans/known_link.md).

    .venv/bin/python -B -m scripts.rubin.known_link candidates   # every kept peak per night, inside the run-2 region
    .venv/bin/python -B -m scripts.rubin.known_link link         # refit Rubin + each newer-night peak, look on the other night
    .venv/bin/python -B -m scripts.rubin.known_link report
    Add --veto soft to any step for the softer template veto (plans/known_link_soft.md), written to link_soft/.

A single DECam night cannot pick a known TNO out of a large region (known_decam run 2). Here each kept candidate on
the newer night is added to the object's Rubin three-night detections and the orbit refitted (prior scaled to the
fitted distance). If the refit is bound and adds little chi2, its 95% ellipse on the other night is searched for a
kept candidate; that pair is refitted the same way. A link is a pair passing both gates; the lowest-chi2 link is the
object's answer. Chance links: the other night's candidates shifted by +-90" in RA and Dec before linking.

Uses the run-2 orbits (rubin_backsearch.fit(scaled=True), the same draws and seeds as known_decam --run 2) and the
CCDs both known_decam runs downloaded. No network. Writes data/rubin/known_decam/link/.
"""
import json
import sys
import warnings
from itertools import combinations
from multiprocessing import Pool

import numpy as np

from scripts.common.rubin_orbit import Observation, correct, regions, sample_directions
from scripts.rubin import known_decam as K
from scripts.rubin import rubin_backsearch as B

OUT = K.OUT / "link"
SOFT_FRACTION = 0.5     # soft veto: a template peak vetoes only if z >= max(3, this x the search peak's z)
SIGMA_DECAM = 0.2       # arcsec per axis for a DECam peak
GATE_ONE = 11.83        # chi2 added by one DECam position (2 dof, 99.73%)
GATE_TWO = 16.25        # chi2 added by two DECam positions (4 dof, 99.73%)
SHIFTS = ((90, 0), (-90, 0), (0, 90), (0, -90))  # arcsec (east, north) for chance controls


def rubin_fit(o):
    """Run 2's fit of the object's first three Rubin nights, and its observations."""
    g = o["rows"]
    nights = sorted(g.day.unique())
    dets = K.detections(g[g.day.isin(nights[:3])])
    model, frame, orbit = B.fit(dets, "cpu", scaled=True)
    obs = [Observation.make(frame, "X05", d.mjd_tai, d.ra, d.dec, max(d.sigma, 0.02), d.night) for d in dets]
    return model, frame, orbit, obs


def nights_on_disk():
    """Per object, per night: the search and template CCDs either run downloaded (deduplicated)."""
    out = {}
    for path in (K.OUT / "ccds.json", K.OUT / "v2" / "ccds.json"):
        for c in K.read(path):
            if "ext" not in c or not c.get("fetch"):
                continue
            if not all(p.exists() for p in K.ccd_files(c["key"], c["ext"]).values()):
                continue
            night = out.setdefault(c["object"], {}).setdefault(c["night"], {})
            night.setdefault((c["role"], c["key"], c["ext"]), c)
    return {o: {n: list(v.values()) for n, v in ns.items()} for o, ns in out.items()}


def passes_soft(cs, load, c, ra, dec, z_peak):
    """known_decam._passes with a softer template veto: a static source must reach max(3, SOFT_FRACTION x z_peak)."""
    for key in {o["key"] for o in cs if o["role"] == "search"} - {c["key"]}:
        vals = [K.near_max(*load(o)[:2], ra, dec, 1.0 / K.PIX) for o in cs if o["role"] == "search" and o["key"] == key]
        vals = [v for v in vals if v is not None]
        if vals and max(vals) < 3:
            return False
    for t in cs:
        if t["role"] != "template":
            continue
        z, w, _ = load(t)
        v = K.near_max(z, w, ra, dec, 1.3 / K.PIX)
        if v is not None and v >= max(3.0, SOFT_FRACTION * z_peak):
            return False
    return True


def candidates_one(job):
    """All kept peaks of one object's nights in the run-2 region, with truth S/N for reporting."""
    o, nights, soft = job
    plan = {x["key"]: x for x in K.read(K.OUT / "v2" / "plan.json")["objects"]}[o["key"]]
    model, frame, orbit, _ = rubin_fit(o)
    tm = K.horizons(plan)
    search = sorted({(c["key"], c["mjd_tai"]) for cs in nights.values() for c in cs if c["role"] == "search"}, key=lambda x: x[1])
    rng = np.random.default_rng(np.random.SeedSequence([K.SEED, int.from_bytes(o["key"].encode(), "big")]))
    eps = [Observation.make(frame, "W84", m, 0., 0., .1, "decam") for _, m in search]
    draws = {}
    for (key, _), d in zip(search, sample_directions(model, orbit, eps, rng, count=K.DRAWS), strict=True):
        xyz = d @ frame
        draws[key] = (np.degrees(np.arctan2(xyz[:, 1], xyz[:, 0])) % 360, np.degrees(np.arcsin(xyz[:, 2])))
    out = {}
    for date, cs in sorted(nights.items()):
        maps = {}

        def load(c):
            k = (c["key"], c["ext"])
            if k not in maps:
                maps[k] = K.snr_map(c)
            return maps[k]

        kept, truth_z, area = [], [], 0.
        for c in [c for c in cs if c["role"] == "search"]:
            z, w, fwhm = load(c)
            ra, dec = draws[c["key"]]
            mask = K.region_mask(z.shape, w, ra, dec, fwhm) & np.isfinite(z)
            area += mask.sum() * K.PIX ** 2
            x, y, v = K.peaks(z, mask, 5.0)
            for vv, s in zip(v, w.all_pix2world(np.c_[x, y], 0) if len(x) else []):
                if (passes_soft(cs, load, c, s[0], s[1], float(vv)) if soft else K._passes(cs, load, c, s[0], s[1])):
                    kept.append(dict(z=float(vv), ra=float(s[0]), dec=float(s[1]), key=c["key"], mjd_tai=c["mjd_tai"],
                                     jd_utc=c["jd_utc"]))
            if tm is not None:
                t = K.at(tm, c["jd_utc"])
                truth_z.append(K.near_max(z, w, t["ra"], t["dec"], K.match_radius(t) / K.PIX))
        # One entry per source: the same peak seen on the night's other exposure is merged (within 1").
        kept.sort(key=lambda k: -k["z"])
        merged = []
        for k in kept:
            if not any(np.hypot(*K.tangent(k["ra"], k["dec"], m["ra"], m["dec"])) <= 1.0 for m in merged):
                merged.append(k)
        vis = [v for v in truth_z if v is not None]
        out[date] = dict(candidates=merged, truth_z=truth_z, visible=bool(vis) and max(vis) >= 5,
                         region_arcsec2=area / max(len([c for c in cs if c["role"] == "search"]), 1))
        print(o["designation"], date, "candidates", len(merged), "visible", out[date]["visible"], flush=True)
    return o["key"], out


def candidates():
    nights = nights_on_disk()
    objs = [o for o in K.objects() if len(nights.get(o["key"], {})) >= 2]
    print(len(objs), "objects with two or more nights on disk", flush=True)
    paths = sorted({str(p) for ns in nights.values() for cs in ns.values() for c in cs for p in K.ccd_files(c["key"], c["ext"]).values()})
    from scripts.common.image_cache import Cache

    cache = Cache()
    cache.need(paths, dry=True)
    OUT.mkdir(parents=True, exist_ok=True)
    with cache.images(*paths), Pool(6) as pool:
        res = dict(pool.map(candidates_one, [(o, nights[o["key"]], OUT.name == "link_soft") for o in objs], chunksize=1))
    K.write(OUT / "candidates.json", res)


def offset(ra, dec, east, north):
    d = np.radians(dec)
    return (ra + east / 3600 / np.cos(d)) % 360, dec + north / 3600


def refit(model, frame, base, rubin_obs, extra):
    """Rubin plus DECam positions, prior scaled to the fitted distance. (orbit, added chi2) or None."""
    obs = rubin_obs + [Observation.make(frame, "W84", e["mjd_tai"], e["ra"], e["dec"], SIGMA_DECAM, "decam" + str(i))
                       for i, e in enumerate(extra)]
    try:
        orb = B.rescale(model, obs, correct(model, obs, base.state.copy()))
    except (ValueError, RuntimeError):
        return None
    return orb, orb.residual_chi2 - base.residual_chi2


def link_one(job):
    o, cand = job
    model, frame, base, robs = rubin_fit(o)
    out = dict(pairs=[])
    dates = sorted(cand)
    for older, newer in combinations(dates, 2):
        A, Bn = cand[newer]["candidates"], cand[older]["candidates"]
        res = dict(newer=newer, older=older, anchors=len(A), targets=len(Bn), links=[], control_links=[0] * len(SHIFTS))
        for a in A:
            got = refit(model, frame, base, robs, [a])
            if got is None or not got[0].bound or got[1] > GATE_ONE:
                continue
            orb = got[0]
            ell = {}
            for m in {b["mjd_tai"] for b in Bn}:
                ell[m] = next(regions(model, orb, [Observation.make(frame, "W84", m, 0., 0., SIGMA_DECAM, "decam")]))
            for b_set, tag in [(Bn, None)] + [([dict(b, **dict(zip(("ra", "dec"), offset(b["ra"], b["dec"], *s)))) for b in Bn], i)
                                              for i, s in enumerate(SHIFTS)]:
                for b in b_set:
                    r = ell[b["mjd_tai"]]
                    dx, dy = K.tangent(b["ra"], b["dec"], r["ra"], r["dec"])
                    if K.ellipse_d(dx, dy, r) > 1:
                        continue
                    two = refit(model, frame, base, robs, [a, b])
                    if two is None or not two[0].bound or two[1] > GATE_TWO:
                        continue
                    if tag is None:
                        res["links"].append(dict(a=a, b=b, chi2_added=float(two[1]), distance_au=float(1 / two[0].state[4])))
                    else:
                        res["control_links"][tag] += 1
        out["pairs"].append(res)
    print(o["designation"], [(p["newer"], p["older"], len(p["links"]), p["control_links"]) for p in out["pairs"]], flush=True)
    return o["key"], out


def link():
    cand = K.read(OUT / "candidates.json")
    objs = [o for o in K.objects() if o["key"] in cand]
    with Pool(8) as pool:
        res = dict(pool.map(link_one, [(o, cand[o["key"]]) for o in objs], chunksize=1))
    K.write(OUT / "links.json", res)


def is_truth(tm, c):
    t = K.at(tm, c["jd_utc"])
    return bool(np.hypot(*K.tangent(c["ra"], c["dec"], t["ra"], t["dec"])) <= K.match_radius(t))


def report():
    cand = K.read(OUT / "candidates.json")
    links = K.read(OUT / "links.json")
    plan = {x["key"]: x for x in K.read(K.OUT / "v2" / "plan.json")["objects"]}
    rows = []
    for key, nights in cand.items():
        tm = K.horizons(plan[key])
        vis = [d for d, n in nights.items() if n["visible"]]
        allp = [(p, l) for p in links[key]["pairs"] for l in p["links"]]
        best = min(allp, key=lambda pl: pl[1]["chi2_added"]) if allp else None
        correct = [pl for pl in allp if is_truth(tm, pl[1]["a"]) and is_truth(tm, pl[1]["b"])]
        truth_kept = {d: any(is_truth(tm, c) for c in n["candidates"]) for d, n in nights.items()}
        rows.append(dict(key=key, designation=plan[key]["designation"], nights=len(nights), visible_nights=len(vis),
                         truth_kept_nights=sum(truth_kept.values()),
                         candidates={d: len(n["candidates"]) for d, n in nights.items()},
                         regions={d: round(n["region_arcsec2"]) for d, n in nights.items()},
                         links=len(allp), correct_links=len(correct),
                         best_correct=bool(best and is_truth(tm, best[1]["a"]) and is_truth(tm, best[1]["b"])),
                         controls=sum(sum(p["control_links"]) for p in links[key]["pairs"]),
                         control_trials=len(SHIFTS) * len(links[key]["pairs"])))
    eligible = [r for r in rows if r["visible_nights"] >= 2]
    out = dict(objects=len(rows), eligible=len(eligible),
               best_correct=sum(r["best_correct"] for r in eligible),
               any_correct=sum(r["correct_links"] > 0 for r in eligible),
               fraction=sum(r["best_correct"] for r in eligible) / max(len(eligible), 1),
               false_links_per_object=float(np.mean([r["links"] - r["correct_links"] for r in rows])) if rows else None,
               control_links_per_trial=sum(r["controls"] for r in rows) / max(sum(r["control_trials"] for r in rows), 1),
               criterion=sum(r["best_correct"] for r in eligible) / max(len(eligible), 1) >= 0.8, rows=rows)
    K.write(OUT / "report.json", out)
    for r in rows:
        print(r["designation"], "visible", r["visible_nights"], "/", r["nights"], "truth kept", r["truth_kept_nights"],
              "candidates", r["candidates"], "links", r["links"], "correct", r["correct_links"], "best correct",
              r["best_correct"], "controls", r["controls"], "/", r["control_trials"])
    print({k: v for k, v in out.items() if k != "rows"})


if __name__ == "__main__":
    K.RUN, K.SCALED = K.OUT / "v2", True
    if sys.argv[2:] == ["--veto", "soft"]:
        OUT = K.OUT / "link_soft"
    elif sys.argv[2:]:
        sys.exit("usage: known_link {candidates,link,report} [--veto soft]")
    with warnings.catch_warnings():
        warnings.filterwarnings("ignore")
        {"candidates": candidates, "link": link, "report": report}[sys.argv[1]]()
