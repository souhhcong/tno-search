"""Do the four COSMOS leads reappear in other Rubin visits? (exploratory, local only)

    .venv/bin/python -B -m scripts.rubin.cosmos_forward             # the four COSMOS leads
    .venv/bin/python -B -m scripts.rubin.cosmos_forward --control   # 2016 AG401 from four detections
    .venv/bin/python -B -m scripts.rubin.cosmos_forward --links     # every bound non-COSMOS link in followup.json
    .venv/bin/python -B -m scripts.rubin.cosmos_forward --known     # known TNOs cut to three alerts (sensitivity)

Link mode (rules fixed before running, 18 December 2026): every bound link, positive and negative, is searched
against the positive alerts, so the negative links (no real objects) measure how often the test passes by chance.
Pass: the joint refit holds alerts from two or more new nights. Compare pass rates, positive against negative.

Rules, fixed before running:
- Orbit: each lead's four alerts, rubin_backsearch.fit with the prior scaled to the fitted distance.
- Visits: every visit in visit_stats.json, on nights other than the lead's own, whose sky cells hold the nominal
  predicted position. Region: convex hull of 2,048 bound draws at the visit time, widened by 1".
- Expected detections: sum over covering visits of P(measured S/N >= 5) for the lead's r-equivalent brightness
  (median of its g/r/i/z/y alerts, TNO colours), with the visit's flux error. Also at 0.5 mag fainter, since
  near-threshold discoveries are biased bright.
- Found: positive alerts of that visit inside the region, excluding the lead's own. Chance baseline: the same
  regions shifted by (+-0.2 deg, 0) and (0, +-0.2 deg).
- Consistent: a found alert that, added to the four, keeps the refit bound with added chi2 <= 11.83 (2 dof,
  99.73%). Then all consistent alerts on two or more nights are refitted together (gate: 99.73% for 2n dof).
A lead reappears if a joint refit holds alerts from two or more new nights.
Writes cosmos_forward.json, cosmos_forward_control.json or links_forward.json in data/rubin/survey_link/retired_348_dev/.
"""
import json
import warnings

import numpy as np
from scipy.stats import chi2 as CHI2, norm

from scipy.integrate import solve_ivp

from scripts.common.rubin_orbit import LIGHT, MASSES, Observation, correct, initial
from scripts.rubin import known_decam as K
from scripts.rubin import rubin_backsearch as B
from scripts.rubin import survey_link as S

DIR = S.OUT / "retired_348_dev"
SEED = 20261221
DRAWS = 2048
SHIFTS = ((0.2, 0.0), (-0.2, 0.0), (0.0, 0.2), (0.0, -0.2))  # deg in RA (on sky) and Dec
WIDEN = 1.0  # arcsec


def sample_both(model, orbit, epochs, rng, count):
    """rubin_orbit.sample_directions (bound draws, N-body, light time), for epochs before and after the fit epoch.
    The library version only integrates backward; this copy integrates each direction separately."""
    vals = []
    for _ in range(20):
        for state in rng.multivariate_normal(orbit.state, orbit.covariance, size=count * 2):
            if not 1 / 4000 < state[4] < 1 / 20:
                continue
            pv, _ = initial(state)
            if np.dot(pv[3:], pv[3:]) < 2 * MASSES.sum() / np.linalg.norm(pv[:3]):
                vals.append(pv)
                if len(vals) == count:
                    break
        if len(vals) == count:
            break
    if len(vals) < count:
        raise ValueError("Insufficient bound state samples")
    vals = np.array(vals)
    times = np.array([o.t - model.epoch for o in epochs])

    def acceleration(t, p):
        dr = (model.ephem(t + model.epoch) @ model.frame.T)[None, :, :] - p[:, None, :]
        return np.einsum("ij,ijk->ik", MASSES / np.sum(dr * dr, axis=-1) ** 1.5, dr)

    def rhs(t, y):
        pv = y.reshape(-1, 6)
        return np.column_stack((pv[:, 3:], acceleration(t, pv[:, :3]))).ravel()

    states = np.empty((len(times), count, 6))
    for sign in (-1, 1):
        sel = np.nonzero(np.sign(times) == sign)[0]
        if not len(sel):
            continue
        unique, idx = np.unique(times[sel], return_inverse=True)
        order = unique if sign > 0 else unique[::-1]
        for start in range(0, count, 64):
            block = vals[start:start + 64]
            sol = solve_ivp(rhs, (0, order[-1]), block.ravel(), t_eval=order, method="DOP853", rtol=2e-11, atol=1e-13)
            if not sol.success:
                raise RuntimeError(sol.message)
            got = sol.y.T.reshape(len(order), len(block), 6)
            if sign < 0:
                got = got[::-1]
            states[sel, start:start + len(block)] = got[idx]
    for o, t, pv in zip(epochs, times, states, strict=True):
        rel = pv[:, :3] - o.station
        acc = acceleration(t, pv[:, :3])
        ray = rel
        for _ in range(4):
            tau = np.linalg.norm(ray, axis=1)[:, None] / LIGHT
            ray = rel - tau * pv[:, 3:] + .5 * tau * tau * acc
        yield ray / np.linalg.norm(ray, axis=1)[:, None]


def tangent_arcsec(ra, dec, ra0, dec0):
    x, y = K.tangent(ra, dec, ra0, dec0)
    return np.c_[x, y] if np.ndim(x) else np.array([x, y])


def refit(model, frame, base, obs, extra):
    more = obs + [Observation.make(frame, "X05", e["mjd"], e["ra"], e["dec"], e["sigma"], "n" + str(i))
                  for i, e in enumerate(extra)]
    try:
        orb = B.rescale(model, more, correct(model, more, base.state.copy()))
    except (ValueError, RuntimeError):
        return None
    return orb, orb.residual_chi2 - base.residual_chi2


COLS = ["diaSourceId", "visit", "midpointMjdTai", "ra", "dec", "raErr", "decErr", "band", "psfFlux", "psfFluxErr",
        "isNegative", "day"]
POOL = None       # positive alerts sorted by visit, and visit -> (start, stop)
LINK_ROWS = None  # the alerts of the links being checked, positive or negative
VISITS = None


def load(box=None, ids=()):
    """Positive alerts (optionally inside an RA/Dec box) sorted by visit; also the rows of the given alert ids."""
    import pyarrow as pa
    import pyarrow.compute as pc
    import pyarrow.parquet as pq

    global POOL, LINK_ROWS, VISITS
    filters = [("isNegative", "=", False)]
    if box:
        filters += [("ra", ">", box[0]), ("ra", "<", box[1]), ("dec", ">", box[2]), ("dec", "<", box[3])]
    t = pq.read_table(S.OUT / "input.parquet", columns=COLS, filters=filters).to_pandas()
    t = t[t.psfFlux > 0].sort_values("visit", kind="stable").reset_index(drop=True)
    v = t.visit.to_numpy()
    starts = np.flatnonzero(np.r_[True, v[1:] != v[:-1]])
    POOL = (t, dict(zip(v[starts].tolist(), zip(starts.tolist(), np.r_[starts[1:], len(v)].tolist()))))
    want = pa.array(sorted({int(i) for i in ids}), pa.int64())
    LINK_ROWS = pq.read_table(S.OUT / "input.parquet", columns=COLS,
                              filters=pc.is_in(pc.field("diaSourceId"), value_set=want)).to_pandas()
    VISITS = K.read(S.OUT / "visit_stats.json")


def alerts_of(v):
    t, idx = POOL
    if v not in idx:
        return None
    a, b = idx[v]
    return t.iloc[a:b]


def own_rows(ids):
    return LINK_ROWS[LINK_ROWS.diaSourceId.isin(ids)].sort_values("midpointMjdTai")


def check(lead):
    """Predict one link into every other visit that covers it and look for positive alerts that fit its orbit."""
    ids = [int(i) for i in lead["ids"]]
    visits = VISITS
    g = own_rows(ids)
    dets = K.detections(g)
    model, frame, base = B.fit(dets, "cpu", scaled=True)
    obs = [Observation.make(frame, "X05", d.mjd_tai, d.ra, d.dec, max(d.sigma, 0.02), d.night) for d in dets]
    mag, _ = S.r_equivalent(g.psfFlux.values, g.psfFluxErr.values, g.band.values)
    rmag = float(np.nanmedian(mag))
    own = {int(np.floor(m)) for m in g.midpointMjdTai.values}
    cand = [(v, x) for v, x in visits.items() if int(np.floor(x["mjd"])) not in own]
    nominal = B.predict(model, frame, base, np.array([x["mjd"] for _, x in cand]))
    cover = [(v, x, p) for (v, x), p in zip(cand, nominal) if int(S.cell_of(p["ra"], p["dec"])) in set(x["cells"])]
    rng = np.random.default_rng(np.random.SeedSequence([SEED, ids[0] % (2 ** 32)]))
    eps = [Observation.make(frame, "X05", x["mjd"], 0., 0., .1, "e") for _, x, _ in cover]
    draws = list(sample_both(model, base, eps, rng, DRAWS)) if eps else []
    rows, matches = [], []
    for (v, x, p), d in zip(cover, draws):
        xyz = d @ frame
        ra = np.degrees(np.arctan2(xyz[:, 1], xyz[:, 0])) % 360
        dec = np.degrees(np.arcsin(xyz[:, 2]))
        band = x["band"]
        exp_snr = [10 ** ((31.4 - (rmag + dm + S.COLOUR.get(band, np.nan))) / 2.5) / x["flux_err"] for dm in (0.0, 0.5)]
        alerts = alerts_of(int(v))
        counts, area = [], None
        for shift in ((0.0, 0.0),) + SHIFTS:
            r0 = (ra + shift[0] / np.cos(np.radians(dec))) % 360
            d0 = dec + shift[1]
            c_ra, c_dec = float(np.median(r0)), float(np.median(d0))
            pts = tangent_arcsec(r0, d0, c_ra, c_dec)
            if area is None:
                from scipy.spatial import ConvexHull
                area = float(ConvexHull(pts).volume)
            hits = []
            if alerts is not None:
                reach = float(np.max(np.hypot(pts[:, 0], pts[:, 1]))) + 5
                near = alerts[B.separation(alerts.ra.values, alerts.dec.values, c_ra, c_dec) * 3600 < reach]
                hits = [a for a in near.itertuples() if a.diaSourceId not in ids
                        and K.in_hull(pts, tangent_arcsec(a.ra, a.dec, c_ra, c_dec), WIDEN)]
            counts.append(len(hits))
            if shift != (0.0, 0.0):
                continue
            for a in hits:
                sig = float(np.hypot(a.raErr * np.cos(np.radians(a.dec)), a.decErr) / np.sqrt(2) * 3600)
                e = dict(id=int(a.diaSourceId), visit=int(v), mjd=float(a.midpointMjdTai), ra=float(a.ra),
                         dec=float(a.dec), sigma=max(sig, 0.02), band=a.band, day=int(a.day),
                         mag=float(31.4 - 2.5 * np.log10(a.psfFlux)))
                got = refit(model, frame, base, obs, [e])
                e["consistent"] = bool(got and got[0].bound and got[1] <= 11.83)
                e["chi2_added"] = None if got is None else float(got[1])
                matches.append(e)
        rows.append(dict(visit=int(v), mjd=x["mjd"], band=band, region_arcsec2=area,
                         p_detect=[float(norm.sf(5 - s_)) if np.isfinite(s_) else 0.0 for s_ in exp_snr],
                         found=counts[0], control=counts[1:]))
    # Joint refit: greedily add consistent alerts, one per night, best chi2 first.
    joint, used = [], set()
    for e in sorted([m for m in matches if m["consistent"]], key=lambda m: m["chi2_added"]):
        if e["day"] in used:
            continue
        got = refit(model, frame, base, obs, joint + [e])
        if got and got[0].bound and got[1] <= CHI2.ppf(0.9973, 2 * (len(joint) + 1)):
            joint.append(e)
            used.add(e["day"])
    res = dict(distance_au=lead["distance_au"], bands=lead["bands"], r_mag=rmag, fitted_au=float(1 / base.state[4]),
               visits=len(rows), nights=len({int(np.floor(r["mjd"])) for r in rows}),
               expected=[float(sum(r["p_detect"][i] for r in rows)) for i in (0, 1)],
               found=sum(r["found"] for r in rows), control_mean=float(np.mean([sum(r["control"][k] for r in rows)
                                                                                for k in range(len(SHIFTS))])),
               consistent=sum(m["consistent"] for m in matches),
               consistent_nights=len({m["day"] for m in matches if m["consistent"]}),
               joint_nights=len(joint), joint=joint, region_median=float(np.median([r["region_arcsec2"] for r in rows]))
               if rows else None, rows=rows, matches=matches)
    print("%s %.0f AU (%s): r %.2f; %d covering visits on %d nights; expected detections %.1f (%.1f if 0.5 mag "
          "fainter); region median %.0f arcsec2; alerts in regions %d vs chance %.1f; consistent %d on %d nights; "
          "joint refit holds %d new nights" % (lead.get("label", ""), res["distance_au"], res["bands"], rmag, res["visits"], res["nights"],
                                                *res["expected"], res["region_median"] or 0, res["found"],
                                                res["control_mean"], res["consistent"], res["consistent_nights"],
                                                res["joint_nights"]), flush=True)
    return res


def _job(lead):
    import traceback
    warnings.filterwarnings("ignore")
    try:
        return check(lead)
    except Exception as e:  # recorded and reported, not hidden
        return dict(error=repr(e), trace=traceback.format_exc()[-400:])


def main(mode):
    if mode == "links":
        links = [l for l in K.read(DIR / "followup.json") if l["bound"]]
        for l in links:
            l["label"] = "%s patch %d" % (l["kind"], l["patch"])
        load(ids=[i for l in links for i in l["ids"]])
        from multiprocessing import get_context
        with get_context("fork").Pool(6) as pool:
            res = pool.map(_job, links, chunksize=1)
        out = [dict(link={k: l[k] for k in ("ids", "patch", "kind", "bands", "r_mag", "deep_nights")}, **r)
               for l, r in zip(links, res)]
        K.write(DIR / "links_forward.json", out)
        summarise(out)
        return
    if mode == "known":
        leads = known_threes()
        load(ids=[i for l in leads for i in l["ids"]])
        from multiprocessing import get_context
        with get_context("fork").Pool(6) as pool:
            res = pool.map(_job, leads, chunksize=1)
        out = [dict(link=dict(kind="known", patch=-1, designation=l["designation"], ids=l["ids"]), **r)
               for l, r in zip(leads, res)]
        K.write(DIR / "known_forward.json", out)
        summarise(out, kinds=("known",))
        return
    leads = [r["link"] for r in K.read(DIR / "late_fourth_diagnostics.json")["reports"] if r["decam"].get("bound")]
    if mode == "control":
        o = next(o for o in K.objects() if "2016 AG401" in o["designation"])
        rows = o["rows"].sort_values("midpointMjdTai")
        firsts = rows.groupby("day").head(1)
        firsts = firsts[(firsts.midpointMjdTai >= 61040) & (firsts.midpointMjdTai <= 61100)]
        pick = firsts.iloc[np.linspace(0, len(firsts) - 1, 4).round().astype(int)]
        leads = [dict(ids=[str(i) for i in pick.diaSourceId], distance_au=0.0, bands="".join(pick.band), control=o["key"])]
    load(box=(146.0, 154.0, -2.0, 6.5), ids=[i for l in leads for i in l["ids"]])
    out = [check(lead) for lead in leads]
    K.write(DIR / ("cosmos_forward_control.json" if mode == "control" else "cosmos_forward.json"), out)


def known_threes():
    """Sensitivity control (fixed before running): each known TNO cut to three alerts like a min3 link, one per night,
    on the first, middle and last night of its earliest 20-day window holding three or more nights."""
    leads = []
    for o in K.objects():
        r = o["rows"][~o["rows"].isNegative & (o["rows"].psfFlux > 0)].sort_values("midpointMjdTai")
        firsts = r.groupby(np.floor(r.midpointMjdTai).astype(int)).head(1)
        days = np.floor(firsts.midpointMjdTai.to_numpy())
        for k in range(len(days)):
            w = np.flatnonzero((days >= days[k]) & (days <= days[k] + 20))
            if len(w) >= 3:
                pick = firsts.iloc[[w[0], w[len(w) // 2], w[-1]]]
                leads.append(dict(ids=[str(i) for i in pick.diaSourceId], distance_au=0.0, bands="".join(pick.band),
                                  designation=o["designation"], label=o["designation"]))
                break
    return leads


def summarise(out, kinds=("pos", "neg")):
    for kind in kinds:
        rs = [r for r in out if r["link"]["kind"] == kind]
        ok = [r for r in rs if "error" not in r]
        passed = [r for r in ok if r["joint_nights"] >= 2]
        print("%s: %d bound links, %d checked (%d failed); median covering nights %.0f; consistent alerts on >= 1 new "
              "night %d; pass (joint refit >= 2 new nights) %d" % (
                  kind, len(rs), len(ok), len(rs) - len(ok), np.median([r["nights"] for r in ok]) if ok else 0,
                  sum(r["consistent_nights"] >= 1 for r in ok), len(passed)))
        for r in passed:
            print("   PASS patch %d r %.2f: %d new nights, expected %.1f, found %d vs chance %.1f" % (
                r["link"]["patch"], r["r_mag"], r["joint_nights"], r["expected"][1], r["found"], r["control_mean"]))


if __name__ == "__main__":
    import sys
    warnings.filterwarnings("ignore")
    main({"--control": "control", "--links": "links", "--known": "known"}.get(" ".join(sys.argv[1:]), "cosmos"))
