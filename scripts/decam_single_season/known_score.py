"""Known-TNO benchmark, step 4: recall, false positives and F1 of three detection statistics on real,
catalogued KBOs in the DES SN-S2 exposures.

Each object's stamps (known_stamps.py) follow its SkyBoT ephemeris, so the object sits near the centre on
every night. The search family absorbs ephemeris error: per-night position = centre + a + b*(t - t_mid),
|a| <= A_MAX per axis on the 0.5" grid, |b| <= B_MAX "/day per axis. The detection score is the maximum of a
statistic over that family.
  positives: the family at the object (sign +1)
  negatives: the same-sized family at 8 blank-sky offsets 60" away (sign +1, real residuals and any
             uncatalogued sources included), plus the object and offset families on negated maps (sign -1)
Statistics compared (all on per-night matched-filter psi, phi):
  stack    plain stacked SNR, sum psi / sqrt(sum phi)               (KBMOD likelihood)
  sigmag   stacked SNR after KBMOD-style sigma-G clipping of per-night SNRs (keep |x-med| < 2 sigma_G)
  robust   drop the 2 strongest nights, then stacked SNR              (this repo's CPU pipeline / kbmod_vet)
Thresholds: the maximum over all negatives (zero false positives on the controls, as in kbmod_vet.py), and,
for reference only, the in-sample F1-optimal threshold.
The controls cover only ~1e2 families of ~3e5 trajectories each, far fewer trials than a blind search, so
recall is also reported at the thresholds the blind S2 searches used (BLIND).
usage: python -I scripts/decam_single_season/known_score.py [--summary-only]   (--summary-only re-summarises benchmark.json)
"""
import glob
import json
import os

import numpy as np
from astropy.table import Table

OUT = "data/decam_single_season/known_bench"
A_MAX = 15.0   # arcsec, per axis; covers SkyBoT position errors up to ~11"
B_MAX = 0.10   # arcsec/day, per axis
B_STEP = 0.025
OFFS = [(60, 0), (-60, 0), (0, 60), (0, -60), (60, 60), (60, -60), (-60, 60), (-60, -60)]
MIN_NIGHTS = 5  # robust needs >= DROP + 3 nights to mean anything
# null thresholds of the blind 250-2000 AU S2 searches (README): KBMOD likelihood with bright-star zones
# masked; robust SNR over KBMOD's top null trajectories; robust SNR over the full CPU grid
BLIND = {"stack": {"KBMOD masked null max": 65.78}, "robust": {"KBMOD top-600 null": 5.16, "CPU full-grid null": 7.67}}


def per_night(psi, phi, mjd, pix, cx, cy, sign):
    """per-night psi, phi over the whole family: arrays (n_b, nights, na, na)"""
    na = int(round(2 * A_MAX / pix)) + 1
    a = (np.arange(na) - na // 2)
    t = mjd - 0.5 * (mjd.min() + mjd.max())
    bs = np.arange(-B_MAX, B_MAX + 1e-9, B_STEP)
    P, F = [], []
    for be in bs:
        for bn in bs:
            pp, ff = [], []
            for k in range(len(mjd)):
                sx = int(round(cx + (-be * t[k]) / pix))     # east = -x
                sy = int(round(cy + (bn * t[k]) / pix))
                ys, xs = sy + a, sx + a
                pp.append(sign * psi[k][np.ix_(ys, xs)])
                ff.append(phi[k][np.ix_(ys, xs)])
            P.append(pp)
            F.append(ff)
    return np.array(P), np.array(F)


def stats(P, F):
    """max over the family of each statistic. P, F: (fam_b, nights, na, na)"""
    valid = F > 0
    P = np.where(valid, P, 0.0)
    F = np.where(valid, F, 0.0)
    nval = valid.sum(1)
    out = {}
    stack = P.sum(1) / np.sqrt(np.maximum(F.sum(1), 1e-30))
    out["stack"] = stack
    snr = np.where(valid, P / np.sqrt(np.maximum(F, 1e-30)), np.nan)
    q25, med, q75 = np.nanpercentile(snr, [25, 50, 75], axis=1)
    sg = 0.7413 * (q75 - q25)
    keep = valid & (np.abs(snr - med[:, None]) <= 2 * np.maximum(sg, 1e-6)[:, None])
    out["sigmag"] = (P * keep).sum(1) / np.sqrt(np.maximum((F * keep).sum(1), 1e-30))
    order = np.argsort(np.where(valid, snr, -np.inf), axis=1)       # ascending; invalid first
    rank = np.argsort(order, axis=1)
    top2 = rank >= (P.shape[1] - 2)                                 # two strongest valid nights
    keep = valid & ~top2
    out["robust"] = (P * keep).sum(1) / np.sqrt(np.maximum((F * keep).sum(1), 1e-30))
    ok = nval >= MIN_NIGHTS
    return {k: float(np.max(np.where(ok, v, -np.inf))) for k, v in out.items()}


def f1(tp, fn, fp):
    return 2 * tp / max(2 * tp + fn + fp, 1)


def main():
    hits = Table.read(f"{OUT}/hits.ecsv")
    vmag = {n: float(np.min(hits["mv"][hits["name"] == n])) for n in set(hits["name"])}
    dist = {n: float(np.median(hits["dg"][hits["name"] == n])) for n in set(hits["name"])}
    perr = {n: float(np.max(hits["err"][hits["name"] == n])) for n in set(hits["name"])}
    objs, skipped = [], []
    for f in sorted(glob.glob(f"{OUT}/stamps/*.npz")):
        z = np.load(f)
        name = os.path.basename(f)[:-4].replace("_", " ")
        if len(z["mjd"]) < MIN_NIGHTS:
            skipped.append((name, len(z["mjd"])))
            continue
        pix = float(z["pix"])
        ns = z["psi"].shape[1]
        c = ns / 2 - 0.5
        rec = dict(name=name, V=vmag[name], dist_au=dist[name], pos_err=perr[name], nights=len(z["mjd"]))
        P, F = per_night(z["psi"], z["phi"], z["mjd"], pix, c, c, +1)
        rec["pos"] = stats(P, F)
        rec["neg"] = [stats(*per_night(z["psi"], z["phi"], z["mjd"], pix, c, c, -1))]
        for oe, on in OFFS:
            cx, cy = c - oe / pix, c + on / pix
            for sign in (+1, -1):
                rec["neg"].append(stats(*per_night(z["psi"], z["phi"], z["mjd"], pix, cx, cy, sign)))
        objs.append(rec)
        print(f"{name:12s} V={rec['V']:4.1f} {rec['dist_au']:4.1f} AU {rec['nights']} nights  " +
              "  ".join(f"{k} {v:5.2f}" for k, v in rec["pos"].items()), flush=True)
    for n, k in skipped:
        print(f"{n:12s} skipped: {k} usable nights (< {MIN_NIGHTS})")

    json.dump(dict(config=dict(a_max=A_MAX, b_max=B_MAX, offsets=OFFS, min_nights=MIN_NIGHTS),
                   objects=objs, skipped=skipped), open(f"{OUT}/benchmark.json", "w"), indent=1)
    summarise()


def summarise():
    b = json.load(open(f"{OUT}/benchmark.json"))
    objs = b["objects"]
    summary = {}
    for st in ("stack", "sigmag", "robust"):
        pos = np.array([o["pos"][st] for o in objs])
        neg = np.array([s[st] for o in objs for s in o["neg"]])
        thr = float(neg.max())
        tp = int((pos > thr).sum())
        best = max(((f1(int((pos > t).sum()), int((pos <= t).sum()), int((neg > t).sum())), t)
                    for t in np.unique(np.r_[pos, neg]) - 1e-9), key=lambda q: q[0])
        summary[st] = dict(threshold=thr, tp=tp, fn=len(pos) - tp, fp=0, recall=tp / len(pos),
                           f1=f1(tp, len(pos) - tp, 0), neg_p99=float(np.percentile(neg, 99)),
                           f1_opt_insample=best[0], thr_opt_insample=float(best[1]),
                           detected=[o["name"] for o in objs if o["pos"][st] > thr],
                           blind={k: dict(threshold=v, tp=int((pos > v).sum()),
                                          detected=[o["name"] for o in objs if o["pos"][st] > v])
                                  for k, v in BLIND.get(st, {}).items()})
    print(f"\n{len(objs)} objects, {len(objs) * (1 + 2 * len(OFFS))} control families "
          f"(family: +-{A_MAX:.0f}\" x +-{B_MAX}\"/day per axis)")
    print(f"{'statistic':9s} {'thr(null max)':>13s} {'recall':>7s} {'F1':>5s} {'F1 opt (in-sample)':>19s}")
    for st, s in summary.items():
        print(f"{st:9s} {s['threshold']:13.2f} {s['tp']}/{s['tp'] + s['fn']:<5d} {s['f1']:5.2f} "
              f"{s['f1_opt_insample']:8.2f} @ {s['thr_opt_insample']:.2f}")
        for k, v in s["blind"].items():
            print(f"   at blind threshold {v['threshold']:.2f} ({k}): {v['tp']}/{len(objs)}")
    b["summary"] = summary
    json.dump(b, open(f"{OUT}/benchmark.json", "w"), indent=1)


if __name__ == "__main__":
    import sys  # noqa: E401
    summarise() if "--summary-only" in sys.argv else main()
