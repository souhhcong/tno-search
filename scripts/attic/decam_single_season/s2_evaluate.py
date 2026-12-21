"""Evaluate the CPU shift-and-stack output: fake recovery vs magnitude and real candidates.

Threshold = maximum surviving detection statistic seen in the negated
null stack. A fake counts as recovered if a positive peak with statistic above the
threshold lies within 2" of its reference-epoch position. Candidates whose
trajectory passes within 3" of any fake on any night are discarded as cross-talk.
Usage: s2_evaluate.py data/decam_single_season/s2_work/nightly_fakes40.npz [--plain | --capped | --refined]
"""
import json
import os
import sys

import numpy as np
from astropy.wcs import WCS
from pathlib import Path
sys.path.insert(0, str(next(p for p in Path(__file__).resolve().parents if p.name == "scripts")))
import codepaths  # noqa: E402

codepaths.add()
from s2_common import FIELD_DEC, FIELD_RA, offsets, search_options

args, fn, WORK, tag = search_options(__doc__)
z = np.load(fn)
mjd, ref, pix, NX, NY = z["mjd"], float(z["ref"]), float(z["pix"]), int(z["nx"]), int(z["ny"])
res = json.load(open(os.path.join(WORK, f"candidates_{tag}.json")))
fakes = json.load(open(os.path.join(WORK, "fakes.json")))
metric = res.get("metric", "robust_snr")
thr = res.get("threshold", res["null_robust_max"])
cands = res["candidates"]

grid = WCS(naxis=2)
grid.wcs.ctype = ["RA---TAN", "DEC--TAN"]
grid.wcs.crval = [FIELD_RA, FIELD_DEC]
grid.wcs.crpix = [NX / 2 + 0.5, NY / 2 + 0.5]
grid.wcs.cdelt = [-pix / 3600, pix / 3600]


def en_from_radec(ra, dec):
    x, y = grid.all_world2pix([ra], [dec], 0)
    return (NX / 2 - 0.5 - x[0]) * pix, (y[0] - (NY / 2 - 0.5)) * pix   # east, north arcsec


def track(e0, n0, inv_d, ve, vn):
    o = offsets(mjd, ref, inv_d, (ve, vn))
    return np.stack([e0 + o[:, 0], n0 + o[:, 1]], 1)


ftracks = [track(f["e0"], f["n0"], f["inv_d"], f["ve"], f["vn"]) for f in fakes]
cen = [en_from_radec(c["ra"], c["dec"]) for c in cands]

# --- fake recovery ---
rec = []
for f, truth in zip(fakes, ftracks):
    matches = []
    for c, (e, n) in zip(cands, cen):
        if np.hypot(e-f["e0"], n-f["n0"]) >= 2.0:
            continue
        tr = track(e, n, 1/c["dist_au"], c["v_e"], c["v_n"])
        rms = float(np.sqrt(np.mean(np.sum((tr-truth)**2, axis=1))))
        fitted = None
        if "astrometry" in c:
            a = c["astrometry"]
            fit = track(*en_from_radec(a["ra"], a["dec"]), 1/c["dist_au"], a["v_e"], a["v_n"])
            fitted = float(np.sqrt(np.mean(np.sum((fit-truth)**2, axis=1))))
        matches.append((c[metric], rms, fitted))
    best, rms, fitted = max(matches, default=(-np.inf, None, None))
    track_hit = any(score > thr and error < 2.0 for score, error, _ in matches)
    rec.append((f["mag"], 1/f["inv_d"], best, best > thr, rms, track_hit, fitted))
rec.sort()
print(f"null {metric} maximum (threshold): {thr:.2f}")
print(f"fakes recovered: {sum(r[3] for r in rec)}/{len(rec)}")
print(f"also within 2 arcsec RMS over all nights: {sum(r[5] for r in rec)}/{len(rec)}")
bins = np.arange(22.5, 26.01, 0.5)
for lo, hi in zip(bins[:-1], bins[1:]):
    sel = [r for r in rec if lo <= r[0] < hi]
    if sel:
        print(f"  {lo:.1f}-{hi:.1f} mag: {sum(r[3] for r in sel)}/{len(sel)} recovered  "
              f"({metric} {', '.join(f'{r[2]:.1f}' for r in sel)})")

# --- candidates above threshold that are not fakes or fake cross-talk ---
out = []
for c, (e, n) in zip(cands, cen):
    if c[metric] <= thr:
        continue
    tr = track(e, n, 1 / c["dist_au"], c["v_e"], c["v_n"])
    near_fake = any(np.min(np.hypot(*(tr - ft).T)) < 3.0 for ft in ftracks)
    if not near_fake:
        out.append(c)
print(f"\n{len(out)} candidate(s) above threshold that are not fakes or fake cross-talk")
for c in out[:30]:
    mag = 25 - 2.5 * np.log10(c["flux"]) if c["flux"] > 0 else np.nan
    print(f"  score={c[metric]:.2f} rob={c['robust_snr']:.2f} raw={c['snr']:.2f} ra={c['ra']:.5f} dec={c['dec']:+.5f} (MJD {ref:.1f}) "
          f"d~{c['dist_au']:.0f}AU m~{mag:.2f} per_night={c['per_night']}")
recovery = [dict(mag=mag, dist_au=distance, score=score if np.isfinite(score) else None,
                 recovered=bool(hit), best_track_rms_arcsec=rms, fitted_rms_arcsec=fitted, track_recovered=bool(track_hit))
            for mag, distance, score, hit, rms, track_hit, fitted in rec]
with open(os.path.join(WORK, f"evaluation_{tag}.json"), "w") as stream:
    json.dump(dict(metric=metric, threshold=thr, recovery=recovery, candidates=out), stream, indent=1)
