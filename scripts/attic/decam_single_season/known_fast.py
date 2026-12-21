"""Search real SkyBoT stamps and matched controls with capped nightly evidence."""
import argparse
import json
from pathlib import Path
import sys
import time

import numpy as np
from astropy.table import Table
sys.path.insert(0, str(next(p for p in Path(__file__).resolve().parents if p.name == "scripts")))
import codepaths  # noqa: E402

codepaths.add()
from known_horizons import compare
from fast_stack import CAP, prepare
from s2_common import TARGET_FWHM
from known_score import OUT, OFFS, MIN_NIGHTS, B_MAX, B_STEP, A_MAX, f1


def family(p, f, mjd, pix, cx, cy, sigma=None, drift_sigma=None):
    """Scan all drifts and positions once for both polarities."""
    r = round(A_MAX / pix)
    dt = (mjd - (mjd.min() + mjd.max()) / 2) / pix
    vs = np.arange(-B_MAX, B_MAX + 1e-9, B_STEP)
    ve, vn = np.meshgrid(vs, vs, indexing="ij")
    x = np.rint(cx - ve.reshape(-1, 1)*dt).astype(int)
    y = np.rint(cy + vn.reshape(-1, 1)*dt).astype(int)
    if x.min()<r or y.min()<r or x.max()+r>=p.shape[2] or y.max()+r>=p.shape[1]:
        raise ValueError("family extends beyond stamp")
    shape = (len(x), 2*r+1, 2*r+1)
    total, weight = np.zeros(shape, 'f'), np.zeros(shape, 'f')
    count = np.zeros(shape, np.int16)
    for k in range(len(mjd)):
        def windows(a):
            view = np.lib.stride_tricks.sliding_window_view(a[k], shape[1:])
            return view[y[:, k]-r, x[:, k]-r]
        total += windows(p)
        w = windows(f)
        weight += w
        count += w > 0
    score = total / np.sqrt(np.maximum(weight, 1e-30))
    valid = count >= MIN_NIGHTS
    if not valid.any():
        return [dict(score=None), dict(score=None)]
    if sigma is not None:
        # Twice the Gaussian log-prior penalty on the midpoint position.
        radius2 = ((np.arange(-r, r+1) * pix) / sigma)**2
        penalty = radius2[:, None] + radius2[None, :]
        if drift_sigma is not None:
            penalty = penalty + ((ve**2 + vn**2).reshape(-1, 1, 1) / drift_sigma**2)
    result = []
    for sign in (1, -1):
        s = np.where(valid, sign*score, -np.inf)
        if sigma is not None:
            s = np.where(valid, np.sqrt(np.maximum(np.maximum(s, 0)**2 - penalty, 0)), -np.inf)
        i, j, l = np.unravel_index(s.argmax(), shape)
        result.append(dict(score=float(s[i,j,l]), east=float((r-l)*pix), north=float((j-r)*pix),
                           ve=float(ve.flat[i]), vn=float(vn.flat[i]), support=int(count[i,j,l])))
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--skybot-only", action="store_true", help="use the original positional prior")
    args = parser.parse_args()
    start = time.perf_counter()
    root = Path(OUT)
    hits = Table.read(root / "hits.ecsv")
    objects = []
    reference_scores = []
    # Outer ring on the same stamps, excluded from threshold selection.
    outer = [(x, y) for x in range(-90, 91, 30) for y in range(-90, 91, 30)
             if max(abs(x), abs(y)) == 90]
    for path in sorted((root/"stamps").glob("*.npz")):
        name = path.stem.replace("_", " ")
        with np.load(path) as z:
            mjd, pix = z["mjd"], float(z["pix"])
            if len(mjd) < MIN_NIGHTS:
                print(name, "skipped", len(mjd), "nights")
                continue
            p, f = prepare(z["psi"], z["phi"])
        c = (p.shape[1]-1)/2
        # SkyBoT sometimes reports zero uncertainty. Allow at least one PSF width.
        sigma = max(TARGET_FWHM, float(max(hits["err"][hits["name"] == name])))
        original_sigma = sigma
        cache = root/f"{path.stem}_horizons.txt"
        if not args.skybot_only and cache.exists():
            delta, uncertainty = compare(cache, hits[hits["name"] == name], mjd)
            if uncertainty is not None:
                # Conservatively keep the full disagreement and quoted three-sigma error.
                bound = np.linalg.norm(delta, axis=1).max() + uncertainty
                sigma = max(TARGET_FWHM, bound)
        # A residual drift of one PSF width over the arc incurs a one-unit penalty.
        drift_sigma = None if args.skybot_only else TARGET_FWHM / np.ptp(mjd)
        pos, neg = family(p, f, mjd, pix, c, c, sigma, drift_sigma)
        controls = [neg]
        for e, n in OFFS:
            controls.extend(family(p, f, mjd, pix, c-e/pix, c+n/pix, sigma, drift_sigma))
        # Freeze the original decision boundary while testing stricter priors.
        if not args.skybot_only:
            for e, n in [(0, 0), *OFFS]:
                pair = family(p, f, mjd, pix, c-e/pix, c+n/pix, original_sigma)
                for item in (pair if e or n else pair[1:]):
                    if item["score"] is not None:
                        reference_scores.append(item["score"])
        validation = []
        for e, n in outer:
            for sign, peak in zip((1, -1), family(p, f, mjd, pix, c-e/pix, c+n/pix, sigma, drift_sigma)):
                validation.append(dict(offset=[e, n], sign=sign, **peak))
        objects.append(dict(name=name, V=float(min(hits["mv"][hits["name"]==name])),
                            nights=len(mjd), sigma=sigma, drift_sigma=drift_sigma, pos=pos, neg=controls, validation=validation))
        print(name, pos, flush=True)
    def scores(key):
        return [v["score"] for o in objects for v in o[key] if v["score"] is not None]

    calibration = scores("neg")
    validation = scores("validation")
    threshold = max(calibration + reference_scores)
    detected = [o["name"] for o in objects if o["pos"]["score"] > threshold]
    tp = len(detected)
    fp = sum(s > threshold for s in validation)
    summary = dict(cap=CAP, threshold=threshold, detected=detected, recall=tp/len(objects),
                   control_max=max(calibration), usable_controls=len(calibration), validation_count=len(validation),
                   validation_fp=fp, validation_max=max(validation, default=None),
                   outer_f1=f1(tp, len(objects)-tp, fp), calibration_f1=f1(tp, len(objects)-tp, 0), seconds=time.perf_counter()-start)
    print(summary)
    filename = "capped.json" if args.skybot_only else "joint.json"
    (root/filename).write_text(json.dumps(dict(objects=objects, summary=summary), indent=2))


if __name__ == "__main__":
    main()
