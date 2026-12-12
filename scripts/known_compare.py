"""Compare drop-two and capped scoring on the outer controls from known_fast.py."""
import json
from pathlib import Path
import sys

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
from known_score import OUT, MIN_NIGHTS, per_night, f1


def drop_two(p, f):
    valid = f > 0
    ok = valid.sum(axis=1) >= MIN_NIGHTS
    if not ok.any():
        return None
    snr = np.where(valid, p / np.sqrt(np.maximum(f, 1e-30)), -np.inf)
    rank = np.argsort(np.argsort(snr, axis=1), axis=1)
    keep = valid & (rank < p.shape[1]-2)
    score = (p*keep).sum(1) / np.sqrt(np.maximum((f*keep).sum(1), 1e-30))
    return float(score[ok].max())


def main():
    root = Path(OUT)
    old = json.loads((root/"benchmark.json").read_text())
    new = json.loads((root/"capped.json").read_text())
    joint = json.loads((root/"joint.json").read_text())
    baseline = {o["name"]: o for o in old["objects"]}
    threshold = old["summary"]["robust"]["threshold"]
    pairs = []
    for obj in new["objects"]:
        with np.load(root/"stamps"/(obj["name"].replace(" ", "_")+".npz")) as z:
            p, f, mjd, pix = z["psi"], z["phi"], z["mjd"], float(z["pix"])
        c = (p.shape[1]-1)/2
        check = drop_two(*per_night(p, f, mjd, pix, c, c, 1))
        np.testing.assert_allclose(check, baseline[obj["name"]]["pos"]["robust"])
        for peak in obj["validation"]:
            if peak["sign"] == 1:
                e, n = peak["offset"]
                P, F = per_night(p, f, mjd, pix, c-e/pix, c+n/pix, 1)
            score = drop_two(peak["sign"]*P, F)
            assert (score is None) == (peak["score"] is None)
            if score is not None:
                pairs.append((score, peak["score"]))
    summary = {}
    for i, (method, cut) in enumerate([("drop_two", threshold), ("capped", new["summary"]["threshold"])]):
        tp = old["summary"]["robust"]["tp"] if i == 0 else len(new["summary"]["detected"])
        fn = len(new["objects"])-tp
        fp = sum(pair[i] > cut for pair in pairs)
        summary[method] = dict(threshold=cut, tp=tp, fn=fn, fp=fp, tn=len(pairs)-fp,
                               precision=tp/(tp+fp), recall=tp/(tp+fn), f1=f1(tp,fn,fp))
    updated = joint["summary"]
    if updated["validation_count"] != len(pairs) or updated["threshold"] != new["summary"]["threshold"]:
        raise ValueError("Inconsistent control samples or thresholds. Re-run both known_fast modes.")
    tp, fp = len(updated["detected"]), updated["validation_fp"]
    fn = len(joint["objects"]) - tp
    summary["joint"] = dict(threshold=updated["threshold"], tp=tp, fn=fn, fp=fp, tn=len(pairs)-fp,
                            precision=tp/max(tp+fp, 1), recall=tp/(tp+fn), f1=f1(tp,fn,fp))
    print(summary)
    (root/"comparison.json").write_text(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
