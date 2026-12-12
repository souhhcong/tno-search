"""Compare unchanged detections on cached maps. Fit on E1, X1 and C1 only."""

from pathlib import Path

import numpy as np
from v9_motion import Projection, refine_candidates, start
from v9_rank import (
    apply,
    extract,
    fit,
    labeled,
    metrics,
    motion_features,
    predict,
    save,
)
from v9_search import ROOT, read, suite

OUT = ROOT.parent / "accuracy"
KEYS = ["score", "distance", "rim", "consistency"]


def load(work):
    cfg = read(work / "input.json")
    data = read(work / ("candidates_wide_" + cfg["tag"] + ".json"))
    rows = (
        read(work / "features.json")
        if (work / "features.json").exists()
        else extract(work)
    )
    for r in rows:
        c = data["controls" if r["control"] else "candidates"][r["index"]]
        r["features"].update(motion_features(c))
    return labeled(rows)


def train():
    model = read(Path("scripts/v9/baseline.json"))
    dev = []
    for name, field, seed, _ in suite():
        if seed and field not in ("x2", "c2"):
            dev.extend(load(ROOT / name / f"seed_{seed}"))
    model["discovery"] = fit(dev, KEYS)
    # Conservative 1st percentile: the priority list is a triage aid.
    recovered = [r for r in dev if not r["control"] and r["detected"]]
    model["cut"] = float(
        np.quantile(predict(recovered, model["discovery"]), 0.01, method="lower")
    )
    model["version"] = "V9.1"
    save(OUT / "model.json", model)
    return model


def motion(work, rows):
    cfg = read(work / "input.json")
    point = cfg["config"][:2]
    tag = cfg["tag"]
    cs = read(work / f"candidates_wide_{tag}.json")["candidates"]
    truth = read(work / "fakes.json")
    selected = [r for r in rows if not r["control"] and r["detected"]]
    cand = [cs[r["index"]] for r in selected]
    with np.load(work / (tag + ".npz")) as z:
        t, ref = z["mjd"], float(z["ref"])
        fits = list(refine_candidates(z, point, cand))
    m = Projection(t, ref, point)
    outer = Projection(ref + np.array([-42, -36, -30, 30, 36, 42]), ref, point)
    records = []
    for row, c, a in zip(selected, cand, fits):
        f = truth[row["truth"]]
        target = np.array([f[k] for k in ("e0", "n0", "ve", "vn", "inv_d")])
        old, new = start(c, m.w), start(a, m.w)

        def rms(proj, q, target=target):
            return float(
                np.sqrt(
                    np.mean(np.sum((proj.track(q) - proj.track(target)) ** 2, axis=1))
                )
            )

        records.append(
            {
                "index": row["index"],
                "status": a["status"],
                "mag": f["mag"],
                "distance": 1 / f["inv_d"],
                "in_rms": [rms(m, q) for q in (old, new)],
                "outer_rms": [rms(outer, q) for q in (old, new)],
                "distance_error": [abs(f["inv_d"] / q[4] - 1) for q in (old, new)],
            }
        )
    return records


def compare(group, works, model):
    rows = []
    records = []
    for work in works:
        batch = load(work)
        rows.extend(batch)
        records.extend(motion(work, batch))
    save(OUT / (group + "_tracks.json"), records)
    result = {"n": len(records), "fit": sum(r["status"] == "fit" for r in records)}
    for key in ["in_rms", "outer_rms", "distance_error"]:
        v = np.array([r[key] for r in records])
        result[key] = {
            "median": np.median(v, 0).tolist(),
            "p90": np.quantile(v, 0.9, axis=0).tolist(),
            "better": int((v[:, 1] < v[:, 0]).sum()),
            "worse": int((v[:, 1] > v[:, 0]).sum()),
        }
    for label, m in [
        ("before", read(Path("scripts/v9/baseline.json"))),
        ("after", model),
    ]:
        apply(rows, m)
        result[label] = metrics(rows)
        result[label]["distance_bins"] = []
        for lo, hi in [(250, 500), (500, 1000), (1000, 2001)]:
            a = [
                r
                for r, item in zip(
                    [r for r in rows if not r["control"] and r["detected"]], records
                )
                if lo <= item["distance"] < hi
            ]
            result[label]["distance_bins"].append(
                [sum(r["priority"] for r in a), len(a)]
            )
    save(OUT / (group + ".json"), result)
    print(
        group,
        result["in_rms"],
        result["outer_rms"],
        result["distance_error"],
        flush=True,
    )
    for label in ("before", "after"):
        r = result[label]
        print(
            label,
            r["recovered"],
            r["controls"],
            r["near_cut_auc"],
            r["near_cut_score_auc"],
            r["distance_bins"],
            flush=True,
        )


def followup(work, zfile, rows, model):
    from v9_rank import morphology, sample

    cfg = read(work / "input.json")
    point = cfg["config"][:2]
    tag = cfg["tag"]
    cs = read(work / f"candidates_wide_{tag}.json")["candidates"]
    apply(rows, model)
    cand = [cs[r["index"]] for r in rows]
    with np.load(work / (tag + ".npz")) as z:
        ref = float(z["ref"])
        times = z["mjd"]
        fitted = list(refine_candidates(z, point, cand))
    with np.load(zfile) as z:
        assert float(z["ref"]) == ref and np.min(abs(z["mjd"][:, None] - times)) > 1
        m = Projection(z["mjd"], ref, point)
        tr = np.array(
            [m.track(start(c, m.w)) for pair in zip(cand, fitted) for c in pair]
        )
        stamps = sample(z, tr, np.ones(len(tr)), True)
    truth = read(work / "fakes.json")
    result = []
    for i, (row, a) in enumerate(zip(rows, fitted)):
        s = stamps[2 * i : 2 * i + 2, :, 0]
        valid = np.isfinite(s).all(0)
        n = int(valid.sum())
        r = {
            "field": cfg["field"],
            "index": row["index"],
            "nights": n,
            "status": a["status"],
            "rank": row["rank"],
            "priority": row["priority"],
            "extended": morphology(stamps[2 * i + 1])[1],
        }
        if n >= 3:
            r["scores"] = (np.clip(s[:, valid], -4, 4).sum(1) / np.sqrt(n)).tolist()
        if truth:
            f = truth[row["truth"]]
            target = m.track(
                np.array([f[k] for k in ("e0", "n0", "ve", "vn", "inv_d")])
            )
            r["year_rms"] = np.sqrt(
                np.mean(np.sum((tr[2 * i : 2 * i + 2] - target) ** 2, axis=2), axis=1)
            ).tolist()
        result.append(r)
    return result


def verify(model):
    recheck = []
    for tile in sorted({r["tile"] for r in read(ROOT / "review.json")}):
        arm = ROOT / ("replay_" + tile) / "seed_0"
        zroot = (
            Path("data/v6/e1_epochs")
            if tile == "t+00+00"
            else Path("data/e1_followup") / tile
        )
        rows = [
            r
            for r in extract(arm)
            if not r["control"] and r["detected"] and not r["extended"]
        ]
        recheck.extend(followup(arm, zroot / "seed_0/nightly.npz", rows, model))
    save(OUT / "review.json", sorted(recheck, key=lambda r: -r["rank"]))
    records = []
    for arm in sorted(ROOT.glob("pair_*/seed_20*")):
        rows = [r for r in load(arm) if not r["control"] and r["detected"]]
        records.extend(followup(arm, arm / "season/nightly_fakes120.npz", rows, model))
    save(OUT / "annual.json", records)
    rms = np.array([r["year_rms"] for r in records])
    s = np.array([r["scores"] for r in records if "scores" in r])
    print(
        "annual",
        len(rms),
        np.median(rms, 0),
        len(s),
        np.median(s, 0),
        np.sum(s > 3, axis=0),
    )


if __name__ == "__main__":
    OUT.mkdir(exist_ok=True)
    model = train()
    for field in ["x1", "c1", "x2", "c2"]:
        compare(
            field,
            [
                ROOT / name / f"seed_{seed}"
                for name, k, seed, _ in suite()
                if k == field and seed
            ],
            model,
        )
    compare("s2", [ROOT / "independent_demo/seed_20270109"], model)
    compare("s2_fresh", [ROOT / "accuracy_check_s2/seed_20270123"], model)
    compare(
        "s1", [ROOT / f"accuracy_s1_{s}/seed_{s}" for s in [20270121, 20270122]], model
    )
    verify(model)
