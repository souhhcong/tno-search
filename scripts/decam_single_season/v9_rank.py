"""V9 image checks and injection-vs-control ranking. Scores are not TNO probabilities."""

import argparse
import json
from pathlib import Path

import numpy as np
from scipy.ndimage import map_coordinates
from scipy.optimize import minimize
from scipy.spatial import cKDTree
from scipy.special import expit
from scipy.stats import rankdata
from v5.measure import Motion, frame
import sys
sys.path.insert(0, str(next(p for p in Path(__file__).resolve().parents if p.name == "scripts")))
import codepaths; codepaths.add()  # noqa: E401,E402
from v9_motion import ESCAPE, refine_candidates
from v9_search import ROOT, read, suite

FEATURES = [
    "support",
    "drop_two",
    "scatter",
    "dominance",
    "consistency",
    "balance",
    "inner",
    "outer",
    "asymmetry",
    "broad_fraction",
    "coverage",
    "core_scatter",
]
FOLLOW = ["season_score", "season_support", "season_floor"]


def save(p, x):
    p.write_text(json.dumps(x, indent=1, allow_nan=False))


def paths(q, t, ref, point):
    m = Motion(t, ref, point)
    inv = q[:, None, 4:5]
    return q[:, None, :2] + (m.dt * q[:, None, 2:4] + m.parallax * inv) / (
        1 + m.radial * inv
    )


def sample(z, track, sign, rings=False):
    center = np.array([z["nx"], z["ny"]]) / 2 - 0.5
    pix = float(z["pix"])
    xy = track * [-1, 1] / pix + center
    ang = np.arange(16) * np.pi / 8
    unit = np.stack([np.cos(ang), np.sin(ang)], 1)
    offsets = (
        np.vstack([np.zeros(2), 1.6 * unit, 3.2 * unit]) / pix
        if rings
        else np.zeros((1, 2))
    )
    coords = xy[:, :, None, :] + offsets

    def interp(arr):
        return np.stack(
            [
                map_coordinates(a, coords[:, j, :, ::-1].transpose(2, 0, 1), order=1)
                for j, a in enumerate(arr)
            ],
            axis=1,
        )

    p, f = interp(z["psi"]), interp(z["phi"])
    return np.where(
        (f > 0) & np.isfinite(f) & np.isfinite(p),
        sign[:, None, None] * p / np.sqrt(np.maximum(f, 1e-30)),
        np.nan,
    )


def morphology(stamp):
    core = stamp[:, 0]
    ok = np.isfinite(core)
    valid = ok & (np.isfinite(stamp[:, 17:]).sum(1) >= 12)
    if valid.sum() < 3:
        return [0.0, 0.0, 0.0, 0.0, float(valid.mean()), 0.0], False
    a = stamp[valid]
    c = a[:, 0]

    def ring(r):
        return np.nansum(r, axis=1) / np.maximum(1, np.isfinite(r).sum(1))

    inside = ring(a[:, 1:17])
    outside = ring(a[:, 17:])
    asym = ring(np.abs(a[:, 17:25] - a[:, 25:]))
    strength = np.maximum(1.0, c)
    # Broad coherent signal at two FWHM on multiple nights, or one
    # very strong diffuse residual supplying most of the positive flux.
    broad = (outside > 1.0) & (outside > 0.35 * strength) & (c > 1)
    veto = broad.sum() >= 2 or np.any(
        broad & (c > 6) & (c > 0.5 * np.maximum(core[ok], 0).sum())
    )
    return [
        float(np.median(inside / strength)),
        float(np.median(outside / strength)),
        float(np.median(asym / strength)),
        float(broad.mean()),
        float(valid.mean()),
        float(np.std(np.clip(c, -4, 4))),
    ], bool(veto)


def features(c, stamp):
    s = np.array([v for v in c["per_night"] if v is not None])
    clipped = np.clip(s, -4, 4)
    even, odd = clipped[::2], clipped[1::2]
    morph, veto = morphology(stamp)
    vals = [
        (s > 1).mean(),
        np.sort(clipped)[:-2].mean(),
        np.std(clipped),
        max(s) / max(1, np.maximum(s, 0).sum()),
        np.log1p(c["chisq"] / len(s)),
        abs(even.mean() - odd.mean()),
        *morph,
    ]
    x = dict(zip(FEATURES, map(float, vals)))
    x.update(motion_features(c))
    return x, veto


def motion_features(c):
    fraction = np.hypot(c["v_e"], c["v_n"]) * c["dist_au"] ** 1.5 / ESCAPE
    return {
        "score": c["score"],
        "distance": float(np.log(c["dist_au"])),
        "rim": float(fraction > 0.999),
    }


def follow(s):
    s = np.clip(s[np.isfinite(s)], -4, 4)
    if len(s) < 3:
        return None
    return dict(
        zip(
            FOLLOW,
            map(
                float,
                [
                    s.sum() / np.sqrt(len(s)),
                    (s > 0).mean(),
                    (s.sum() - max(s)) / np.sqrt(len(s) - 1),
                ],
            ),
        )
    )


def extract(work):
    cfg = read(work / "input.json")
    tag = cfg["tag"]
    d = read(work / f"candidates_wide_{tag}.json")
    point = cfg["config"][:2]
    cs = d["candidates"] + d["controls"]
    n = len(d["candidates"])
    if not cs:
        return []
    sign = np.where(np.arange(len(cs)) < n, 1, -1)
    e, b = frame(point).world_to_pixel_values(
        [c["ra"] for c in cs], [c["dec"] for c in cs]
    )
    q = np.column_stack([e, b, [[c["v_e"], c["v_n"], 1 / c["dist_au"]] for c in cs]])
    with np.load(work / (tag + ".npz")) as z:
        t, ref = z["mjd"], float(z["ref"])
        track = paths(q, t, ref, point)
        stamps = sample(z, track, sign, True)
    followup = [None] * len(cs)
    if (work / "season/done").exists():
        with np.load(work / "season" / (tag + ".npz")) as z:
            if float(z["ref"]) != ref or np.min(abs(z["mjd"] - ref)) <= 180:
                raise ValueError("require a separate season and common reference")
            s = sample(z, paths(q, z["mjd"], ref, point), sign)
            followup = [follow(v[:, 0]) for v in s]
    # Truth is used only for benchmark labels, never as input to ranking.
    truth = read(work / "fakes.json")
    labels = {}
    if truth and n:
        f = np.array([[v[k] for k in ("e0", "n0", "ve", "vn", "inv_d")] for v in truth])
        tr = paths(f, t, ref, point)
        dist, idx = cKDTree(f[:, :2]).query(q[:n, :2])
        rms = np.sqrt(np.mean(np.sum((tr[idx] - track[:n]) ** 2, axis=2), axis=1))
        for i in np.flatnonzero((dist < 2) & (rms < 2)):
            labels[i] = int(idx[i])
    rows = []
    for i, (c, s) in enumerate(zip(cs, stamps)):
        x, veto = features(c, s)
        rows.append(
            {
                "index": i if i < n else i - n,
                "control": i >= n,
                "truth": labels.get(i),
                "score": c["score"],
                "detected": c["score"] > d["threshold"],
                "extended": veto,
                "features": x,
                "follow": followup[i],
            }
        )
    return rows


def labeled(rows):
    # One training example per injected object and one source of negative
    # labels: the negative-sign control search. Real peaks stay unlabeled.
    best = {}
    for r in rows:
        if r["truth"] is not None:
            key = r["truth"]
            if key not in best or best[key]["score"] < r["score"]:
                best[key] = r
    return list(best.values()) + [r for r in rows if r["control"]]


def matrix(rows, keys):
    return np.array(
        [
            [(r["follow"] or {})[k] if k in FOLLOW else r["features"][k] for k in keys]
            for r in rows
        ]
    )


def fit(rows, keys):
    x = matrix(rows, keys)
    y = np.array([int(not r["control"]) for r in rows])
    if not 0 < y.sum() < len(y):
        raise ValueError("both label classes required")
    mean = x.mean(0)
    scale = np.maximum(x.std(0), 1e-5)
    a = np.column_stack([np.ones(len(x)), np.clip((x - mean) / scale, -5, 5)])
    weight = np.where(y == 1, 0.5 / y.sum(), 0.5 / (len(y) - y.sum()))

    def loss(w):
        t = a @ w
        penalty = np.r_[0.0, w[1:]] * 0.01
        return weight @ (np.logaddexp(0, t) - y * t) + 0.5 * (penalty @ w), a.T @ (
            weight * (expit(t) - y)
        ) + penalty

    res = minimize(loss, np.zeros(a.shape[1]), jac=True, method="L-BFGS-B")
    if not res.success:
        raise RuntimeError(res.message)
    return {
        "keys": keys,
        "mean": mean.tolist(),
        "scale": scale.tolist(),
        "weights": res.x.tolist(),
        "movers": int(y.sum()),
        "controls": int(len(y) - y.sum()),
    }


def predict(rows, m):
    if not rows:
        return np.empty(0)
    a = np.clip((matrix(rows, m["keys"]) - m["mean"]) / m["scale"], -5, 5)
    return expit(a @ m["weights"][1:] + m["weights"][0])


def apply(rows, model):
    scores = predict(rows, model["discovery"])
    paired = [r for r in rows if r["follow"]]
    extra = iter(predict(paired, model["season"])) if "season" in model else iter([])
    for r, s in zip(rows, scores):
        r["rank"] = float(s)
        r["priority"] = bool(not r["extended"] and s >= model["cut"])
        if r["follow"] and "season" in model:
            r["season_rank"] = float(next(extra))
            r["season_priority"] = bool(
                not r["extended"] and r["season_rank"] >= model["season_cut"]
            )


def rank(work, path):
    rows = extract(work)
    model = read(path)
    apply(rows, model)
    selected = [r for r in rows if r["detected"] and not r["control"]]
    if selected:
        cfg = read(work / "input.json")
        tag = cfg["tag"]
        raw = read(work / f"candidates_wide_{tag}.json")["candidates"]
        with np.load(work / (tag + ".npz")) as z:
            measurements = refine_candidates(
                z, cfg["config"][:2], [raw[r["index"]] for r in selected]
            )
            for r, estimate in zip(selected, measurements, strict=True):
                r["motion"] = estimate
                r["rank_version"] = model.get("version", "V9")
    selected.sort(
        key=lambda r: (not r["extended"], r.get("season_rank", r["rank"])), reverse=True
    )
    save(work / "ranked.json", selected)
    save(work / "review.json", [r for r in selected if not r["extended"]])
    print(
        work,
        len(selected),
        "detections,",
        sum(r["priority"] for r in selected),
        "priority",
    )
    return selected


def metrics(rows):
    good = [r for r in rows if not r["control"]]
    ctrl = [r for r in rows if r["control"]]

    def counts(a):
        return {
            "total": len(a),
            "after_image_veto": sum(not r["extended"] for r in a),
            "priority": sum(r["priority"] for r in a),
        }

    def auc(a, k):
        y = np.array([not r["control"] for r in a], bool)
        n = int(y.sum())
        if not 0 < n < len(a):
            return None
        return float(
            (rankdata([r[k] for r in a])[y].sum() - n * (n + 1) / 2)
            / (n * (len(a) - n))
        )

    hard = [r for r in rows if 5.8 <= r["score"] <= 7.1]
    return {
        "recovered": counts([r for r in good if r["detected"]]),
        "controls": counts(ctrl),
        "high_controls": counts([r for r in ctrl if r["score"] >= 5.8]),
        "auc": auc(rows, "rank"),
        "near_cut_auc": auc(hard, "rank"),
        "near_cut_score_auc": auc(hard, "score"),
        "near_cut_movers": sum(not r["control"] for r in hard),
    }


def train():
    sets = {k: [] for k in ["train", "x2", "c2", "season_train", "season_test"]}
    inputs = {}
    required = [name for name, _, seed, _ in suite() if seed]
    required += ["pair_t+02+03_20270103", "pair_t+03+03_20270104"]
    for name in required:
        folder = ROOT / name
        group = name.split("_")[0]
        if group not in ("e1", "pair", "x1", "x2", "c1", "c2"):
            continue
        work = next(folder.glob("seed_*"))
        cfg = read(work / "input.json")
        if not cfg["seed"]:
            continue
        if group == "pair" and not (work / "season/done").exists():
            raise ValueError("missing season")
        rows = extract(work)
        inputs[name] = rows
        if group == "pair":
            key = "season_train" if cfg["field"] == "t+02+03" else "season_test"
            sets[key].extend(r for r in labeled(rows) if r["follow"])
        else:
            sets[group if group in ("x2", "c2") else "train"].extend(labeled(rows))
    if len(inputs) != 15:
        raise ValueError("complete the benchmark and paired injections first")
    model = {
        "discovery": fit(sets["train"], FEATURES),
        "season": fit(sets["season_train"], FEATURES + FOLLOW),
    }
    val = [r for r in sets["x2"] if r["detected"] and not r["control"]]
    s = predict(val, model["discovery"])
    s[[r["extended"] for r in val]] = -1
    model["cut"] = float(max(0, np.sort(s)[int(0.05 * len(s))]))
    season_val = [r for r in sets["season_train"] if r["detected"] and not r["control"]]
    model["season_cut"] = float(
        np.quantile(predict(season_val, model["season"]), 0.05, method="lower")
    )
    report = {}
    for key, rows in sets.items():
        apply(rows, model)
        if key.startswith("season"):
            report[key + "_discovery_only"] = metrics(rows)
            for r in rows:
                r["rank"] = r["season_rank"]
                r["priority"] = bool(
                    not r["extended"] and r["rank"] >= model["season_cut"]
                )
        report[key] = metrics(rows)
    save(ROOT / "model.json", model)
    save(ROOT / "validation.json", report)
    print(json.dumps(report, indent=1))
    for name, rows in inputs.items():
        apply(rows, model)
        save(next((ROOT / name).glob("seed_*")) / "features.json", rows)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("action", choices=["train", "rank"])
    p.add_argument("work", nargs="*", type=Path)
    p.add_argument("--model", type=Path, default=Path("scripts/common/v9/model.json"))
    args = p.parse_args()
    if args.action == "train":
        train()
    else:
        if not args.work:
            p.error("supply at least one seed directory")
        for work in args.work:
            rank(work, args.model)
