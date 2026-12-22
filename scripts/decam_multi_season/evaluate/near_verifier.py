"""Field-held-out comparison of near DES stamp filters. All outputs are local."""
import argparse
import json
from pathlib import Path
import sys

import numpy as np
from scipy.optimize import minimize
from scipy.special import expit

sys.path.insert(0, str(next(p for p in Path(__file__).resolve().parents if p.name == "scripts")))
import codepaths
codepaths.add()
from metrics import far_threshold
from near_stamps import COUNT, FIELDS, SHUFFLES, centre_sample
from search_tile import stamp_physics

TARGETS = (95, 99)
SEED = 80422


def diagnostics(psi, phi, score):
    """The four near-field warnings and their continuous measurements."""
    p, f = psi[:, 24, 24], phi[:, 24, 24]
    sn = [a/np.sqrt(b) if b > 0 else None for a, b in zip(p, f)]
    seen = np.flatnonzero(f > 0)
    if not len(seen):
        raise ValueError("no usable nights at peak")
    best = max(seen, key=lambda k: sn[k])

    def total(ix):
        return float(p[ix].sum()/np.sqrt(f[ix].sum())) if len(ix) else 0.

    full, rest = total(seen), total(seen[seen != best])
    phys = stamp_physics(psi, phi, sn)
    edge = phys["edge_mask_frac"]
    dip, low = phys["dipole_ratio"], -phys["stamp_min_z"]
    width, bg = phys["psf_sigma"], abs(phys["psf_bg_med"])
    flags = [edge > .02, dip > .55 and low > 4,
             not 1.2 <= width <= 4.5 or bg > max(1.8, .15*score), rest < .8*full]
    features = [np.log1p(100*edge), min(dip, 3.), low, width, abs(width-2.2), bg,
                np.clip(rest/max(full, 1e-6), -1., 1.)]
    return flags, features


def images(stamps, *, normalize_peak=False):
    """Nightly S/N and relative weight, plus the stack. Stride two preserves the central pixel."""
    psi, phi = stamps[:, 0, :, ::2, ::2], stamps[:, 1, :, ::2, ::2]
    p = np.where(phi > 0, psi, 0.)
    f = np.maximum(phi, 0.)
    p = np.concatenate((p, p.sum(1, keepdims=True)), axis=1)
    f = np.concatenate((f, f.sum(1, keepdims=True)), axis=1)
    noise = np.sqrt(f)
    sn = np.divide(p, noise, out=np.zeros_like(p), where=noise > 0)
    if normalize_peak:
        peak = sn[:, -1:, 11:14, 11:14].max(axis=(2, 3), keepdims=True)
        sn *= 6. / np.maximum(peak, 1.)
    scale = np.maximum(noise[:, -1:, 12:13, 12:13], 1e-6)
    return np.stack((sn.clip(-8, 8), (noise/scale).clip(0, 2)), -1).astype(np.float16)


def load(root, fields):
    return load_samples(root, [centre_sample(field) for field in fields])


def load_samples(root, samples, *, compare_peaks=False):
    """Keep paired CNN inputs in identical order. Skip physical diagnostics for the image-only trial."""
    chunks = []
    for sample in samples:
        paths = sorted((root / sample.folder).glob("t*.npz"))
        if len(paths) != sample.tiles or any(not p.stem.endswith(sample.rows) for p in paths):
            raise ValueError(f"incomplete or unexpected sample {sample.folder}")
        for i, tile in enumerate(paths):
            with np.load(tile) as z:
                if int(z["seed"]) != sample.seed + i or len(z["mag"]) != COUNT:
                    raise ValueError(f"unexpected sample in {tile}")
                stamps, score, index = z["stamps"], z["score"], z["index"]
                if stamps.shape != (len(score), 2, 16, 49, 49) or not np.isfinite(stamps).all():
                    raise ValueError(f"bad stamps in {tile}")
                if not np.array_equal(index >= 0, z["group"] == 0):
                    raise ValueError("inconsistent labels")
                chunk = dict(x=images(stamps), score=score, y=index >= 0, tile=np.full(len(score), len(chunks)),
                             area=[float(z["area"])*SHUFFLES])
                if compare_peaks:
                    chunk["peak"] = images(stamps, normalize_peak=True)
                else:
                    chunk["flags"], chunk["features"] = zip(
                        *(diagnostics(p, f, s) for (p, f), s in zip(stamps, score, strict=True)))
                chunks.append(chunk)
        print("loaded", sample.folder, flush=True)
    return {k: np.concatenate([c[k] for c in chunks]) for k in chunks[0]}


def primary(score):
    return (score >= 5.5) & (score < 7.)


def balance(score, y):
    """Equal total weight per class in each 0.1-wide bin. Unsupported bins carry no weight."""
    weights = np.zeros(len(y))
    for b in range(55, 70):
        use = (score >= b/10) & (score < (b+1)/10)
        pos, neg = use & y, use & ~y
        mass = min(pos.sum(), neg.sum())
        if mass:
            weights[pos] = mass/pos.sum()
            weights[neg] = mass/neg.sum()
    if not weights.any():
        raise ValueError("no supported score bins")
    return weights/weights.sum()


def fit_physics(features, y, weights):
    def objective(beta):
        z = features @ beta
        loss = weights @ (np.logaddexp(0., z) - y*z) + .001*(beta @ beta)
        grad = features.T @ ((expit(z)-y)*weights) + .002*beta
        return loss, grad
    fit = minimize(objective, np.zeros(features.shape[1]), jac=True, method="L-BFGS-B")
    if not fit.success:
        raise RuntimeError(fit.message)
    return fit.x


def threshold(positive, target):
    if not len(positive):
        raise ValueError("no positive calibration examples")
    return float(np.sort(positive)[len(positive)*(100-target)//100])


def bootstrap(mask, success, tile):
    """Tile bootstrap for rates and paired differences, conditional on the fitted thresholds."""
    count = int(tile.max()) + 1
    rng = np.random.default_rng(SEED)
    draw = rng.integers(count, size=(2000, count))
    def totals(values):
        return np.bincount(tile[mask], weights=values[mask], minlength=count)[draw].sum(1)
    den, num = totals(np.ones(len(mask))), totals(success)
    return np.quantile(num[den > 0]/den[den > 0], [.025, .975]).tolist()


def rates(mask, y, passed):
    pos, neg = mask & y, mask & ~y
    return dict(kept=int(passed[pos].sum()), positives=int(pos.sum()),
                rejected=int((~passed[neg]).sum()), negatives=int(neg.sum()))


def matched_retention(data, scores, current=None, *, include_strong=False):
    """Descriptive ROC comparisons only. Never export these as operating thresholds."""
    use = primary(data["score"])
    y = data["y"]
    n = int((use & y).sum())
    keep = {str(t): (n*t+99)//100 for t in TARGETS}
    if current is not None:
        keep["current"] = int(current[use & y].sum())
    comparison = {}
    for tag, count in keep.items():
        if count:
            comparison[tag] = {}
            for method, s in scores.items():
                passed = s >= np.sort(s[use & y])[-count]
                row = rates(use, y, passed)
                if include_strong:
                    row["strong"] = rates(data["score"] >= 7., y, passed)
                comparison[tag][method] = row
    return comparison


def filter_results(data, decisions):
    score, tile, y = (data[k] for k in ("score", "tile", "y"))
    area = float(data["area"].sum())
    use = primary(score)
    rows = {}
    for name, passed in decisions.items():
        cut, far, above = far_threshold(score[~y & passed], area, 5., floor=5.5)
        rows[name] = dict(**rates(use, y, passed),
                          retention_ci=bootstrap(use & y, passed, tile),
                          rejection_ci=bootstrap(use & ~y, ~passed, tile),
                          bins=[rates((score >= lo) & (score < lo+.5), y, passed) for lo in (5.5, 6., 6.5)],
                          cutoff=cut, far=far, controls_above=above,
                          recovered=int((y & passed & (score > cut)).sum()))
    return dict(control_area=area, injected=len(data["area"])*COUNT, methods=rows)


def report(data, decisions):
    tile, y = data["tile"], data["y"]
    use = primary(data["score"])
    comparisons = {}
    for target in TARGETS:
        base = decisions[f"physics_{target}"].astype(int)
        for model in ("cnn", "combined"):
            key = f"{model}_{target}"
            diff = decisions[key].astype(int) - base
            comparisons[key] = dict(retention_delta_ci=bootstrap(use & y, diff, tile),
                                    rejection_delta_ci=bootstrap(use & ~y, -diff, tile))
    return dict(**filter_results(data, decisions), versus_physics=comparisons)


def fit(root, out):
    import stamp_cnn
    data = load(root, FIELDS[:2])
    weights = balance(data["score"], data["y"])
    print("nonzero training weights", int((data["y"] & (weights > 0)).sum()),
          "injections,", int((~data["y"] & (weights > 0)).sum()), "controls", flush=True)
    features = data["features"]
    mean = weights @ features
    scale = np.maximum(np.sqrt(weights @ (features-mean)**2), 1e-6)
    standardized = ((features-mean)/scale).clip(-5, 5)
    beta = fit_physics(standardized, data["y"], weights)
    np.savez(out / "physics.npz", mean=mean, scale=scale, beta=beta)
    print("train", rates(primary(data["score"]), data["y"], ~data["flags"].any(1)), flush=True)
    for name, f in (("cnn", standardized[:, :0]), ("combined", standardized)):
        print("training", name, flush=True)
        model = stamp_cnn.train(data["x"], f, data["y"], weights, SEED)
        model.save_weights(str(out / f"{name}.safetensors"))


def predict(data, out):
    import stamp_cnn
    with np.load(out / "physics.npz") as z:
        f = ((data["features"]-z["mean"])/z["scale"]).clip(-5, 5)
        scores = {"physics": f @ z["beta"]}
    for name, features in (("cnn", f[:, :0]), ("combined", f)):
        model = stamp_cnn.StampCNN(features.shape[1])
        model.load_weights(str(out / f"{name}.safetensors"))
        scores[name] = stamp_cnn.predict(model, data["x"], features)
    if not all(np.isfinite(s).all() for s in scores.values()):
        raise ValueError("non-finite model scores")
    return scores


def calibrate(root, out):
    data = load(root, ["c2"])
    keep = primary(data["score"]) & data["y"]
    limits = {f"{name}_{n}": threshold(scores[keep], n)
              for name, scores in predict(data, out).items() for n in TARGETS}
    (out / "thresholds.json").write_text(json.dumps(limits, indent=2))
    print("C2 calibration positives", int(keep.sum()), limits, flush=True)


def evaluate(root, out):
    limits = json.loads((out / "thresholds.json").read_text())
    data = load(root, ["e1"])
    scores = predict(data, out)
    decisions = dict(unfiltered=np.ones(len(data["y"]), bool),
                     four_flags=~data["flags"].any(1), current=~data["flags"][:, :3].any(1))
    for key, cut in limits.items():
        decisions[key] = scores[key.split("_")[0]] >= cut
    result = report(data, decisions)
    result["descriptive_roc"] = matched_retention(data, scores, decisions["current"])
    np.savez(out / "e1_predictions.npz", **scores, **{k: data[k] for k in ("score", "y", "tile", "flags")})
    with (out / "report.json").open("x") as file:
        json.dump(result, file, indent=2, allow_nan=False)
    for name, row in result["methods"].items():
        print(name, row["kept"], row["rejected"], row["recovered"], round(row["cutoff"], 3))


def rank(root, out):
    """Print local scores for saved verify_peaks cutouts. No thresholds or vetoes."""
    from collections import Counter
    import re

    if any(part.lower().startswith("e2") for part in root.resolve().parts):
        raise ValueError("sealed field")
    records = json.loads((root / "verify_clean.json").read_text())
    counts = Counter()
    patches, features, names = [], [], []
    for record in records:
        tile = record["tile"]
        if not re.fullmatch(r"t[+-]\d\d[+-]\d\d", tile):
            raise ValueError("unexpected tile name")
        name = f"{tile}_{counts[tile]}"
        counts[tile] += 1
        with np.load(root / "verify" / f"{name}.npz") as z:
            pair = np.stack((z["psi"], z["phi"]))
        if pair.shape != (2, 16, 49, 49) or not np.isfinite(pair).all():
            raise ValueError(f"bad stamps for {name}")
        flags, values = diagnostics(*pair, record["score"])
        expected = [key in record["flags"] for key in ("edge_masked", "dipole", "bad_psf", "one_night")]
        if flags != expected:
            raise ValueError(f"cutout and verifier disagree for {name}")
        names.append(name)
        patches.append(pair)
        features.append(values)
    if not names:
        return []
    scores = predict(dict(x=images(np.stack(patches)), features=np.asarray(features)), out)
    return [dict(stamp=names[i], search=records[i]["score"], **{k: float(v[i]) for k, v in scores.items()})
            for i in np.argsort(-scores["cnn"])]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage", choices=["fit", "calibrate", "evaluate", "rank"])
    parser.add_argument("root", type=Path, help="examples folder, or a verify_peaks run for rank")
    parser.add_argument("out", type=Path, help="local model directory, new for fit")
    args = parser.parse_args()
    if args.stage == "rank":
        print(json.dumps(rank(args.root, args.out), indent=2, allow_nan=False))
    elif args.stage == "fit":
        args.out.mkdir()
        fit(args.root, args.out)
    elif args.stage == "calibrate":
        if (args.out / "thresholds.json").exists():
            parser.error("thresholds already saved")
        calibrate(args.root, args.out)
    else:
        if (args.out / "report.json").exists():
            parser.error("already evaluated")
        evaluate(args.root, args.out)


if __name__ == "__main__":
    main()
