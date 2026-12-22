"""Compare the near DES image-only classifiers. See docs/near-peak-plan.md and docs/near-dual-plan.md."""
import argparse
import json
from pathlib import Path
import sys

import numpy as np

sys.path.insert(0, str(next(p for p in Path(__file__).resolve().parents if p.name == "scripts")))
import codepaths
codepaths.add()
import near_verifier as verify
from near_stamps import DUAL_TEST, PEAK_TEST, centre_sample

SEEDS = (80422, 80423, 80424)


def views(data, dual):
    """Use the same weight channel once, alongside both views of the signal."""
    original, scaled = data["x"], data["peak"]
    inputs = {"original": original, "scaled": scaled}
    if dual:
        inputs["dual"] = np.concatenate((original, scaled[..., :1]), axis=-1)
    return inputs


def no_features(data):
    return np.empty((len(data["y"]), 0), np.float32)


def scores(data, inputs, folder):
    import stamp_cnn
    result = {}
    for name, x in inputs.items():
        model = stamp_cnn.StampCNN(0, channels=x.shape[-1])
        model.load_weights(str(folder / f"{name}.safetensors"))
        result[name] = stamp_cnn.predict(model, x, no_features(data))
        if not np.all(np.isfinite(result[name])):
            raise ValueError(f"invalid {name} output")
    return result


def fit(root, out, dual):
    import stamp_cnn
    data = verify.load_samples(root, [centre_sample(f) for f in ("c1", "c3")], compare_peaks=True)
    weights = verify.balance(data["score"], data["y"])
    inputs = views(data, dual)
    for seed in SEEDS:
        folder = out / str(seed)
        folder.mkdir()
        for name, x in inputs.items():
            print("training", seed, name, flush=True)
            model = stamp_cnn.train(x, no_features(data), data["y"], weights, seed)
            model.save_weights(str(folder / f"{name}.safetensors"))
    del data, inputs, x
    calibration = verify.load_samples(root, [centre_sample("c2")], compare_peaks=True)
    inputs = views(calibration, dual)
    positives = calibration["y"] & verify.primary(calibration["score"])
    limits = {}
    for seed in SEEDS:
        predictions = scores(calibration, inputs, out / str(seed))
        limits[str(seed)] = {f"{name}_{target}": verify.threshold(s[positives], target)
                             for name, s in predictions.items() for target in verify.TARGETS}
    with (out / "thresholds.json").open("x") as file:
        json.dump(limits, file, allow_nan=False, indent=2)
    print("C2 calibration positives", positives.sum(), limits, flush=True)


def differences(data, baseline, trial):
    """Positive deltas favour the trial. Resample each tile with both classifiers together."""
    y, tile, score = data["y"], data["tile"], data["score"]
    change = trial.astype(int) - baseline.astype(int)
    faint = verify.primary(score)
    comparison = {}
    for name, mask, sign in (
        ("strong_retention", y & (score >= 7.), 1),
        ("faint_retention", y & faint, 1),
        ("faint_rejection", ~y & faint, -1),
    ):
        diff = change*sign
        comparison[name] = dict(gains=int((diff[mask] > 0).sum()), losses=int((diff[mask] < 0).sum()),
                                delta=float(diff[mask].mean()), ci=verify.bootstrap(mask, diff, tile))
    return comparison


def compare(data, predictions, limits):
    passed = {"unfiltered": np.ones_like(data["y"])}
    for target in verify.TARGETS:
        for name in predictions:
            key = f"{name}_{target}"
            passed[key] = predictions[name] >= limits[key]
    result = verify.filter_results(data, passed)
    for name, decision in passed.items():
        result["methods"][name]["strong"] = verify.rates(data["score"] >= 7., data["y"], decision)
    result["paired"] = {str(t): differences(data, passed[f"original_{t}"], passed[f"scaled_{t}"])
                        for t in verify.TARGETS}
    if "dual" in predictions:
        result["dual_vs"] = {
            base: {str(t): differences(data, passed[f"{base}_{t}"], passed[f"dual_{t}"])
                   for t in verify.TARGETS}
            for base in ("original", "scaled")
        }
    result["descriptive_roc"] = verify.matched_retention(data, predictions, include_strong="dual" in predictions)
    return result


def evaluate(root, out, dual):
    limits = json.loads((out / "thresholds.json").read_text())
    if any(("dual_95" in row) != dual for row in limits.values()):
        raise ValueError("use the same --dual setting for fit and evaluate")
    sample = DUAL_TEST if dual else PEAK_TEST
    data = verify.load_samples(root, [sample], compare_peaks=True)
    inputs = views(data, dual)
    reports = {}
    for seed in SEEDS:
        folder = out / str(seed)
        predictions = scores(data, inputs, folder)
        reports[str(seed)] = compare(data, predictions, limits[str(seed)])
        np.savez(folder / "predictions.npz", **predictions, **{k: data[k] for k in ("tile", "y", "score")})
        for name, row in reports[str(seed)]["methods"].items():
            print(seed, name, "strong", row["strong"]["kept"], "faint", row["kept"],
                  "rejected", row["rejected"], "matched budget", row["recovered"])
    with (out / "report.json").open("x") as file:
        json.dump(reports, file, indent=2, allow_nan=False)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage", choices=["fit", "evaluate"])
    parser.add_argument("root", type=Path, help="near DES examples folder")
    parser.add_argument("out", type=Path, help="new local model directory for fit")
    parser.add_argument("--dual", action="store_true", help="include both inputs and use the separate dual test rows")
    args = parser.parse_args()
    if args.stage == "fit":
        args.out.mkdir()
        fit(args.root, args.out, args.dual)
    else:
        if (args.out / "report.json").exists():
            parser.error("already evaluated")
        evaluate(args.root, args.out, args.dual)


if __name__ == "__main__":
    main()
