"""Paired Metal timing on two retired E1 tiles. No production outputs."""
import json
import tempfile
from dataclasses import replace
from pathlib import Path
from time import perf_counter
from unittest.mock import patch

import numpy as np

import multiseason_search_v17 as night

t5 = night.t5


def compare(row, layers):
    masked, _ = night.mask_static_residuals(
        layers, z_thr=night.CFG.static_z_thr, dilate_px=night.CFG.static_dilate_px,
        var_slack=night.CFG.static_var_slack,
    )
    perms = t5.layer_perms(layers)
    cfg = replace(night.CFG, static_mask=False)
    mjd = np.concatenate([layer.mjd for layer in layers])
    original = night._run_v17
    calls = []

    def record(*args, **kwargs):
        result = original(*args, **kwargs)
        calls.append(result)
        if len(calls) % 8 == 0:
            print(len(calls), "calls", flush=True)
        return result

    with patch.object(night, "_run_v17", record):
        start = perf_counter()
        cutoff, _ = night.cutoff(row, masked, perms)
        real = night._run_v17(masked, cfg)
        baseline = perf_counter() - start
        controls, calls = calls[:-1], []
        print("baseline", baseline, "s", flush=True)
        start = perf_counter()
        candidates, threshold, info = night.fast_search(row, masked, perms)
        fast = perf_counter() - start
    done = info["controls_run"]
    print("fast", fast, "s", done, "controls", flush=True)
    if candidates != real or calls[1:] != controls[:done]:
        raise AssertionError("real or control candidates differ")
    expected = night.merge([c for c in real if c["score"] > cutoff], mjd)
    actual = night.merge([c for c in candidates if threshold is not None and c["score"] > threshold], mjd)
    if actual != expected or (threshold is None and info["cutoff_lower_bound"] > cutoff):
        raise AssertionError("detection or bound mismatch")
    if threshold is not None and threshold != cutoff:
        raise AssertionError("full cutoff differs")
    # Check all remaining permutations separately, outside the fast timing.
    for i in range(done, len(controls)):
        if original(masked, cfg, order=perms[i - 1]) != controls[i]:
            raise AssertionError(f"indexed control {i} differs")
    print(row["tile"], len(layers), "layers", len(real), "real candidates",
          sum(map(len, controls)), "control candidates", len(actual), "detections, exact", flush=True)


def compare_batch(row, layers):
    """Compare the two indexed paths with the same stopping rule and masked arrays."""
    masked, _ = night.mask_static_residuals(
        layers, z_thr=night.CFG.static_z_thr, dilate_px=night.CFG.static_dilate_px,
        var_slack=night.CFG.static_var_slack,
    )
    perms = t5.layer_perms(layers)
    mjd = np.concatenate([layer.mjd for layer in layers])
    cfg = replace(night.CFG, static_mask=False)
    # Warm both grid directions and compile Metal outside the timed runs.
    for anti in (True, False):
        night._run_v17(masked, cfg, anti=anti)

    original = night._run_v17
    def timed(use_batch):
        records = []
        def record(*args, **kwargs):
            records.append(original(*args, **kwargs))
            return records[-1]

        with patch.object(night, "_run_v17", record):
            start = perf_counter()
            if use_batch:
                real, threshold, info = night.fast_search(row, masked, perms)
            else:
                real, threshold, info = night._fast_search(row, masked, perms, None)
            elapsed = perf_counter() - start
        merged = night.merge([c for c in real if threshold is not None and c["score"] > threshold], mjd)
        print(row["tile"], len(layers), "layers", "batch" if use_batch else "serial",
              round(elapsed, 3), "s", info["controls_run"], "controls",
              sum(map(len, records)), "candidates", len(merged), "detections", flush=True)
        return records, threshold, info, merged

    reference = timed(False)
    if timed(True) != reference:
        raise AssertionError("candidate, stopping, cutoff or detection mismatch")
    if reference[2]["early_stopped"]:
        if timed(True) != reference or timed(False) != reference:
            raise AssertionError("reverse-order mismatch")
    print("exact", flush=True)


def benchmark(tile, fixture_seed=0, compare_fn=compare):
    rows = json.loads((night.HOME / "tiles.json").read_text())
    row = next(r for r in rows if r["field"] == "e1" and r["tile"] == tile)
    if tile == "t+03-02":
        # Use just the 2015–17 layers to stay within the local disk reserve.
        row = dict(row, seasons=3)
    with tempfile.TemporaryDirectory(dir=night.HOME.parent) as folder:
        night.use(row, folder=folder)
        start = perf_counter()
        if tile == "t-04+02":
            root = night.HOME.parent / "bench/tune_e1_t-04+02_gravity/round_0"
            paths = {}
            for layer in t5.LAYERS:
                meta = json.loads((root / layer / "truth.json").read_text())["meta"]
                if (meta["field_ra"], meta["field_dec"], meta["n"], meta["orbit_mode"]) != (
                    row["ra"], row["dec"], 0, "gravity"
                ):
                    raise ValueError("unexpected clean map metadata")
                paths[layer] = root / layer / "seed_0/nightly.npz"
        else:
            paths = night.build_maps(row, fixture_seed=fixture_seed)
        layers = night._load_layers_from_paths(paths)
        print(tile, "build/load", perf_counter() - start, flush=True)
        compare_fn(row, layers)
        if tile == "t-04+02":
            compare_fn(row, layers[:2])


if __name__ == "__main__":
    import argparse
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("tile", choices=["t-04+02", "t+03-02"])
    parser.add_argument("--batch", action="store_true", help="Compare serial and batched v17_fast")
    args = parser.parse_args()
    tile = args.tile
    run = compare_batch if args.batch else compare
    benchmark(tile, compare_fn=run)
    if tile == "t+03-02":
        print("Positive fixture, 150 injected objects, including in shuffled maps", flush=True)
        benchmark(tile, fixture_seed=20261216, compare_fn=run)
