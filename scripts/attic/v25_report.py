"""Audit a completed v25 development sweep at each arm's own control cutoff."""
from __future__ import annotations

import argparse
import json
from pathlib import Path
import statistics

import numpy as np

from v25_bench import TILES, VARIANTS


def audit(run, *, experiment="v25_pool", variants=VARIANTS):
    import v24_dev as dev
    from decam_multi_season.metrics import BOX_AREA_DEG2, far_threshold
    from harness import paired

    folder = dev.OUT.parent / experiment / run
    if Path(run).name != run or run in ("", "..") or not (folder / "report.json").is_file():
        raise ValueError("expected a completed local run ID")
    seeds = dev.FAKE_SEEDS
    if experiment.endswith("_near"):
        from v27_bench import NEAR_SEEDS
        seeds = NEAR_SEEDS
    report = json.loads((folder / "report.json").read_text())
    if set(report["tiles"]) != set(TILES) or set(report["variants"]) != set(variants):
        raise ValueError("incomplete development set")
    rows = {f"{r['field']}_{r['tile']}": r for r in json.loads((dev.night.HOME / "tiles.json").read_text())
            if r["field"] in ("c2", "c3")}
    details = {}
    for tile in TILES:
        if tile not in dev.DEVELOPMENT:
            raise ValueError("unregistered tile")
        dev.night.use(rows[tile], folder=str(folder / tile / "rounds"))
        fakes = dev.t5.fake_rows(seeds, light_time=True)
        if len(fakes) != 600:
            raise ValueError("expected 600 fakes per tile")
        if experiment in ("v27_bands", "v27_near", "v28_radial", "v28_near"):
            lo, hi = (180, 250) if experiment.endswith("_near") else (250, 2000)
            if any(not lo <= f["dist_au"] <= hi for f in fakes):
                raise ValueError("incorrect injection distances")
        magnitudes = np.array([f["mag_r"] for f in fakes])
        tile_stats = details[tile] = {}
        found = {}
        for arm in variants:
            path = folder / tile / arm
            clean = json.loads((path / "round_0.json").read_text())
            parts = clean["parts"]
            if set(parts) != {"real", "anti", *(f"shuffle_{i}" for i in range(30))} or clean["seconds"] <= 0:
                raise ValueError("incomplete control run")
            if clean["covered"] != next(iter(tile_stats.values()), clean)["covered"]:
                raise ValueError("different control areas")
            scores = [c["score"] for label, cs in parts.items() if label != "real" for c in cs]
            cut, achieved, n = far_threshold(scores, 31 * clean["covered"] * BOX_AREA_DEG2, dev.night.OP_FAR)
            coords = {}
            for seed in seeds:
                cs = json.loads((path / f"round_{seed}.json").read_text())["parts"]["real"]
                coords[seed] = np.array([(c["e0"], c["n0"], c["score"]) for c in cs]).reshape(-1, 3)
            # Separate missing matches from matches rejected by this arm's control cutoff.
            scores_at_truth = np.full(len(fakes), -np.inf)
            for i, fake in enumerate(fakes):
                e, north, score = coords[fake["seed"]].T
                matched = np.hypot(e - fake["e0"], north - fake["n0"]) < dev.MATCH_ARCSEC
                if matched.any():
                    scores_at_truth[i] = score[matched].max()
            found[arm] = scores_at_truth > cut
            tile_stats[arm] = dict(seconds=clean["seconds"], covered=clean["covered"], threshold=cut,
                                   controls_above=n, achieved_far=achieved, found=int(found[arm].sum()),
                                   sky_above=sum(c["score"] > cut for c in parts["real"]))
            if arm != "base":
                tile_stats[arm]["paired"] = paired(found["base"], found[arm], magnitudes)
                lost = found["base"] & ~found[arm]
                tile_stats[arm]["no_match"] = int((lost & np.isneginf(scores_at_truth)).sum())
                tile_stats[arm]["below_cut"] = int((lost & np.isfinite(scores_at_truth)).sum())
            if arm.startswith("peak"):
                tile_stats[arm]["vs_step3"] = paired(found["step3"], found[arm], magnitudes)
        if len({a["controls_above"] for a in tile_stats.values()}) != 1:
            raise ValueError("different achieved control counts")
    summary = {}
    for arm in variants:
        stats = report["variants"][arm]
        if sum(t[arm]["found"] for t in details.values()) != stats["found"]:
            raise ValueError("recovery mismatch")
        summary[arm] = dict(seconds=stats["seconds"], found=stats["found"],
                            median_speedup=statistics.median(t["base"]["seconds"]/t[arm]["seconds"]
                                                             for t in details.values()))
        if arm != "base":
            summary[arm].update({key: sum(t[arm][key] for t in details.values())
                                 for key in ("no_match", "below_cut")})
            if summary[arm]["no_match"] + summary[arm]["below_cut"] != stats["vs_base"]["lost"]:
                raise ValueError("paired loss counts disagree")
    return dict(summary=summary, tiles=details)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("run", help="timestamp folder under bench/v25_pool")
    print(json.dumps(audit(parser.parse_args().run), indent=2, allow_nan=False))
