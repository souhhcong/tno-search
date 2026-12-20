"""Radial refit of nearby peaks on the v27 three-band search. Retired v24 pilot tiles only. Local, exploratory."""
from __future__ import annotations

import json
from contextlib import contextmanager
from pathlib import Path
import shutil
import time

from v26_bench import TILES, configure, preflight
from v27_bench import NEAR_SEEDS
import v27_bands
import v28_radial
from v28_radial import ARMS


def near_controls(dev, run):
    """Reuse this experiment's clean searches. Only the injected distances change."""
    if not run or run in (".", "..") or Path(run).name != run:
        raise ValueError("expected local v28 run identifier")
    controls = dev.OUT.parent.parent / "v28_radial" / run
    for tile in TILES:
        for arm in ARMS:
            target = dev.OUT / tile / arm
            target.mkdir(parents=True, exist_ok=True)
            shutil.copyfile(controls / tile / arm / "round_0.json", target / "round_0.json")
    dev.FAKE_SEEDS = NEAR_SEEDS
    draw = dev.night.draw_population

    def near(**kwargs):
        if kwargs["seed"] not in NEAR_SEEDS or kwargs["n"] != 150:
            raise ValueError("unexpected injection request")
        return draw(**(kwargs | {"dist_range": (180., 250.)}))

    dev.night.draw_population = near
    (dev.OUT / "controls.json").write_text(json.dumps(dict(run=run, seeds=NEAR_SEEDS)) + "\n")


def main(near_from=None):
    from v26_search import load
    from v20_builder import Builder

    dev = configure()
    regular = dev.knobs

    @contextmanager
    def knobs(setting):
        # The radial wrapper sits outside the band split so it records the full distance range.
        with regular(setting) as cfg, v27_bands.enabled(setting), v28_radial.enabled(setting):
            yield cfg

    dev.knobs, dev.VARIANTS = knobs, ARMS
    previous = dev.OUT
    if near_from:
        from v26_report import evaluate
        evaluate(near_from, experiment="v28_radial", arms=ARMS)
    experiment = "v28_near" if near_from else "v28_radial"
    dev.OUT = previous.parent / experiment / time.strftime("%Y%m%d_%H%M%S")
    dev.OUT.mkdir(parents=True)
    print("Run", dev.OUT, flush=True)
    dev.night.check_disk_reserve(27_000_000_000)
    preflight(dev, previous)
    load(3, True)
    (dev.OUT / "settings.json").write_text(json.dumps(ARMS, indent=2) + "\n")
    if near_from:
        near_controls(dev, near_from)
    with Builder(keep=True) as builder:
        for i, tile in enumerate(TILES):
            order = list(ARMS)
            dev.run_tile(tile, builder, order[i:] + order[:i])
            if builder.fallbacks:
                raise RuntimeError("map worker restarted")
    report = dev.report()
    if report["fakes"] != 600*len(TILES) or set(report["variants"]) != set(ARMS):
        raise RuntimeError("incomplete development sweep")


if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--near-from", help="completed v28 main run supplying the clean controls")
    main(parser.parse_args().near_from)
