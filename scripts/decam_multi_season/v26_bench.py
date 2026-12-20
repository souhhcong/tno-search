"""Screen motion banks on kept maps, then run paired exploratory trials on retired tiles."""
from __future__ import annotations

import os
from contextlib import contextmanager

from v25_bench import TILES, preflight

ARMS = {
    "base": {},
    "fast": dict(planes=3, k0=3, spacing=2.8, peaks=300, max_seeds=2400),
    "local": dict(planes=3, k0=3, spacing=2.8, peaks=300, max_seeds=2400, rerank=10000),
    "quick": dict(spacing=2.3, peaks=400, planes=3, k0=3, max_seeds=4000),
    "deep": dict(spacing=2.3, peaks=700, k0=4, max_seeds=6500, rerank=16000),
}


def configure():
    if os.environ.get("V10_DEVICE") != "metal" or os.environ.get("V24_LIBRARY", "v23") != "v23":
        raise SystemExit("V10_DEVICE=metal and v23 reference required")
    import v24_dev as dev
    import v26_search
    from decam_multi_season import v13_gpu

    if any(t not in dev.DEVELOPMENT for t in TILES):
        raise RuntimeError("unregistered development tile")
    if dev.v23_gpu.load() is None or v26_search.load() is None:
        raise RuntimeError("Metal setup failed")

    def reject(*args, **kwargs):
        raise RuntimeError("unexpected fallback from Metal v23")

    regular = dev.knobs

    @contextmanager
    def knobs(setting):
        with v26_search.enabled(setting), regular(setting) as cfg:
            yield cfg

    dev.knobs = knobs
    dev.VARIANTS = ARMS
    v13_gpu.scan_anchor_gpu = reject
    return dev


def main():
    import time
    import json
    from v26_search import load

    dev = configure()
    previous = dev.OUT
    dev.OUT = previous.parent / "v26_search" / time.strftime("%Y%m%d_%H%M%S")
    dev.OUT.mkdir(parents=True)
    print("Run", dev.OUT, flush=True)
    dev.night.check_disk_reserve(27_000_000_000)
    preflight(dev, previous)
    for arm in ARMS.values():
        if "spacing" in arm:
            load(arm.get("planes", 5), True)
    (dev.OUT / "settings.json").write_text(json.dumps(ARMS, indent=2) + "\n")
    with dev.night.Builder(keep=True) as builder:
        for i, tile in enumerate(TILES):
            order = list(ARMS)
            dev.run_tile(tile, builder, order[i:] + order[:i])
            if builder.fallbacks:
                raise RuntimeError("map worker restarted")
    report = dev.report()
    if report["fakes"] != 600*len(TILES) or set(report["variants"]) != set(ARMS):
        raise RuntimeError("incomplete development sweep")


if __name__ == "__main__":
    main()
