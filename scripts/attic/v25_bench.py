"""Paired exploratory pooling sweep on the three retired v24 development tiles. Local only."""
from __future__ import annotations

from contextlib import contextmanager, nullcontext
import json
import os
import time

TILES = ("c2_t-04+00", "c2_t+02+06", "c3_t+03-03")
VARIANTS = {
    "base": {},
    "step3": {"step": 3},
    "peak3": {"step": 3, "pool": True},
    "peak3_8k": {"step": 3, "pool": True, "max_seeds": 8000},
}


def preflight(dev, previous):
    """Require the v24 pilot's exact adjacent-season manifests, plus all science and mask files."""
    from v19_bench_maps import check_files

    night = dev.night
    rows = {f"{r['field']}_{r['tile']}": r for r in json.loads((night.HOME / "tiles.json").read_text())
            if r["field"] in ("c2", "c3")}
    for name in TILES:
        if name not in dev.DEVELOPMENT or rows[name]["seasons"] != 3:
            raise ValueError(f"unregistered three-season tile {name}")
        row = rows[name]
        night.use(row, folder=str(dev.OUT / name / "rounds"))
        raw = night.home(row["field"]) / row["tile"] / "raw"
        source = night.DATA / night.t5.T.others[0][2]
        sources = [str(raw), str(source)]
        cache = night.Cache()
        if any(not (cache.root / p).is_file() for p in cache.files(sources, known=True)):
            raise FileNotFoundError("missing local images")
        with night.images(*sources):
            check_files(raw, json.loads((raw / "plan.json").read_text()))
            prior = previous / name / "rounds" / "raw" / "15_17_1250x950" / "plan.json"
            plan = json.loads(prior.read_text())
            check_files(source, plan)
            adjacent = night._raw_for("15_17", night.t5.T.others)
            if json.loads((adjacent / "plan.json").read_text()) != plan:
                raise ValueError(f"v24 inputs changed for {name}")
            check_files(adjacent, plan)


def run():
    if os.environ.get("V10_DEVICE") != "metal" or os.environ.get("V24_LIBRARY", "v23") != "v23":
        raise SystemExit("V10_DEVICE=metal and v23 reference required")
    import v24_dev as dev
    import v25_pool
    from decam_multi_season import v13_gpu

    previous = dev.OUT
    dev.OUT = previous.parent / "v25_pool" / time.strftime("%Y%m%d_%H%M%S")
    dev.OUT.mkdir(parents=True)
    print("Run", dev.OUT, flush=True)
    dev.night.check_disk_reserve(27_000_000_000)
    preflight(dev, previous)
    if dev.v23_gpu.load() is None or v25_pool.load() is None:
        raise RuntimeError("both Metal libraries are required")

    def reject_fallback(*args, **kwargs):
        raise RuntimeError("unexpected fallback from the v23 anchor kernel")

    regular = dev.knobs

    @contextmanager
    def knobs(setting):
        with v25_pool.enabled() if setting.get("pool") else nullcontext():
            with regular(setting) as cfg:
                yield cfg

    dev.knobs = knobs
    dev.VARIANTS = VARIANTS
    v13_gpu.scan_anchor_gpu = reject_fallback
    # Rotate order across tiles. Each arm sees the very same arrays and controls.
    with dev.night.Builder(keep=True) as builder:
        for i, name in enumerate(TILES):
            order = list(VARIANTS)
            dev.run_tile(name, builder, order[i:] + order[:i])
            if builder.fallbacks:
                raise RuntimeError("map worker restarted")
    result = dev.report()
    if result["fakes"] != 600*len(TILES) or set(result["variants"]) != set(VARIANTS):
        raise RuntimeError("incomplete paired sweep")


if __name__ == "__main__":
    run()
