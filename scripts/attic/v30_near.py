"""Second near-band sweep: which motion resolution in the 180-350 AU band recovers the near fakes, at what cost.

    V10_DEVICE=metal .venv/bin/python -B scripts/decam_multi_season/v30_near.py run
    .venv/bin/python -B scripts/decam_multi_season/v30_near.py report RUN

Same six development tiles and seeds as v29_near. base, three and near_fine are copied from v29_near run
20261219_173403. A band's "curve" entry samples the remaining curvature at its own spacing (arcsec) instead of
the velocity lattice spacing. Exploratory, local only.
"""
from __future__ import annotations

from contextlib import contextmanager
from functools import lru_cache
import json
from pathlib import Path
import shutil
import sys
import time

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))

import v29_near  # noqa: E402
from v29_near import BENCH, THREE, near_band, seeds, OLD, NEW  # noqa: E402

PREVIOUS = "20261219_173403"
ARMS = {
    "base": {},
    "three": THREE,
    "near_fine": v29_near.ARMS["near_fine"],
    "v2c3": dict(THREE, bands=near_band(spacing=2.), curve={"350": 3.}),
    "v3c2": dict(THREE, curve={"350": 2.}),
    "s24": dict(THREE, bands=near_band(spacing=2.4)),
    "split": dict(THREE, bands=[[250, 2., 4500, 1100], [350, 2.5, 3500, 800], *[list(b) for b in THREE["bands"][1:]]]),
}
COPIED = ("base", "three", "near_fine")


@lru_cache(maxsize=24)
def curved_tracks(mjd, ref, pixel, spacing, anti, ra, dec, ref_mjd, d_min, d_max, curve):
    import v26_search
    from decam_multi_season import v17_search

    dates = np.array(mjd)
    par = v17_search._offsets_custom(dates, ref, 1/500, (0., 0.), anti, tile_ra=ra, tile_dec=dec, ref_mjd=ref_mjd)*500
    return v26_search.motion_bank(dates-ref, par, pixel, spacing, d_min, d_max, v17_search.s2_common.ESCAPE, curve=curve)


@contextmanager
def curved(setting):
    """Route bands named in setting["curve"] (by upper distance) to the curvature-spacing bank."""
    import v26_search

    if "curve" not in setting:
        yield
        return
    plain = v26_search.tracks
    curve = {float(k): float(v) for k, v in setting["curve"].items()}

    def tracks(mjd, ref, pixel, spacing, anti, ra, dec, ref_mjd, d_min, d_max):
        if float(d_max) in curve:
            return curved_tracks(mjd, ref, pixel, spacing, anti, ra, dec, ref_mjd, d_min, d_max, curve[float(d_max)])
        return plain(mjd, ref, pixel, spacing, anti, ra, dec, ref_mjd, d_min, d_max)

    v26_search.tracks = tracks
    try:
        yield
    finally:
        v26_search.tracks = plain


def run():
    import os
    if os.environ.get("V10_DEVICE") != "metal":
        raise SystemExit("V10_DEVICE=metal required")
    import v26_bench
    import v27_bands

    dev = v26_bench.configure()
    for tile in (*OLD, *NEW):
        if tile not in dev.DEVELOPMENT:
            raise SystemExit(f"{tile} is not a registered development tile")
    regular = dev.knobs

    @contextmanager
    def knobs(setting):
        # curved() must patch v26_search.tracks before v27_bands.enabled() reads it.
        with regular(setting) as cfg, curved(setting), v27_bands.enabled(setting):
            yield cfg

    dev.knobs, dev.VARIANTS = knobs, ARMS
    bench = BENCH
    previous = bench / "v29_near" / PREVIOUS
    dev.OUT = bench / "v30_near" / time.strftime("%Y%m%d_%H%M%S")
    dev.OUT.mkdir(parents=True)
    print("Run", dev.OUT, flush=True)
    (dev.OUT / "settings.json").write_text(json.dumps(ARMS, indent=1) + "\n")
    draw = dev.night.draw_population
    near = set()

    def population(**kwargs):
        return draw(**(kwargs | {"dist_range": (180., 250.)})) if kwargs["seed"] in near else draw(**kwargs)

    dev.night.draw_population = population
    from v20_builder import Builder  # byte-identical maps (v20_parity on C2 and five-season E1)

    with Builder(keep=True) as builder:
        for i, tile in enumerate((*OLD, *NEW)):
            dev.night.check_disk_reserve(27_000_000_000)
            main, nr = seeds(tile)
            near.clear()
            near.update(nr)
            dev.FAKE_SEEDS = tuple(main + nr)
            for arm in COPIED:
                shutil.copytree(previous / tile / arm, dev.OUT / tile / arm)
            order = [a for a in ARMS if a not in COPIED]
            dev.run_tile(tile, builder, order[i % len(order):] + order[:i % len(order)] + list(COPIED))
            if builder.fallbacks:
                raise RuntimeError("map worker restarted")
    report(dev.OUT.name)


def report(run):
    v29_near.ARMS = ARMS
    folder = BENCH / "v30_near" / run
    link = BENCH / "v29_near" / f"v30_{run}"
    # v29_near.report reads bench/v29_near/RUN; point it at this run without copying.
    if not link.exists():
        link.symlink_to(folder)
    try:
        return v29_near.report(link.name)
    finally:
        link.unlink()


if __name__ == "__main__":
    if sys.argv[1:2] == ["run"]:
        run()
    elif sys.argv[1:2] == ["report"] and len(sys.argv) == 3:
        report(sys.argv[2])
    else:
        raise SystemExit(__doc__)
