"""Search large DES 2016 nightly maps for 130–180 AU leads. See scripts/README.md."""
import argparse
from concurrent.futures import ThreadPoolExecutor
from dataclasses import replace
from math import ceil, fsum, log, sqrt
from statistics import median
import json
from pathlib import Path
import sys
import time

import numpy as np

sys.path.insert(0, str(next(p for p in Path(__file__).resolve().parents if p.name == "scripts")))
import codepaths; codepaths.add()  # noqa: E401,E402
import search_tile as night
from controls import make_derangements
from map_files import read_npz
from near_des import NearDES
from search_des import _check_not_e2


def read_planes(src, indices, dest):
    """Read selected uncompressed nights directly into the final writable cube."""
    if not isinstance(src, np.memmap) or not src.flags.c_contiguous or src.dtype != dest.dtype:
        for j, i in enumerate(indices):
            dest[j] = src[i]
        return
    with open(src.filename, "rb", buffering=0) as stream:
        for plane, i in zip(dest, indices, strict=True):
            stream.seek(src.offset + int(i)*src.strides[0])
            view = memoryview(plane).cast("B")
            while view:
                got = stream.readinto(view)
                if not got:
                    raise OSError(f"truncated nightly map {src.filename}")
                view = view[got:]


def combine(anchor, extra):
    ref = night.t5.DES.ref
    if any(float(z["pix"]) != .5 or float(z["ref"]) != ref for z in (anchor, extra)):
        raise ValueError("expected 0.5 arcsec maps at the DES reference epoch")
    if len(anchor["mjd"]) != 8 or len(extra["mjd"]) < 8:
        raise ValueError("need eight anchor and at least eight additional nights")
    shape = anchor["psi"].shape[1:]
    for z in (anchor, extra):
        if any(z[name].shape != (len(z["mjd"]), *shape) for name in ("psi", "phi")):
            raise ValueError("nightly map dimensions disagree")
    ix = np.sort(np.argsort(abs(extra["mjd"] - ref))[:8])
    mjd = np.r_[anchor["mjd"], extra["mjd"][ix]]
    seasons = night.t5.DES.season_ids(mjd)
    if not np.all(seasons == 2) or len(np.unique(np.floor(mjd-.625))) != 16:
        raise ValueError("expected sixteen distinct 2016 nights")

    def join(name):
        cube = np.empty((16, *anchor[name].shape[1:]), np.float32)
        read_planes(anchor[name], range(8), cube[:8])
        read_planes(extra[name], ix, cube[8:])
        return cube

    return night.SeasonLayer("2016", mjd, join("psi"), join("phi"), 0., 0., .5, seasons)


def load(row):
    _check_not_e2(row["field"])
    layer = combine(read_npz(row["anchor"], mmap=True), read_npz(row["extra"], mmap=True))
    if layer.psi.shape[1:] != (4408, 6524):
        raise ValueError("expected 1631 × 1102 arcsec half-size maps")
    cfg = night.CFG
    masked, _ = night.mask_static_residuals([layer], z_thr=cfg.static_z_thr, dilate_px=cfg.static_dilate_px,
                                             var_slack=cfg.static_var_slack, in_place=True)
    return masked


def search(row, full_controls):
    started = time.monotonic()
    masked = load(row)
    night.use(dict(row, seasons=1))
    start = time.monotonic()
    candidates, cutoff, info = night.fast_search(row, masked, night.t5.layer_perms(masked), NearDES(),
                                                  early_stop=not full_controls)
    passed = [c for c in candidates if cutoff is not None and c["score"] > cutoff]
    elapsed = time.monotonic()
    return dict(row, **info, cutoff=cutoff, search_seconds=elapsed-start, map_and_search_seconds=elapsed-started,
                best=max((c["score"] for c in candidates), default=0.), leads=night.merge(passed, masked[0].mjd))


def field_sample(row, index, count):
    """Fix the sample independently of the real peaks. Keep unrounded scores until calibration."""
    started = time.monotonic()
    masked = load(row)
    night.use(dict(row, seasons=1))
    info, mjd, candidates = sample_masked(row, masked, index, count)
    info["map_and_search_seconds"] = time.monotonic()-started
    return info, mjd, candidates


def run_orders(masked, orders, detector=None, packed=None, keep=None, cfg=night.CFG):
    """Search the maps once per order of nights (None: as observed). One search refines while the next one scans.

    packed: the maps from near_des.prepack, if they were prepared ahead. keep: a dict that receives the packed maps used."""
    cfg = replace(cfg, static_mask=False)
    with night.ControlBatch(masked, detector or NearDES()) as batch, ThreadPoolExecutor(2) as pool:
        if packed is not None:
            batch.anchor_cache["maps"] = packed
        found = list(pool.map(lambda order: night._run_v17(masked, cfg, order=None if order is None else [order], batch=batch),
                              orders))
        if keep is not None:
            keep.update(maps=batch.anchor_cache["maps"])
        return found


def sample_masked(row, masked, index, count, detector=None, packed=None, keep=None):
    """Run a field sample on the current tile's masked maps, including assembled strip windows."""
    start = time.monotonic()
    layer = masked[0]
    covered = night._covered_fraction(row, layer)
    if not 0 < covered <= 1:
        raise ValueError(f"invalid coverage for {row['tile']}")
    seed = night.t5.SHUFFLE_SEED + index
    orders = make_derangements(layer.mjd, count, seed=seed)
    candidates, *noise = run_orders(masked, [None, *orders], detector, packed, keep)
    controls = [[float(c["score"]) for c in run] for run in noise]
    end = time.monotonic()
    info = dict(row, covered=covered, controls_run=count, shuffle_seed=seed, controls=controls,
                search_seconds=end-start,
                best=max((c["score"] for c in candidates), default=0.))
    return info, layer.mjd, candidates


def noise_level(controls):
    """Typical upper tail, insensitive to a single high peak in a shuffle."""
    rank = 10 * len(controls)
    scores = sorted((s for run in controls for s in run), reverse=True)
    return scores[rank-1] if len(scores) >= rank else 5.5


def tail_cutoff(scores, area, rate, start=6.):
    """Score that noise passes `rate` times per square degree, from an exponential fit in score²/2 above `start`.

    One shuffle per tile leaves only ~13 peaks above the cutoff, so counting them directly gave 2.6-8.4 false alarms
    per square degree for a target of 5. The fit uses every peak above `start` and gave 2.8-5.3 (95% of resampled fields).
    """
    tail = [s for s in scores if s > start]
    if len(tail) < 100 or len(tail) <= rate*area:
        raise ValueError(f"only {len(tail)} shuffle peaks above {start}: too few to fit the noise")
    scale = fsum((s*s - start*start)/2 for s in tail) / len(tail)
    return sqrt(start*start + 2*scale*log(len(tail)/area/rate))


def field_results(samples):
    """One field-wide false-alarm budget. Every tile contributes equal shuffle multiplicity."""
    area = fsum(info["covered"] * len(info["controls"]) for info, _, _ in samples) * night.BOX_AREA_DEG2
    scores = [s for info, _, _ in samples for run in info["controls"] for s in run]
    cutoff = tail_cutoff(scores, area, night.OP_FAR)
    above = sum(s > cutoff for s in scores)
    for info, mjd, candidates in samples:
        night.use(dict(info, seasons=1))
        passed = [c for c in candidates if c["score"] > cutoff]
        local = sum(s > cutoff for run in info["controls"] for s in run)
        yield dict(info, calibration="field", cutoff=cutoff, controls_above=local, field_controls_above=above,
                   field_control_area_deg2=area, leads=night.merge(passed, mjd))


def field_search(rows):
    if not rows or len({r["field"] for r in rows}) != 1:
        raise ValueError("field calibration needs one DES field")
    for key in ("tile", "anchor", "extra"):
        if len({r[key] for r in rows}) != len(rows):
            raise ValueError(f"duplicate {key} in field manifest")
    if len(rows) == 1:
        yield search(rows[0], False)
        return
    count = ceil((night.t5.SHUFFLES+1) / len(rows))
    samples = []
    ordered = sorted(rows, key=lambda r: r["tile"])
    for i, row in enumerate(ordered):
        samples.append(field_sample(row, i, count))
        print(f"calibrating {row['field']} {i+1}/{len(rows)}", flush=True)
    # Broad artifact tails can set the threshold for an entire field. Separate
    # those tiles using only noise scores, before looking at the real peaks.
    levels = [noise_level(info["controls"]) for info, _, _ in samples]
    limit = median(levels) + .5
    pooled = [sample for sample, level in zip(samples, levels, strict=True) if level <= limit]
    results = iter(field_results(pooled))
    for row, (pilot, _, _), level in zip(ordered, samples, levels, strict=True):
        if level <= limit:
            result = next(results)
        else:
            result = search(row, False)
            result.update(calibration="individual", pilot_controls_run=count,
                          pilot_shuffle_seed=pilot["shuffle_seed"])
            for key in ("search_seconds", "map_and_search_seconds"):
                result[key] += pilot[key]
        yield dict(result, noise_level=level, field_noise_limit=limit)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("manifest", type=Path)
    parser.add_argument("output", type=Path)
    modes = parser.add_mutually_exclusive_group()
    modes.add_argument("--full-controls", action="store_true")
    modes.add_argument("--field-controls", action="store_true", help="pool fixed shuffles across one DES field")
    args = parser.parse_args()
    rows = json.loads(args.manifest.read_text())
    for row in rows:
        _check_not_e2(row["field"])
    started = time.monotonic()
    results = field_search(rows) if args.field_controls else (search(row, args.full_controls) for row in rows)
    with args.output.open("x") as out:
        for result in results:
            print(json.dumps(result, allow_nan=False), file=out, flush=True)
            print(result["field"], result["tile"], result["controls_run"], "controls",
                  round(result["search_seconds"], 2), "s,", len(result["leads"]), "unverified leads", flush=True)
    print(len(rows), "tiles in", round(time.monotonic()-started, 2), "s")


if __name__ == "__main__":
    main()
