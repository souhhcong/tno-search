"""Collect local, detector-selected injection and time-shuffle examples for near DES."""
import argparse
from dataclasses import dataclass, replace
import gc
import json
from pathlib import Path
import sys
import tempfile

import numpy as np
from scipy.optimize import linear_sum_assignment

sys.path.insert(0, str(next(p for p in Path(__file__).resolve().parents if p.name == "scripts")))
import codepaths
codepaths.add()
from common.orbits import draw_population
from controls import make_derangements
import des_strips
import detector
import field_strips
import image_cache
from near_des import NearDES
import search_tile as night
from season_layers import _en_to_xy
import sky_grid
import strip_tiles

FIELDS = ("c1", "c3", "c2", "e1")
SHUFFLES = 3
COUNT = 128


@dataclass(frozen=True)
class Sample:
    folder: str
    rows: tuple[str, ...]
    tiles: int
    seed: int


def centre_sample(field):
    return Sample(field, ("+00",), 13, 80422000 + FIELDS.index(field)*1000)


PEAK_TEST = Sample("e1_peak_test", ("+02", "+03"), 22, 80622000)
DUAL_TEST = Sample("e1_dual_test", ("-02", "-03"), 22, 80822000)


def population(row, centre, exposures, seed):
    local = row["ra"], row["dec"]
    fakes = draw_population(
        n=COUNT, field_ra=local[0], field_dec=local[1], mjd_ref=night.t5.DES.ref,
        exp_keys=list(exposures), mjds=np.array([im["mjd_obs"] for im in exposures.values()]),
        bands=[im["ifilter"][0] for im in exposures.values()], seed=seed,
        mag_range=(24.3, 25.6), dist_range=(130., 180.), color_mode="kbo", orbit_mode="gravity",
    )["fakes"]
    xy = np.array([[f[k] - f["dist_au"]/173.1446*f[v] for k, v in (("e0", "ve"), ("n0", "vn"))]
                   for f in fakes])
    return fakes, sky_grid.transport(local, centre)(xy)


def matched(candidates, truth):
    """Maximum number of unique recoveries, breaking ties by total angular separation."""
    xy = np.array([[c["e0"], c["n0"]] for c in candidates]).reshape(-1, 2)
    distances = np.linalg.norm(xy[:, None] - truth, axis=2)
    rows, cols = linear_sum_assignment(np.where(distances < 2., distances, 2*len(truth)+1))
    return [(candidates[i], j) for i, j in zip(rows, cols) if distances[i, j] < 2.]


def stamps(layer, xy, order):
    """Sample a 49×49 square per night, reading each 50×50 neighbourhood once."""
    x, y = _en_to_xy(layer, *xy.T)
    h, w = layer.psi.shape[1:]
    dy, dx = np.mgrid[-24:26, -24:26]
    x, y = x[:, None, None], y[:, None, None]
    cols, rows = np.floor(x).astype(int)+dx, np.floor(y).astype(int)-dy
    u, v = x-np.floor(x), y-np.floor(y)
    # North is up. The extra row is needed above the square.
    key = np.asarray(order)[:, None, None], (rows+1).clip(0, h-1), cols.clip(0, w-1)
    inside = (cols >= 0) & (cols < w) & (rows+1 >= 0) & (rows+1 < h)
    def sample(cube):
        block = np.where(inside, cube[key], 0.)
        horizontal = block[:, :, :-1]*(1-u) + block[:, :, 1:]*u
        return (horizontal[:, :-1]*v + horizontal[:, 1:]*(1-v)).astype(np.float32)
    return sample(layer.psi), sample(layer.phi)


def collect(layer, row, cfg, seed, truth, fakes, dest):
    night.use(row)
    detector.tracks.cache_clear()
    orders = [None, *make_derangements(layer.mjd, SHUFFLES, seed=seed+100000)]
    examples, labels, scores, groups = [], [], [], []
    with night.ControlBatch([layer], NearDES()) as batch:
        for group, order in enumerate(orders):
            perm = None if order is None else [np.asarray(order)]
            found = night._run_v17([layer], replace(cfg, static_mask=False), order=perm, batch=batch)
            chosen = matched(found, truth) if group == 0 else [(c, -1) for c in found]
            indices = np.arange(16) if order is None else order
            for c, label in chosen:
                examples.append(stamps(layer, night.track(c, layer.mjd), indices))
                labels.append(label)
                scores.append(c["score"])
                groups.append(group)
    covered = night._covered_fraction(row, layer)
    tmp = dest.with_suffix(".part")
    with tmp.open("wb") as stream:
        np.savez(stream, stamps=np.asarray(examples, np.float32), index=labels, score=scores, group=groups,
                 area=covered*night.BOX_AREA_DEG2, mag=[f["mag_r"] for f in fakes], seed=seed)
    tmp.replace(dest)
    print(row["field"], row["tile"], np.bincount(groups, minlength=SHUFFLES+1), flush=True)


def generate(doc, out, plans, sample):
    field, rows = doc["field"], doc["rows"]
    centre, pad = sky_grid.layout([(r["ra"], r["dec"]) for r in rows])
    layers = [field_strips.Layer(name, rows, centre, pad, plan, size=(6524, 4408), stored="float16")
              for name, plan in zip(("2016", "extra"), plans, strict=True)]
    subset = sorted((r for r in rows if r["tile"].endswith(sample.rows)), key=lambda r: r["tile"])
    if len({r["tile"] for r in subset}) != sample.tiles or len(strip_tiles.planned_nights(layers)) != 16:
        raise ValueError(f"expected {sample.tiles} distinct tiles and 16 nights")
    seed = sample.seed
    exposures = {key: im for plan in plans for key, (im, _, _) in plan.items()}
    draws = {r["tile"]: population(r, centre, exposures, seed+i) for i, r in enumerate(subset)}
    truth = dict(meta=dict(seed=seed), fakes=[f for fakes, _ in draws.values() for f in fakes])
    cfg = replace(night.CFG, flux_spread=.4 if field == "c3" else .25)
    with tempfile.TemporaryDirectory(dir=out) as folder, des_strips.engine() as (_, one), des_strips.engine() as (_, two):
        workers = {"2016": one, "extra": two}

        def build(layer, core):
            halo = field_strips.HALO
            rect = layer.rect((max(0, core[0]-halo), min(layer.dims[1], core[1]+halo)))
            return des_strips.build(layer, (core[0], core, rect), workers[layer.name], Path(folder),
                                    truth, seed, [], reserve_bytes=16_000_000_000)

        with strip_tiles.StripFeed(strip_tiles.StripMasks(layers, cfg), build, ahead=1) as feed:
            for i, row in sorted(enumerate(subset), key=lambda item: layers[0].windows[item[1]["tile"]][0][3]):
                tile = row["tile"]
                dest = out / (tile+".npz")
                if dest.exists():
                    continue
                layer = feed.tile(tile, night.t5.DES.season_ids)
                fakes, positions = draws[tile]
                with sky_grid.parallax((row["ra"], row["dec"]), centre):
                    collect(layer, row, cfg, seed+i, positions, fakes, dest)
                del layer
                gc.collect()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    parser.add_argument("field", choices=FIELDS)
    trial = parser.add_mutually_exclusive_group()
    trial.add_argument("--peak-test", dest="sample", action="store_const", const=PEAK_TEST,
                       help="E1 rows for the peak normalization trial")
    trial.add_argument("--dual-test", dest="sample", action="store_const", const=DUAL_TEST,
                       help="E1 rows for the dual-input trial")
    args = parser.parse_args()
    if args.sample and args.field != "e1":
        parser.error("the test rows require e1")
    sample = args.sample or centre_sample(args.field)
    source = (args.root / (args.field+".json")).read_bytes()
    doc = json.loads(source)
    if doc["field"] != args.field or any(r["field"] != args.field for r in doc["rows"]):
        raise ValueError("field mismatch")
    out = args.root / sample.folder
    out.mkdir(exist_ok=True)
    manifest = out / "manifest.json"
    if manifest.exists() and source != manifest.read_bytes():
        raise ValueError("inputs changed, use a new output folder")
    manifest.write_bytes(source)
    plans = [{key: (im, mk, {chip: Path(path) for chip, path in chips.items()})
              for key, (im, mk, chips) in plan.items()} for plan in doc["plans"]]
    folders = {str(p.resolve().parent.relative_to(Path.cwd()))
               for plan in plans for _, _, chips in plan.values() for p in chips.values()}
    cache = image_cache.Cache(root=Path.cwd())
    with cache.lock():
        pin = cache.add_pin(sorted(folders))
    try:
        generate(doc, out, plans, sample)
    finally:
        pin.unlink(missing_ok=True)


if __name__ == "__main__":
    main()
