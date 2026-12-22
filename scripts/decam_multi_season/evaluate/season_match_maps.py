"""Search one season of a DES field at 130-180 AU and keep what matching it with another season needs.

    season_match_maps.py OUTPUT_FOLDER 2016|2017 clean|fake [--field e1|c1] [--peaks-only] [TILE...]
    season_match_maps.py OUTPUT_FOLDER 2016|2017 noise [--field e1|c1] --shuffles N --seed N [TILE...]

Writes peaks_KIND_YEAR/TILE.json (peaks as observed, and for clean runs those of one shuffle, with their paths over the
field) and maps_KIND_YEAR/ (the masked nightly maps of the whole field, see FieldMaps). Both seasons get the same fakes.
noise writes only noise_YEAR/TILE.json: the scores of N shuffles, to measure the false alarms of one season alone.
"""
import argparse
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
import gc
import json
from pathlib import Path
import sys
import tempfile
import time

import numpy as np

sys.path.insert(0, str(next(p for p in Path(__file__).resolve().parents if p.name == "scripts")))
import codepaths; codepaths.add()  # noqa: E401,E402
from common import orbits as O
from controls import make_derangements
import des_strips
import detector
import field_strips
import search_near as near
import sky_grid
from season_match import FieldMaps, PIX
import strip_tiles

night = near.night
FAKES, FAKE_SEED, MAGNITUDES = 24, 20301300, (23., 26.)
REF = night.t5.DES.ref  # epoch of the fakes' starting points


class Season2017(night.t5.Field):
    """2017 as the anchor season. The epoch is the middle of its sixteen nights."""

    home = Path("data/decam_multi_season/season_match/tiles").absolute()  # without done.json: coverage comes from the maps
    others = ()

    def __init__(self, lo, hi):
        self.lo, self.hi = lo, hi


@dataclass(frozen=True)
class SkyField:
    """A field with sixteen nights in 2016 and in 2017."""

    tiles: str
    images: dict  # by year: (layer, image plan, folder) of each group of nights that shares a reference image
    season: Season2017
    live: float  # cutoff of the live 2016 search, for 5 false alarms per square degree
    sizes: dict  # by year: maps around a tile in pixels, wide enough for every orbit

    def setup(self, year):
        """Season, size of the maps around a tile in pixels, and rows of one strip."""
        return (night.t5.DES if year == 2016 else self.season, self.sizes[year], 800 if year == 2016 else 500)


NEAR, MATCH, C1 = "work/near-field", "work/season-match", "work/season-match/c1"
FIELDS = {
    "e1": SkyField(f"{NEAR}/tiles.json", {
        2016: [("2016", f"{NEAR}/anchor.json", "data/common/field_runs/e1/raw"), ("extra", f"{NEAR}/extra.json", f"{NEAR}/raw")],
        2017: [("2017", f"{MATCH}/plan_2017.json", f"{MATCH}/raw_fixed")]}, Season2017(58013.5, 58133.5), 6.768, {2016: (6524, 4408), 2017: (7560, 6120)}),
    "c1": SkyField(f"{C1}/tiles.json", {
        2016: [("2016", f"{C1}/plan_2016.json", f"{C1}/raw_2016"), ("extra", f"{C1}/plan_extra.json", f"{C1}/raw_2016")],
        2017: [("2017", f"{C1}/plan_2017.json", f"{C1}/raw_2017")]}, Season2017(58003.5, 58124.5), 6.73, {2016: (6524, 4624), 2017: (7936, 5800)}),
}
YEARS = 2016, 2017


def read(path):
    return json.loads(Path(path).read_text())


def exposures(field, year):
    """The image plans of one season and the folder of each."""
    return [(name, read(plan), Path(folder)) for name, plan, folder in FIELDS[field].images[year]]


def tiles(field):
    return read(FIELDS[field].tiles)


def draw_fakes(field, rows, names=None):
    """The same objects for both seasons, by tile, on every exposure of both. names: only these tiles."""
    plan = [p for year in YEARS for _, group, _ in exposures(field, year) for p in group]
    times = np.array([p[1]["mjd_obs"] for p in plan])
    return {row["tile"]: O.draw_population(
        n=FAKES, seed=FAKE_SEED+i, field_ra=row["ra"], field_dec=row["dec"], mjd_ref=REF, exp_keys=[p[0] for p in plan],
        mjds=times, bands=[p[1]["ifilter"][0] for p in plan], mag_range=MAGNITUDES, dist_range=(130., 180.),
        color_mode="kbo", orbit_mode="gravity")["fakes"] for i, row in enumerate(rows) if names is None or row["tile"] in names}


def path_on_field(peak, mjd, window, origin, dims):
    """Field offsets (east, north) of a peak on every night, in map pixels from the field centre. Needs sky.parallax."""
    e, n = (night.track(peak, mjd) - origin).T/PIX
    x0, x1, y0, y1 = window
    return np.column_stack(((dims[0]-1)/2 - x0 - (x1-x0-1)/2 + e, y0 + (y1-y0-1)/2 - (dims[1]-1)/2 + n))


@dataclass
class Tile:
    """One tile's masked nights, and its place in the grid of the field."""

    row: dict
    index: int
    layer: object
    centre: tuple
    window: tuple
    origin: np.ndarray
    dims: tuple
    pad: int

    def search(self, season, orders, **settings):
        """Peaks of each order of nights, with their paths over the field."""
        row, mjd = self.row, self.layer.mjd
        night.use(row, source=None if season is night.t5.DES else season)
        with sky_grid.parallax((row["ra"], row["dec"]), self.centre):
            detector.tracks.cache_clear()
            found = [[dict(score=c["score"], dist=c["dist_au"], path=path_on_field(c, mjd, self.window, self.origin, self.dims).round(2).tolist())
                      for c in run] for run in near.run_orders([self.layer], orders, **settings)]
            detector.tracks.cache_clear()
        return found

    def shuffled_order(self):
        return make_derangements(self.layer.mjd, 1, seed=night.t5.SHUFFLE_SEED+self.index)[0]


def built_tiles(field, year, kind, out, names):
    """Build the maps of one season strip by strip and yield each Tile. The layer is freed once the caller drops it."""
    rows = tiles(field)
    index = {r["tile"]: i for i, r in enumerate(rows)}
    centre, pad = sky_grid.layout([(r["ra"], r["dec"]) for r in rows])
    season, size, strip_rows = FIELDS[field].setup(year)
    fakes = draw_fakes(field, rows, names) if kind == "fake" else {}
    truth = dict(meta={"seed": FAKE_SEED}, fakes=[f for t in names for f in fakes[t]]) if fakes else None
    layers = [field_strips.Layer(name, rows, centre, pad, {k: (im, mk, {c: folder.resolve()/f"{k}_{c}_img.fits" for _, c in chips})
              for k, im, mk, chips in plan}, size=size, stored="float16", season=season) for name, plan, folder in exposures(field, year)]
    dims = layers[0].dims
    names = sorted(names, key=lambda t: layers[0].windows[t][0][3])
    logs = []
    with tempfile.TemporaryDirectory(dir=out) as tmp:
        engines = [des_strips.engine() for _ in layers]
        workers = {layer.name: engine.__enter__()[1] for layer, engine in zip(layers, engines)}

        def build(layer, core):
            rect = layer.rect((max(0, core[0]-field_strips.HALO), min(layer.dims[1], core[1]+field_strips.HALO)))
            return des_strips.build(layer, (core[0], core, rect), workers[layer.name], Path(tmp), truth, FAKE_SEED if truth else 0,
                                    logs, reserve_bytes=12_000_000_000)

        try:
            with strip_tiles.StripFeed(strip_tiles.StripMasks(layers, night.CFG), build, size=strip_rows) as feed:
                for name in names:
                    window, origin = layers[0].windows[name]
                    yield Tile(rows[index[name]], index[name], feed.tile(name, season.season_ids), centre, window, origin, dims, pad)
                    gc.collect()
        finally:
            for engine in engines:
                engine.__exit__(None, None, None)
    print({k: round(v, 1) for k, v in feed.seconds.items()}, flush=True)


def search(field, year, kind, out, names, peaks_only=False):
    started = tic = time.monotonic()
    season, *_ = FIELDS[field].setup(year)
    peaks, maps = out/f"peaks_{kind}_{year}", None
    peaks.mkdir(parents=True)
    with ThreadPoolExecutor(1) as saver:
        for tile in built_tiles(field, year, kind, out, names):
            layer, name = tile.layer, tile.row["tile"]
            if maps is None and not peaks_only:
                maps = FieldMaps.create(out/f"maps_{kind}_{year}", layer.mjd, 2*tile.pad+4*600)
            saved = saver.submit(maps.save, layer, tile.window, tile.dims) if maps else None
            order = tile.shuffled_order()
            found = tile.search(season, [None] if kind == "fake" else [None, order])
            result = dict(tile=name, mjd=layer.mjd.tolist(), covered=night._covered_fraction(tile.row, layer), peaks=found[0])
            if kind == "clean":
                result.update(shuffled=found[1], order=list(map(int, order)))
            if saved:
                saved.result()
            (peaks/f"{name}.json").write_text(json.dumps(result))
            print(year, kind, name, "seconds", round(time.monotonic()-tic, 1), "peaks", len(found[0]), flush=True)
            tic = time.monotonic()
            tile.layer = layer = None
    print("seconds", round(time.monotonic()-started, 1))


def noise(field, year, out, names, shuffles, seed):
    folder = out/f"noise_{year}"
    folder.mkdir(parents=True)
    tic = time.monotonic()
    for tile in built_tiles(field, year, "clean", out, names):
        orders = make_derangements(tile.layer.mjd, shuffles, seed=seed+tile.index)
        found = tile.search(FIELDS[field].setup(year)[0], orders)
        result = dict(seed=seed+tile.index, covered=night._covered_fraction(tile.row, tile.layer), scores=[[p["score"] for p in run] for run in found])
        (folder/f"{tile.row['tile']}.json").write_text(json.dumps(result))
        print(year, "noise", tile.row["tile"], "seconds", round(time.monotonic()-tic, 1), flush=True)
        tic = time.monotonic()
        tile.layer = None


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("output", type=Path)
    parser.add_argument("year", type=int, choices=YEARS)
    parser.add_argument("kind", choices=("clean", "fake", "noise"))
    parser.add_argument("--shuffles", type=int, default=20)
    parser.add_argument("--seed", type=int, default=1)
    parser.add_argument("--peaks-only", action="store_true", help="for maps that were saved before")
    parser.add_argument("--field", choices=FIELDS, default="e1")
    parser.add_argument("tiles", nargs="*")
    args = parser.parse_args()
    names = args.tiles or [r["tile"] for r in tiles(args.field)]
    if args.kind == "noise":
        noise(args.field, args.year, args.output, names, args.shuffles, args.seed)
    else:
        search(args.field, args.year, args.kind, args.output, names, args.peaks_only)


if __name__ == "__main__":
    main()
