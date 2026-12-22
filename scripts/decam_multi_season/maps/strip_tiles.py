"""Read tiles straight from the strips of a field, masked once per strip instead of once per tile.

The sixteen-night search moves its tracks across maps twenty times the area of the tile box, so neighbouring tiles
share most of their pixels. StripMasks masks every strip once, with rows of its neighbours around it. tile() then
gives a SeasonLayer whose maps stay in the strip files: the scan packs the part it needs and the refinement
looks up single pixels. Both give the values that masking a copy of the whole field would give.
"""
from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor
import ctypes as ct
import shutil
import threading
import time

import numpy as np

import detector
import field_strips as strips
import star_mask
from map_files import read_npz
from season_layers import SeasonLayer
from sky_grid import PIX

BLOCK = strips.BLOCK


class Part(ct.Structure):
    """NearPart in detector.m: some rows of the maps, in blocks of columns, with their masks."""

    _fields_ = [(k, ct.c_int) for k in "top rows left block mask_columns half".split()] + [
        ("zeroed", ct.c_void_p), ("scale", ct.c_void_p), ("psi", ct.c_void_p*16), ("phi", ct.c_void_p*16)]


def planned_nights(layers):
    """(layer index, night id) of every night in the field, in the order the tiles use them."""
    return [(j, night) for j, layer in enumerate(layers)
            for night in sorted({int(strips.night_ids(im["mjd_obs"])) for im, _, _ in layer.plan.values()})]


def planned_time(layer, night):
    return float(np.mean([im["mjd_obs"] for im, _, _ in layer.plan.values() if strips.night_ids(im["mjd_obs"]) == night]))


class Strip:
    """One layer of one strip: its stored maps, and which night of the field each stored night is."""

    def __init__(self, layer_index, built, nights):
        self.core, self.rect = built["core"], built["rect"]
        self.slots = np.array([nights.index((layer_index, int(n))) for n in strips.night_ids(built["mjd"])], np.int32)
        self.cubes = {}
        if built["path"] is not None:
            maps = read_npz(built["path"], mmap=True)
            self.cubes = {name: maps[name] for name in ("psi", "phi")}

    def copy(self, name, dest, rows, columns, nights=None):
        """Fill dest[slot, row, column] from field rows and columns, leaving what the strip does not hold."""
        y0, y1 = max(rows.start, self.core[0]), min(rows.stop, self.core[1])
        x0, x1 = max(columns.start, self.rect[0]), min(columns.stop, self.rect[1])
        if y0 >= y1 or x0 >= x1 or not self.cubes:
            return
        cube = self.cubes[name]
        left = self.rect[0]
        for block in range((x0-left)//BLOCK, (x1-1-left)//BLOCK + 1):
            a, b = max(x0, left+block*BLOCK), min(x1, left+(block+1)*BLOCK)
            for k in range(len(self.slots)) if nights is None else nights:
                slot = self.slots[k]
                dest[slot, y0-rows.start:y1-rows.start, a-columns.start:b-columns.start] = \
                    cube[k, block, y0-self.core[0]:y1-self.core[0], a-left-block*BLOCK:b-left-block*BLOCK]


class StripMasks:
    def __init__(self, layers, cfg):
        self.layers, self.nights = layers, planned_nights(layers)
        if len(self.nights) > 16:
            raise ValueError("at most sixteen nights")
        self.settings = dict(z_thr=cfg.static_z_thr, dilate_px=cfg.static_dilate_px, var_slack=cfg.static_var_slack)
        self.reach = star_mask.mask_reach(cfg)
        self.done = {}  # core -> (strips of each layer, zeroed, scale)

    def first_row(self, tile):
        """Strips that end before this row are no longer needed for the tile, or for masking the strips under it."""
        return max(self.layers[0].rows()[0], self.layers[0].windows[tile][0][2]-self.reach)

    def covers(self, tile):
        """Whether every strip under the tile is masked. Until then, build the next strip and update."""
        _, _, y0, y1 = self.layers[0].windows[tile][0]
        under = [core for core in self.done if core[0] < y1 and core[1] > y0]  # done is replaced, never changed
        return bool(under) and min(under)[0] <= y0 and max(under)[1] >= y1

    def update(self, active, last):
        """Mask every strip whose neighbours are built. last: the final row of the field."""
        opened = [[Strip(j, built, self.nights) for built in live] for j, live in enumerate(active)]
        cores = [strip.core for strip in opened[0]]
        if any([s.core for s in live] != cores for live in opened) or any(
                len({live[i].rect for live in opened}) != 1 for i in range(len(cores))):
            raise ValueError("the layers need the same strips")
        done = {core: self.done[core] for core in cores if core in self.done}
        for i, core in enumerate(cores):
            if core not in done and (core[1] >= last or i+1 < len(cores)):
                done[core] = [live[i] for live in opened], *self.mask(core, opened)
        self.done = done

    def mask(self, core, opened):
        x0, x1 = next(s.rect for s in opened[0] if s.core == core)[:2]
        rows, columns = slice(core[0]-self.reach, core[1]+self.reach), slice(x0, x1)
        psi = np.zeros((len(self.nights), rows.stop-rows.start, x1-x0), np.float32)
        phi = np.zeros_like(psi)
        with ThreadPoolExecutor(8) as pool:
            jobs = [pool.submit(strip.copy, name, dest, rows, columns, [k])
                    for live in opened for strip in live for name, dest in (("psi", psi), ("phi", phi))
                    for k in range(len(strip.slots))]
            for job in jobs:
                job.result()
        times = np.arange(len(self.nights), dtype=float)
        masks = star_mask.static_masks(SeasonLayer("strip", times, psi, phi, 0., 0., PIX, times.astype(int)), **self.settings)
        return tuple(np.ascontiguousarray(m[self.reach:-self.reach]) for m in masks)

    def tile(self, tile, active, season_ids):
        """The tile as one layer of all its nights, with maps that read from the strips."""
        times = []
        for j, (layer, live) in enumerate(zip(self.layers, active, strict=True)):
            _, index, mjd, _ = strips.join(tile, layer, live)
            # A night of few exposures can miss a tile at the field edge. Its maps are empty there.
            seen = dict(zip(map(int, index), mjd, strict=True))
            times.append([seen.get(night, planned_time(layer, night)) for k, night in self.nights if k == j])
        (x0, x1, y0, y1), origin = self.layers[0].windows[tile]
        if not self.covers(tile):
            raise ValueError(f"unmasked strips under {tile}")
        done = self.done
        parts = [done[core] for core in sorted(done) if core[0] < y1 and core[1] > y0]
        mjd = np.concatenate(times)
        psi, phi = (TileMaps(name, parts, (x0, x1, y0, y1), len(mjd)) for name in ("psi", "phi"))
        return SeasonLayer("2016", mjd, psi, phi, *origin, PIX, season_ids(mjd))


class StripFeed:
    """Build and mask strips on a thread while the tiles before them are searched.

    build(layer, core) makes one strip, and the layers of a strip are built at the same time. Tiles must be asked for
    in order of their last row. At most `ahead` strips beyond the current tile wait on disk. Masking a
    tile already takes one of them, so nothing is built during a search unless there are two.
    """

    def __init__(self, masks, build, size=800, ahead=2):
        self.masks, self.build, self.size, self.ahead = masks, build, size, ahead
        self.active = [[] for _ in masks.layers]
        self.seconds = dict(build=0., mask=0., wait=0.)
        self.change = threading.Condition()
        self.keep = self.need = None
        self.error, self.closed = None, False
        self.thread = threading.Thread(target=self._run, daemon=True)

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        with self.change:
            self.closed = True
            self.change.notify_all()
        if self.thread.is_alive():
            self.thread.join()

    def tile(self, name, season_ids):
        """The maps of the next tile, once its strips are ready."""
        started = time.perf_counter()
        with self.change:
            self.keep, self.need = self.masks.first_row(name), self.masks.layers[0].windows[name][0][3]
            if not self.thread.ident:
                self.thread.start()
            self.change.notify_all()
            self.change.wait_for(lambda: self.error or self.masks.covers(name))
            if self.error:
                raise RuntimeError("could not build the strips") from self.error
            active = self.active
        self.seconds["wait"] += time.perf_counter()-started
        return self.masks.tile(name, active, season_ids)

    def _run(self):
        try:
            with ThreadPoolExecutor(len(self.active)) as pool:
                self._strips(pool)
        except BaseException as error:
            with self.change:
                self.error = error
                self.change.notify_all()

    def _strips(self, pool):
        first, last = map(int, self.masks.layers[0].rows())
        start = first + (self.keep-first)//self.size*self.size
        while start < last:
            with self.change:
                self.change.wait_for(lambda: self.closed or start < self.need + self.ahead*self.size)
                if self.closed:
                    return
                keep = self.keep
            core = start, min(last, start+self.size)
            tic = time.perf_counter()
            built = list(pool.map(lambda layer: self.build(layer, core), self.masks.layers))
            toc = time.perf_counter()
            old = [part for live in self.active for part in live if part["core"][1] <= keep]
            active = [[part for part in live if part["core"][1] > keep] + [new] for live, new in zip(self.active, built)]
            self.masks.update(active, last)
            self.seconds["build"] += toc-tic
            self.seconds["mask"] += time.perf_counter()-toc
            with self.change:
                self.active = active
                self.change.notify_all()
            for part in old:
                shutil.rmtree(part["work"])
            start = core[1]


class TileMaps:
    """maps[night, row, column] of one tile, for index arrays or a block of all nights, without loading the tile."""

    dtype = np.dtype(np.float32)

    def __init__(self, name, parts, window, nights):
        self.name, self.parts, self.window = name, parts, window
        x0, x1, y0, y1 = window
        self.shape = nights, y1-y0, x1-x0
        self.native = native_parts(parts)

    def __array__(self, *args, **kwargs):
        raise TypeError("a tile of strips would be copied; index it, or use maps[:, rows, columns]")

    def __getitem__(self, key):
        nights, rows, columns = key
        if isinstance(rows, slice):
            if nights != slice(None):
                raise IndexError("a block holds all nights")
            return self.block(slice(*rows.indices(self.shape[1])), slice(*columns.indices(self.shape[2])))
        return self.points(*np.broadcast_arrays(nights, rows, columns))

    def block(self, rows, columns):
        x0, _, y0, _ = self.window
        rows, columns = slice(rows.start+y0, rows.stop+y0), slice(columns.start+x0, columns.stop+x0)
        out = np.zeros((self.shape[0], rows.stop-rows.start, columns.stop-columns.start), np.float32)
        weights = out if self.name == "phi" else np.zeros_like(out)
        for layers, zeroed, scale in self.parts:
            for strip in layers:
                strip.copy(self.name, out, rows, columns)
                if weights is not out:
                    strip.copy("phi", weights, rows, columns)
            (a, b), left = layers[0].core, layers[0].rect[0]
            a, b = max(a, rows.start), min(b, rows.stop)
            if a >= b:
                continue
            here = slice(a-layers[0].core[0], b-layers[0].core[0]), slice(columns.start-left, columns.stop-left)
            part = slice(None), slice(a-rows.start, b-rows.start)
            bits = zeroed[here][None] >> np.arange(self.shape[0])[:, None, None] & 1
            out[part] = masked(out[part], weights[part], bits, scale[here][None])
        return out

    def points(self, nights, rows, columns):
        x0, _, y0, _ = self.window
        k, y, x = (np.ascontiguousarray(i, np.int32).ravel() for i in (nights, rows, columns))
        if k.size and (min(k.min(), y.min(), x.min()) < 0 or any(i.max() >= n for i, n in zip((k, y, x), self.shape))):
            raise IndexError("outside the tile")
        y, x = y+np.int32(y0), x+np.int32(x0)
        out = np.empty(k.size, np.float32)
        run = detector.library().near_points
        run.restype = ct.c_long
        run.argtypes = [ct.c_void_p, ct.c_int, ct.c_int, ct.c_long] + [ct.c_void_p]*4
        if run(self.native, len(self.native), self.name == "phi", k.size, k.ctypes.data, y.ctypes.data, x.ctypes.data,
               out.ctypes.data):
            raise IndexError("outside the strips")
        return out.reshape(rows.shape)


def native_parts(parts):
    """The strips of a tile as the native code reads them. They must outlive the result."""
    out = (Part*len(parts))()
    for part, (layers, zeroed, scale) in zip(out, parts):
        (top, bottom), left = layers[0].core, layers[0].rect[0]
        part.top, part.rows, part.left, part.block = top, bottom-top, left, BLOCK
        part.mask_columns, part.zeroed, part.scale = zeroed.shape[1], zeroed.ctypes.data, scale.ctypes.data
        kinds = {cube.dtype for strip in layers for cube in strip.cubes.values()}
        if len(kinds) > 1 or not kinds <= {np.dtype(np.float32), np.dtype(np.float16)}:
            raise ValueError("expected float or half-precision strips")
        part.half = np.dtype(np.float16) in kinds
        for strip in layers:
            for name, cube in strip.cubes.items():
                for k, slot in enumerate(strip.slots):
                    getattr(part, name)[slot] = cube.ctypes.data + k*cube.strides[0]
    return out


def whole_maps(psi, phi):
    """Maps in memory, already masked, as a single part."""
    if any(m.dtype != np.float32 or not m.flags.c_contiguous for m in (psi, phi)):
        raise ValueError("expected contiguous float32 maps")
    _, height, width = psi.shape
    part = Part(0, height, 0, width, width, 0)
    for name, maps in (("psi", psi), ("phi", phi)):
        for k in range(len(maps)):
            getattr(part, name)[k] = maps.ctypes.data + k*maps.strides[0]
    return (Part*1)(part)


def masked(value, weight, zeroed, scale):
    """As masked_pixel in detector.m, for a block of all nights."""
    value = np.where((zeroed > 0) & (weight != 0) | (scale == 0), np.float32(0), value)
    return np.where((scale > 0) & (scale < 1), value*scale, value)
