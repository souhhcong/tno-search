"""Two-stage 130–180 AU scan of one sixteen-night DES season."""
import ctypes as ct
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
from functools import partial
import threading
import weakref

import numpy as np
from scipy import ndimage


import detector
import linker
import linker_gpu
import strip_tiles


class Box(ct.Structure):
    _fields_ = [(k, ct.c_int) for k in "n H W x0 y0 w h".split()] + [("least", ct.c_float)]


def upload(array):
    lib = detector.library()
    lib.near_upload.argtypes = [ct.c_void_p, ct.c_long]
    lib.near_upload.restype = ct.c_void_p
    lib.near_release.argtypes = [ct.c_void_p]
    lib.near_release.restype = None
    handle = ct.c_void_p(lib.near_upload(np.ascontiguousarray(array).ctypes.data_as(ct.c_void_p), array.nbytes))
    if not handle:
        raise MemoryError("could not upload near DES scan buffer")
    weakref.finalize(handle, lib.near_release, handle.value)
    return handle


def neighbours(coords, reps, radius):
    """Use padded bins so each query can visit its 27 neighbours without edge branches."""
    if coords.ndim != 2 or coords.shape[1] != 5 or radius <= 0 or not np.isfinite(coords).all():
        raise ValueError("expected finite five-dimensional track coordinates")
    cells = np.floor(coords[:, :3] / radius).astype(np.int64)
    cells -= cells.min(0) - 1
    dims = tuple(cells.max(0) + 2)
    if np.prod(dims) > 10_000_000:
        raise ValueError("unexpected shape range for near DES bank")
    ids = np.ravel_multi_index(cells.T, dims)
    starts = np.r_[0, np.cumsum(np.bincount(ids, minlength=np.prod(dims)))].astype(np.int32)
    order = np.argsort(ids, kind="stable").astype(np.int32)
    points = np.ascontiguousarray(coords[order], np.float64)
    centres = np.ascontiguousarray(coords[reps], np.float64)
    selected = ids[reps].astype(np.int32)
    bounds = np.zeros(len(reps)+1, np.int64)
    query = detector.library().near_groups
    query.restype = None
    query.argtypes = [ct.c_int] + [ct.c_void_p]*5 + [ct.c_int, ct.c_int, ct.c_double, ct.c_void_p, ct.c_void_p]
    args = (len(reps), points.ctypes.data, order.ctypes.data, centres.ctypes.data, selected.ctypes.data,
            starts.ctypes.data, dims[2], dims[1]*dims[2], radius, bounds.ctypes.data)
    query(*args, None)
    np.cumsum(bounds, out=bounds)
    if bounds[-1] > np.iinfo(np.int32).max:
        raise OverflowError("too many track memberships")
    members = np.empty(bounds[-1], np.int32)
    query(*args, members.ctypes.data)
    return bounds, members


def group_tracks(models, nights, cell, radius):
    """Index full tracks by RMS displacement after removing the half-season translation."""
    paths = models[:, :, nights]
    shift = np.rint(paths.mean(2)).astype(np.int32)
    shape = paths - shift[:, :, None]
    flat = (shape - shape.mean(2, keepdims=True)).reshape(len(paths), -1) / np.sqrt(len(nights))
    centered = flat - flat.mean(0)
    _, _, axes = np.linalg.svd(centered[::max(1, len(flat)//20000)], full_matrices=False)
    coords = centered @ axes[:5].T
    if coords.shape[1] < 5:
        coords = np.pad(coords, ((0, 0), (0, 5-coords.shape[1])))
    index = np.floor(coords / cell)
    distance = np.square(coords - (index + .5) * cell).sum(1)
    order = np.lexsort((distance, *index.T[::-1]))
    reps = order[np.r_[True, np.any(np.diff(index[order], axis=0), axis=1)]]
    bounds, members = neighbours(coords, reps, radius)
    return np.rint(shape[reps]).astype(np.int32), shift, bounds, members


def chunks(x, y, ids, bounds):
    """Split long lists into fixed-size GPU jobs without crossing group boundaries."""
    start, end = bounds[ids], bounds[ids+1]
    counts = (end - start + 31) // 32
    peak = np.repeat(np.arange(len(ids)), counts)
    lo = start[peak] + 32 * (np.arange(len(peak)) - np.repeat(np.cumsum(counts)-counts, counts))
    return np.ascontiguousarray(np.column_stack((x[peak], y[peak], lo, np.minimum(lo+32, end[peak]))), np.int32)


class PackedMaps:
    """Every second pixel as capped half-precision (psi, phi) pairs on the GPU, filled where the tracks go."""

    def __init__(self, psi, phi, cap):
        n, h, w = psi.shape
        if h % 2 or w % 2 or psi.shape != phi.shape or n != 16:
            raise ValueError("invalid near map dimensions")
        self.shape, self.cap = (n, h//2, w//2), cap
        if isinstance(psi, strip_tiles.TileMaps):
            self.left, _, self.top, _ = psi.window
            self.parts = psi.native
        else:
            self.left = self.top = 0
            self.parts = strip_tiles.whole_maps(psi, phi)
        self.source = psi, phi  # keeps the memory behind the parts
        lib = detector.library()
        lib.near_zeros.argtypes, lib.near_zeros.restype = [ct.c_long], ct.c_void_p
        lib.near_contents.argtypes, lib.near_contents.restype = [ct.c_void_p], ct.c_void_p
        lib.near_release.argtypes, lib.near_release.restype = [ct.c_void_p], None
        lib.near_pack.argtypes = [ct.c_void_p] + [ct.c_int]*6 + [ct.c_void_p, ct.c_float, ct.c_void_p]
        lib.near_pack.restype = None
        self.handle = ct.c_void_p(lib.near_zeros(4*n*(h//2)*(w//2)))
        if not self.handle:
            raise MemoryError("could not allocate the packed maps")
        weakref.finalize(self, lib.near_release, self.handle.value)
        self.filled = [[] for _ in range(n)]

    def fill(self, rects):
        """Pack rects[night] = (x0, y0, x1, y1), unless an earlier rectangle of that night holds it."""
        _, h, w = self.shape
        rects = np.array(np.clip(rects, 0, [w, h, w, h]), np.int32, order="C")
        for night, rect in enumerate(rects):
            if any((rect[:2] >= old[:2]).all() and (rect[2:] <= old[2:]).all() for old in self.filled[night]):
                rect[:] = 0
            else:
                self.filled[night].append(rect.copy())
        if rects.any():
            lib = detector.library()
            lib.near_pack(self.parts, len(self.parts), self.left, self.top, *self.shape, rects.ctypes.data, self.cap,
                          lib.near_contents(self.handle))


def prepack(layer, like):
    """Packed maps of the next tile, filled ahead of its scan where the tracks of another tile (`like`) went.

    Tracks hardly change between tiles. The scan packs whatever a rectangle still misses."""
    packed = PackedMaps(layer.psi, layer.phi, linker.CAP)
    depth = max(map(len, like.filled))
    for i in range(depth):
        packed.fill([np.add(rects[i], (-8, -8, 8, 8)) if i < len(rects) else (0, 0, 0, 0) for rects in like.filled])
    return packed


def reach(paths, x0, y0, w, h, margin=0):
    """Per night, the rectangle that paths [track, axis, night] touch from every pixel of a box."""
    low, high = paths.min(0).T, paths.max(0).T
    return np.column_stack((low + (x0, y0) - margin, high + (x0+w, y0+h) + margin))


class HalfScan:
    """The coarse tracks of one half of the season, laid out for the GPU."""

    def __init__(self, paths, width, height):
        self.paths = paths
        self.low = paths.min((0, 2))
        self.width, self.height = width, height
        self.columns, self.rows = np.array((width, height)) + np.ptp(paths, axis=(0, 2)) + 8
        dx, dy = (paths - self.low[None, :, None]).astype(np.int64).transpose(1, 0, 2)
        shifts = (np.arange(paths.shape[2])*self.rows + dy)*self.columns + dx
        self.shifts, *_, self.group = linker_gpu._direct_groups(np.ascontiguousarray(shifts, np.uint32),
                                                              np.zeros(len(paths), np.float32))

    def __call__(self, maps, shape, nights, left, bottom, cap, floor):
        """Best score and coarse track of every pixel, on the given nights of the packed maps."""
        run = detector.library().near_scan
        run.argtypes = [ct.c_void_p]*2 + [ct.c_int32]*7 + [ct.c_float, ct.c_void_p] + [ct.c_uint32]*3 + [
            ct.c_uint64, ct.c_float] + [ct.c_void_p]*2
        run.restype = ct.c_int
        nights = np.ascontiguousarray(nights, np.uint32)
        scores = np.empty((self.height, self.width), np.float32)
        ids = np.empty(scores.shape, np.int32)
        code = run(maps, nights.ctypes.data, len(nights), shape[1], shape[2], int(self.rows), int(self.columns),
                   int(left+self.low[0]), int(bottom+self.low[1]), cap, self.shifts.ctypes.data, len(self.shifts),
                   self.width, self.height, self.group, floor, scores.ctypes.data, ids.ctypes.data)
        if code:
            raise RuntimeError(f"Metal half-season scan failed ({code})")
        return scores, ids


def scan(psi, phi, offsets, x0, y0, w, h, *, step, cap, floor, anchor_cache, perm, map_token, bank, halves, settings):
    cache = anchor_cache
    if not 0 < floor <= 5 or step != 2:
        raise ValueError("unexpected near scan grid or score floor")
    if "maps" not in cache:
        cache["maps"] = PackedMaps(psi, phi, cap)
    packed = cache["maps"]
    shape, maps = packed.shape, packed.handle
    order = np.arange(16, dtype=np.int32) if perm is None else np.ascontiguousarray(perm, np.int32)
    key = np.zeros((h, w), np.uint64)
    box = Box(*shape, x0, y0, w, h, floor)
    lib = detector.library()
    lib.complete_tracks.argtypes = [ct.c_void_p]*3 + [ct.c_long] + [ct.c_void_p]*4 + [Box]
    if id(offsets) not in cache:
        if offsets.min() < -32768 or offsets.max() > 32767:
            raise OverflowError("track outside short offset range")
        cache[id(offsets)] = offsets, upload(offsets.astype(np.int16))
    scans = []
    # Completion looks one pixel around each track.
    rects = reach(offsets, x0, y0, w, h, margin=1)
    names = [(id(offsets), int(half[0])) for half in halves]
    if any(name not in cache for name in names):
        with ThreadPoolExecutor(len(halves)) as pool:
            groups = pool.map(lambda half: group_tracks(bank[2], half, settings.cell, settings.radius), halves)
        for name, (coarse, shift, bounds, members) in zip(names, groups):
            pad = np.ptp(shift, axis=0)
            cache[name] = (HalfScan(coarse, int(w+pad[0]), int(h+pad[1])), shift.min(0), bounds, upload(members),
                           upload(shift))
    for half, name in zip(halves, names):
        half_scan, origin, *groups = cache[name]
        left, bottom = origin + (x0, y0)
        # The coarse scan tries every shape at every shift, further out than the tracks themselves.
        wide = reach(half_scan.paths, left, bottom, half_scan.width, half_scan.height)
        rects[half] = np.column_stack((np.minimum(rects[half, :2], wide[:, :2]), np.maximum(rects[half, 2:], wide[:, 2:])))
        scans.append((half, half_scan, left, bottom, *groups))
    by_map = np.empty_like(rects)
    by_map[order] = rects
    packed.fill(by_map)
    for half, half_scan, left, bottom, bounds, members, shift in scans:
        scores, ids = half_scan(maps, shape, order[half], left, bottom, cap, settings.half_score)
        y, x = np.nonzero((scores >= settings.half_score) & (scores == ndimage.maximum_filter(scores, 3)))
        jobs = chunks(x+left, y+bottom, ids[y, x], bounds)
        result = lib.complete_tracks(maps, order.ctypes.data, jobs.ctypes.data, len(jobs), members, shift,
                                     cache[id(offsets)][1], key.ctypes.data, box)
        if result:
            raise RuntimeError(f"Metal track completion failed ({result})")
    scores = (key >> 32).astype(np.uint32).view(np.float32)
    scores[key == 0] = -np.inf
    return scores, np.where(key, 0x7fffffff - (key & 0xffffffff), 0).astype(np.int32)


GPU = threading.Lock()  # one scan at a time, while other threads refine


@dataclass(frozen=True)
class NearDES:
    """Search settings, in arcsec and sigma. Wider spacing or higher scores are faster and lose faint objects."""

    spacing: float = 3.      # between tracks of the full bank, at the end of the season
    cell: float = 2.7        # between coarse tracks, RMS over half a season
    radius: float = 3.0      # full tracks completed around each coarse peak, RMS over half a season
    half_score: float = 4.5  # of a coarse peak, before its tracks are completed on all nights
    halves: tuple = (0, 1)   # which halves of the season start tracks
    peaks: int = 1000        # refined per search
    least: float = 5.        # of a scan peak, to be refined

    single_layer_only = True
    distance_range = (130., 180.)
    shuffles_first = True
    library = staticmethod(detector.library)
    link = None

    def anchor(self, layer, threshold, limit, anti, ref, ra, dec, box_e, box_n, d_min, d_max, **kwargs):
        if (d_min, d_max, layer.pix, len(layer.mjd)) != (130., 180., .5, 16):
            raise ValueError("expected sixteen half-arcsecond nights at 130–180 AU")
        with GPU:
            bank = detector.tracks(tuple(layer.mjd), ref, 1., self.spacing, anti, round(ra, 6), round(dec, 6), ref, d_min, d_max)
        run = partial(scan, bank=bank, settings=self,
                      halves=[np.split(np.argsort(layer.mjd), 2)[i] for i in self.halves])
        with GPU:
            return linker._extract_anchor_and_map(
                layer, threshold, 0, anti, ref, ra, dec, box_e, box_n, d_min, d_max,
                **(kwargs | dict(tol=self.spacing, tracks=lambda *args: bank, scan=run)))

    def single_season(self, layer, info, *args):
        return linker._extract_1season_candidates(*detector.stored_order(layer, info), *args, min_score_1s=self.least, standalone_limit=self.peaks)
