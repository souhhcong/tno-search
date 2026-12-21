"""The live multi-season detector ("v27_three"): every setting in one object, handed to the search explicitly.

    from decam_multi_season.detector import THREE
    with ControlBatch(masked, THREE) as batch:
        search_v17(masked, cfg, batch=batch)

v17_search runs the search; a detector replaces three of its steps:
  - anchor(): one motion bank per distance band (motion_bank), scanned directly on the GPU, then the best of each
    band rescored on the original maps (rerank). One common list of starting points goes to the linker;
  - single_season(): the single-season branch, limited to the `peaks` strongest peaks;
  - link(): the multi-season linker with `k0` starting directions.
A ControlBatch without a detector is the plain v17 search. Nothing is patched, so detectors can be used in any order
and any number of times in one process.

detector.m and detector.metal are v23_metal with the v26 direct scan (v26_direct.metal), the v26 local rescoring
(v26_local.m) and a three-plane linker. The experiments that led here are v26_search.py and v27_bands.py, which use
the functions below.
"""
from __future__ import annotations

import ctypes as ct
from dataclasses import dataclass, replace
from functools import lru_cache
import os
from pathlib import Path

import numpy as np

from decam_multi_season import v17_gpu, v17_search, v23_gpu

HERE = Path(__file__).resolve().parent


@dataclass(frozen=True)
class Band:
    """Starting points from one distance range, which begins where the previous band ends."""

    upper: float  # AU
    spacing: float  # arcsec between neighbouring motions at the ends of the season
    shortlist: int  # peaks rescored on the original maps
    keep: int  # peaks sent to the linker


@dataclass(frozen=True)
class Detector:
    bands: tuple[Band, ...]
    peaks: int
    k0: int

    def __post_init__(self):
        if not self.bands or any(not 0 < b.keep <= b.shortlist for b in self.bands) or any(
            a.upper >= b.upper for a, b in zip(self.bands, self.bands[1:])
        ):
            raise ValueError("invalid distance bands")

    @staticmethod
    def library():
        return library()

    def anchor(self, layer, threshold, limit, anti, ref, ra, dec, box_e, box_n, d_min, d_max, **kwargs):
        """As v17_search._extract_anchor_and_map, one distance band at a time."""
        if self.bands[-1].upper != d_max or self.bands[0].upper <= d_min or sum(b.keep for b in self.bands) > limit:
            raise ValueError("the bands do not fit the distance range or the seed budget")
        lower = d_min
        seeds, infos = [], []
        for band in self.bands:
            found, info = v17_search._extract_anchor_and_map(
                layer, threshold, band.shortlist, anti, ref, ra, dec, box_e, box_n, lower, band.upper,
                **(kwargs | dict(tol=band.spacing, tracks=tracks, scan=scan)))
            seeds.extend(rerank(library(), layer, ref, found, info, band.keep))
            infos.append(info)
            lower = band.upper
        return seeds, merge(infos)

    def single_season(self, layer, info, *args):
        return v17_search._extract_1season_candidates(*stored_order(layer, info), *args, max_peaks=self.peaks)

    def link(self, *args, **kwargs):
        return v17_gpu.link_seeds_gpu(*args, k0=self.k0, lib=library(), **kwargs)


THREE = Detector(bands=(Band(350.0, 3.0, 7500, 1800), Band(750.0, 2.0, 3500, 1100), Band(2000.0, 1.25, 3000, 900)),
                 peaks=300, k0=3)


@lru_cache(None)
def library():
    """The detector's Metal library, compiled once per process."""
    if os.environ.get("V10_DEVICE") != "metal":
        raise RuntimeError("the detector needs V10_DEVICE=metal")
    lib = v23_gpu.build(HERE / "detector.m", HERE / "detector.metal")
    if lib is None:
        raise RuntimeError("the detector's Metal library did not build")
    return lib


def scan(psi, phi, offs, x0, y0, width, height, **kwargs):
    return v17_gpu.scan_anchor_gpu(psi, phi, offs, x0, y0, width, height, lib=library(), direct=True, **kwargs)


def stored_order(layer, info):
    """A shuffled layer as its stored maps with the dates shuffled instead, which avoids copying the maps."""
    if not isinstance(layer.psi, v17_search.NightIndexed):
        return layer, info
    inv = np.argsort(layer.psi.order)
    layer = replace(layer, psi=layer.psi.source, phi=layer.phi.source, mjd=layer.mjd[inv])
    return layer, (*info[:3], info[3][:, :, inv], *info[4:])


def motion_bank(dt, par, pixel, spacing, d_min, d_max, escape, curve=None):
    """Tile apparent velocity on a triangular lattice, then sample the remaining curvature.

    u is the fitted apparent velocity along the parallactic slope, q is across it.
    At fixed (u, q), allowed inverse distances z satisfy
    (u - slope*z)^2 + q^2 <= escape^2*z^3. Find the minimum of the difference
    and bisect both roots. The inequality is convex over the DECam search range.
    """
    t = np.max(np.abs(dt))
    if t <= 0 or pixel <= 0 or spacing <= 0 or not 0 < d_min < d_max:
        raise ValueError("invalid track grid")
    slope = dt @ par / (dt @ dt)
    s = np.linalg.norm(slope)
    lo, hi = 1/d_max, 1/d_min
    if s*s <= 3 * escape**2 * hi:
        raise ValueError("motion bank requires a sufficiently strong parallactic slope")
    along = slope/s
    across = np.array([-along[1], along[0]])
    curvature = np.max(np.linalg.norm(par - dt[:, None]*slope, axis=1))
    du = spacing/t
    dq = du * np.sqrt(0.75)
    vmax = escape * hi**1.5
    n = int(np.floor(vmax/dq))
    i, j = np.meshgrid(np.arange(np.floor((s*lo - escape*lo**1.5)/du), np.ceil((s*hi + vmax)/du)+1),
                       np.arange(-n, n+1))
    u, q = (i.ravel() + 0.5*(j.ravel() % 2))*du, j.ravel()*dq

    def inside(z):
        return (u-s*z)**2 + q*q <= escape**2 * z**3

    # Smaller root of d/dz, rationalized to avoid cancellation.
    z0 = np.clip(2*u/(s+np.sqrt(s*s - 6*escape**2*u/s)), lo, hi)
    keep = inside(z0)
    u, q, z0 = u[keep], q[keep], z0[keep]

    def boundary(end):
        a, b = np.full_like(u, end), z0
        for _ in range(18):
            mid = (a+b)/2
            ok = inside(mid)
            a, b = np.where(ok, a, mid), np.where(ok, mid, b)
        return np.where(inside(end), end, b)

    a, b = boundary(lo), boundary(hi)
    count = np.maximum(1, np.ceil((b-a)*curvature/(curve or spacing)).astype(int))
    ix = np.repeat(np.arange(len(u)), count)
    fraction = (np.arange(len(ix)) - (np.cumsum(count)-count)[ix] + 0.5)/count[ix]
    z = a[ix] + fraction*(b-a)[ix]
    v = (u[ix]-s*z)[:, None]*along + q[ix, None]*across
    models = (z[:, None, None]*par.T + v[:, :, None]*dt)*np.array([[-1.], [1.]])
    paths = np.rint(models/pixel).astype(np.int32)
    # Morton order by apparent motion keeps successive shifted reads local.
    col = (i.ravel()[keep][ix] - i.min()).astype(np.int64)
    row = j.ravel()[keep][ix] + n
    key = sum(((col >> k & 1) + 2*(row >> k & 1)) << (2*k) for k in range(16))
    order = np.argsort(key, kind="stable")
    return paths[order], np.column_stack((z, v))[order], models[order]


@lru_cache(maxsize=12)
def tracks(mjd, ref, pixel, spacing, anti, ra, dec, ref_mjd, d_min, d_max):
    dates = np.array(mjd)
    par = v17_search._offsets_custom(dates, ref, 1/500, (0., 0.), anti,
                                      tile_ra=ra, tile_dec=dec, ref_mjd=ref_mjd)*500
    return motion_bank(dates-ref, par, pixel, spacing, d_min, d_max, v17_search.s2_common.ESCAPE)


def merge(infos):
    """Preserve the single-season branch's one winning model per anchor pixel."""
    if not infos or all(info is None for info in infos):
        return None
    if any(info is None for info in infos):
        raise ValueError("inconsistent search footprints")
    best, arg, params, _, *geometry = infos[0]
    offset = len(params)
    for scores, ids, p, _, *other in infos[1:]:
        if other != geometry or scores.shape != best.shape:
            raise ValueError("inconsistent anchor geometry")
        choose = scores > best
        arg = np.where(choose, ids+offset, arg)
        best = np.maximum(best, scores)
        offset += len(p)
    return (best, arg, np.concatenate([i[2] for i in infos]), np.concatenate([i[3] for i in infos]), *geometry)


def rerank(lib, layer, ref, seeds, info, limit):
    """Rescore a wider shortlist on the original maps and pass the best trials to the linker."""
    if not seeds:
        return []
    _, arg, _, models, x0, y0, step, cx, cy = info
    x = cx - (np.array([s["e"] for s in seeds])-layer.origin_e)/layer.pix
    y = cy + (np.array([s["n"] for s in seeds])-layer.origin_n)/layer.pix
    ids = arg[np.rint(y/step-y0).astype(int), np.rint(x/step-x0).astype(int)]
    pos = np.column_stack((x, y))[:, None, :] + models[ids].transpose(0, 2, 1)/layer.pix
    dt = layer.mjd-ref
    scale = 2/np.max(np.abs(dt))
    order = getattr(layer.psi, "order", np.arange(len(dt)))
    trial = np.empty((len(seeds), 2), np.float32)
    f = np.ctypeslib.ndpointer(dtype=np.float32, flags="C_CONTIGUOUS")
    u = np.ctypeslib.ndpointer(dtype=np.uint32, flags="C_CONTIGUOUS")
    lib.v26_local.argtypes = [ct.c_uint32, u, f, f, u, f]
    code = lib.v26_local(len(seeds), np.array([*layer.psi.shape, 0], np.uint32),
                         np.ascontiguousarray(pos, np.float32), np.ascontiguousarray(dt*scale, np.float32),
                         np.ascontiguousarray(order, np.uint32), trial)
    if code:
        raise RuntimeError(f"Metal velocity refinement failed ({code})")
    out = []
    for i in np.argsort(-trial[:, 0], kind="stable")[:limit]:
        score, j = trial[i]
        if not np.isfinite(score):
            break
        j = int(j)
        a = seeds[i]
        out.append(dict(a, score=float(score), e=a["e"]-(j%3-1)*layer.pix,
                        n=a["n"]+(j//3%3-1)*layer.pix, ve=a["ve"]-(j//9%3-1)*layer.pix*scale,
                        vn=a["vn"]+(j//27-1)*layer.pix*scale))
    return out
