"""Development-only motion bank and three-plane linker for the v23 Metal search."""
from __future__ import annotations

from contextlib import contextmanager
from functools import lru_cache
from pathlib import Path
import tempfile

import numpy as np

import v23_gpu
from decam_multi_season import v17_gpu, v17_search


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


def three_planes(source):
    """Keep the central three dp values. Key encoding and decoding stay synchronized."""
    for old, new in (("int ip = 0; ip < 5;", "int ip = 1; ip < 4;"),):
        if source.count(old) != 1:
            raise ValueError("unexpected v23 linker")
        source = source.replace(old, new)
    return source


def direct_groups(gx, gy, w_c, h_c, bon, shifts, n_nights, cells_override=None):
    """Use the v23 scan ABI without constructing window tables. Slot 5 now counts tracks."""
    stub = np.zeros(1, dtype=np.uint32)
    v17_gpu._ANCHOR_NEXT_GROUP_ID += 1
    return (shifts, bon, np.array([[0, 1]], np.uint32), [stub]*5, bon, bon, v17_gpu._ANCHOR_NEXT_GROUP_ID)


@lru_cache(None)
def load(planes=3, direct=False):
    host, src = v23_gpu.SOURCES
    code = src.read_text()
    if planes == 3:
        code = three_planes(code)
    with tempfile.TemporaryDirectory() as tmp:
        path = Path(tmp) / src.name
        if direct:
            i, j = code.index("/* Function-constant specialized"), code.index("/* 13-tap Gaussian")
            code = code[:i] + Path(__file__).with_name("v26_direct.metal").read_text() + code[j:]
            code = code.replace("device float2 *pf_crop", "device half2 *pf_crop")
            code = code.replace(" = float2(p, f);", " = f >= 6.104e-5f ? half2(p, f) : half2(0.0h);", 1)
            body = host.read_text()
            i, j = body.index("cmd = anchor_split(cmd, 0);"), body.index("cmd = anchor_split(cmd, 1);")
            host = Path(tmp) / host.name
            host.write_text(body[:i] + body[j:] + Path(__file__).with_name("v26_local.m").read_text())
        path.write_text(code)
        lib = v23_gpu.build(host, path)
    if lib is None:
        raise RuntimeError("v26 Metal setup failed")
    return lib


@contextmanager
def enabled(setting):
    """Apply only to one complete, isolated ControlBatch in the development runner."""
    from dataclasses import replace

    grid, loader = v17_search._cached_grid_tracks, v17_gpu._load_metal
    groups, refine = v17_gpu._get_anchor_groups, v17_search._extract_1season_candidates
    direct = "spacing" in setting
    if direct or setting.get("planes") == 3:
        lib = load(setting.get("planes", 5), direct)
        v17_gpu._load_metal = lru_cache(None)(lambda: lib)
    if direct:
        def bank(mjd, ref, pixel, tol, *args):
            return tracks(mjd, ref, pixel, setting["spacing"], *args)

        v17_search._cached_grid_tracks = bank
        v17_gpu._get_anchor_groups = direct_groups
    extract = v17_search._extract_anchor_and_map
    if "rerank" in setting:
        def local(layer, threshold, limit, anti, ref, *args, **kwargs):
            seeds, info = extract(layer, threshold, setting["rerank"], anti, ref, *args, **kwargs)
            return rerank(lib, layer, ref, seeds, info, limit), info
        v17_search._extract_anchor_and_map = local
    if "peaks" in setting:
        def single(layer, info, *args):
            if isinstance(layer.psi, v17_search.NightIndexed):
                # Move the tiny time and model arrays to physical map order.
                inv = np.argsort(layer.psi.order)
                layer = replace(layer, psi=layer.psi.source, phi=layer.phi.source, mjd=layer.mjd[inv])
                info = (*info[:3], info[3][:, :, inv], *info[4:])
            return refine(layer, info, *args, max_peaks=setting["peaks"])
        v17_search._extract_1season_candidates = single
    try:
        yield
    finally:
        v17_search._cached_grid_tracks, v17_gpu._load_metal = grid, loader
        v17_search._extract_anchor_and_map = extract
        v17_gpu._get_anchor_groups, v17_search._extract_1season_candidates = groups, refine


def rerank(lib, layer, ref, seeds, info, limit):
    """Rescore a wider shortlist on the original maps and pass the best trials to the linker."""
    import ctypes as ct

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
