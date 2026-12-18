"""rubin_link_snr._hopeless_w with the chi-square on the Metal GPU, and seeds that surely fail their fit skipped
before it (exploratory, docs/rubin.md).

The GPU computes each combination's weighted closed-form chi-square in float32 (rubin_chi_metal.metal, a stable form
of rubin_link_snr.points_chi_w). A row is decided on the GPU only when its chi-square is clearly on one side of the
cut: more than REL of the cut plus ABS away, and its parallax not nearly collinear with time (c / pp above SOUND).
Every other row is recomputed by rubin_link_snr's own float64 code. The result is therefore the same as
rubin_link_snr._hopeless_w whenever the float32 error stays inside that margin, which test_rubin_chi_gpu.py checks
on real deep-field combinations. surely_unfit does the same for the seed fit: the kernel also returns the fit's
distance (g), its variance and the velocity with its covariance trace, and a seed is skipped only when a cut of
rubin_link_snr._exact_fit_w fails by more than FIT_REL, so every seed that could fit still gets the exact fit. No Metal GPU, or a shader that does not compile, is an error.
"""
from __future__ import annotations

import ctypes as ct
import subprocess
import tempfile
from functools import lru_cache
from pathlib import Path

import numpy as np

from scripts.rubin import rubin_link_gpu as G
from scripts.rubin.rubin_link import AS, MU

HERE = Path(__file__).resolve().parent
KMAX = 8
REL, ABS, SOUND = 0.02, 0.05, 1e-5
FIT_REL = 0.02  # margin for the fit cuts (distance band, velocity); float32 error measured in test_rubin_chi_gpu
FIT_REL_CPU = 1e-6  # the same margin for the float64 screen (fit_quantities64), which agrees with lstsq to ~1e-10
STATS = dict(rows=0, rechecked=0, seeds=0, skipped=0, ball_points=0, ball_unsure=0)


class _BallParams(ct.Structure):
    _fields_ = [("x0", ct.c_float), ("y0", ct.c_float), ("cell", ct.c_float), ("margin", ct.c_float),
                ("nx", ct.c_uint32), ("ny", ct.c_uint32), ("nq", ct.c_uint32)]


class _Params(ct.Structure):
    _fields_ = [("m", ct.c_uint32), ("k", ct.c_uint32), ("gmin", ct.c_float), ("gmax", ct.c_float),
                ("prior_k", ct.c_float)]


@lru_cache(None)
def _load():
    with tempfile.TemporaryDirectory() as tmp:
        made = subprocess.run(["cc", "-O3", "-fobjc-arc", "-dynamiclib", "-framework", "Metal", "-framework", "Foundation",
                               str(HERE / "rubin_chi_metal.m"), "-o", f"{tmp}/rc.dylib"], capture_output=True, text=True)
        if made.returncode:
            raise RuntimeError(f"rubin_chi_metal.m does not compile:\n{made.stderr}")
        lib = ct.CDLL(f"{tmp}/rc.dylib")
    lib.rc_params_size.restype = ct.c_uint32
    lib.rc_ball_params_size.restype = ct.c_uint32
    if lib.rc_params_size() != ct.sizeof(_Params) or lib.rc_ball_params_size() != ct.sizeof(_BallParams):
        raise RuntimeError("rubin_chi_gpu.py and rubin_chi_metal.m disagree on the parameter struct")
    lib.rc_setup.argtypes = [ct.c_char_p]
    status = lib.rc_setup((HERE / "rubin_chi_metal.metal").read_text().encode())
    if status == 1:
        raise RuntimeError("no Metal GPU")
    if status:
        raise RuntimeError("rubin_chi_metal.metal does not compile")
    f32 = np.ctypeslib.ndpointer(dtype=np.float32, flags="C_CONTIGUOUS")
    u32 = np.ctypeslib.ndpointer(dtype=np.uint32, flags="C_CONTIGUOUS")
    lib.rc_chi.argtypes = [ct.POINTER(_Params), f32, ct.c_uint32, u32, f32, f32]
    lib.rc_chi.restype = ct.c_int
    lib.rc_balls.argtypes = [ct.POINTER(_BallParams), f32, f32, ct.c_uint32, u32, ct.c_uint32, u32, u32, ct.c_uint64, u32]
    lib.rc_balls.restype = ct.c_int64
    return lib


MARGIN = 0.02  # arcsec: float32 distances within this of the radius are decided in float64 on the host
_CAP: list = [1 << 20]


def gpu_balls(n, centres: np.ndarray, radii: np.ndarray):
    """rubin_link_gpu.gpu_balls (same counts and indices, each query's ascending) with the ordering and nearly all of
    the radius cut done on the GPU: only points within MARGIN of a radius come back flagged, to be cut in float64."""
    m = len(centres)
    if m < G.SMALL:
        return G.gpu_balls(n, centres, radii)
    lib = _load()
    cell = float(2.0 ** np.ceil(np.log2(max(float(np.median(radii)), 1.0))))
    lo, shape, order, start, pts, cell = G._grid(n, cell)
    order32 = n.__dict__.setdefault("_chi_order", {})
    if cell not in order32:
        order32[cell] = np.ascontiguousarray(order, np.uint32)
    q = np.zeros((m, 4), np.float32)
    q[:, :2] = centres - lo
    q[:, 2] = radii
    p = _BallParams(x0=0., y0=0., cell=cell, margin=MARGIN, nx=int(shape[0]), ny=int(shape[1]), nq=m)
    counts = np.empty(m, np.uint32)
    while True:
        out = np.empty(_CAP[0], np.uint32)
        got = lib.rc_balls(ct.byref(p), q.ravel(), pts.ravel(), len(pts), start, len(start) - 1, order32[cell], counts,
                           _CAP[0], out)
        if got < 0:
            raise RuntimeError("the Metal ordered radius search failed")
        if got <= _CAP[0]:
            break
        _CAP[0] = int(got * 1.25) + 1
    raw = out[:got]
    lens = counts.astype(np.int64)
    flat = (raw & 0x7fffffff).astype(np.int64)
    unsure = np.flatnonzero(raw >> 31)
    if len(unsure):
        qi = np.searchsorted(np.cumsum(lens), unsure, side="right")
        d = n.xy[flat[unsure]] - centres[qi]
        drop = np.einsum("ij,ij->i", d, d) > radii[qi] ** 2
        if drop.any():
            lens -= np.bincount(qi[drop], minlength=m)
            keep = np.ones(len(flat), bool)
            keep[unsure[drop]] = False
            flat = flat[keep]
    STATS["ball_points"] += len(raw)
    STATS["ball_unsure"] += len(unsure)
    return lens, flat


def _pack(n, sig):
    """Per night, cached: float32 (x, y, t - tm, px - pm, py - pm, 1/sigma^2) and the float64 reference (tm, pm)."""
    got = n.__dict__.get("_chi_pack")
    if got is None:
        par = n.xy * n.earth[:, 2:] - AS * n.earth[:, :2]
        tm, pm = float(np.median(n.t)), np.median(par, axis=0)
        d = np.column_stack((n.xy, n.t - tm, par - pm, 1 / sig ** 2)).astype(np.float32)
        got = n.__dict__["_chi_pack"] = (np.ascontiguousarray(d), np.r_[tm, pm])
    return got


def gpu_fit(nights, cols, sigs, near):
    """Per row of cols (one index array per night), from the GPU in float32: (m, 6) array of chi, c / pp, g, var(g),
    |velocity| (arcsec/day) and the trace of the velocity covariance."""
    k, m = len(nights), len(cols[0])
    if k > KMAX:
        raise ValueError(f"at most {KMAX} nights")
    packs = [_pack(n, s) for n, s in zip(nights, sigs)]
    off = np.cumsum([0] + [len(p[0]) for p in packs[:-1]])
    data = np.concatenate([p[0] for p in packs]) if k > 1 else packs[0][0]
    idx = np.ascontiguousarray(np.stack([np.asarray(c, np.int64) + o for c, o in zip(cols, off)], axis=1), np.uint32)
    ref = np.array([p[1] for p in packs])
    nref = np.ascontiguousarray((ref - ref[0]).astype(np.float32).ravel())
    out = np.empty(6 * m, np.float32)
    p = _Params(m=m, k=k, gmin=1 / 2200, gmax=1 / 20 if near else 1 / 150, prior_k=AS * np.sqrt(MU))
    if _load().rc_chi(ct.byref(p), data, len(data), idx.ravel(), nref, out):
        raise RuntimeError("the Metal chi-square failed")
    return out.reshape(m, 6).astype(np.float64)


def gpu_chi(nights, cols, sigs, near):
    """(chi, c / pp) in float32 for rows of cols, on the GPU."""
    out = gpu_fit(nights, cols, sigs, near)
    return out[:, 0], out[:, 1]


def fit_quantities64(nights, cols, sigs, near):
    """gpu_fit's six quantities in float64 with NumPy, the same stable form (for batches too small for a GPU call)."""
    xy = np.stack([n.xy[c] for n, c in zip(nights, cols)], 1)
    t = np.stack([n.t[c] for n, c in zip(nights, cols)], 1)
    e = np.stack([n.earth[c] for n, c in zip(nights, cols)], 1)
    w = 1 / np.stack([s[c] for s, c in zip(sigs, cols)], 1) ** 2
    par = xy * e[:, :, 2:] - AS * e[:, :, :2]
    z, pr, t = xy - xy[:, :1], par - par[:, :1], t - t[:, :1]
    g0 = np.clip(np.linalg.norm(z[:, -1], axis=1) / np.maximum(1., np.linalg.norm(pr[:, -1], axis=1)),
                 1 / 2200, 1 / 20 if near else 1 / 150)
    ip2 = 1 / (AS * np.sqrt(MU) * g0 ** 1.5) ** 2
    z = z - g0[:, None, None] * pr
    sw = w.sum(1, keepdims=True)
    w3 = w[:, :, None]
    t = t - (w * t).sum(1, keepdims=True) / sw
    z = z - (w3 * z).sum(1, keepdims=True) / sw[:, :, None]
    pr = pr - (w3 * pr).sum(1, keepdims=True) / sw[:, :, None]
    dd = (w * t * t).sum(1) + ip2
    tz, tp = (w3 * t[:, :, None] * z).sum(1), (w3 * t[:, :, None] * pr).sum(1)
    pp = (w3 * pr * pr).sum((1, 2))
    beta, gam = tz / dd[:, None], tp / dd[:, None]
    zr, prr = z - beta[:, None] * t[:, :, None], pr - gam[:, None] * t[:, :, None]
    c = (gam * gam).sum(1) * ip2 + (w3 * prr * prr).sum((1, 2))
    b = (beta * gam).sum(1) * ip2 + (w3 * zr * prr).sum((1, 2))
    with np.errstate(divide="ignore", invalid="ignore"):
        g = b / c
        bg = beta - g[:, None] * gam
        res = zr - g[:, None, None] * prr
        chi = (bg * bg).sum(1) * ip2 + (w3 * res * res).sum((1, 2))
        out = np.column_stack((chi, c / pp, g0 + g, 1 / c, np.linalg.norm(bg, axis=1), 2 / dd + (gam * gam).sum(1) / c))
    out[~(c > 0)] = np.nan
    return out


def surely_unfit(nights, cols, sigs, near, *, cpu: bool = False):
    """Rows whose rubin_link_snr._exact_fit_w surely returns None: one of its cuts (chi, distance band with its 2.5
    sigma pad, bound velocity) fails by more than FIT_REL of the quantities compared. Other rows may fit or not."""
    o = fit_quantities64(nights, cols, sigs, near) if cpu else gpu_fit(nights, cols, sigs, near)
    chi, ratio, g, vg, u, tu = o.T
    k = len(nights)
    ok = np.isfinite(o).all(axis=1) & (ratio > SOUND) & (vg > 0) & (tu > 0)
    lim = 4 * (2 * k - 3)
    pad = 2.5 * np.sqrt(np.where(ok, vg, 0))
    low, high = (25, 180) if near else (180, 2000)
    d, rel, ab = (FIT_REL_CPU, FIT_REL_CPU, 1e-9) if cpu else (FIT_REL, REL, ABS)
    bad = (chi > lim * (1 + rel) + ab)
    bad |= g + pad < 1 / high - d * (np.abs(g) + pad + 1 / high)
    bad |= g - pad > 1 / low + d * (np.abs(g) + pad + 1 / low)
    with np.errstate(invalid="ignore"):
        bound = AS * np.sqrt(2 * MU) * np.where(g > 0, g, np.nan) ** 1.5 + 3 * np.sqrt(np.where(ok, tu, 0))
        bad |= (g > 0) & (u > bound + d * (u + bound))
    return ok & bad


def hopeless(nights, cols, near, limit, cpu, sigs, chunk=4_000_000):
    """cpu(nights, cols, near, limit) (rubin_link_snr._hopeless_w) for every row, deciding clear rows on the GPU."""
    m = len(cols[0])
    out = np.zeros(m, bool)
    thr = limit * 1.01 + 1e-6
    lo, hi = thr * (1 - REL) - ABS, thr * (1 + REL) + ABS
    for s in range(0, m, chunk):
        cc = [np.asarray(c[s:s + chunk]) for c in cols]
        chi, ratio = gpu_chi(nights, cc, sigs, near)
        ok = np.isfinite(chi) & (ratio > SOUND)
        sure_out, sure_in = ok & (chi > hi), ok & (chi < lo)
        unsure = np.flatnonzero(~(sure_out | sure_in))
        res = sure_out
        if len(unsure):
            res[unsure] = cpu(nights, [c[unsure] for c in cc], near, limit)
        out[s:s + len(chi)] = res
        STATS["rows"] += len(chi)
        STATS["rechecked"] += len(unsure)
    return out
