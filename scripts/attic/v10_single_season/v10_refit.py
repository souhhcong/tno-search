"""Experimental Metal fit of the five discovery motion parameters."""

import ctypes as ct

import numpy as np
import sys
from pathlib import Path
sys.path.insert(0, str(next(p for p in Path(__file__).resolve().parents if p.name == "scripts")))
import codepaths; codepaths.add()  # noqa: E401,E402
from v9_motion import ARC, ESCAPE, HIGH, LOW
from v10_gpu import checked


def pack(group, q, sign):
    m, _, f, _, pix = group
    old, j = m.local(q)(q)
    origin = np.array(f.shape[:0:-1]) / 2 - 0.5
    xy = origin + old * [-1, 1] / pix
    at = np.rint(xy).astype(int)
    if (at < 6).any() or (at >= np.array(f.shape[:0:-1]) - 6).any():
        return None
    dy, dx = np.mgrid[-3:4, -3:4]
    patch = f[
        np.arange(len(f))[:, None, None],
        at[:, 1, None, None] + dy,
        at[:, 0, None, None] + dx,
    ]
    valid = patch.min((1, 2)) > 0.85 * patch.max((1, 2))
    if valid.sum() < 5:
        return None
    basis, r = np.linalg.qr(j.reshape(-1, 5))
    if np.linalg.cond(r) > 1.0e9:
        return None
    trans = np.linalg.inv(r)
    rot = m.rotation(q)
    denominator = (
        rot[2, 2] + (m.delta[:, 2] * q[4] + m.dt[:, 0] * (q[2:4] @ rot[:2, 2])) / ARC
    )
    ratio = (m.dt * rot[:2, 2] @ trans[2:4] + m.delta[:, 2:3] * trans[4]) / (
        ARC * denominator[:, None]
    )
    night = np.column_stack((xy, sign * valid, basis.reshape(len(f), 10), ratio))
    return np.r_[q[2:], trans[2:].ravel(), ESCAPE, night.ravel()], trans, old


def refit(group, seeds, gpu):
    m = group[0]
    ready = []
    output = seeds.copy()
    for i, (q, sign) in enumerate(seeds):
        row = pack(group, q, sign)
        if row is not None:
            ready.append((i, *row))
    if not ready:
        return output
    inputs = np.ascontiguousarray([r[1] for r in ready], np.float32)
    if not np.isfinite(inputs).all():
        raise ValueError("invalid fit inputs")
    x = np.empty((len(ready), 5), np.float32)
    ptr = np.ctypeslib.ndpointer(dtype=np.float32, flags="C_CONTIGUOUS")
    gpu.m.refit_grid.argtypes = [ct.c_uint, ct.c_uint, ptr, ptr]
    checked(gpu.m.refit_grid(*inputs.shape, inputs, x))
    for (idx, _, trans, old), delta in zip(ready, x, strict=True):
        q, sign = seeds[idx]
        v = q + trans @ delta
        if not np.isfinite(v).all():
            continue
        v[4] = np.clip(v[4], LOW, HIGH)
        v[2:4] *= min(1.0, ESCAPE * v[4] ** 1.5 / max(1.0e-30, np.linalg.norm(v[2:4])))
        if np.max(abs(m.track(v) - old)) <= 1.02:
            output[idx] = (v, sign)
    return output
