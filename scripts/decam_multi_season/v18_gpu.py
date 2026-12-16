"""GPU linker of v18: v17's host code and smoothing kernels with the linking kernels of v18_link.metal."""

from __future__ import annotations

import ctypes as ct
import subprocess
import tempfile
from functools import lru_cache
from pathlib import Path

import numpy as np
import sys
sys.path.insert(0, str(next(p for p in Path(__file__).resolve().parents if p.name == "scripts")))
import codepaths; codepaths.add()  # noqa: E401,E402

from decam_multi_season.v17_gpu import INNER_DAYS, _LinkParams4, _LinkResult, _Night4


class _Params(ct.Structure):
    _fields_ = [*_LinkParams4._fields_, ("u", ct.c_float), ("u_free", ct.c_float)]


class _Night(ct.Structure):
    _fields_ = [*_Night4._fields_, ("dt", ct.c_float), ("eu", ct.c_float)]


RESULT = np.dtype([(n, np.float32 if t is ct.c_float else np.int32) for n, t in _LinkResult._fields_])


def _once(text: str, old: str, new: str) -> str:
    if text.count(old) != 1:
        raise RuntimeError(f"v17_metal changed: {old!r} found {text.count(old)} times")
    return text.replace(old, new)


@lru_cache(None)
def _load():
    here = Path(__file__).resolve().parent
    host = _once((here / "v17_metal.m").read_text(), "} LinkParams4;", "    float u, u_free;\n} LinkParams4;")
    host = _once(host, "} Night4;", "    float dt, eu;\n} Night4;")
    v17 = (here / "v17_metal.metal").read_text()
    if v17.count("struct LinkParams4 {") != 1:
        raise RuntimeError("v17_metal.metal changed")
    shader = v17.split("struct LinkParams4 {")[0] + (here / "v18_link.metal").read_text()
    with tempfile.TemporaryDirectory() as tmp:
        (Path(tmp) / "host.m").write_text(host)
        made = subprocess.run(["cc", "-O3", "-fobjc-arc", "-dynamiclib", "-framework", "Metal", "-framework", "Foundation",
                               f"{tmp}/host.m", "-o", f"{tmp}/v18.dylib"], capture_output=True, text=True)
        if made.returncode:
            raise RuntimeError(f"v18 GPU host does not compile:\n{made.stderr}")
        lib = ct.CDLL(f"{tmp}/v18.dylib")
    sizes = (ct.c_uint32 * 3)()
    lib.v17_struct_sizes(sizes)
    if list(sizes) != [ct.sizeof(t) for t in (_Params, _Night, _LinkResult)]:
        raise RuntimeError("v18_gpu.py and the host disagree on a struct layout")
    f32 = np.ctypeslib.ndpointer(dtype=np.float32, flags="C_CONTIGUOUS")
    maps = [f32, f32, ct.c_uint32, ct.c_uint32, ct.c_uint32]
    lib.v17_link_seeds_4stage.argtypes = [ct.POINTER(_Params), f32, ct.POINTER(_Night), *maps * 3, ct.c_uint32, ct.POINTER(_LinkResult)]
    lib.v17_link_seeds_4stage.restype = ct.c_int
    lib.v17_setup.argtypes = [ct.c_char_p]
    if lib.v17_setup(shader.encode()) != 0:
        raise RuntimeError("the v18 shader does not compile, or there is no Metal GPU")
    return lib


def link(seeds: np.ndarray, passes: list[tuple[float, float, float]], *, s_hat, p_hat, slope_norm: float, escape: float, inv_min: float, inv_max: float,
         dt: np.ndarray, par: np.ndarray, eu: np.ndarray, season: np.ndarray, layer: np.ndarray, night: np.ndarray,
         psi: list[np.ndarray], phi: list[np.ndarray], origin: np.ndarray, pix: np.ndarray, cap: float,
         min_seas: int, min_nights_2s: int, pen_2s: float, dist_pen_k: float) -> list[np.ndarray]:
    """Link 2016 seeds (n x 4: east, north, slope along and across the parallax) to the other seasons.

    One pass per (u, u_free, nearest 1/d): line-of-sight speed and tangential room as fractions of escape speed.
    par is arcsec of parallax per 1/AU, n x 2, without the 1/d^2 part, which the kernels add through eu.
    """
    lib = _load()
    n = len(dt)
    if n > 48 or not 2 <= len(psi) <= 3:
        raise ValueError(f"v18 links 2 or 3 layers with up to 48 nights, got {len(psi)} and {n}")
    kind = np.where(layer == 0, 0, np.where(np.abs(dt) <= INNER_DAYS, 1, 2))
    order = np.argsort(kind, kind="stable")
    dt, par, eu, season, layer, night = (np.asarray(a)[order] for a in (dt, par, eu, season, layer, night))
    by_place = np.lexsort((np.floor(seeds[:, 1] / 16.0), np.floor(seeds[:, 0] / 16.0)))
    seeds4 = np.ascontiguousarray(seeds[by_place], dtype=np.float32)
    psi, phi = ([np.ascontiguousarray(a, dtype=np.float32) for a in m] + [np.zeros((0, 1, 1), np.float32)] * (3 - len(m)) for m in (psi, phi))

    sizes = [[a.shape[1:] for a in psi]]  # full, then halved three times
    for _ in range(3):
        sizes.append([((h + 1) // 2, (w + 1) // 2) for h, w in sizes[-1]])
    starts = [np.cumsum([0] + [len(a) * h * w for a, (h, w) in zip(psi, s)]) for s in sizes]
    nights = (_Night * n)()
    for k, nm in enumerate(nights):
        lay, i = int(layer[k]), int(night[k])
        full_h, full_w = sizes[0][lay]

        def fill(tag: str, level: int) -> None:
            ip = 1.0 / (float(pix[lay]) * 2**level)
            h, w = sizes[level][lay]
            if tag != "hi":
                setattr(nm, f"base_{tag}", int(starts[level][lay]) + i * h * w + (int(starts[2][-1]) if level == 3 else 0))
            setattr(nm, f"w_{tag}", w)
            setattr(nm, f"h_{tag}", h)
            for name, v in (("par_ex", -par[k, 0] * ip), ("dt_ex", -dt[k] * ip), ("ox", (0.5 * full_w - 0.5) / 2**level + origin[lay, 0] * ip),
                            ("inv_pix", ip), ("par_ny", par[k, 1] * ip), ("dt_ny", dt[k] * ip), ("oy", (0.5 * full_h - 0.5) / 2**level - origin[lay, 1] * ip)):
                setattr(nm, f"{name}_{tag}", float(v))

        fill("sm4", 2 if abs(dt[k]) <= INNER_DAYS else 3)
        fill("sm2", 2)
        fill("sm", 1)
        fill("hi", 0)
        nm.layer_id, nm.nl_hi, nm.season_id, nm.season_bit = lay, i, int(season[k]), 1 << int(season[k])
        nm.dt, nm.eu = float(dt[k]), float(eu[k])

    cfg = _Params(n_seeds=len(seeds4), n_nights=n, s_hat_e=s_hat[0], s_hat_n=s_hat[1], p_hat_e=p_hat[0], p_hat_n=p_hat[1], slope_norm=slope_norm,
                  escape_const=escape, inv_max=inv_max, cap=cap, k0=8, k1=48, k2=24, n_anchor=int((kind == 0).sum()), n_inner=int((kind == 1).sum()),
                  min_seas=min_seas, min_nights_2s=min_nights_2s, pen_2s=pen_2s, dist_pen_k=dist_pen_k)
    out = []
    for j, (u, u_free, near) in enumerate(passes):
        cfg.u, cfg.u_free, cfg.inv_min = u, u_free, max(inv_min, near)
        res = (_LinkResult * len(seeds4))()
        code = lib.v17_link_seeds_4stage(ct.byref(cfg), seeds4, nights, *(x for a, b in zip(psi, phi) for x in (a, b, *a.shape)), int(j > 0), res)
        if code != 0:
            raise RuntimeError(f"v18 GPU linker failed with code {code}")
        found = np.empty(len(seeds4), RESULT)
        found[by_place] = np.frombuffer(res, RESULT)
        # the kernels count the distance penalty from this pass's farthest distance
        found["score"] -= np.float32(dist_pen_k * np.log(cfg.inv_min / inv_min))
        out.append(found)
    return out
