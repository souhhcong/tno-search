"""v18: v17 plus motion toward or away from us.

v17 keeps an object's distance fixed for up to four years, which bends the path of a near object by arcseconds,
so the linker drops it or keeps only part of its signal (docs/tuning.md). v18 follows the exact path. Its linker
runs several passes, each with one trial line-of-sight speed, and its refit then adjusts that speed together with
the other five numbers, within orbits bound to the Sun. Beyond FAR the sixth number changes nothing measurable,
so only the pass without it looks there. Everything else is v17: 2016 seeds, static mask, 2016-only branch,
background test. Shuffled controls must go through the same function.
"""

from __future__ import annotations

import ctypes
import os
import subprocess
import tempfile
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass, field, replace
from functools import lru_cache
from pathlib import Path

import numpy as np
import sys
sys.path.insert(0, str(next(p for p in Path(__file__).resolve().parents if p.name == "scripts")))
import codepaths; codepaths.add()  # noqa: E401,E402

from decam_multi_season import v18_gpu
from decam_multi_season.v13_multiseason import CAP, SeasonLayer, _dedup_candidates_grid, _get_earth_xyz
from decam_multi_season.presets import PRESETS
from decam_multi_season.v17_clean import mask_static_residuals
from decam_multi_season.v17_search import (  # s2_common is the V9 one; a plain import can find an older one
    V17Config,
    _extract_1season_candidates,
    _extract_anchor_and_map,
    s2_common,
    search_v17,
    shuffle_nights,
)

ARC = 206264.80624709636
FAR = 450.0  # AU


@dataclass(frozen=True)
class V18Config:
    v17: V17Config = field(default_factory=lambda: PRESETS["v17_tier1_v2_d12"])
    speeds: tuple[float, ...] = (0.0, -0.35, 0.35, -0.7, 0.7)  # trial line-of-sight speeds, as fractions of escape speed
    w_step: float = 0.35  # arcsec rms between speeds in the refit, after the other five numbers adjust
    reach: int = 4  # steps tried on each side


@lru_cache(None)
def _kernel():
    src = Path(__file__).with_name("v18_kernel.c")
    with tempfile.TemporaryDirectory() as tmp:
        lib_path = Path(tmp) / "v18_kernel.so"
        subprocess.run([os.getenv("CC", "cc"), "-O3", "-Wall", "-Werror", "-shared", "-fPIC", str(src), "-o", str(lib_path), "-lm"], check=True)
        lib = ctypes.CDLL(str(lib_path))
    f64, i32 = (np.ctypeslib.ndpointer(dtype=t, flags="C_CONTIGUOUS") for t in (np.float64, np.int32))
    ptrs, num, whole = ctypes.POINTER(ctypes.c_void_p), ctypes.c_double, ctypes.c_int
    lib.refit_v18.argtypes = [whole, f64, whole, f64, f64, f64, f64, i32, i32, i32, ptrs, ptrs, i32, i32, f64, f64, f64, f64, whole,
                              f64, f64, f64, num, whole, num, num, num, num, f64, i32]
    lib.refit_v18.restype = None
    return lib


def earth_parts(mjd: np.ndarray, ref: float, ra: float, dec: float, anti_parallax: bool = False) -> np.ndarray:
    """Earth's motion since ref in AU: east, north and toward the tile."""
    u0 = s2_common._unit(ra, dec)
    east = np.array([-np.sin(np.radians(ra)), np.cos(np.radians(ra)), 0.0])
    earth = _get_earth_xyz(anti_parallax, ref_mjd=ref)
    return (earth(mjd) - earth(ref)[0]) @ np.stack([east, np.cross(u0, east), u0], axis=1)


def path(c: dict, mjd: np.ndarray, ref: float, ra: float, dec: float, anti_parallax: bool = False) -> np.ndarray:
    """East and north offsets (arcsec) of a v18 candidate on each night. w is its line-of-sight speed / distance, per day."""
    dt = np.asarray(mjd) - ref
    e, n, up = earth_parts(np.asarray(mjd), ref, ra, dec, anti_parallax).T
    inv = 1.0 / c["dist_au"]
    den = 1.0 + c.get("w", 0.0) * dt - up * inv
    return np.stack([(c["e0"] + c["ve"] * dt - e * inv * ARC) / den, (c["n0"] + c["vn"] * dt - n * inv * ARC) / den], axis=1)


def refit(cands: list[dict], layers: list[SeasonLayer], cfg: V18Config, nights: dict, box_e: tuple, box_n: tuple, d_min: float,
          d_max: float) -> list[dict]:
    """Climb to the best path near each linked one and put the result through v17's background test."""
    if not cands:
        return []
    v = cfg.v17
    if v.use_redesc or v.bg_slack_base is None or v.mad_slack is None:
        raise ValueError("v18 supports only the background test of v17_tier1_v2")
    n, dt = len(nights["dt"]), np.ascontiguousarray(nights["dt"], dtype=np.float64)
    if n > 64:
        raise ValueError(f"v18 supports up to 64 nights, got {n}")
    ee, en, eu = (np.ascontiguousarray(a, dtype=np.float64) for a in nights["earth"].T)
    design = np.zeros((2 * n, 5))
    design[:n, 0] = design[n:, 1] = 1.0
    design[:n, 2], design[n:, 2] = -ee * ARC, -en * ARC
    design[:n, 3] = design[n:, 4] = dt
    scale = np.linalg.norm(design, axis=0)
    _, s, vt = np.linalg.svd(design / scale, full_matrices=False)
    dirs = np.ascontiguousarray(vt / s[:, None] / scale * np.sqrt(n))
    back = np.ascontiguousarray(np.linalg.pinv(design / scale) / scale[:, None])
    start = np.array([[c["e0"], c["n0"], 1.0 / c["dist_au"], c["ve"], c["vn"], c["w"]] for c in cands])

    psi, phi = ([np.ascontiguousarray(getattr(L, k), dtype=np.float32) for L in layers] for k in ("psi", "phi"))
    pp, fp = ((ctypes.c_void_p * len(layers))(*(a.ctypes.data for a in m)) for m in (psi, phi))
    season, layer, night = (np.ascontiguousarray(nights[k], dtype=np.int32) for k in ("season", "layer", "night"))
    h, w = (np.array([a.shape[i] for a in psi], dtype=np.int32) for i in (1, 2))
    oe, on, pix = (np.array([getattr(L, k) for L in layers], dtype=np.float64) for k in ("origin_e", "origin_n", "pix"))
    lim = np.array([CAP, 1.0 / d_max, 1.0 / d_min, float(s2_common.ESCAPE), *box_e, *box_n, v.pen_2s, v.dist_pen_k], dtype=np.float64)
    out, counts = np.empty((len(cands), 10)), np.empty((len(cands), 2), dtype=np.int32)
    lib = _kernel()

    def part(a: int, b: int) -> None:
        o, k = np.empty((b - a, 10)), np.empty((b - a, 2), dtype=np.int32)
        lib.refit_v18(b - a, np.ascontiguousarray(start[a:b]), n, dt, ee, en, eu, season, layer, night, pp, fp, h, w, oe, on, pix, lim,
                      v.min_nights_2s, dirs, back, np.ascontiguousarray(design), cfg.w_step, cfg.reach, 6.0,
                      float(v.bg_slack_base), float(v.bg_slack_slope), float(v.mad_slack), o, k)
        out[a:b], counts[a:b] = o, k

    edges = np.linspace(0, len(cands), min(64, len(cands)) + 1, dtype=int)
    with ThreadPoolExecutor(max_workers=min(8, os.cpu_count() or 1)) as pool:
        list(pool.map(lambda i: part(int(edges[i]), int(edges[i + 1])), range(len(edges) - 1)))
    return [dict(score=float(o[1]), raw_score=float(o[0]), score_linked=c["score"], e0=float(o[2]), n0=float(o[3]), dist_au=float(1.0 / o[4]),
                 ve=float(o[5]), vn=float(o[6]), w=float(o[7]), ring_med=round(float(o[8]), 3), ring_mad=round(float(o[9]), 3),
                 n_nights=int(k[0]), n_seasons=int(k[1]), branch="3s+" if k[1] >= 3 else "2s")
            for c, o, k in zip(cands, out, counts, strict=True) if o[0] > -1e8]


def search_v18(layers: list[SeasonLayer], cfg: V18Config = V18Config(), *, anti_parallax: bool = False, tile_ra: float, tile_dec: float,
               ref_mjd: float, box_e: tuple, box_n: tuple, d_min: float, d_max: float = 2000.0,
               order: list | None = None) -> list[dict]:
    """Search one tile on the GPU. layers[0] is 2016. With one season there is nothing to link and v17 runs unchanged.
    order shuffles the nights without copying the maps (shuffle_nights)."""
    v = cfg.v17
    if len(layers) == 1:
        return search_v17(layers, cfg=v, anti_parallax=anti_parallax, device="gpu", tile_ra=tile_ra, tile_dec=tile_dec, ref_mjd=ref_mjd,
                          box_e=box_e, box_n=box_n, d_min=d_min, d_max=d_max, order=order)
    mjd = np.concatenate([L.mjd for L in layers])
    if len(np.unique(np.round(mjd, 4))) < len(mjd):
        raise ValueError("the same night is in two layers")
    season = np.concatenate([L.season_ids for L in layers])
    if season.min() < 0 or season.max() > 4:
        raise ValueError(f"v18 supports the five seasons 2014-2018, got ids {season.min()} to {season.max()}")
    if v.static_mask:
        layers, _ = mask_static_residuals(layers, z_thr=v.static_z_thr, dilate_px=v.static_dilate_px, var_slack=v.static_var_slack)
    first, night = shuffle_nights(layers, order)
    seeds, anchor = _extract_anchor_and_map(first, v.seed_thr, v.max_seeds, anti_parallax, ref_mjd, tile_ra, tile_dec, box_e, box_n,
                                            d_min, d_max, device="gpu", tol=1.5)
    one = []
    if v.use_1s and anchor is not None:
        one = _extract_1season_candidates(first, anchor, anti_parallax, ref_mjd, tile_ra, tile_dec, box_e, box_n, d_min, v, multi_layer=True)
    nights = dict(dt=mjd - ref_mjd, earth=earth_parts(mjd, ref_mjd, tile_ra, tile_dec, anti_parallax), season=season,
                  layer=np.concatenate([np.full(len(L.mjd), i) for i, L in enumerate(layers)]),
                  night=night)
    linked = []
    if seeds:
        par = -nights["earth"][:, :2] * ARC
        m = nights["layer"] == 0
        slope = nights["dt"][m] @ par[m] / float((nights["dt"][m] ** 2).sum())
        size = float(np.linalg.norm(slope))
        along = slope / size
        across = np.array([-along[1], along[0]])
        sd = np.array([[s["e"], s["n"], s["ve"] + s["inv_d"] * slope[0], s["vn"] + s["inv_d"] * slope[1], s["score"]] for s in seeds])
        sd = np.column_stack([sd[:, :2], sd[:, 2:4] @ along, sd[:, 2:4] @ across, sd[:, 4]])
        hot = sd[sd[:, 4] >= 6.5]  # bright seeds get a wider range across the parallax, as in v17
        sd = np.concatenate([sd, hot + [0, 0, 0, -0.18, 0], hot + [0, 0, 0, 0.18, 0]])[:, :4]
        half = 0.5 * min((abs(u) for u in cfg.speeds if u), default=0.0)  # each pass also covers speeds up to halfway to the next
        passes = [(u, float(np.sqrt(1.0 - max(abs(u) - half, 0.0) ** 2)), 0.0 if u == 0.0 else 1.0 / FAR) for u in cfg.speeds]
        for (u, _, _), r in zip(passes, v18_gpu.link(
            sd, passes, s_hat=along, p_hat=across, slope_norm=size, escape=float(s2_common.ESCAPE), inv_min=1.0 / d_max, inv_max=1.0 / d_min,
            dt=nights["dt"], par=par, eu=nights["earth"][:, 2], season=season, layer=nights["layer"], night=nights["night"],
            psi=[L.psi for L in layers], phi=[L.phi for L in layers], origin=np.array([[L.origin_e, L.origin_n] for L in layers]),
            pix=np.array([L.pix for L in layers]), cap=CAP, min_seas=v.min_seas, min_nights_2s=v.min_nights_2s, pen_2s=v.pen_2s,
            dist_pen_k=v.dist_pen_k), strict=True):
            ok = ((r["score"] >= 6.0) & (r["e0"] >= box_e[0] - 5.0) & (r["e0"] <= box_e[1] + 5.0)
                  & (r["n0"] >= box_n[0] - 5.0) & (r["n0"] <= box_n[1] + 5.0))
            r = r[ok]
            w = u * float(s2_common.ESCAPE) * r["inv_d"].astype(float) ** 1.5 / ARC
            linked += _dedup_candidates_grid([dict(score=float(x["score"]), e0=float(x["e0"]), n0=float(x["n0"]), dist_au=1.0 / float(x["inv_d"]),
                                                   ve=float(x["ve"]), vn=float(x["vn"]), w=float(y)) for x, y in zip(r, w)], radius=2.5)
    found = [c for c in refit(linked, layers, cfg, nights, box_e, box_n, d_min, d_max) if c["score"] >= 6.0]
    kept = _dedup_candidates_grid(found + [dict(c, w=0.0) for c in one], radius=2.5)
    if kept:
        ra, dec = s2_common.tangent_sky(tile_ra, tile_dec, np.array([c["e0"] for c in kept]), np.array([c["n0"] for c in kept]))
        for c, a, d in zip(kept, ra, dec, strict=True):
            c["ra"], c["dec"] = float(a), float(d)
    return kept


def unmasked(cfg: V18Config) -> V18Config:
    return replace(cfg, v17=replace(cfg.v17, static_mask=False))


def mask_settings(cfg: V18Config) -> dict | None:
    v17 = cfg.v17
    return dict(z_thr=v17.static_z_thr, dilate_px=v17.static_dilate_px, var_slack=v17.static_var_slack) if v17.static_mask else None
