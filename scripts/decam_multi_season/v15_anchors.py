"""Multi-season linker that can start from any season, not only 2016.

v13 finds starting points in 2016 and extends them to the other seasons. An object that fell in a
chip gap in 2016 is then lost, however bright it was in other years. Here each chosen season gives
its own starting points. The GPU linker is the one v13 uses, with the time origin moved to that
season, and every path is carried back to the same reference date before the lists are merged.
"""

from __future__ import annotations

import math

import numpy as np
import sys
from pathlib import Path
sys.path.insert(0, str(next(p for p in Path(__file__).resolve().parents if p.name == "scripts")))
import codepaths; codepaths.add()  # noqa: E401,E402

from decam_multi_season import v13_gpu
from decam_multi_season.v13_multiseason import CAP, SeasonLayer, _extract_anchor_seeds, _offsets_custom, s2_common

DEFAULT_D_MIN, DEFAULT_D_MAX = 180.0, 2000.0
INV_MIN, INV_MAX = 1.0 / DEFAULT_D_MAX, 1.0 / DEFAULT_D_MIN
ESC = 1.03 * float(s2_common.ESCAPE)
ANCHORS = (2, 3)  # 2016 and 2017
MERGE = 2.5  # arcsec


def _season(layers: list[SeasonLayer], season: int) -> SeasonLayer | None:
    for L in layers:
        m = np.asarray(L.season_ids) == season
        if m.any():
            return SeasonLayer(L.name, L.mjd[m], L.psi[m], L.phi[m], L.origin_e, L.origin_n, L.pix, L.season_ids[m])
    return None


def reaches_box(se, sn, up, uq, slope_norm, s_hat, p_hat, par_ref, dt_ref, box, slack: float = 40.0,
                inv_min: float = INV_MIN, inv_max: float = INV_MAX) -> np.ndarray:
    """Which starting points can be inside the box on the reference date, for some allowed distance."""
    inv = np.linspace(inv_min, inv_max, 60)
    vp = up[:, None] - inv * slope_norm
    ok = np.hypot(np.maximum(np.abs(vp) - 0.125, 0), np.maximum(np.abs(uq[:, None]) - 0.12, 0)) <= ESC * inv**1.5
    e = se[:, None] + inv * par_ref[0] + (vp * s_hat[0] + uq[:, None] * p_hat[0]) * dt_ref
    n = sn[:, None] + inv * par_ref[1] + (vp * s_hat[1] + uq[:, None] * p_hat[1]) * dt_ref
    (e0, e1), (n0, n1) = box
    return (ok & (e > e0 - slack) & (e < e1 + slack) & (n > n0 - slack) & (n < n1 + slack)).any(1)


def link_from(layers, season, anti, seed_thr, seeds_per_arcmin2, tile_ra, tile_dec, ref_mjd, box, tol=1.5,
              d_min: float = DEFAULT_D_MIN, d_max: float = DEFAULT_D_MAX, reuse_pyramid: bool = False) -> list[dict]:
    anchor = _season(layers, season)
    if anchor is None or len(anchor.mjd) < 3:
        return []
    inv_min, inv_max = 1.0 / d_max, 1.0 / d_min
    ref_s = float(ref_mjd) if abs(np.mean(anchor.mjd) - ref_mjd) < 60 else 0.5 * float(anchor.mjd.min() + anchor.mjd.max())
    kw = dict(anti_parallax=anti, tile_ra=tile_ra, tile_dec=tile_dec, ref_mjd=ref_mjd)
    dt_ref = float(ref_mjd - ref_s)
    unit = lambda mjd: _offsets_custom(np.atleast_1d(mjd), ref_s, 1 / 500, (0.0, 0.0), **kw) * 500.0  # noqa: E731
    par_ref = unit(ref_mjd)[0]
    if dt_ref == 0.0:
        seed_box = box
    else:
        h, w = anchor.psi.shape[1:]
        half_e, half_n = 0.5 * w * anchor.pix, 0.5 * h * anchor.pix
        v_esc_max = ESC * (inv_max ** 1.5)
        drift = v_esc_max * abs(dt_ref) + 20.0
        par_e = (inv_min * par_ref[0], inv_max * par_ref[0])
        par_n = (inv_min * par_ref[1], inv_max * par_ref[1])
        seed_box = (
            (max(-half_e, box[0][0] - max(par_e) - drift), min(half_e, box[0][1] - min(par_e) + drift)),
            (max(-half_n, box[1][0] - max(par_n) - drift), min(half_n, box[1][1] - min(par_n) + drift)),
        )
        if seed_box[0][1] <= seed_box[0][0] or seed_box[1][1] <= seed_box[1][0]:
            return []
    area = (seed_box[0][1] - seed_box[0][0]) * (seed_box[1][1] - seed_box[1][0]) / 3600.0
    seeds = _extract_anchor_seeds(anchor, list(range(len(anchor.mjd))), seed_thr, int(seeds_per_arcmin2 * area), ref_s=ref_s,
                                  peak_size=3, step=2, tol=tol, box_e=seed_box[0], box_n=seed_box[1],
                                  d_min=d_min, d_max=d_max, **kw)
    if not seeds:
        return []

    d = anchor.mjd - ref_s
    slope = (d[:, None] * unit(anchor.mjd)).sum(0) / float((d * d).sum())
    slope_norm = float(np.hypot(*slope))
    s_hat = slope / slope_norm
    p_hat = np.array([-s_hat[1], s_hat[0]])
    se, sn, inv, start = (np.array([s[k] for s in seeds]) for k in ("e", "n", "inv_d", "score"))
    u = np.array([[s["ve"], s["vn"]] for s in seeds]) + inv[:, None] * slope
    up, uq = u @ s_hat, u @ p_hat
    if dt_ref != 0.0:
        k = reaches_box(se, sn, up, uq, slope_norm, s_hat, p_hat, par_ref, dt_ref, box,
                        inv_min=inv_min, inv_max=inv_max)
        se, sn, up, uq, start = se[k], sn[k], up[k], uq[k], start[k]
        if not len(se):
            return []

    mjd = np.concatenate([L.mjd for L in layers])
    par = unit(mjd).astype(np.float32)
    score, rem, e, n, inv, ve, vn, n_val, n_seas = v13_gpu.link_seeds_gpu(
        *(np.ascontiguousarray(a, dtype=np.float32) for a in (se, sn, up, uq)), s_hat, p_hat, slope_norm,
        float(s2_common.ESCAPE), inv_min, inv_max, (mjd - ref_s).astype(np.float32), par[:, 0], par[:, 1],
        np.concatenate([L.season_ids for L in layers]).astype(np.int32),
        np.concatenate([np.full(len(L.mjd), i) for i, L in enumerate(layers)]).astype(np.int32),
        np.concatenate([np.arange(len(L.mjd)) for L in layers]).astype(np.int32),
        [L.psi for L in layers], [L.phi for L in layers], np.array([L.origin_e for L in layers], np.float32),
        np.array([L.origin_n for L in layers], np.float32), np.array([L.pix for L in layers], np.float32),
        cap=CAP, reuse_pyramid=reuse_pyramid,
    )
    e0, n0 = e + inv * par_ref[0] + ve * dt_ref, n + inv * par_ref[1] + vn * dt_ref
    (be0, be1), (bn0, bn1) = box
    good = (score >= 6.0) & (e0 >= be0 - 5) & (e0 <= be1 + 5) & (n0 >= bn0 - 5) & (n0 <= bn1 + 5)
    return [dict(score=float(score[i]), rem_snr=round(float(rem[i]), 3), e0=float(e0[i]), n0=float(n0[i]),
                 dist_au=float(1 / inv[i]), ve=float(ve[i]), vn=float(vn[i]), n_nights=int(n_val[i]),
                 n_seasons=int(n_seas[i]), anchor=int(season), start_score=round(float(start[i]), 3)) for i in np.flatnonzero(good)]


def merge(cands: list[dict], radius: float = MERGE) -> list[dict]:
    """Keep the best path within the radius on the reference date."""
    cands = sorted(cands, key=lambda c: (-c["score"], c["e0"], c["n0"]))
    grid: dict[tuple[int, int], list[tuple[float, float]]] = {}
    r2 = radius * radius
    inv_r = 1.0 / radius
    kept: list[dict] = []
    for c in cands:
        e0, n0 = c["e0"], c["n0"]
        cx = math.floor(e0 * inv_r)
        cy = math.floor(n0 * inv_r)
        hit = False
        for dx in (-1, 0, 1):
            for dy in (-1, 0, 1):
                pts = grid.get((cx + dx, cy + dy))
                if not pts:
                    continue
                for ke, kn in pts:
                    de = e0 - ke
                    dn = n0 - kn
                    if de * de + dn * dn < r2:
                        hit = True
                        break
                if hit:
                    break
            if hit:
                break
        if not hit:
            kept.append(c)
            grid.setdefault((cx, cy), []).append((e0, n0))
    return kept


def search(layers, anti=False, anchors=ANCHORS, seed_thr=4.2, seeds_per_arcmin2=260, *, tile_ra, tile_dec, ref_mjd,
           box=((-300.0, 300.0), (-300.0, 300.0)), d_min: float = DEFAULT_D_MIN, d_max: float = DEFAULT_D_MAX) -> list[dict]:
    out = []
    built = False
    for a in anchors:
        got = link_from(layers, a, anti, seed_thr, seeds_per_arcmin2, tile_ra, tile_dec, ref_mjd, box,
                        d_min=d_min, d_max=d_max, reuse_pyramid=built)
        if got:
            built = True
            out.extend(got)
    return merge(out)
