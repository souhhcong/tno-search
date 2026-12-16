"""Idea #1: 5-Season Sub-Threshold Multi-Season Linking on cached E1 t+03+01 (2014-2018, 27 nights)."""

from __future__ import annotations

import ctypes
import json
import math
import os
import subprocess
import sys
import tempfile
import time
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
from functools import lru_cache
from pathlib import Path

import numpy as np
from scipy import ndimage
sys.path.insert(0, str(next(p for p in Path(__file__).resolve().parents if p.name == "scripts")))
import codepaths  # noqa: E402

REPO_ROOT = Path(__file__).resolve().parents[2]
_V9_CODE = str(REPO_ROOT / "scripts" / "common" / "v9" / "code")
codepaths.add()
sys.path.insert(0, _V9_CODE)

for _mod in ("s2_common", "refine", "fast_stack"):
    if _mod in sys.modules and "/v9/code/" not in str(getattr(sys.modules[_mod], "__file__", "")):
        del sys.modules[_mod]

import fast_stack
import refine as refine_mod
import s2_common
from decam_multi_season import v13_gpu
from decam_multi_season.controls import make_derangements
from decam_multi_season.metrics import clopper_pearson, far_threshold, fit_m50
from common.orbits import draw_population

TILE_RA = 8.55632307322822
TILE_DEC = -42.842933333333335
REF_MJD = 57702.0
PIX = 0.5
TARGET_FWHM = 1.6
CAP = 4.0
DEFAULT_D_MIN = 250.0
DEFAULT_D_MAX = 2000.0
PLANET_X2_D_MIN = 180.0

# 5' x 5' common 5-season overlap box in tangent-plane arcsec relative to tile center
BOX_E = (30.0, 330.0)
BOX_N = (-300.0, 0.0)


@dataclass
class SeasonLayer:
    name: str
    mjd: np.ndarray
    psi: np.ndarray
    phi: np.ndarray
    origin_e: float
    origin_n: float
    pix: float
    season_ids: np.ndarray  # integer year/season ID per night


def _season_id_from_mjd(mjd: np.ndarray) -> np.ndarray:
    """Assign integer season index (0=2014, 1=2015, 2=2016, 3=2017, 4=2018)."""
    return np.floor((np.asarray(mjd) - 56800.0) / 365.25).astype(int)


def load_5season_e1() -> list[SeasonLayer]:
    """Load all 27 cached nights across 2014-2018 for E1 t+03+01."""
    p16 = REPO_ROOT / "data" / "common" / "field_runs" / "e1" / "tiles" / "t+03+01" / "seed_0" / "nightly.npz"
    padj = REPO_ROOT / "data" / "decam_single_season" / "cross_season" / "t+03+01_0" / "adjacent" / "nightly.npz"
    pres = REPO_ROOT / "data" / "decam_single_season" / "cross_season" / "t+03+01_0" / "reserve" / "nightly.npz"
    madj = json.loads((REPO_ROOT / "data" / "decam_single_season" / "cross_season" / "t+03+01_0_adjacent.json").read_text())
    mres = json.loads((REPO_ROOT / "data" / "decam_single_season" / "cross_season" / "t+03+01_0_reserve.json").read_text())

    layers: list[SeasonLayer] = []
    for name, path, origin in [
        ("2016", p16, [0.0, 0.0]),
        ("15_17", padj, madj["origin"]),
        ("14_18", pres, mres["origin"]),
    ]:
        with np.load(path) as z:
            mjd = z["mjd"].copy()
            layers.append(
                SeasonLayer(
                    name=name,
                    mjd=mjd,
                    psi=z["psi"].copy(),
                    phi=z["phi"].copy(),
                    origin_e=float(origin[0]),
                    origin_n=float(origin[1]),
                    pix=float(z["pix"]),
                    season_ids=_season_id_from_mjd(mjd),
                )
            )
    return layers


def _copy_layers(layers: list[SeasonLayer]) -> list[SeasonLayer]:
    return [
        SeasonLayer(
            name=L.name,
            mjd=L.mjd.copy(),
            psi=L.psi.copy(),
            phi=L.phi.copy(),
            origin_e=L.origin_e,
            origin_n=L.origin_n,
            pix=L.pix,
            season_ids=L.season_ids.copy(),
        )
        for L in layers
    ]


def _en_to_xy(L: SeasonLayer, e: np.ndarray, n: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Convert tangent-plane (e, n) arcsec about tile center to (x, y) pixels in layer L."""
    h, w = L.psi.shape[1], L.psi.shape[2]
    cx, cy = w / 2.0 - 0.5, h / 2.0 - 0.5
    x = cx - (np.asarray(e) - L.origin_e) / L.pix
    y = cy + (np.asarray(n) - L.origin_n) / L.pix
    return x, y


def _radec_to_en(ra: np.ndarray, dec: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    from astropy.wcs import WCS

    w = WCS(naxis=2)
    w.wcs.ctype = ["RA---TAN", "DEC--TAN"]
    w.wcs.crval = [TILE_RA, TILE_DEC]
    w.wcs.crpix = [1.0, 1.0]
    w.wcs.cdelt = [-1.0 / 3600.0, 1.0 / 3600.0]
    x, y = w.all_world2pix(ra, dec, 0)
    return -np.asarray(x), np.asarray(y)


def inject_5season_fakes(
    layers: list[SeasonLayer],
    n_fakes: int = 200,
    seed: int = 20270501,
    mag_range: tuple[float, float] = (23.5, 26.5),
    dist_range: tuple[float, float] = (DEFAULT_D_MIN, DEFAULT_D_MAX),
) -> tuple[list[SeasonLayer], list[dict]]:
    """Inject N realistic 5-year Keplerian faint objects into the 27-night real-sky matched-filter maps."""
    all_mjds = np.concatenate([L.mjd for L in layers])
    exp_keys = [f"n_{i}" for i in range(len(all_mjds))]
    bands = ["r"] * len(all_mjds)

    # Draw population centered at the 5' x 5' overlap box center (+180", -150")
    e_c = 0.5 * (BOX_E[0] + BOX_E[1])
    n_c = 0.5 * (BOX_N[0] + BOX_N[1])
    ra_c, dec_c = s2_common.tangent_sky(TILE_RA, TILE_DEC, e_c, n_c)

    pop = draw_population(
        n=n_fakes,
        field_ra=float(ra_c),
        field_dec=float(dec_c),
        mjd_ref=REF_MJD,
        exp_keys=exp_keys,
        mjds=all_mjds,
        bands=bands,
        seed=seed,
        box_arcmin=4.0,
        mag_range=mag_range,
        dist_range=dist_range,
        dist_mode="log",
        color_mode="flat",
        rotation_mode="realistic",
        astrom_jitter_arcsec=0.04,
    )

    out_layers = _copy_layers(layers)
    # Matched-filter autocorrelation PSF width: sqrt(2) * sigma_psf
    sig_auto = np.sqrt(2.0) * (TARGET_FWHM / 2.354820045) / PIX
    rad = int(np.ceil(3.5 * sig_auto))
    yy, xx = np.mgrid[-rad : rad + 1, -rad : rad + 1]

    truth_rows = []
    offset_idx = 0
    layer_slices = []
    for L in out_layers:
        layer_slices.append((offset_idx, offset_idx + len(L.mjd)))
        offset_idx += len(L.mjd)

    for f in pop["fakes"]:
        ras = np.array([f["exposures"][k][0] for k in exp_keys], dtype=float)
        decs = np.array([f["exposures"][k][1] for k in exp_keys], dtype=float)
        mags = np.array([f["exposures"][k][2] for k in exp_keys], dtype=float)
        es, ns = _radec_to_en(ras, decs)
        e0, n0 = _radec_to_en(np.array([f["ra0"]]), np.array([f["dec0"]]))
        e0, n0 = float(e0[0]), float(n0[0])

        covered_nights = 0
        covered_seasons = set()
        for L, (s0, s1) in zip(out_layers, layer_slices):
            xs, ys = _en_to_xy(L, es[s0:s1], ns[s0:s1])
            h, w = L.psi.shape[1], L.psi.shape[2]
            for k in range(len(L.mjd)):
                x, y = float(xs[k]), float(ys[k])
                ix, iy = int(round(x)), int(round(y))
                if not (rad <= ix < w - rad and rad <= iy < h - rad):
                    continue
                if L.phi[k, iy, ix] <= 0 or not np.isfinite(L.phi[k, iy, ix]):
                    continue
                covered_nights += 1
                covered_seasons.add(int(L.season_ids[k]))
                flux = 10.0 ** (-0.4 * (float(mags[s0 + k]) - 25.0))
                dx, dy = x - ix, y - iy
                kern = np.exp(-0.5 * ((xx - dx) ** 2 + (yy - dy) ** 2) / (sig_auto * sig_auto))
                sl = np.s_[iy - rad : iy + rad + 1, ix - rad : ix + rad + 1]
                # Matched filter response: E[psi(r)] = F * phi(r) * autocorrelation(r)
                L.psi[k][sl] += (flux * kern * L.phi[k][sl]).astype(np.float32)

        truth_rows.append(
            dict(
                id=int(f["id"]),
                e0=e0,
                n0=n0,
                dist_au=float(f["dist_au"]),
                ve=float(f["ve"]),
                vn=float(f["vn"]),
                mag_r=float(f["mag_r"]),
                rot_amp=float(f["rot_amp"]),
                covered_nights=covered_nights,
                covered_seasons=len(covered_seasons),
            )
        )
    return out_layers, truth_rows


def _get_earth_xyz(anti_parallax: bool, ref_mjd: float = REF_MJD) -> callable:
    orig = s2_common.earth_xyz
    if not anti_parallax:
        return orig
    e_ref = orig(ref_mjd)[0]
    return lambda mjd: 2.0 * e_ref - orig(mjd)


def _offsets_custom(
    mjds: np.ndarray,
    ref: float,
    inv_d: float,
    v_orb: tuple[float, float],
    anti_parallax: bool,
    tile_ra: float = TILE_RA,
    tile_dec: float = TILE_DEC,
    ref_mjd: float = REF_MJD,
) -> np.ndarray:
    orig = s2_common.earth_xyz
    s2_common.earth_xyz = _get_earth_xyz(anti_parallax, ref_mjd=ref_mjd)
    try:
        return s2_common.offsets(mjds, ref, inv_d, v_orb, tile_ra, tile_dec)
    finally:
        s2_common.earth_xyz = orig


@lru_cache(None)
def _load_v13_kernel():
    with tempfile.TemporaryDirectory() as tmp:
        lib_path = Path(tmp) / "v13_kernel.so"
        src = Path(__file__).with_name("v13_kernel.c")
        subprocess.run(
            [os.getenv("CC", "cc"), "-O3", "-ffast-math", "-shared", "-fPIC", str(src), "-o", str(lib_path), "-lm"],
            check=True,
        )
        lib = ctypes.CDLL(str(lib_path))

    f32p = np.ctypeslib.ndpointer(dtype=np.float32, flags="C_CONTIGUOUS")
    f64p = np.ctypeslib.ndpointer(dtype=np.float64, flags="C_CONTIGUOUS")
    i32p = np.ctypeslib.ndpointer(dtype=np.int32, flags="C_CONTIGUOUS")
    vp_p = ctypes.POINTER(ctypes.c_void_p)

    lib.link_seed_batch.argtypes = [
        ctypes.c_int, ctypes.c_int,
        f32p, f32p, f32p, f32p,
        ctypes.c_float, ctypes.c_float, ctypes.c_float, ctypes.c_float,
        ctypes.c_float, ctypes.c_float, ctypes.c_float, ctypes.c_float,
        ctypes.c_int,
        f32p, f32p, f32p,
        i32p, i32p, i32p,
        f32p, f32p, f32p, f32p, f32p, f32p,
        i32p, i32p, f32p, f32p, f32p,
        f32p, f32p, f32p, f32p, f32p, f32p,
        i32p, i32p, f32p,
        f32p, f32p, f32p, f32p, f32p, f32p, f32p,
        i32p, i32p,
    ]
    lib.link_seed_batch.restype = None
    lib.refine_and_vet_batch.argtypes = [
        ctypes.c_int,
        f64p, f64p, f64p, f64p, f64p, f64p,
        ctypes.c_int, f32p, f32p, f32p, i32p, i32p,
        ctypes.c_int, vp_p, vp_p, i32p, i32p, f32p, f32p, f32p,
        ctypes.c_double, ctypes.c_double, ctypes.c_double, ctypes.c_double, ctypes.c_double,
        ctypes.c_int, ctypes.c_double,
        ctypes.c_int, ctypes.c_double,
        ctypes.c_int, ctypes.c_double,
        f64p, f64p, f64p, f64p, f64p, i32p,
    ]
    lib.refine_and_vet_batch.restype = None
    return lib


def grid_tracks_range(
    mjd: np.ndarray,
    ref: float,
    pixel: float,
    spacing: float,
    parallax=None,
    d_min: float = DEFAULT_D_MIN,
    d_max: float = DEFAULT_D_MAX,
):
    """Deduplicate integer paths over [d_min, d_max] AU, retaining the first physical model for each."""
    dt = mjd - ref
    dv = spacing / np.max(np.abs(dt))
    dinv = spacing / np.abs(s2_common.offsets(mjd, ref, 1.0)).max()
    invs = np.arange(1.0 / d_max, 1.0 / d_min + 1e-12, dinv)
    paths, params, models = [], [], []
    for inv in invs:
        vmax = float(s2_common.escape_speed(inv))
        m = int(np.ceil(vmax / dv))
        vs = np.arange(-m, m + 1) * dv
        base = s2_common.offsets(mjd, ref, inv) if parallax is None else parallax(inv)
        east, north = base.T[:, None, :] + vs[None, :, None] * dt

        def unique_axis(a):
            q = np.rint(a / pixel).astype(np.int32)
            ids = np.sort(np.unique(q, axis=0, return_index=True)[1])
            return q[ids], ids

        _dx, i = unique_axis(-east)
        _dy, j = unique_axis(north)
        u, v = np.indices((len(i), len(j))).reshape(2, -1)
        bound = np.hypot(vs[i[u]], vs[j[v]]) <= vmax + dv / 2
        u, v = u[bound], v[bound]
        vxy = np.column_stack((vs[i[u]], vs[j[v]]))
        vxy *= np.minimum(1.0, vmax / np.maximum(np.linalg.norm(vxy, axis=1), 1e-30))[:, None]
        model = (base.T + vxy[:, :, None] * dt) * np.array([[-1.0], [1.0]])
        paths.append(np.rint(model / pixel).astype(np.int32))
        params.append(np.column_stack((np.full(len(u), inv), vxy)))
        models.append(model)
    paths = np.concatenate(paths)
    records = paths.reshape(len(paths), -1).view(np.dtype((np.void, paths[0].nbytes)))
    keep = np.sort(np.unique(records, return_index=True)[1])
    return paths[keep], np.concatenate(params)[keep], np.concatenate(models)[keep]


@lru_cache(maxsize=64)
def _cached_grid_tracks(
    mjd_tuple: tuple[float, ...],
    ref_s: float,
    pix_s: float,
    tol: float,
    anti_parallax: bool,
    tile_ra: float = TILE_RA,
    tile_dec: float = TILE_DEC,
    ref_mjd: float = REF_MJD,
    d_min: float = DEFAULT_D_MIN,
    d_max: float = DEFAULT_D_MAX,
):
    mjd_s = np.array(mjd_tuple, dtype=float)
    orig_earth = s2_common.earth_xyz
    s2_common.earth_xyz = _get_earth_xyz(anti_parallax, ref_mjd=ref_mjd)
    try:
        return grid_tracks_range(
            mjd_s,
            ref_s,
            pix_s,
            tol,
            lambda inv: s2_common.offsets(mjd_s, ref_s, inv, (0.0, 0.0), tile_ra, tile_dec),
            d_min=d_min,
            d_max=d_max,
        )
    finally:
        s2_common.earth_xyz = orig_earth


def _extract_anchor_seeds(
    L: SeasonLayer,
    night_idx: list[int],
    seed_thr: float,
    max_seeds: int,
    anti_parallax: bool,
    ref_s: float | None = None,
    peak_size: int = 5,
    full_map: bool = False,
    step: int = 2,
    tol: float = 1.25,
    device: str = "auto",
    tile_ra: float = TILE_RA,
    tile_dec: float = TILE_DEC,
    ref_mjd: float = REF_MJD,
    box_e: tuple[float, float] = BOX_E,
    box_n: tuple[float, float] = BOX_N,
    d_min: float = DEFAULT_D_MIN,
    d_max: float = DEFAULT_D_MAX,
) -> list[dict]:
    """Run fast C grid scan on one anchor season (zero-padded so no edge clipping occurs)."""
    mjd_s = L.mjd[night_idx]
    if ref_s is None:
        ref_s = float(0.5 * (mjd_s.min() + mjd_s.max()))
    h_full, w_full = L.psi.shape[1], L.psi.shape[2]
    h_s = (h_full + step - 1) // step
    w_s = (w_full + step - 1) // step

    if full_map:
        phi_sub = L.phi[night_idx, ::step, ::step]
        cov = (np.isfinite(phi_sub) & (phi_sub > 0)).sum(axis=0) >= 4
        if not np.any(cov):
            return []
        ys_c, xs_c = np.nonzero(cov)
        x0, x1 = int(xs_c.min()), int(xs_c.max()) + 1
        y0, y1 = int(ys_c.min()), int(ys_c.max()) + 1
    else:
        x_e1, y_n0 = _en_to_xy(L, box_e[1], box_n[0])
        x_e0, y_n1 = _en_to_xy(L, box_e[0], box_n[1])
        x0 = max(0, int(np.floor(min(x_e0, x_e1) / step)))
        x1 = min(w_s, int(np.ceil(max(x_e0, x_e1) / step)))
        y0 = max(0, int(np.floor(min(y_n0, y_n1) / step)))
        y1 = min(h_s, int(np.ceil(max(y_n0, y_n1) / step)))
    bw, bh = x1 - x0, y1 - y0
    if bw <= 0 or bh <= 0:
        return []

    offs, params, _ = _cached_grid_tracks(
        tuple(float(m) for m in mjd_s), float(ref_s), float(step * L.pix), float(tol), bool(anti_parallax),
        round(float(tile_ra), 6), round(float(tile_dec), 6), float(ref_mjd), float(d_min), float(d_max),
    )
    eff_thr = float(seed_thr)
    if len(offs) > 51000:
        eff_thr = math.sqrt(eff_thr * eff_thr + 2.0 * math.log(len(offs) / 51000.0))

    use_gpu = v13_gpu.use_gpu(device)
    if use_gpu:
        all_nights = (len(night_idx) == L.psi.shape[0] and list(night_idx) == list(range(L.psi.shape[0])))
        psi_in = L.psi if all_nights else np.ascontiguousarray(L.psi[night_idx], dtype=np.float32)
        phi_in = L.phi if all_nights else np.ascontiguousarray(L.phi[night_idx], dtype=np.float32)
        best, arg = v13_gpu.scan_anchor_gpu(
            psi_in, phi_in, offs, x0, y0, bw, bh, step=step, cap=CAP, floor=max(eff_thr - 0.1, 0.0),
        )
    else:
        psi_s = L.psi[night_idx, ::step, ::step]
        phi_s = L.phi[night_idx, ::step, ::step]
        p_prep, f_prep = fast_stack.prepare(psi_s, phi_s, CAP)
        mx_x = int(np.abs(offs[:, 0, :]).max()) + 1
        mx_y = int(np.abs(offs[:, 1, :]).max()) + 1
        p_pad = np.ascontiguousarray(np.pad(p_prep, ((0, 0), (mx_y, mx_y), (mx_x, mx_x))), dtype=np.float32)
        f_pad = np.ascontiguousarray(np.pad(f_prep, ((0, 0), (mx_y, mx_y), (mx_x, mx_x))), dtype=np.float32)
        res = fast_stack.search(p_pad, f_pad, offs, x0 + mx_x, y0 + mx_y, bw, bh, threads=8)
        best, arg = res[1]
    mxf = ndimage.maximum_filter(best, size=peak_size)
    yy, xx = np.nonzero((best == mxf) & (best >= eff_thr))
    order = np.argsort(best[yy, xx])[::-1][:max_seeds]

    h_full, w_full = L.psi.shape[1], L.psi.shape[2]
    cx, cy = w_full / 2.0 - 0.5, h_full / 2.0 - 0.5
    seeds = []
    for i in order:
        py, px = int(yy[i]), int(xx[i])
        t = int(arg[py, px])
        xf = (x0 + px) * step
        yf = (y0 + py) * step
        e_s = L.origin_e + (cx - xf) * L.pix
        n_s = L.origin_n + (yf - cy) * L.pix
        seeds.append(
            dict(
                score=float(best[py, px]),
                e=float(e_s),
                n=float(n_s),
                inv_d=float(params[t, 0]),
                ve=float(params[t, 1]),
                vn=float(params[t, 2]),
                ref_s=ref_s,
                mjd_s=mjd_s,
            )
        )
    return seeds


def search_single_season_2016(
    layers: list[SeasonLayer],
    anti_parallax: bool = False,
    device: str = "auto",
    d_min: float = DEFAULT_D_MIN,
    d_max: float = DEFAULT_D_MAX,
) -> list[dict]:
    """Baseline: single-season 2016 V10 search inside the 5' x 5' overlap box at exact REF_MJD."""
    L16 = layers[0]
    seeds = _extract_anchor_seeds(
        L16, list(range(len(L16.mjd))), seed_thr=5.0, max_seeds=2000, anti_parallax=anti_parallax, ref_s=REF_MJD, peak_size=7, device=device,
        d_min=d_min, d_max=d_max,
    )
    return [dict(score=s["score"], e0=s["e"], n0=s["n"], dist_au=1.0 / s["inv_d"], ve=s["ve"], vn=s["vn"]) for s in seeds]


def _filter_morph_5season(
    kept: list[dict],
    layers: list[SeasonLayer],
    tile_ra: float,
    tile_dec: float,
    ref_mjd: float,
    anti_parallax: bool,
    max_check: int = 120,
) -> list[dict]:
    """Fast 2D stacked-PSF morphology veto on top candidates (extracts 21x21 patches directly)."""
    from decam_multi_season.v11_algos import morphology_check

    all_mjd = np.concatenate([L.mjd for L in layers])
    rad = 10
    passed: list[dict] = []
    for c in kept[:max_check]:
        par = _offsets_custom(
            all_mjd, ref_mjd, 1.0 / c["dist_au"], (c["ve"], c["vn"]),
            anti_parallax=anti_parallax, tile_ra=tile_ra, tile_dec=tile_dec, ref_mjd=ref_mjd,
        )
        es = c["e0"] + par[:, 0]
        ns = c["n0"] + par[:, 1]
        stamps_p, stamps_f = [], []
        col = 0
        for L in layers:
            nl = len(L.mjd)
            xs, ys = _en_to_xy(L, es[col : col + nl], ns[col : col + nl])
            h, w = L.psi.shape[1], L.psi.shape[2]
            for k in range(nl):
                ix, iy = int(round(float(xs[k]))), int(round(float(ys[k])))
                if rad <= ix < w - rad and rad <= iy < h - rad:
                    p_sub = L.psi[k, iy - rad : iy + rad + 1, ix - rad : ix + rad + 1]
                    f_sub = L.phi[k, iy - rad : iy + rad + 1, ix - rad : ix + rad + 1]
                    if np.isfinite(f_sub[rad, rad]) and f_sub[rad, rad] > 0:
                        ok = np.isfinite(p_sub) & np.isfinite(f_sub) & (f_sub > 0)
                        fc = np.where(ok, f_sub, 0.0).astype(np.float32)
                        lim = CAP * np.sqrt(fc)
                        pc = np.clip(np.where(ok, p_sub, 0.0), -lim, lim).astype(np.float32)
                        stamps_p.append(pc)
                        stamps_f.append(fc)
            col += nl
        if len(stamps_p) < 5:
            continue
        sp_arr = np.asarray(stamps_p, dtype=np.float32)
        sf_arr = np.asarray(stamps_f, dtype=np.float32)
        xy_c = np.vstack([np.full(len(sp_arr), rad), np.full(len(sp_arr), rad)])
        morph = morphology_check(sp_arr, sf_arr, xy_c, pix=0.5, fwhm=1.6, min_nights=5)
        if not morph["morph_rejected"]:
            passed.append(c)
    return passed


def _dedup_candidates_grid(candidates: list[dict], radius: float = 2.5) -> list[dict]:
    """Spatial-hash non-maximum suppression keeping highest-score candidate within radius."""
    candidates.sort(key=lambda c: (-c["score"], c["e0"], c["n0"]))
    grid: dict[tuple[int, int], list[tuple[float, float]]] = {}
    r2 = radius * radius
    inv_r = 1.0 / radius
    kept: list[dict] = []
    for c in candidates:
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


def _refine_and_vet_5season(
    kept: list[dict],
    layers: list[SeasonLayer],
    dt_all: np.ndarray,
    par_e: np.ndarray,
    par_n: np.ndarray,
    box_e: tuple[float, float],
    box_n: tuple[float, float],
    bg_slack: float | None = 0.5,
    mad_slack: float | None = 1.5,
    uncapped_refit: bool = True,
    min_score: float = 7.2,
) -> list[dict]:
    """Subtract local stacked-annulus pedestal, penalize noisy patches, and snap bright CAP-clipped peaks."""
    if not kept or (bg_slack is None and mad_slack is None and not uncapped_refit):
        return kept
    vet_idx = [i for i, c in enumerate(kept) if c["score"] >= min_score]
    if not vet_idx:
        return kept

    n_vet = len(vet_idx)
    cand_score = np.ascontiguousarray([kept[i]["score"] for i in vet_idx], dtype=np.float64)
    cand_e0 = np.ascontiguousarray([kept[i]["e0"] for i in vet_idx], dtype=np.float64)
    cand_n0 = np.ascontiguousarray([kept[i]["n0"] for i in vet_idx], dtype=np.float64)
    cand_dist = np.ascontiguousarray([kept[i]["dist_au"] for i in vet_idx], dtype=np.float64)
    cand_ve = np.ascontiguousarray([kept[i]["ve"] for i in vet_idx], dtype=np.float64)
    cand_vn = np.ascontiguousarray([kept[i]["vn"] for i in vet_idx], dtype=np.float64)

    psis = [np.ascontiguousarray(L.psi, dtype=np.float32) for L in layers]
    phis = [np.ascontiguousarray(L.phi, dtype=np.float32) for L in layers]
    n_layers = len(layers)
    psi_ptrs = (ctypes.c_void_p * n_layers)(*(a.ctypes.data for a in psis))
    phi_ptrs = (ctypes.c_void_p * n_layers)(*(a.ctypes.data for a in phis))
    hs = np.ascontiguousarray([a.shape[1] for a in psis], dtype=np.int32)
    ws = np.ascontiguousarray([a.shape[2] for a in psis], dtype=np.int32)
    orig_es = np.ascontiguousarray([L.origin_e for L in layers], dtype=np.float32)
    orig_ns = np.ascontiguousarray([L.origin_n for L in layers], dtype=np.float32)
    pixs = np.ascontiguousarray([L.pix for L in layers], dtype=np.float32)

    dt_f = np.ascontiguousarray(dt_all, dtype=np.float32)
    pe_f = np.ascontiguousarray(par_e, dtype=np.float32)
    pn_f = np.ascontiguousarray(par_n, dtype=np.float32)
    layer_id = np.ascontiguousarray(
        np.concatenate([np.full(len(L.mjd), li, dtype=np.int32) for li, L in enumerate(layers)]),
        dtype=np.int32,
    )
    night_in_layer = np.ascontiguousarray(
        np.concatenate([np.arange(len(L.mjd), dtype=np.int32) for L in layers]),
        dtype=np.int32,
    )

    out_score = np.empty(n_vet, dtype=np.float64)
    out_ring_med = np.empty(n_vet, dtype=np.float64)
    out_ring_mad = np.empty(n_vet, dtype=np.float64)
    out_e0 = np.empty(n_vet, dtype=np.float64)
    out_n0 = np.empty(n_vet, dtype=np.float64)
    out_vetted = np.empty(n_vet, dtype=np.int32)

    lib = _load_v13_kernel()
    n_threads = min(8, n_vet // 64) if n_vet >= 128 else 1
    if n_threads <= 1:
        lib.refine_and_vet_batch(
            n_vet,
            cand_score, cand_e0, cand_n0, cand_dist, cand_ve, cand_vn,
            len(dt_f), dt_f, pe_f, pn_f, layer_id, night_in_layer,
            n_layers, psi_ptrs, phi_ptrs, hs, ws, orig_es, orig_ns, pixs,
            float(CAP), float(box_e[0]), float(box_e[1]), float(box_n[0]), float(box_n[1]),
            1 if bg_slack is not None else 0, float(bg_slack or 0.0),
            1 if mad_slack is not None else 0, float(mad_slack or 0.0),
            1 if uncapped_refit else 0, float(min_score),
            out_score, out_ring_med, out_ring_mad, out_e0, out_n0, out_vetted,
        )
    else:
        edges = np.linspace(0, n_vet, n_threads + 1, dtype=int)

        def _vet_chunk(s0: int, s1: int) -> None:
            cs = np.ascontiguousarray(cand_score[s0:s1])
            ce = np.ascontiguousarray(cand_e0[s0:s1])
            cn = np.ascontiguousarray(cand_n0[s0:s1])
            cd = np.ascontiguousarray(cand_dist[s0:s1])
            cve = np.ascontiguousarray(cand_ve[s0:s1])
            cvn = np.ascontiguousarray(cand_vn[s0:s1])
            os_c = np.empty(s1 - s0, dtype=np.float64)
            orm_c = np.empty(s1 - s0, dtype=np.float64)
            orad_c = np.empty(s1 - s0, dtype=np.float64)
            oe_c = np.empty(s1 - s0, dtype=np.float64)
            on_c = np.empty(s1 - s0, dtype=np.float64)
            ov_c = np.empty(s1 - s0, dtype=np.int32)
            lib.refine_and_vet_batch(
                s1 - s0,
                cs, ce, cn, cd, cve, cvn,
                len(dt_f), dt_f, pe_f, pn_f, layer_id, night_in_layer,
                n_layers, psi_ptrs, phi_ptrs, hs, ws, orig_es, orig_ns, pixs,
                float(CAP), float(box_e[0]), float(box_e[1]), float(box_n[0]), float(box_n[1]),
                1 if bg_slack is not None else 0, float(bg_slack or 0.0),
                1 if mad_slack is not None else 0, float(mad_slack or 0.0),
                1 if uncapped_refit else 0, float(min_score),
                os_c, orm_c, orad_c, oe_c, on_c, ov_c,
            )
            out_score[s0:s1] = os_c
            out_ring_med[s0:s1] = orm_c
            out_ring_mad[s0:s1] = orad_c
            out_e0[s0:s1] = oe_c
            out_n0[s0:s1] = on_c
            out_vetted[s0:s1] = ov_c

        with ThreadPoolExecutor(max_workers=n_threads) as pool:
            futs = [pool.submit(_vet_chunk, int(edges[t]), int(edges[t + 1])) for t in range(n_threads)]
            for fut in futs:
                fut.result()

    for j, idx in enumerate(vet_idx):
        c = kept[idx]
        if out_vetted[j]:
            c["raw_score"] = float(cand_score[j])
            c["ring_med"] = round(float(out_ring_med[j]), 3)
            c["ring_mad"] = round(float(out_ring_mad[j]), 3)
            c["score"] = float(out_score[j])
        c["e0"] = float(out_e0[j])
        c["n0"] = float(out_n0[j])
    return kept


def search_5season_v13(
    layers: list[SeasonLayer],
    anti_parallax: bool = False,
    seed_thr: float = 4.2,
    max_seeds: int = 6500,
    device: str = "auto",
    tile_ra: float = TILE_RA,
    tile_dec: float = TILE_DEC,
    ref_mjd: float = REF_MJD,
    box_e: tuple[float, float] = BOX_E,
    box_n: tuple[float, float] = BOX_N,
    apply_morph: bool = False,
    d_min: float = DEFAULT_D_MIN,
    d_max: float = DEFAULT_D_MAX,
    bg_slack: float | None = 0.5,
    mad_slack: float | None = 1.5,
    uncapped_refit: bool = True,
) -> list[dict]:
    """Idea #1: Hierarchical 2016-seed -> 27-night coherent linker (Metal GPU or C CPU)."""
    use_gpu = v13_gpu.use_gpu(device)
    L16 = layers[0]
    m16 = L16.mjd
    seeds = _extract_anchor_seeds(
        L16,
        list(range(len(m16))),
        seed_thr=seed_thr,
        max_seeds=max_seeds,
        anti_parallax=anti_parallax,
        ref_s=ref_mjd,
        peak_size=3,
        full_map=False,
        step=2,
        tol=1.5,
        device=device,
        tile_ra=tile_ra,
        tile_dec=tile_dec,
        ref_mjd=ref_mjd,
        box_e=box_e,
        box_n=box_n,
        d_min=d_min,
        d_max=d_max,
    )
    if not seeds:
        return []

    par16 = _offsets_custom(m16, ref_mjd, 1.0 / 500.0, (0.0, 0.0), anti_parallax, tile_ra=tile_ra, tile_dec=tile_dec, ref_mjd=ref_mjd) * 500.0
    dt16 = m16 - ref_mjd
    slope16 = (dt16[:, None] * par16).sum(0) / max(float((dt16 * dt16).sum()), 1e-9)
    slope_norm = float(np.linalg.norm(slope16))
    s_hat = slope16 / max(slope_norm, 1e-9)
    p_hat = np.array([-s_hat[1], s_hat[0]], dtype=np.float64)

    n_seeds = len(seeds)
    se = np.ascontiguousarray([s["e"] for s in seeds], dtype=np.float32)
    sn = np.ascontiguousarray([s["n"] for s in seeds], dtype=np.float32)
    u_e = np.array([s["ve"] + s["inv_d"] * slope16[0] for s in seeds], dtype=np.float64)
    u_n = np.array([s["vn"] + s["inv_d"] * slope16[1] for s in seeds], dtype=np.float64)
    su_par = np.ascontiguousarray(u_e * s_hat[0] + u_n * s_hat[1], dtype=np.float32)
    su_perp = np.ascontiguousarray(u_e * p_hat[0] + u_n * p_hat[1], dtype=np.float32)
    bright_idx = np.flatnonzero(np.array([s["score"] >= 6.5 for s in seeds], dtype=bool))
    if len(bright_idx):
        se = np.ascontiguousarray(np.concatenate([se, se[bright_idx], se[bright_idx]]), dtype=np.float32)
        sn = np.ascontiguousarray(np.concatenate([sn, sn[bright_idx], sn[bright_idx]]), dtype=np.float32)
        su_par = np.ascontiguousarray(np.concatenate([su_par, su_par[bright_idx], su_par[bright_idx]]), dtype=np.float32)
        su_perp = np.ascontiguousarray(
            np.concatenate([su_perp, su_perp[bright_idx] - 0.18, su_perp[bright_idx] + 0.18]),
            dtype=np.float32,
        )
        n_seeds = len(se)

    all_mjd = np.concatenate([L.mjd for L in layers])
    par_all = _offsets_custom(all_mjd, ref_mjd, 1.0 / 500.0, (0.0, 0.0), anti_parallax, tile_ra=tile_ra, tile_dec=tile_dec, ref_mjd=ref_mjd) * 500.0
    dt_all = np.ascontiguousarray(all_mjd - ref_mjd, dtype=np.float32)
    par_e = np.ascontiguousarray(par_all[:, 0], dtype=np.float32)
    par_n = np.ascontiguousarray(par_all[:, 1], dtype=np.float32)
    season_id = np.ascontiguousarray(np.concatenate([L.season_ids for L in layers]), dtype=np.int32)
    layer_id = np.ascontiguousarray(np.concatenate([np.full(len(L.mjd), li, dtype=np.int32) for li, L in enumerate(layers)]), dtype=np.int32)
    night_in_layer = np.ascontiguousarray(np.concatenate([np.arange(len(L.mjd), dtype=np.int32) for L in layers]), dtype=np.int32)

    orig_e = np.ascontiguousarray([L.origin_e for L in layers], dtype=np.float32)
    orig_n = np.ascontiguousarray([L.origin_n for L in layers], dtype=np.float32)
    pix_hi = np.ascontiguousarray([L.pix for L in layers], dtype=np.float32)

    inv_min, inv_max = 1.0 / d_max, 1.0 / d_min
    if use_gpu:
        out_score, out_rem_snr, out_e0, out_n0, out_inv_d, out_ve, out_vn, out_n_val, out_n_seas = v13_gpu.link_seeds_gpu(
            se, sn, su_par, su_perp,
            s_hat, p_hat, slope_norm, float(s2_common.ESCAPE), inv_min, inv_max,
            dt_all, par_e, par_n, season_id, layer_id, night_in_layer,
            [L.psi for L in layers], [L.phi for L in layers],
            orig_e, orig_n, pix_hi, cap=CAP,
        )
    else:
        p_hi_list, f_hi_list = [], []
        p_sm_list, f_sm_list = [], []
        for L in layers:
            p_hi, f_hi = fast_stack.prepare(L.psi, L.phi, CAP)
            p_hi_list.append(np.ascontiguousarray(p_hi, dtype=np.float32))
            f_hi_list.append(np.ascontiguousarray(f_hi, dtype=np.float32))
            p_ds = p_hi[:, ::2, ::2]
            f_ds = f_hi[:, ::2, ::2]
            p_sm = ndimage.gaussian_filter(p_ds, sigma=(0.0, 1.5, 1.5))
            f_sm = ndimage.gaussian_filter(f_ds, sigma=(0.0, 1.5, 1.5))
            p_sm_list.append(np.ascontiguousarray(p_sm, dtype=np.float32))
            f_sm_list.append(np.ascontiguousarray(f_sm, dtype=np.float32))

        h_sm = np.ascontiguousarray([a.shape[1] for a in p_sm_list], dtype=np.int32)
        w_sm = np.ascontiguousarray([a.shape[2] for a in p_sm_list], dtype=np.int32)
        h_hi = np.ascontiguousarray([a.shape[1] for a in p_hi_list], dtype=np.int32)
        w_hi = np.ascontiguousarray([a.shape[2] for a in p_hi_list], dtype=np.int32)
        pix_sm = np.ascontiguousarray([2.0 * L.pix for L in layers], dtype=np.float32)

        out_score = np.full(n_seeds, -1e9, dtype=np.float32)
        out_rem_snr = np.full(n_seeds, -1e9, dtype=np.float32)
        out_e0 = np.zeros(n_seeds, dtype=np.float32)
        out_n0 = np.zeros(n_seeds, dtype=np.float32)
        out_inv_d = np.zeros(n_seeds, dtype=np.float32)
        out_ve = np.zeros(n_seeds, dtype=np.float32)
        out_vn = np.zeros(n_seeds, dtype=np.float32)
        out_n_val = np.zeros(n_seeds, dtype=np.int32)
        out_n_seas = np.zeros(n_seeds, dtype=np.int32)

        lib = _load_v13_kernel()
        n_threads = min(8, n_seeds)
        edges = np.linspace(0, n_seeds, n_threads + 1, dtype=int)

        def _run_chunk(st: int, ed: int) -> None:
            lib.link_seed_batch(
                st, ed,
                se, sn, su_par, su_perp,
                float(s_hat[0]), float(s_hat[1]), float(p_hat[0]), float(p_hat[1]),
                float(slope_norm), float(s2_common.ESCAPE), inv_min, inv_max,
                len(dt_all),
                dt_all, par_e, par_n,
                season_id, layer_id, night_in_layer,
                p_sm_list[0], f_sm_list[0], p_sm_list[1], f_sm_list[1], p_sm_list[2], f_sm_list[2],
                h_sm, w_sm, orig_e, orig_n, pix_sm,
                p_hi_list[0], f_hi_list[0], p_hi_list[1], f_hi_list[1], p_hi_list[2], f_hi_list[2],
                h_hi, w_hi, pix_hi,
                out_score, out_rem_snr, out_e0, out_n0, out_inv_d, out_ve, out_vn,
                out_n_val, out_n_seas,
            )

        with ThreadPoolExecutor(max_workers=n_threads) as pool:
            futs = [pool.submit(_run_chunk, int(edges[t]), int(edges[t + 1])) for t in range(n_threads)]
            for fut in futs:
                fut.result()

    candidates: list[dict] = []
    mask = (
        (out_score >= 6.0)
        & (out_e0 >= box_e[0] - 5.0)
        & (out_e0 <= box_e[1] + 5.0)
        & (out_n0 >= box_n[0] - 5.0)
        & (out_n0 <= box_n[1] + 5.0)
    )
    for i in np.flatnonzero(mask):
        candidates.append(
            dict(
                score=float(out_score[i]),
                rem_snr=round(float(out_rem_snr[i]), 3),
                e0=float(out_e0[i]),
                n0=float(out_n0[i]),
                dist_au=float(1.0 / out_inv_d[i]),
                ve=float(out_ve[i]),
                vn=float(out_vn[i]),
                n_nights=int(out_n_val[i]),
                n_seasons=int(out_n_seas[i]),
            )
        )

    kept = _dedup_candidates_grid(candidates, radius=2.5)
    kept = _refine_and_vet_5season(
        kept, layers, dt_all, par_e, par_n, box_e, box_n,
        bg_slack=bg_slack, mad_slack=mad_slack, uncapped_refit=uncapped_refit,
    )
    kept = [c for c in kept if c["score"] >= 6.0]
    kept = _dedup_candidates_grid(kept, radius=2.5)
    if kept:
        ras, decs = s2_common.tangent_sky(
            tile_ra,
            tile_dec,
            np.array([c["e0"] for c in kept], dtype=np.float64),
            np.array([c["n0"] for c in kept], dtype=np.float64),
        )
        for c, ra_c, dec_c in zip(kept, ras, decs, strict=True):
            c["ra"] = float(ra_c)
            c["dec"] = float(dec_c)
    if apply_morph:
        kept = _filter_morph_5season(kept, layers, tile_ra, tile_dec, ref_mjd, anti_parallax)
    return kept


def _shuffle_layers(layers: list[SeasonLayer], seed: int) -> list[SeasonLayer]:
    """Shuffle nights within each layer using derangements (positive-sign control)."""
    out = _copy_layers(layers)
    for i, L in enumerate(out):
        if len(L.mjd) >= 3:
            perm = make_derangements(L.mjd, 1, seed=seed + 97 * i)[0]
            L.psi = L.psi[perm]
            L.phi = L.phi[perm]
    return out


def run_multiseason_benchmark(out_dir: str | Path, n_fakes: int = 200, seed: int = 20270501, device: str = "auto", apply_morph: bool = False) -> dict:
    """Compare 1-season V10 (2016) vs 5-season v13_multiseason (2014-2018) at matched FAR."""
    out_dir = Path(out_dir).resolve()
    out_dir.mkdir(parents=True, exist_ok=True)
    clean_layers = load_5season_e1()
    inj_layers, truth = inject_5season_fakes(clean_layers, n_fakes=n_fakes, seed=seed)

    box_area = ((BOX_E[1] - BOX_E[0]) / 3600.0) * ((BOX_N[1] - BOX_N[0]) / 3600.0)
    shuf_layers = [_shuffle_layers(clean_layers, seed + 1000 * i) for i in range(3)]
    ctrl_area = 4.0 * box_area  # 1 anti-parallax + 3 night-shuffles

    if v13_gpu.use_gpu(device):
        print(f"[v13] Metal GPU active: {v13_gpu.device_name()}", flush=True)
    else:
        print(f"[v13] Running on CPU (device={device})", flush=True)

    results = {}
    for name, fn in [
        ("single_season_2016", search_single_season_2016),
        ("v13_multiseason", lambda ls, anti_parallax=False, device="auto": search_5season_v13(ls, anti_parallax=anti_parallax, device=device, apply_morph=apply_morph)),
    ]:
        t0 = time.perf_counter()
        inj_c = fn(inj_layers, anti_parallax=False, device=device)
        clean_c = fn(clean_layers, anti_parallax=False, device=device)
        anti_c = fn(clean_layers, anti_parallax=True, device=device)
        shuf_c = [c for sl in shuf_layers for c in fn(sl, anti_parallax=False, device=device)]
        elapsed = time.perf_counter() - t0

        ctrl_scores = [c["score"] for c in anti_c] + [c["score"] for c in shuf_c]
        thr0, far0, n0 = far_threshold(ctrl_scores, ctrl_area, 0.0)
        thr10, far10, n10 = far_threshold(ctrl_scores, ctrl_area, 10.0)

        # Match fakes within 2.5" at REF_MJD
        best_scores = []
        for f in truth:
            bs = max((c["score"] for c in inj_c if np.hypot(c["e0"] - f["e0"], c["n0"] - f["n0"]) < 2.5), default=-np.inf)
            best_scores.append(bs)

        def eval_op(thr: float, far_v: float, n_fp: int) -> dict:
            hits = np.array([1.0 if s > thr else 0.0 for s in best_scores])
            mags = np.array([f["mag_r"] for f in truth])
            m50 = fit_m50(mags, hits)
            by_mag = {}
            for lo, hi in [(23.5, 24.0), (24.0, 24.5), (24.5, 25.0), (25.0, 25.5), (25.5, 26.0), (26.0, 26.51)]:
                m = (mags >= lo) & (mags < hi)
                if np.any(m):
                    k = int(hits[m].sum())
                    n = int(m.sum())
                    c_lo, c_hi = clopper_pearson(k, n)
                    by_mag[f"{lo:.1f}-{min(hi, 26.5):.1f}"] = dict(hits=k, total=n, recall=round(k / n, 4), ci95=[round(c_lo, 4), round(c_hi, 4)])
            by_dist = {}
            for lo, hi in [(250, 400), (400, 800), (800, 2001)]:
                m = np.array([lo <= f["dist_au"] < hi for f in truth])
                if np.any(m):
                    k, n = int(hits[m].sum()), int(m.sum())
                    by_dist[f"{lo}-{min(hi, 2000)}"] = dict(hits=k, total=n, recall=round(k / n, 4))
            k_all = int(hits.sum())
            return dict(
                threshold=round(thr, 4),
                far_per_deg2=round(far_v, 1),
                ctrl_fp=n_fp,
                clean_above=sum(1 for c in clean_c if c["score"] > thr),
                m50=None if m50 is None else round(m50, 3),
                overall=dict(hits=k_all, total=len(truth), recall=round(k_all / len(truth), 4)),
                by_mag=by_mag,
                by_dist=by_dist,
            )

        results[name] = dict(
            runtime_sec=round(elapsed, 2),
            anti_parallax_max=round(max((c["score"] for c in anti_c), default=0.0), 4),
            shuffle_max=round(max((c["score"] for c in shuf_c), default=0.0), 4),
            zero_ctrl=eval_op(thr0, far0, n0),
            far_10=eval_op(thr10, far10, n10),
        )
        print(f"[v13] {name}: zero_ctrl thr={thr0:.3f} m50={results[name]['zero_ctrl']['m50']} recall={results[name]['zero_ctrl']['overall']['hits']}/{len(truth)} in {elapsed:.1f}s", flush=True)

    report = dict(
        tile="e1/t+03+01",
        seasons="2014-2018 (27 nights)",
        n_fakes=len(truth),
        mag_range=[23.5, 26.5],
        box_area_deg2=round(box_area, 5),
        ctrl_area_deg2=round(ctrl_area, 5),
        note="Map-space autocorrelation PSF injections on real 27-night DECam backgrounds with true 5-year Keplerian orbits.",
        results=results,
    )
    (out_dir / "report.json").write_text(json.dumps(report, indent=2))
    md = format_multiseason_md(report)
    (out_dir / "MULTISEASON_REPORT.md").write_text(md)
    print(md)
    return report


def format_multiseason_md(report: dict) -> str:
    s1 = report["results"]["single_season_2016"]
    s5 = report["results"]["v13_multiseason"]
    z1, z5 = s1["zero_ctrl"], s5["zero_ctrl"]
    dm50 = (z5["m50"] - z1["m50"]) if (z5["m50"] and z1["m50"]) else None
    lines = [
        f"# Idea #1 Benchmark: 1-Season V10 vs 5-Season `v13_multiseason` ({report['tile']}, {report['seasons']})",
        "",
        f"- **Fakes:** {report['n_fakes']} true 5-year Keplerian orbits (`mag = 23.5–26.5`, `250–2000 AU`, rotating)",
        f"- **Note:** {report['note']}",
        f"- **Positive-control area:** {report['ctrl_area_deg2']:.4f} deg² (1 anti-parallax + 3 night-shuffles across all 27 nights)",
        "",
        "## Headline Comparison at `zero_ctrl` (0 FP on all positive controls)",
        "",
        "| Metric | 1-Season V10 (2016, 8n) | 5-Season `v13_multiseason` (27n) | Gain |",
        "|---|---:|---:|---:|",
        f"| Threshold (`zero_ctrl`) | {z1['threshold']:.3f} | {z5['threshold']:.3f} | — |",
        f"| `m50` (mag) | {z1['m50']} | {z5['m50']} | {f'{dm50:+.2f} mag' if dm50 is not None else '—'} |",
        f"| Overall recall (`23.5–26.5`) | {z1['overall']['hits']}/{z1['overall']['total']} ({100*z1['overall']['recall']:.1f}%) | {z5['overall']['hits']}/{z5['overall']['total']} ({100*z5['overall']['recall']:.1f}%) | {100*(z5['overall']['recall']-z1['overall']['recall']):+.1f} pp |",
        f"| Clean-sky peaks | {z1['clean_above']} | {z5['clean_above']} | {z5['clean_above']-z1['clean_above']:+d} |",
        f"| Runtime (all 6 runs) | {s1['runtime_sec']:.1f} s | {s5['runtime_sec']:.1f} s | — |",
        "",
        "## Recall by Magnitude at `zero_ctrl`",
        "",
        "| Magnitude | 1-Season V10 (8n) | 5-Season `v13_multiseason` (27n) |",
        "|---|---:|---:|",
    ]
    for k in z1["by_mag"]:
        a, b = z1["by_mag"][k], z5["by_mag"][k]
        lines.append(f"| {k} | {a['hits']}/{a['total']} ({100*a['recall']:.1f}%) | {b['hits']}/{b['total']} ({100*b['recall']:.1f}%) |")
    lines.extend(["", "## Recall by Distance (AU) at `zero_ctrl`", "", "| Distance | 1-Season V10 | 5-Season `v13_multiseason` |", "|---|---:|---:|"])
    for k in z1["by_dist"]:
        a, b = z1["by_dist"][k], z5["by_dist"][k]
        lines.append(f"| {k} AU | {a['hits']}/{a['total']} ({100*a['recall']:.1f}%) | {b['hits']}/{b['total']} ({100*b['recall']:.1f}%) |")
    lines.append("")
    return "\n".join(lines)


if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser()
    parser.add_argument("--out", type=Path, default=REPO_ROOT / "data" / "decam_multi_season" / "bench" / "multiseason_e1")
    parser.add_argument("--n", type=int, default=200)
    parser.add_argument("--seed", type=int, default=20270501)
    parser.add_argument("--device", choices=["auto", "gpu", "cpu"], default="auto")
    parser.add_argument("--morph", action="store_true")
    args = parser.parse_args()
    run_multiseason_benchmark(args.out, n_fakes=args.n, seed=args.seed, device=args.device, apply_morph=args.morph)
