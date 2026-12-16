"""Tier-2 map-building prototype: sharper 1.35" PSF + deep cross-season per-band template.

Builds nightly (psi, phi) SeasonLayers for e1_kbo (2016, 15_17, 14_18) on the
(900, 760) tangent-plane grid, optionally injecting truth.json fakes with real
star PSF stamps, and benchmarks v17_tier1_final on the exact same 600 KBO fakes
and 30 shuffles as e1_kbo.
"""

from __future__ import annotations

import hashlib
import json
import sys
import time
from concurrent.futures import ThreadPoolExecutor
from dataclasses import asdict
from pathlib import Path

import numpy as np
from astropy.io import fits
from astropy.wcs import WCS
from scipy import ndimage
from scipy.stats import binomtest
sys.path.insert(0, str(next(p for p in Path(__file__).resolve().parents if p.name == "scripts")))
import codepaths  # noqa: E402

REPO_ROOT = Path(__file__).resolve().parents[2]
codepaths.add()
sys.path.insert(0, str(REPO_ROOT / "scripts" / "common" / "v9" / "code"))

from artifacts import mask_impulses
from decam_multi_season import tile5 as t5
from decam_multi_season.fields import check_disk_reserve
from decam_multi_season.metrics import BOX_AREA_DEG2, _summarize_pooled_op, far_threshold
from common.psf_stamps import extract_star_library, render_star_stamp
from decam_multi_season.v13_multiseason import SeasonLayer, _season_id_from_mjd
from decam_multi_season.v17_bench import PRESETS
from decam_multi_season.v17_clean import mask_static_residuals
from decam_multi_season.v17_search import V17Config, search_v17
from resample import SIGMA, project

PIX = 0.5
SIG2FWHM = 2.354820045
TARGET_FWHM = 1.35
MAX_SEEING = 1.65
STAR_SIGMA = 15.0  # tighter than s2_process's 30 sigma thanks to deep cross-season template


def _block_bg(img: np.ndarray, b: int = 128) -> np.ndarray:
    ny, nx = img.shape
    by, bx = ny // b, nx // b
    blk = img[: by * b, : bx * b].reshape(by, b, bx, b).transpose(0, 2, 1, 3).reshape(by, bx, -1)
    med = np.nanmedian(blk, axis=2)
    med = np.where(np.isfinite(med), med, np.nanmedian(med))
    return ndimage.zoom(med, (ny / by, nx / bx), order=1)[:ny, :nx]


def _nan_gaussian(img: np.ndarray, sigma_px: float) -> np.ndarray:
    if sigma_px <= 1e-3:
        return img.astype(np.float32, copy=True)
    good = np.isfinite(img)
    num = ndimage.gaussian_filter(np.where(good, img, 0.0).astype(np.float32), sigma_px)
    den = ndimage.gaussian_filter(good.astype(np.float32), sigma_px)
    return np.where(den > 0.9, num / np.maximum(den, 1e-6), np.nan).astype(np.float32)


def _matched_filter_exp(diff: np.ndarray, sigma_sky: float, fwhm_mf: float) -> tuple[np.ndarray, np.ndarray]:
    ok = np.isfinite(diff)
    var = float(sigma_sky) ** 2
    sig_px = float(fwhm_mf) / SIG2FWHM / PIX
    rad = max(4, int(np.ceil(3.5 * sig_px)))
    x = np.arange(-rad, rad + 1, dtype=np.float64)
    k1 = np.exp(-0.5 * (x / sig_px) ** 2)
    k1 /= k1.sum()
    k2 = k1 * k1

    def sep(a: np.ndarray, k: np.ndarray) -> np.ndarray:
        return ndimage.convolve1d(ndimage.convolve1d(a, k, axis=1), k, axis=0)

    psi = sep(np.where(ok, diff / var, 0.0).astype(np.float64), k1)
    phi = sep(np.where(ok, 1.0 / var, 0.0).astype(np.float64), k2)

    snr = psi / np.sqrt(np.maximum(phi, 1e-30))
    pos = phi > 0.5 * float(np.nanmedian(phi[phi > 0])) if np.any(phi > 0) else np.zeros_like(phi, dtype=bool)
    if np.any(pos):
        scale = float(1.4826 * np.median(np.abs(snr[pos] - np.median(snr[pos]))))
        if np.isfinite(scale) and scale > 0:
            psi /= scale * scale
            phi /= scale * scale
    return psi.astype(np.float32), phi.astype(np.float32)


def _ccd_rng(base_seed: int, key: str, ext: str) -> np.random.Generator:
    h = hashlib.sha256(f"{base_seed}:{key}:{ext}".encode()).digest()
    return np.random.default_rng(int.from_bytes(h[:8], "little"))


def _gain_e_per_adu(h) -> float:
    ga, gb = h.get("GAINA"), h.get("GAINB")
    if ga and gb:
        return 0.5 * (float(ga) + float(gb))
    for k in ("GAIN", "ARAWGAIN", "GAINA", "GAINB"):
        if h.get(k):
            return float(h[k])
    return 4.0


def build_tier2_layers(
    ra: float,
    dec: float,
    layer_plans: list[tuple[str, Path, list]],
    truth: dict | None = None,
    ext_e: int = 900,
    ext_n: int = 760,
) -> list[SeasonLayer]:
    """Project all layers onto (ext_e, ext_n), build deep cross-season templates, and return SeasonLayers."""
    nx, ny = int(2 * ext_e / PIX), int(2 * ext_n / PIX)
    grid = WCS(naxis=2)
    grid.wcs.ctype = ["RA---TAN", "DEC--TAN"]
    grid.wcs.crval = [ra, dec]
    grid.wcs.crpix = [nx / 2.0 + 0.5, ny / 2.0 + 0.5]
    grid.wcs.cdelt = [-PIX / 3600.0, PIX / 3600.0]

    fakes = truth["fakes"] if truth else []
    base_seed = int(truth["meta"]["seed"]) if truth else 0

    def proc_exp(item):
        layer_name, raw_dir, entry = item
        key, im, _, want = entry
        fwhms = []
        for _, ext in want:
            fi = raw_dir / f"{key}_{ext}_img.fits"
            if fi.is_file():
                with fits.open(fi) as f:
                    ph, h = f[0].header, f[1].header
                if (ph.get("MAGZERO") or h.get("MAGZERO")) is not None and h.get("FWHM"):
                    fwhms.append(float(h["FWHM"]) * 0.263)
        if not fwhms:
            return None
        fwhm = float(np.median(fwhms))
        if fwhm > MAX_SEEING:
            return None

        band = im["ifilter"][0]
        stack = np.full((ny, nx), np.nan, np.float32)
        for _, ext in want:
            fi = raw_dir / f"{key}_{ext}_img.fits"
            fm = raw_dir / f"{key}_{ext}_dqm.fits"
            if not fi.is_file():
                continue
            with fits.open(fi) as f:
                ph, h = f[0].header, f[1].header
                data = f[1].data.astype(np.float32)
            zp = ph.get("MAGZERO") or h.get("MAGZERO")
            if zp is None:
                continue
            if fm.is_file():
                with fits.open(fm) as g:
                    data[g[1].data != 0] = np.nan
            gain = 10.0 ** (0.4 * (25.0 - float(zp)))
            native_fwhm = float(h.get("FWHM") or fwhm / 0.263)
            w_in = WCS(h)
            shape = data.shape

            edge = np.linspace(0, 1, 33)
            zero, one = np.zeros_like(edge), np.ones_like(edge)
            u = np.concatenate((edge, edge, zero, one)) * shape[1]
            v = np.concatenate((zero, one, edge, edge)) * shape[0]
            x, y = grid.all_world2pix(*w_in.all_pix2world(u, v, 0), 0)
            x1, x2 = max(0, int(x.min()) - 16), min(nx, int(x.max()) + 17)
            y1, y2 = max(0, int(y.min()) - 16), min(ny, int(y.max()) + 17)
            if x2 <= x1 or y2 <= y1:
                continue

            level = _block_bg(data)
            sky_med = float(np.nanmedian(level))
            data -= level
            data *= gain

            if fakes:
                sat_raw = float(h.get("SATURATE") or 40000.0)
                sat_sub = max(1000.0, sat_raw - sky_med) * gain
                lib = extract_star_library(data, native_fwhm, sat_sub)
                e_per_adu = _gain_e_per_adu(h)
                ras = np.array([fk["exposures"][key][0] for fk in fakes], dtype=float)
                decs = np.array([fk["exposures"][key][1] for fk in fakes], dtype=float)
                mags = np.array([fk["exposures"][key][2] for fk in fakes], dtype=float)
                xs, ys = w_in.all_world2pix(ras, decs, 0, quiet=True)
                rng = _ccd_rng(base_seed, key, str(ext))
                for i in range(len(fakes)):
                    if np.isfinite(xs[i]) and np.isfinite(ys[i]):
                        render_star_stamp(
                            data, float(xs[i]), float(ys[i]),
                            10.0 ** (-0.4 * (float(mags[i]) - 25.0)),
                            lib, rng=rng, gain_e_per_adu=e_per_adu, flux_scale_to_adu=1.0 / gain,
                        )

            mask_impulses(data, native_fwhm)
            in_scale = float(np.sqrt(abs(np.linalg.det(w_in.celestial.pixel_scale_matrix))) * 3600.0)
            sl = np.s_[y1:y2, x1:x2]
            rep, foot = project(data, w_in, grid[sl], (y2 - y1, x2 - x1))
            rep *= (PIX / in_scale) ** 2
            ok = (foot > 0.99) & np.isfinite(rep)
            stack[sl][ok] = rep[ok]

        if np.all(np.isnan(stack)):
            return None

        fwhm_eff = float(np.hypot(fwhm, SIGMA * 0.263 * SIG2FWHM))
        if fwhm_eff < TARGET_FWHM:
            sk = np.sqrt(max(TARGET_FWHM**2 - fwhm_eff**2, 1e-6)) / SIG2FWHM / PIX
            stack = _nan_gaussian(stack, sk)
            fwhm_eff = TARGET_FWHM
        return dict(layer=layer_name, key=key, band=band, mjd=float(im["mjd_obs"]), img=stack, fwhm=fwhm_eff)

    items = [(lname, rdir, entry) for lname, rdir, plan in layer_plans for entry in plan]
    with ThreadPoolExecutor(6) as pool:
        exps = [e for e in pool.map(proc_exp, items) if e is not None]

    # Deep cross-season per-band template at TARGET_FWHM=1.35"
    night_exps: dict[tuple[str, int], list[tuple[float, np.ndarray, np.ndarray]]] = {}
    for band in sorted({e["band"] for e in exps}):
        bx = [e for e in exps if e["band"] == band]
        sharp = [e for e in bx if e["fwhm"] <= TARGET_FWHM + 0.05]
        if len(sharp) < 6:
            sharp = sorted(bx, key=lambda x: x["fwhm"])[: max(6, len(bx) // 2)]
        tmpl_fwhm = float(np.median([e["fwhm"] for e in sharp]))
        t_cube = []
        for e in sharp:
            if e["fwhm"] < tmpl_fwhm - 1e-3:
                sk = np.sqrt(max(tmpl_fwhm**2 - e["fwhm"] ** 2, 1e-6)) / SIG2FWHM / PIX
                t_cube.append(_nan_gaussian(e["img"], sk))
            else:
                t_cube.append(e["img"])
        tmpl = np.nanmedian(np.stack(t_cube), axis=0).astype(np.float32)
        del t_cube

        tsig = float(1.4826 * np.nanmedian(np.abs(tmpl - np.nanmedian(tmpl))))
        starmask = ndimage.binary_dilation(tmpl > STAR_SIGMA * tsig, iterations=int(3.0 / PIX))

        def diff_one(e):
            img = e.pop("img")
            fe = e["fwhm"]
            if fe > tmpl_fwhm + 1e-3:
                sk = np.sqrt(max(fe**2 - tmpl_fwhm**2, 1e-6)) / SIG2FWHM / PIX
                diff = img - _nan_gaussian(tmpl, sk)
                fwhm_mf = fe
            else:
                diff = img - tmpl
                fwhm_mf = tmpl_fwhm
            diff[starmask] = np.nan
            s_e = float(1.4826 * np.nanmedian(np.abs(diff - np.nanmedian(diff))))
            if not np.isfinite(s_e) or s_e <= 0:
                return None
            psi_e, phi_e = _matched_filter_exp(diff, s_e, fwhm_mf)
            return (e["layer"], int(np.floor(e["mjd"] - 0.625)), e["mjd"], psi_e, phi_e)

        with ThreadPoolExecutor(6) as pool:
            for res in pool.map(diff_one, bx):
                if res is not None:
                    lname, nb, mjd, pe, fe = res
                    night_exps.setdefault((lname, nb), []).append((mjd, pe, fe))

    out_layers: list[SeasonLayer] = []
    for lname, _, _ in layer_plans:
        nbs = sorted(nb for (ln, nb) in night_exps if ln == lname)
        mjds, psis, phis = [], [], []
        for nb in nbs:
            lst = night_exps[(lname, nb)]
            mjd_n = float(np.mean([x[0] for x in lst]))
            p_n = np.sum([x[1] for x in lst], axis=0).astype(np.float32)
            f_n = np.sum([x[2] for x in lst], axis=0).astype(np.float32)
            ok = f_n > 0
            if np.any(ok):
                m = f_n > 0.5 * float(np.median(f_n[ok]))
                if np.any(m):
                    snr = p_n[m] / np.sqrt(f_n[m])
                    sc = float(1.4826 * np.median(np.abs(snr - np.median(snr))))
                    if np.isfinite(sc) and sc > 0:
                        p_n /= sc * sc
                        f_n /= sc * sc
            mjds.append(mjd_n)
            psis.append(p_n)
            phis.append(f_n)
        mjd_arr = np.array(mjds, dtype=np.float64)
        out_layers.append(
            SeasonLayer(
                name=lname, mjd=mjd_arr, psi=np.stack(psis), phi=np.stack(phis),
                origin_e=0.0, origin_n=0.0, pix=PIX, season_ids=_season_id_from_mjd(mjd_arr),
            )
        )
    return out_layers


def run_tier2_bench() -> None:
    t5.use("e1_kbo")
    work_root = t5.BENCH / "tune_e1_t-04+02_kbo_tier2"
    work_root.mkdir(parents=True, exist_ok=True)
    cfg = PRESETS["v17_tier1_final"]
    run_cfg = V17Config(**(asdict(cfg) | {"static_mask": False}))

    layer_plans = [
        (layer, t5.raw_dir(layer), json.loads((t5.raw_dir(layer) / "plan.json").read_text()))
        for layer in t5.LAYERS
    ]

    t0 = time.perf_counter()
    clean_raw = build_tier2_layers(t5.RA, t5.DEC, layer_plans, truth=None)
    print(f"Built Tier-2 clean layers in {time.perf_counter() - t0:.1f}s", flush=True)
    clean_ls, stats = mask_static_residuals(
        clean_raw, z_thr=cfg.static_z_thr, dilate_px=cfg.static_dilate_px, var_slack=cfg.static_var_slack,
    )
    print(f"Tier-2 clean static mask: {stats}", flush=True)

    t1 = time.perf_counter()
    clean_c = search_v17(
        clean_ls, cfg=run_cfg, tile_ra=t5.RA, tile_dec=t5.DEC, ref_mjd=t5.REF,
        box_e=(-300.0, 300.0), box_n=(-300.0, 300.0), d_min=180.0, device="gpu",
    )
    sec_tile = time.perf_counter() - t1

    ctrl = [
        c["score"]
        for c in search_v17(
            clean_ls, cfg=run_cfg, anti_parallax=True, tile_ra=t5.RA, tile_dec=t5.DEC, ref_mjd=t5.REF,
            box_e=(-300.0, 300.0), box_n=(-300.0, 300.0), d_min=180.0, device="gpu",
        )
    ]
    for perms in t5.layer_perms(clean_ls):
        shuf_ls = [
            SeasonLayer(
                name=L.name, mjd=L.mjd, psi=L.psi[p], phi=L.phi[p],
                origin_e=L.origin_e, origin_n=L.origin_n, pix=L.pix, season_ids=L.season_ids,
            )
            for L, p in zip(clean_ls, perms)
        ]
        ctrl.extend(
            c["score"]
            for c in search_v17(
                shuf_ls, cfg=run_cfg, tile_ra=t5.RA, tile_dec=t5.DEC, ref_mjd=t5.REF,
                box_e=(-300.0, 300.0), box_n=(-300.0, 300.0), d_min=180.0, device="gpu",
            )
        )
    del clean_raw, clean_ls

    # Stream each of the 4 exact e1_kbo fake rounds using existing truth.json (no disk .npz kept!)
    fakes_cands = {}
    for seed in t5.SEEDS:
        check_disk_reserve(20_000_000_000)
        # Merge per-layer truth.json exposures for this seed
        merged_fakes: dict[int, dict] = {}
        meta = None
        for layer in t5.LAYERS:
            tj = json.loads((t5.ROOT / f"round_{seed}" / layer / "truth.json").read_text())
            if meta is None:
                meta = tj["meta"]
            for f in tj["fakes"]:
                fid = int(f["id"])
                if fid not in merged_fakes:
                    merged_fakes[fid] = dict(f)
                    merged_fakes[fid]["exposures"] = dict(f["exposures"])
                else:
                    merged_fakes[fid]["exposures"].update(f["exposures"])
        truth = dict(meta=meta, fakes=[merged_fakes[k] for k in sorted(merged_fakes)])
        ls_f = build_tier2_layers(t5.RA, t5.DEC, layer_plans, truth=truth)
        fakes_cands[seed] = search_v17(
            ls_f, cfg=cfg, tile_ra=t5.RA, tile_dec=t5.DEC, ref_mjd=t5.REF,
            box_e=(-300.0, 300.0), box_n=(-300.0, 300.0), d_min=180.0, device="gpu",
        )
        del ls_f

    rows = t5.fake_rows()
    for f in rows:
        f["best_score"] = f["best_track_score"] = max(
            (c["score"] for c in fakes_cands[f["seed"]] if np.hypot(c["e0"] - f["e0"], c["n0"] - f["n0"]) < t5.MATCH_ARCSEC),
            default=None,
        )

    covered = json.loads((t5.ROOT / "runs/v10_baseline/covered.json").read_text())
    area = (1 + t5.SHUFFLES) * covered * BOX_AREA_DEG2
    clean_scores = [c["score"] for c in clean_c]

    base_rows = t5.fake_rows()
    base_cands = {
        seed: json.loads((t5.ROOT / f"runs/v17_tier1_final_5s/fakes_{seed}.json").read_text())["candidates"]
        for seed in t5.SEEDS
    }
    for f in base_rows:
        f["best_score"] = max(
            (c["score"] for c in base_cands[f["seed"]] if np.hypot(c["e0"] - f["e0"], c["n0"] - f["n0"]) < t5.MATCH_ARCSEC),
            default=None,
        )
    base_rep = json.loads((t5.ROOT / "runs/v17_tier1_final_5s/report.json").read_text())
    (work_root / "fakes.json").write_text(json.dumps(rows))

    ops = {}
    for op, target in t5.OPS:
        thr, far, n_fp = far_threshold(ctrl, area, target)
        s = _summarize_pooled_op(rows, thr, far, n_fp, sum(sc > thr for sc in clean_scores))
        bthr = base_rep["operating_points"][op]["threshold"]
        a = [f["best_score"] is not None and f["best_score"] > bthr for f in base_rows]
        b = [f["best_score"] is not None and f["best_score"] > thr for f in rows]
        g = sum(y and not x for x, y in zip(a, b))
        l = sum(x and not y for x, y in zip(a, b))
        p = binomtest(g, g + l, 0.5, alternative="greater").pvalue if g + l else 1.0
        ops[op] = s | dict(gained=g, lost=l, p=float(p))

    rep = dict(name="v17_tier2_135", seconds_per_tile=round(sec_tile, 2), operating_points=ops)
    (work_root / "report.json").write_text(json.dumps(rep, indent=1))
    print(f"\n=== v17_tier2_135 ({sec_tile:.2f}s/tile, vs v17_tier1_final_5s) ===", flush=True)
    for op, _ in t5.OPS:
        o = ops[op]
        print(
            f"  {op:10s} thr={o['threshold']:6.3f} ctrl={o['ctrl_fp']:2d} clean={o['clean_above']} "
            f"hits={o['overall']['hits']:3d}/600 m50={o['m50']} +{o['gained']} -{o['lost']} p={o['p']:.2g}",
            flush=True,
        )


if __name__ == "__main__":
    run_tier2_bench()
