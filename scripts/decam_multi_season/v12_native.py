"""Idea #4: Native-PSF adaptive template matching (no 1.6" blur) + 3-template color bank."""

from __future__ import annotations

import hashlib
import json
import sys
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np
from astropy.io import fits
from astropy.wcs import WCS
from scipy import ndimage
sys.path.insert(0, str(next(p for p in Path(__file__).resolve().parents if p.name == "scripts")))
import codepaths  # noqa: E402

REPO_ROOT = Path(__file__).resolve().parents[2]
codepaths.add()
sys.path.insert(0, str(REPO_ROOT / "scripts" / "common" / "v9" / "code"))

from artifacts import mask_impulses
from decam_multi_season.controls import make_derangements, run_detector
from decam_multi_season.fields import check_disk_reserve, get_field
from decam_multi_season.metrics import evaluate_run, pool_reports
from common.psf_stamps import extract_star_library, render_star_stamp
from resample import SIGMA, project

PIX = 0.5
SIG2FWHM = 2.354820045
MAX_SEEING = 2.20  # keep exposures up to 2.2" instead of dropping > 1.6"

# 3 physical TNO spectral templates: (r, i, z) flux ratios relative to r=1.0
COLOR_TEMPLATES: dict[str, dict[str, float]] = {
    "c0_neutral": {"r": 1.00, "i": 1.10, "z": 1.15},   # r-i=0.10, i-z=0.05
    "c1_red": {"r": 1.00, "i": 1.58, "z": 2.00},       # r-i=0.50, i-z=0.25
    "c2_ultrared": {"r": 1.00, "i": 2.19, "z": 3.31},  # r-i=0.85, i-z=0.45
}


def _block_background(img: np.ndarray, b: int = 128) -> np.ndarray:
    ny, nx = img.shape
    by, bx = ny // b, nx // b
    blk = img[: by * b, : bx * b].reshape(by, b, bx, b).transpose(0, 2, 1, 3).reshape(by, bx, -1)
    med = np.nanmedian(blk, axis=2)
    med = np.where(np.isfinite(med), med, np.nanmedian(med))
    return ndimage.zoom(med, (ny / by, nx / bx), order=1)[:ny, :nx]


def _nan_gaussian(img: np.ndarray, sigma_px: float) -> np.ndarray:
    """NaN-safe normalized Gaussian blur."""
    if sigma_px <= 1e-3:
        return img.astype(np.float32, copy=True)
    good = np.isfinite(img)
    num = ndimage.gaussian_filter(np.where(good, img, 0.0).astype(np.float32), sigma_px)
    den = ndimage.gaussian_filter(good.astype(np.float32), sigma_px)
    return np.where(den > 0.9, num / np.maximum(den, 1e-6), np.nan).astype(np.float32)


def _separable_kernel_1d(sigma_px: float) -> np.ndarray:
    rad = max(4, int(np.ceil(3.5 * sigma_px)))
    x = np.arange(-rad, rad + 1, dtype=np.float64)
    k = np.exp(-0.5 * (x / sigma_px) ** 2)
    k /= k.sum()
    return k


def _matched_filter_exposure(diff: np.ndarray, sigma_sky: float, fwhm_mf: float) -> tuple[np.ndarray, np.ndarray]:
    """Per-exposure exact native-PSF matched filter (psi, phi) empirically normalized to unit SNR variance."""
    ok = np.isfinite(diff)
    var = float(sigma_sky) ** 2
    sig_px = float(fwhm_mf) / SIG2FWHM / PIX
    k1 = _separable_kernel_1d(sig_px)
    k2 = k1 * k1

    def sep(a: np.ndarray, k: np.ndarray) -> np.ndarray:
        return ndimage.convolve1d(ndimage.convolve1d(a, k, axis=1), k, axis=0)

    psi = sep(np.where(ok, diff / var, 0.0).astype(np.float64), k1)
    phi = sep(np.where(ok, 1.0 / var, 0.0).astype(np.float64), k2)

    snr = psi / np.sqrt(np.maximum(phi, 1e-30))
    pos = phi > 0.5 * np.nanmedian(phi[phi > 0]) if np.any(phi > 0) else np.zeros_like(phi, dtype=bool)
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


def _combine_color_template(
    psi_bands: dict[str, np.ndarray],
    phi_bands: dict[str, np.ndarray],
    weights: dict[str, float],
) -> tuple[np.ndarray, np.ndarray]:
    """Combine per-band nightly (psi_b, phi_b) with optimal color weights c_b and unit-variance renorm."""
    first = next(iter(psi_bands.values()))
    n_nights, ny, nx = first.shape
    psi_out = np.zeros((n_nights, ny, nx), dtype=np.float32)
    phi_out = np.zeros((n_nights, ny, nx), dtype=np.float32)
    for b, pb in psi_bands.items():
        c = float(weights.get(b, 1.0))
        psi_out += (c * pb).astype(np.float32)
        phi_out += ((c * c) * phi_bands[b]).astype(np.float32)

    # Empirical per-night unit-variance normalization
    for k in range(n_nights):
        pk, fk = psi_out[k], phi_out[k]
        ok = fk > 0
        if not np.any(ok):
            continue
        m = fk > 0.5 * float(np.median(fk[ok]))
        if np.any(m):
            snr = pk[m] / np.sqrt(fk[m])
            scale = float(1.4826 * np.median(np.abs(snr - np.median(snr))))
            if np.isfinite(scale) and scale > 0:
                psi_out[k] /= scale * scale
                phi_out[k] /= scale * scale
    return psi_out, phi_out


def build_native_maps(bench_dir: str | Path) -> dict:
    """Build native-PSF (clean + injected) and per-band nightly maps for an existing suite_v1 field."""
    check_disk_reserve()
    bench_dir = Path(bench_dir).resolve()
    manifest = json.loads((bench_dir / "manifest.json").read_text())
    cfg = get_field(manifest["field"], verify_files=True)
    truth = json.loads(Path(manifest["truth"]).read_text())
    fakes = truth["fakes"]
    base_seed = int(truth["meta"]["seed"])
    plan = json.loads((cfg.raw_dir / "plan.json").read_text())

    # Match exact grid geometry of s2_process.py
    ext_e = 10 * 30 + 300 + 60 + (48 if (cfg.mjd_hi - cfg.mjd_lo) > 44 else 0)
    ext_n = 10 * 30 + 100 + 60
    nx, ny = int(2 * ext_e / PIX), int(2 * ext_n / PIX)
    grid = WCS(naxis=2)
    grid.wcs.ctype = ["RA---TAN", "DEC--TAN"]
    grid.wcs.crval = [cfg.ra, cfg.dec]
    grid.wcs.crpix = [nx / 2.0 + 0.5, ny / 2.0 + 0.5]
    grid.wcs.cdelt = [-PIX / 3600.0, PIX / 3600.0]

    out_root = bench_dir / "native"
    out_root.mkdir(parents=True, exist_ok=True)
    results = {}

    for arm, use_fakes in [("clean", False), ("injected", True)]:
        t0 = time.perf_counter()

        def process_exp(entry):
            key, im, _, want = entry
            fwhms = []
            for _, ext in want:
                fi = cfg.raw_dir / f"{key}_{ext}_img.fits"
                if not fi.is_file():
                    continue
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
                fi = cfg.raw_dir / f"{key}_{ext}_img.fits"
                fm = cfg.raw_dir / f"{key}_{ext}_dqm.fits"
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

                level = _block_background(data)
                sky_med = float(np.nanmedian(level))
                data -= level
                data *= gain

                if use_fakes:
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
            return dict(key=key, band=band, mjd=float(im["mjd_obs"]), img=stack, fwhm=fwhm_eff)

        with ThreadPoolExecutor(6) as pool:
            exps = [e for e in pool.map(process_exp, plan) if e is not None]

        # Per-band sharp template + one-way adaptive PSF matching + per-exposure matched filter
        night_band_exps: dict[int, dict[str, list[tuple[float, np.ndarray, np.ndarray]]]] = {}
        fwhm_mfs: list[float] = []
        for band in sorted({e["band"] for e in exps}):
            bx = [e for e in exps if e["band"] == band]
            nn = len({int(np.floor(e["mjd"] - 0.625)) for e in bx})
            if nn < 4:
                continue
            bfwhms = np.array([e["fwhm"] for e in bx], dtype=float)
            fwhm_tmpl = float(np.clip(np.percentile(bfwhms, 35), 1.05, 1.30))
            sharp = [e for e in bx if e["fwhm"] <= max(fwhm_tmpl + 0.25, 1.35)]
            if len({int(np.floor(e["mjd"] - 0.625)) for e in sharp}) < 4:
                sharp = bx
                fwhm_tmpl = float(min(np.median(bfwhms), 1.40))

            # Build sharp template (only lightly blur exposures sharper than fwhm_tmpl)
            t_cube = []
            for e in sharp:
                if e["fwhm"] < fwhm_tmpl:
                    sk = np.sqrt(max(fwhm_tmpl**2 - e["fwhm"] ** 2, 1e-6)) / SIG2FWHM / PIX
                    t_cube.append(_nan_gaussian(e["img"], sk))
                else:
                    t_cube.append(e["img"])
            tmpl = np.nanmedian(np.stack(t_cube), axis=0).astype(np.float32)
            del t_cube
            tsig = float(1.4826 * np.nanmedian(np.abs(tmpl - np.nanmedian(tmpl))))
            starmask = ndimage.binary_dilation(tmpl > 30.0 * tsig, iterations=int(3 / PIX))

            for e in bx:
                img = e.pop("img")
                fe = e["fwhm"]
                if fe > fwhm_tmpl:
                    sk = np.sqrt(max(fe**2 - fwhm_tmpl**2, 1e-6)) / SIG2FWHM / PIX
                    t_match = _nan_gaussian(tmpl, sk)
                    diff = img - t_match
                    fwhm_mf = fe
                else:
                    sk = np.sqrt(max(fwhm_tmpl**2 - fe**2, 1e-6)) / SIG2FWHM / PIX
                    diff = _nan_gaussian(img, sk) - tmpl
                    fwhm_mf = fwhm_tmpl
                diff[starmask] = np.nan
                s_e = float(1.4826 * np.nanmedian(np.abs(diff - np.nanmedian(diff))))
                if not np.isfinite(s_e) or s_e <= 0:
                    continue
                psi_e, phi_e = _matched_filter_exposure(diff, s_e, fwhm_mf)
                fwhm_mfs.append(fwhm_mf)
                nb = int(np.floor(e["mjd"] - 0.625))
                night_band_exps.setdefault(nb, {}).setdefault(band, []).append((e["mjd"], psi_e, phi_e))

        sorted_nights = sorted(night_band_exps)
        out_mjd = []
        psi_bands = {b: np.zeros((len(sorted_nights), ny, nx), dtype=np.float32) for b in ("r", "i", "z")}
        phi_bands = {b: np.zeros((len(sorted_nights), ny, nx), dtype=np.float32) for b in ("r", "i", "z")}
        for ni, nb in enumerate(sorted_nights):
            ts = []
            for b, lst in night_band_exps[nb].items():
                if b not in psi_bands:
                    continue
                for t_mjd, pe, fe in lst:
                    ts.append(t_mjd)
                    psi_bands[b][ni] += pe
                    phi_bands[b][ni] += fe
            out_mjd.append(float(np.mean(ts)))

        mjd_arr = np.array(out_mjd, dtype=np.float64)
        # Idea #4A: flat gray native-PSF map
        psi_gray, phi_gray = _combine_color_template(psi_bands, phi_bands, {"r": 1.0, "i": 1.0, "z": 1.0})
        tag = f"_fakes{len(fakes)}" if use_fakes else ""
        gray_path = out_root / f"nightly_native{tag}.npz"
        np.savez(gray_path, mjd=mjd_arr, psi=psi_gray, phi=phi_gray, nx=nx, ny=ny, pix=PIX, ref=cfg.mjd_ref)

        # Idea #4B: per-band maps for 3-template color bank
        bands_path = out_root / f"nightly_bands{tag}.npz"
        np.savez(
            bands_path,
            mjd=mjd_arr, nx=nx, ny=ny, pix=PIX, ref=cfg.mjd_ref,
            psi_r=psi_bands["r"], phi_r=phi_bands["r"],
            psi_i=psi_bands["i"], phi_i=phi_bands["i"],
            psi_z=psi_bands["z"], phi_z=phi_bands["z"],
        )
        results[arm] = dict(
            gray_maps=str(gray_path),
            bands_maps=str(bands_path),
            n_nights=len(sorted_nights),
            median_fwhm_mf=round(float(np.median(fwhm_mfs)), 3) if fwhm_mfs else None,
            wall_sec=round(time.perf_counter() - t0, 2),
        )
        print(f"[v12_native] {cfg.name} {arm}: {len(sorted_nights)} nights, median_fwhm={results[arm]['median_fwhm_mf']}\" in {results[arm]['wall_sec']}s", flush=True)

    (out_root / "native_manifest.json").write_text(json.dumps(results, indent=2))
    return results


def _merge_template_candidates(cand_paths: list[Path], out_path: Path) -> Path:
    """Merge candidates across 3 color templates, keeping max score within 2.0\" at mjd_ref."""
    datas = [json.loads(p.read_text()) for p in cand_paths]
    base = datas[0]

    def dedup(all_cands: list[dict]) -> list[dict]:
        ordered = sorted(all_cands, key=lambda c: float(c["score"]), reverse=True)
        kept: list[dict] = []
        for c in ordered:
            ra, dec = float(c["ra"]), float(c["dec"])
            cos_d = np.cos(np.radians(dec))
            if any(np.hypot((ra - k["ra"]) * cos_d, dec - k["dec"]) * 3600.0 < 2.0 for k in kept):
                continue
            kept.append(c)
        return kept

    pos = dedup([c for d in datas for c in d.get("candidates", [])])
    neg = dedup([c for d in datas for c in d.get("controls", [])])
    null_max = max((float(c["score"]) for c in neg), default=5.0)
    thr = max(7.1, null_max)
    for c in pos:
        c["threshold"] = thr
    merged = dict(
        mode="v12_color",
        metric=base.get("metric", "score"),
        boxes=base.get("boxes", []),
        candidates=pos,
        controls=neg,
        null=sorted((float(c["score"]) for c in neg), reverse=True)[:50],
        threshold=thr,
        null_max=null_max,
    )
    out_path.write_text(json.dumps(merged, indent=1))
    return out_path


def run_native_ablation(
    bench_dir: str | Path,
    run_name: str,
    detector_name: str = "v10",
    color_bank: bool = False,
    shuffles: int = 5,
    shuffle_seed: int = 20270301,
) -> dict:
    """Run Idea #4A (v12_native) or #4B (v12_color) on one field with full positive-sign controls."""
    bench_dir = Path(bench_dir).resolve()
    code_dir = bench_dir / "code"
    n_man = json.loads((bench_dir / "native" / "native_manifest.json").read_text())
    run_dir = bench_dir / "runs" / run_name
    run_dir.mkdir(parents=True, exist_ok=True)

    timings: dict[str, float] = {}

    if not color_bank:
        clean_maps = Path(n_man["clean"]["gray_maps"])
        inj_maps = Path(n_man["injected"]["gray_maps"])
        inj_cand, timings["injected"] = run_detector(detector_name, code_dir, inj_maps, run_dir / "injected")
        clean_cand, timings["clean"] = run_detector(detector_name, code_dir, clean_maps, run_dir / "clean")
        with np.load(clean_maps) as z:
            mjd, ref = z["mjd"].copy(), float(z["ref"])
            psi, phi = z["psi"].copy(), z["phi"].copy()
            meta_npz = {k: z[k] for k in z.files if k not in ("psi", "phi")}
        anti_cand, timings["anti_parallax"] = run_detector(
            detector_name, code_dir, clean_maps, run_dir / "anti_parallax", anti_parallax=True, ref_mjd=ref
        )
        perms = make_derangements(mjd, shuffles, seed=shuffle_seed)
        shuf_cands = []
        shuf_t = 0.0
        for i, perm in enumerate(perms):
            sdir = run_dir / "controls" / f"shuffle_{i}"
            sdir.mkdir(parents=True, exist_ok=True)
            tmp = sdir / "nightly.npz"
            np.savez(tmp, psi=psi[perm], phi=phi[perm], **meta_npz)
            try:
                sc, st = run_detector(detector_name, code_dir, tmp, sdir)
            finally:
                if tmp.exists():
                    tmp.unlink()
            shuf_cands.append(str(sc))
            shuf_t += st
        timings["shuffles"] = round(shuf_t, 2)
    else:
        # 3-template color bank: evaluate all 3 templates on injected, clean, anti_parallax, and shuffles
        clean_b = np.load(n_man["clean"]["bands_maps"])
        inj_b = np.load(n_man["injected"]["bands_maps"])
        mjd, ref = clean_b["mjd"].copy(), float(clean_b["ref"])
        meta_npz = {k: clean_b[k] for k in ("mjd", "nx", "ny", "pix", "ref")}
        perms = make_derangements(mjd, shuffles, seed=shuffle_seed)

        def run_arm_templates(arm_name: str, bands_npz, anti: bool = False, perm: list[int] | None = None) -> tuple[Path, float]:
            adir = run_dir / arm_name
            adir.mkdir(parents=True, exist_ok=True)
            pb = {b: bands_npz[f"psi_{b}"] for b in ("r", "i", "z")}
            fb = {b: bands_npz[f"phi_{b}"] for b in ("r", "i", "z")}
            if perm is not None:
                pb = {b: v[perm] for b, v in pb.items()}
                fb = {b: v[perm] for b, v in fb.items()}
            cpaths = []
            tot_t = 0.0
            for tname, wts in COLOR_TEMPLATES.items():
                tdir = adir / tname
                tdir.mkdir(parents=True, exist_ok=True)
                p_c, f_c = _combine_color_template(pb, fb, wts)
                tmp = tdir / "nightly.npz"
                np.savez(tmp, psi=p_c, phi=f_c, **meta_npz)
                try:
                    cp, ct = run_detector(detector_name, code_dir, tmp, tdir, anti_parallax=anti, ref_mjd=ref)
                finally:
                    if tmp.exists():
                        tmp.unlink()
                cpaths.append(cp)
                tot_t += ct
            merged = _merge_template_candidates(cpaths, adir / "candidates_wide_merged.json")
            return merged, tot_t

        inj_cand, timings["injected"] = run_arm_templates("injected", inj_b)
        clean_cand, timings["clean"] = run_arm_templates("clean", clean_b)
        anti_cand, timings["anti_parallax"] = run_arm_templates("anti_parallax", clean_b, anti=True)
        shuf_cands = []
        shuf_t = 0.0
        for i, perm in enumerate(perms):
            sc, st = run_arm_templates(f"controls/shuffle_{i}", clean_b, perm=perm)
            shuf_cands.append(str(sc))
            shuf_t += st
        timings["shuffles"] = round(shuf_t, 2)
        clean_b.close()
        inj_b.close()

    timings["total"] = round(
        timings["injected"] + timings["clean"] + timings["anti_parallax"] + timings["shuffles"], 2
    )
    run_meta = dict(
        detector=f"{detector_name}_{'color' if color_bank else 'native'}",
        run_name=run_name,
        bench_dir=str(bench_dir),
        injected_candidates=str(inj_cand),
        clean_candidates=str(clean_cand),
        anti_parallax_candidates=str(anti_cand),
        shuffle_candidates=shuf_cands,
        shuffle_perms=perms,
        timings=timings,
    )
    (run_dir / "run_meta.json").write_text(json.dumps(run_meta, indent=2))
    return evaluate_run(bench_dir, run_name)


if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser(description="Idea #4: Native-PSF + Color Bank ablation")
    parser.add_argument("action", choices=("build", "run", "suite"))
    parser.add_argument("--fields", nargs="+", default=["s1", "x1", "c2", "e1"])
    parser.add_argument("--detector", default="v10")
    parser.add_argument("--color-bank", action="store_true")
    parser.add_argument("--name", default="v12_native")
    parser.add_argument("--shuffles", type=int, default=5)
    args = parser.parse_args()

    if args.action in ("build", "suite"):
        for f in args.fields:
            build_native_maps(REPO_ROOT / "data" / "decam_multi_season" / "bench" / "suite_v1" / f)
    if args.action in ("run", "suite"):
        reps = []
        for f in args.fields:
            bdir = REPO_ROOT / "data" / "decam_multi_season" / "bench" / "suite_v1" / f
            run_native_ablation(bdir, args.name, detector_name=args.detector, color_bank=args.color_bank, shuffles=args.shuffles)
            reps.append(bdir / "runs" / args.name / "report.json")
        out = REPO_ROOT / "data" / "decam_multi_season" / "bench" / "suite_v1" / args.name
        pool_reports(reps, out, title=args.name)
        print((out / "POOLED_REPORT.md").read_text())
