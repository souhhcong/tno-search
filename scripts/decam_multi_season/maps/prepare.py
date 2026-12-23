"""Tier 1 benchmark map preparation: clean + empirical real-star-stamp injected maps."""

from __future__ import annotations

import hashlib
import json
import os
import shutil
import subprocess
import sys
import time
from pathlib import Path

import numpy as np
sys.path.insert(0, str(next(p for p in Path(__file__).resolve().parents if p.name == "scripts")))
import codepaths; codepaths.add()  # noqa: E401,E402

from field_registry import FieldConfig, check_disk_reserve, get_field
from common.orbits import draw_population
import zero_points

REPO_ROOT = Path(__file__).resolve().parents[3]
V9_CODE = REPO_ROOT / "scripts" / "common" / "v9" / "code"
V10_PROCESS = REPO_ROOT / "scripts" / "common" / "v10_process.py"


HOOK_TEMPLATE = '''"""Staged empirical-PSF injection hook for Tier 1 benchmark."""
import hashlib
import json
import os
import sys
import threading
from pathlib import Path

import numpy as np

sys.path.insert(0, {scripts_dir!r})
from common.psf_stamps import (
    extract_dq_flags,
    extract_star_library,
    load_star_library,
    render_star_stamp,
    save_star_library,
)

_TRUTH_PATH = Path({truth_path!r})
_OUT_DIR = Path({out_dir!r})
_PSF_CACHE_DIR = Path({psf_cache_dir!r})
_TRUTH = json.loads(_TRUTH_PATH.read_text())
_BASE_SEED = int(_TRUTH["meta"]["seed"])
_FAKES = _TRUTH["fakes"]

_KEEP_DQ7 = {keep_dq7!r}
sys.setswitchinterval(0.0002)  # many short NumPy calls per thread; the default 5 ms makes them queue

_LOCK = threading.Lock()
_PSF_LOG = []
_DQ_AUDIT = []


def _ccd_rng(key, ext):
    h = hashlib.sha256(f"{{_BASE_SEED}}:{{key}}:{{ext}}".encode()).digest()
    return np.random.default_rng(int.from_bytes(h[:8], "little"))


def _gain_e_per_adu(h):
    ga, gb = h.get("GAINA"), h.get("GAINB")
    if ga and gb:
        return 0.5 * (float(ga) + float(gb))
    for k in ("GAIN", "ARAWGAIN", "GAINA", "GAINB"):
        if h.get(k):
            return float(h[k])
    return 4.0


def inject_ccd(data, w_in, key, ext, band, mjd_obs, zp, h, fm, level, gain, native_fwhm):
    ras = np.array([f["exposures"][key][0] for f in _FAKES], dtype=float)
    decs = np.array([f["exposures"][key][1] for f in _FAKES], dtype=float)
    mags = np.array([f["exposures"][key][2] for f in _FAKES], dtype=float)
    # Inverting the chip's distortion is slow, so skip fakes further away than its corners (0.17 degrees).
    h_img, w_img = data.shape[:2]
    ra0, dec0 = w_in.all_pix2world([[w_img / 2, h_img / 2]], 0)[0]
    near = np.hypot(((ras - ra0 + 180.0) % 360.0 - 180.0) * np.cos(np.radians(dec0)), decs - dec0) < 0.25
    xs, ys = np.full(len(ras), np.nan), np.full(len(ras), np.nan)
    if near.any():
        xs[near], ys[near] = w_in.all_world2pix(ras[near], decs[near], 0, quiet=True)

    in_ccd = np.isfinite(xs) & np.isfinite(ys) & (xs >= -20.0) & (xs < w_img + 20.0) & (ys >= -20.0) & (ys < h_img + 20.0)
    if not np.any(in_ccd):
        return

    sky_med = float(np.nanmedian(level)) if level is not None else 0.0
    sat_raw = float(h.get("SATURATE") or 40000.0)
    sat_sub = max(1000.0, sat_raw - sky_med) * float(gain)
    ckey = hashlib.sha256(f"{{key}}:{{ext}}:{{float(native_fwhm):.4f}}:{{sat_sub:.1f}}".encode()).hexdigest()[:24]
    cpath = _PSF_CACHE_DIR / f"{{key}}_{{ext}}_{{ckey}}.npz"
    lib = None
    if cpath.is_file():
        try:
            lib = load_star_library(cpath)
        except Exception:
            lib = None
    if lib is None:
        lib = extract_star_library(data, float(native_fwhm), sat_sub)
        try:
            save_star_library(cpath, lib)
        except Exception:
            pass
    e_per_adu = _gain_e_per_adu(h)

    dq_hits = extract_dq_flags(fm, xs, ys, None if _KEEP_DQ7 else data)
    rng = _ccd_rng(key, ext)
    injected = 0
    for i in range(len(_FAKES)):
        if not (np.isfinite(xs[i]) and np.isfinite(ys[i])):
            continue
        flux_zp25 = 10.0 ** (-0.4 * (float(mags[i]) - 25.0))
        if render_star_stamp(
            data,
            float(xs[i]),
            float(ys[i]),
            flux_zp25,
            lib,
            rng=rng,
            gain_e_per_adu=e_per_adu,
            flux_scale_to_adu=1.0 / float(gain),
        ):
            injected += 1

    rec = dict(key=key, ext=str(ext), band=band, mjd=float(mjd_obs), injected=injected, **lib.summary())
    with _LOCK:
        _PSF_LOG.append(rec)
        for fid, code in dq_hits.items():
            _DQ_AUDIT.append(dict(fake_id=int(fid), key=key, ext=str(ext), mjd=float(mjd_obs), dq=int(code)))


def save_diagnostics():
    with _LOCK:
        psf_sorted = sorted(_PSF_LOG, key=lambda r: (r["key"], r["ext"]))
        n_total = len(psf_sorted)
        n_fb = sum(1 for r in psf_sorted if r["used_fallback"])
        n_low = sum(1 for r in psf_sorted if r["n_stars"] < 5)
        summary = dict(
            ccds=n_total,
            fallbacks=n_fb,
            ccds_below_5_stars=n_low,
            median_stars=float(np.median([r["n_stars"] for r in psf_sorted])) if psf_sorted else 0.0,
            per_ccd=psf_sorted,
        )
        (_OUT_DIR / "psf_summary.json").write_text(json.dumps(summary, indent=2))
        (_OUT_DIR / "dq_audit.json").write_text(json.dumps(_DQ_AUDIT, indent=1))
'''


def _stage_code(
    bench_dir: Path,
    cfg: FieldConfig,
    truth_path: Path,
    keep_dq7: bool,
    d_min: float | None = None,
    d_max: float | None = None,
    zero_points: dict[str, float] | None = None,
) -> Path:
    """zero_points: measured value of every exposure. None: the archive's header values."""
    code_dir = bench_dir / "code"
    if code_dir.exists():
        shutil.rmtree(code_dir)
    shutil.copytree(V9_CODE, code_dir, ignore=shutil.ignore_patterns("__pycache__"))
    if d_min is not None or d_max is not None:
        common_path = code_dir / "s2_common.py"
        common_src = common_path.read_text()
        target_dist = "D_MIN, D_MAX = 250.0, 2000.0"
        if target_dist not in common_src:
            raise RuntimeError("unexpected s2_common.py distance line")
        new_dmin = 250.0 if d_min is None else float(d_min)
        new_dmax = 2000.0 if d_max is None else float(d_max)
        common_path.write_text(common_src.replace(target_dist, f"D_MIN, D_MAX = {new_dmin}, {new_dmax}", 1))
    (code_dir / "fields.py").write_text(
        f"RA, DEC, LO, HI, RAW_DIR = {cfg.as_tuple()!r}\n"
        f"OUT = {str(bench_dir.resolve())!r}\n"
        f"BLOCK = 1\n"
        f"ZERO_POINTS = {zero_points!r}\n"
    )
    (code_dir / "bench_hook.py").write_text(
        HOOK_TEMPLATE.format(
            scripts_dir=str((REPO_ROOT / "scripts").resolve()),
            truth_path=str(truth_path.resolve()),
            out_dir=str(bench_dir.resolve()),
            keep_dq7=keep_dq7,
            psf_cache_dir=str((REPO_ROOT / "data" / "decam_multi_season" / "bench" / ".psf_cache").resolve()),
        )
    )
    proc_path = code_dir / "s2_process.py"
    src = proc_path.read_text()

    target_inject = "        if fakes:\n            inject(data,w_in,sky[key],fakes,native_fwhm)"
    if target_inject not in src:
        raise RuntimeError("unexpected s2_process.py injection call site")
    replacement_inject = (
        "        if fakes:\n"
        "            import bench_hook\n"
        "            bench_hook.inject_ccd(data, w_in, key, ext, band, im['mjd_obs'], zp, h, fm, level, gain, native_fwhm)"
    )
    src = src.replace(target_inject, replacement_inject, 1)

    if keep_dq7:
        target_dq = "                    data[g[1].data != 0] = np.nan"
        if target_dq in src:
            src = src.replace(target_dq, "                    dq = g[1].data\n                    data[(dq != 0) & (dq != 7)] = np.nan", 1)

    target_end = 'print("saved", len(out_mjd), "nightly maps")'
    if target_end not in src:
        raise RuntimeError("unexpected s2_process.py end marker")
    src = src.replace(
        target_end,
        target_end + '\nif fakes:\n    import bench_hook\n    bench_hook.save_diagnostics()',
        1,
    )
    proc_path.write_text(src)
    return code_dir


def _run_process(code_dir: Path, args: list[str], log_path: Path, keep_dq7: bool, process: Path | None = None) -> float:
    env = dict(
        {"V10_DEVICE": "metal", **os.environ},  # stop if the GPU fails; "cpu" only when set by hand
        S2_THREADS="8",
        S2_PREP_THREADS="6",
    )
    if keep_dq7:
        # Native decoder masks all dq != 0; use astropy path when keeping dq == 7.
        env["V10_DECODE"] = "astropy"
    cmd = [sys.executable, "-B", str(process or V10_PROCESS), str(code_dir / "s2_process.py"), *args]
    t0 = time.perf_counter()
    with log_path.open("w") as stream:
        subprocess.run(cmd, env=env, stdout=stream, stderr=subprocess.STDOUT, check=True, cwd=str(REPO_ROOT))
    return time.perf_counter() - t0


def build_benchmark(
    field_name: str,
    seed: int,
    n_fakes: int,
    out_dir: str | Path,
    mag_range: tuple[float, float] = (22.5, 26.0),
    dist_range: tuple[float, float] = (250.0, 2000.0),
    dist_mode: str = "log",
    color_mode: str = "realistic",
    rotation_mode: str = "realistic",
    astrom_jitter_arcsec: float = 0.04,
    keep_dq7: bool = False,
) -> dict:
    """Build clean and Tier-1 empirically injected nightly maps for one cached field."""
    check_disk_reserve()
    cfg = get_field(field_name, verify_files=True)
    bench_dir = Path(out_dir).resolve()
    bench_dir.mkdir(parents=True, exist_ok=True)

    plan = json.loads((cfg.raw_dir / "plan.json").read_text())
    exp_keys = [entry[0] for entry in plan]
    mjds = np.array([entry[1]["mjd_obs"] for entry in plan], dtype=float)
    bands = [entry[1]["ifilter"][0] for entry in plan]

    truth = draw_population(
        n=n_fakes,
        field_ra=cfg.ra,
        field_dec=cfg.dec,
        mjd_ref=cfg.mjd_ref,
        exp_keys=exp_keys,
        mjds=mjds,
        bands=bands,
        seed=seed,
        mag_range=mag_range,
        dist_range=dist_range,
        dist_mode=dist_mode,
        color_mode=color_mode,
        rotation_mode=rotation_mode,
        astrom_jitter_arcsec=astrom_jitter_arcsec,
    )
    truth_path = bench_dir / "truth.json"
    truth_path.write_text(json.dumps(truth, indent=1))

    # V9-compatible fakes file for --fakes-file
    fakes_compat = [
        {k: f[k] for k in ("e0", "n0", "ra0", "dec0", "inv_d", "ve", "vn", "mag")}
        | {"ra": f["ra0"], "dec": f["dec0"]}
        for f in truth["fakes"]
    ]
    fakes_input = bench_dir / "fakes_input.json"
    fakes_input.write_text(json.dumps(fakes_compat, indent=1))

    zeros = zero_points.calibrate(field_name, zero_points.in_folder(plan, cfg.raw_dir))
    code_dir = _stage_code(bench_dir, cfg, truth_path, keep_dq7=keep_dq7, zero_points=zeros)

    # 1. Clean maps (seed_0)
    clean_maps = bench_dir / "seed_0" / "nightly.npz"
    if not clean_maps.is_file():
        clean_sec = _run_process(code_dir, ["--seed", "0", "--fakes", "0"], bench_dir / "clean_process.log", keep_dq7)
    else:
        clean_sec = 0.0

    # 2. Injected maps (seed_<seed>)
    inj_maps = bench_dir / f"seed_{seed}" / f"nightly_fakes{n_fakes}.npz"
    inj_sec = _run_process(
        code_dir,
        ["--seed", str(seed), "--fakes-file", str(fakes_input)],
        bench_dir / "injected_process.log",
        keep_dq7,
    )

    manifest = dict(
        field=cfg.name,
        config=list(cfg.as_tuple()),
        seed=int(seed),
        n_fakes=int(n_fakes),
        keep_dq7=bool(keep_dq7),
        clean_maps=str(clean_maps),
        injected_maps=str(inj_maps),
        truth=str(truth_path),
        psf_summary=str(bench_dir / "psf_summary.json"),
        dq_audit=str(bench_dir / "dq_audit.json"),
        timing=dict(clean_sec=round(clean_sec, 2), injected_sec=round(inj_sec, 2)),
    )
    (bench_dir / "manifest.json").write_text(json.dumps(manifest, indent=2))
    return manifest
