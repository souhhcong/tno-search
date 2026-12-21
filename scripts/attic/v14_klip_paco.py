"""Idea #3: Leave-One-Night-Out KLIP + PACO Spatial/Temporal Whitening on 4-field suite_v1."""

from __future__ import annotations

import json
import sys
import tempfile
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np
from scipy import ndimage
sys.path.insert(0, str(next(p for p in Path(__file__).resolve().parents if p.name == "scripts")))
import codepaths  # noqa: E402

REPO_ROOT = Path(__file__).resolve().parents[2]
codepaths.add()
sys.path.insert(0, str(REPO_ROOT / "scripts" / "common" / "v9" / "code"))

from decam_multi_season.controls import make_derangements, run_detector
from decam_multi_season.metrics import evaluate_run, pool_reports


def loo_median(z_sorted: np.ndarray, z_t: np.ndarray, count: np.ndarray) -> np.ndarray:
    """Per-pixel median of `count` finite values left after removing night t.

    `z_sorted` is every night sorted along axis 0 with invalid pixels set to +inf, and
    `z_t` is the removed night with the same fill, so one sort serves all nights.
    """

    def kth(k: np.ndarray) -> np.ndarray:
        v = np.take_along_axis(z_sorted, k[None], axis=0)[0]
        after = np.take_along_axis(z_sorted, np.minimum(k + 1, len(z_sorted) - 1)[None], axis=0)[0]
        return np.where(v >= z_t, after, v)  # entries from z_t onward shift down by one

    return 0.5 * (kth(np.maximum(count - 1, 0) // 2) + kth(count // 2))


def whiten_klip_paco(psi: np.ndarray, phi: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Leave-one-night-out KLIP + PACO whitening (0% self-subtraction on moving objects).

    1. KLIP-LOO: subtracts leave-one-night-out temporal median static residual and
       seeing-correlated rank-1 static mode at high-variance static pixels.
    2. PACO-LOO: removes broad (>2.5") halo pedestal via 9x9 annulus and downweights
       pixels by leave-one-night-out local 5x5 excess variance (shrunk toward 1.0).
    """
    psi = np.asarray(psi, dtype=np.float32)
    phi = np.asarray(phi, dtype=np.float32)
    n, h, w = psi.shape
    valid = np.isfinite(psi) & np.isfinite(phi) & (phi > 0)
    sf = np.sqrt(np.where(valid, phi, 1.0)).astype(np.float32)
    z = np.where(valid, psi / sf, np.nan).astype(np.float32)

    # Global seeing/weight proxy vector v[t] for rank-1 static seeing mode
    v_raw = np.array([float(np.median(phi[t][valid[t]])) if np.any(valid[t]) else 0.0 for t in range(n)], dtype=np.float64)
    v_vec = v_raw - np.mean(v_raw)
    v_norm = float(np.linalg.norm(v_vec))
    v_vec = (v_vec / v_norm) if v_norm > 1e-12 else np.zeros(n, dtype=np.float64)

    # 9x9 ring kernel (r in [3, 4] px = 1.5"-2.0" radius) for broad halo pedestal
    yy, xx = np.mgrid[-4:5, -4:5]
    rr = np.hypot(yy, xx)
    ring_k = ((rr >= 3.0) & (rr <= 4.5)).astype(np.float32)
    ring_k /= ring_k.sum()

    psi_out = np.zeros_like(psi, dtype=np.float32)
    phi_out = np.zeros_like(phi, dtype=np.float32)

    z_fill = np.where(valid, z, np.float32(np.inf))
    z_sorted = np.sort(z_fill, axis=0)

    def whiten_night(t: int) -> None:
        others = [j for j in range(n) if j != t]
        z_oth = z[others]
        v_oth = valid[others]
        cnt_oth = v_oth.sum(axis=0)
        has_loo = cnt_oth >= 3

        # 1. Leave-one-night-out temporal median (robust to any other night's outlier)
        med_loo = np.where(has_loo, loo_median(z_sorted, z_fill[t], cnt_oth), np.float32(0.0))

        # Residual on other nights and target night
        r_oth = np.where(v_oth, z_oth - med_loo[None, :, :], 0.0)
        r_t = np.where(valid[t], z[t] - med_loo, 0.0)

        # Rank-1 seeing-mode KLIP-LOO at high-variance static pixels
        if v_norm > 1e-12 and len(others) >= 4:
            vo = v_vec[others].astype(np.float32)
            denom = float(np.sum(vo * vo))
            if denom > 1e-6:
                # Only apply where static residual variance across other nights is elevated
                rms_oth = np.sqrt(np.sum(r_oth * r_oth, axis=0) / np.maximum(cnt_oth, 1))
                coeff = np.tensordot(vo, r_oth, axes=(0, 0)) / denom
                pred = coeff * float(v_vec[t])
                static_hi = has_loo & (rms_oth > 1.5)
                r_t = np.where(static_hi & valid[t], r_t - np.clip(pred, -4.0, 4.0), r_t)

        # 2. Broad extended-halo pedestal removal (>2.5" scale)
        ring_m = ndimage.convolve(r_t, ring_k, mode="nearest")
        r_t = np.where(valid[t] & (np.abs(ring_m) > 0.35), r_t - ring_m, r_t)

        # 3. PACO-LOO local 5x5 excess variance across OTHER nights (t' != t)
        # Clip extreme single-night cosmic rays on other nights before variance estimate
        r_oth_sq = np.minimum(r_oth * r_oth, 36.0)
        var_pix = np.sum(r_oth_sq, axis=0) / np.maximum(cnt_oth, 1)
        var_loc = ndimage.uniform_filter(var_pix.astype(np.float32), size=5, mode="nearest")
        # Shrink toward 1.0 and never inflate weights above nominal (v_eff >= 1.0)
        v_eff = np.where(has_loo, np.maximum(1.0, 0.25 + 0.75 * var_loc), 1.0).astype(np.float32)

        phi_out[t] = np.where(valid[t], phi[t] / v_eff, 0.0)
        psi_out[t] = np.where(valid[t], (r_t * sf[t]) / v_eff, 0.0)

    with ThreadPoolExecutor(4) as pool:  # each worker holds a copy of the other nights
        list(pool.map(whiten_night, range(n)))

    return psi_out, phi_out


def run_klip_paco_suite(fields: list[str], shuffles: int = 5, name: str = "v14_klip_paco") -> dict:
    suite_dir = REPO_ROOT / "data" / "decam_multi_season" / "bench" / "suite_v1"
    reports = []
    for field in fields:
        fdir = suite_dir / field
        ndir = fdir / "native"
        rdir = fdir / "runs" / name
        rdir.mkdir(parents=True, exist_ok=True)
        code_dir = fdir / "code"
        truth = json.loads((fdir / "truth.json").read_text())
        t0 = time.perf_counter()

        with tempfile.TemporaryDirectory() as tmp:
            tmp_p = Path(tmp)
            # Whiten clean and injected native maps in memory -> temporary npz
            maps = {}
            for tag, fname in [("clean", "nightly_native.npz"), ("inj", "nightly_native_fakes150.npz")]:
                with np.load(ndir / fname) as z:
                    p_w, f_w = whiten_klip_paco(z["psi"], z["phi"])
                    out_p = tmp_p / f"{tag}.npz"
                    np.savez(out_p, mjd=z["mjd"], psi=p_w, phi=f_w, nx=z["nx"], ny=z["ny"], pix=z["pix"], ref=z["ref"])
                    maps[tag] = (out_p, z["mjd"].copy(), p_w, f_w, z["nx"], z["ny"], z["pix"], z["ref"])

            inj_c, _ = run_detector("v11_dist", code_dir, maps["inj"][0], rdir / "injected")
            clean_c, _ = run_detector("v11_dist", code_dir, maps["clean"][0], rdir / "clean")
            anti_c, _ = run_detector("v11_dist", code_dir, maps["clean"][0], rdir / "controls" / "anti_parallax", anti_parallax=True)

            shuf_c = []
            mjd_c = maps["clean"][1]
            perms = make_derangements(mjd_c, shuffles, seed=20270419 + hash(field) % 1000)
            for si, perm in enumerate(perms):
                sp = tmp_p / f"shuf_{si}.npz"
                np.savez(
                    sp, mjd=mjd_c, psi=maps["clean"][2][perm], phi=maps["clean"][3][perm],
                    nx=maps["clean"][4], ny=maps["clean"][5], pix=maps["clean"][6], ref=maps["clean"][7],
                )
                sc_p, _ = run_detector("v11_dist", code_dir, sp, rdir / "controls" / f"shuffle_{si}")
                shuf_c.append(sc_p)

        elapsed = time.perf_counter() - t0
        run_meta = dict(
            detector=name,
            run_name=name,
            bench_dir=str(fdir),
            injected_candidates=str(inj_c),
            clean_candidates=str(clean_c),
            anti_parallax_candidates=str(anti_c),
            shuffle_candidates=[str(p) for p in shuf_c],
            shuffle_perms=perms,
            timings={"total": round(elapsed, 2)},
        )
        (rdir / "run_meta.json").write_text(json.dumps(run_meta, indent=2))
        rep = evaluate_run(fdir, name)
        reports.append(rdir / "report.json")
        op0 = rep["operating_points"]["zero_ctrl"]
        op10 = rep["operating_points"]["far_10"]
        print(
            f"[{name}] {field}: zero_ctrl m50={op0['m50']} ({op0['overall']['hits']}/150) | "
            f"far_10 m50={op10['m50']} ({op10['overall']['hits']}/150) in {elapsed:.1f}s",
            flush=True,
        )

    pooled_dir = suite_dir / name
    pooled = pool_reports(reports, pooled_dir, title=name)
    print((pooled_dir / "POOLED_REPORT.md").read_text())
    return pooled


if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser()
    parser.add_argument("--fields", nargs="+", default=["s1", "x1", "c2", "e1"])
    parser.add_argument("--shuffles", type=int, default=5)
    parser.add_argument("--name", default="v14_klip_paco")
    args = parser.parse_args()
    run_klip_paco_suite(args.fields, shuffles=args.shuffles, name=args.name)
