"""Idea #6: Learned Per-Pixel Artifact/LLR Weighting (Strict Leave-One-Field-Out CV on 4-field suite_v1)."""

from __future__ import annotations

import json
import sys
import tempfile
import time
from pathlib import Path

import numpy as np
from astropy.wcs import WCS
from scipy import ndimage
from scipy.optimize import minimize
sys.path.insert(0, str(next(p for p in Path(__file__).resolve().parents if p.name == "scripts")))
import codepaths  # noqa: E402

REPO_ROOT = Path(__file__).resolve().parents[2]
codepaths.add()
sys.path.insert(0, str(REPO_ROOT / "scripts" / "common" / "v9" / "code"))

from decam_multi_season.controls import make_derangements, run_detector
from decam_multi_season.metrics import evaluate_run, pool_reports
from decam_multi_season.tier3 import roc_auc

N_FEAT = 9
N_HID = 16


def extract_pixel_features(psi: np.ndarray, phi: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Compute 9 scale-invariant morphology + temporal-context features per pixel (N, H, W, 9).

    Returns (feats, z_snr, active_mask) where active_mask flags candidate/high-residual pixels.
    """
    psi = np.asarray(psi, dtype=np.float32)
    phi = np.asarray(phi, dtype=np.float32)
    n, h, w = psi.shape
    valid = np.isfinite(psi) & np.isfinite(phi) & (phi > 0)
    sf = np.sqrt(np.where(valid, phi, 1.0)).astype(np.float32)
    z = np.where(valid, psi / sf, 0.0).astype(np.float32)
    z_nan = np.where(valid, z, np.nan)

    # Prebuild ring kernels (0.5" pixels)
    yy, xx = np.mgrid[-5:6, -5:6]
    rr = np.hypot(yy, xx)
    k_ring35 = ((rr >= 3.0) & (rr <= 5.0)).astype(np.float32)
    k_ring35 /= k_ring35.sum()
    k_ring2 = ((rr >= 1.5) & (rr <= 2.5)).astype(np.float32)
    k_ring2 /= k_ring2.sum()

    feats = np.zeros((n, h, w, N_FEAT), dtype=np.float32)
    active = np.zeros((n, h, w), dtype=bool)

    for t in range(n):
        zt = z[t]
        vt = valid[t]
        denom = np.maximum(np.abs(zt), 1.0)

        ring35 = ndimage.convolve(zt, k_ring35, mode="nearest")
        ring2 = ndimage.convolve(zt, k_ring2, mode="nearest")
        min5 = ndimage.minimum_filter(zt, size=5, mode="nearest")
        max5 = ndimage.maximum_filter(zt, size=5, mode="nearest")
        gx = ndimage.sobel(zt, axis=1, mode="nearest")
        gy = ndimage.sobel(zt, axis=0, mode="nearest")
        aniso = np.abs(gx * gx - gy * gy) / np.maximum(gx * gx + gy * gy, 1.0)

        # Leave-one-night-out temporal stats
        others = [j for j in range(n) if j != t]
        v_oth = valid[others]
        cnt_oth = v_oth.sum(axis=0)
        with np.errstate(all="ignore"):
            med_loo = np.nanmedian(z_nan[others], axis=0).astype(np.float32)
        med_loo = np.where((cnt_oth >= 3) & np.isfinite(med_loo), med_loo, 0.0)
        r_oth = np.where(v_oth, z[others] - med_loo[None, :, :], 0.0)
        rms_oth = np.sqrt(np.sum(np.minimum(r_oth * r_oth, 36.0), axis=0) / np.maximum(cnt_oth, 1))
        mad_loc = ndimage.uniform_filter(rms_oth.astype(np.float32), size=5, mode="nearest")

        mask_frac = ndimage.uniform_filter((~vt).astype(np.float32), size=7, mode="nearest")
        med_phi = float(np.median(phi[t][vt])) if np.any(vt) else 1.0
        log_f_rel = np.where(vt, np.log(np.maximum(phi[t], 1e-12) / max(med_phi, 1e-12)), -5.0)

        feats[t, :, :, 0] = np.clip(ring35 / denom, -3.0, 3.0)
        feats[t, :, :, 1] = np.clip(min5 / denom, -5.0, 1.0)
        feats[t, :, :, 2] = np.clip((max5 + min5) / denom, -5.0, 5.0)
        feats[t, :, :, 3] = np.clip((zt - ring2) / denom, -3.0, 3.0)
        feats[t, :, :, 4] = np.clip(aniso, 0.0, 1.0)
        feats[t, :, :, 5] = np.clip(med_loo, -8.0, 8.0)
        feats[t, :, :, 6] = np.clip(mad_loc, 0.0, 8.0)
        feats[t, :, :, 7] = mask_frac
        feats[t, :, :, 8] = np.clip(log_f_rel, -4.0, 2.0)

        active[t] = vt & ((np.abs(zt) >= 2.0) | (mad_loc >= 1.5) | (mask_frac >= 0.05))

    return feats, z, active


class TinyMLP:
    """Pure-NumPy/SciPy L2-regularized 2-layer MLP (9 -> 16 tanh -> 1 sigmoid)."""

    def __init__(self, n_in: int = N_FEAT, n_hid: int = N_HID, l2: float = 1e-3):
        self.n_in = n_in
        self.n_hid = n_hid
        self.l2 = l2
        self.mu = np.zeros(n_in, dtype=np.float32)
        self.sd = np.ones(n_in, dtype=np.float32)
        self.w1 = np.zeros((n_in, n_hid), dtype=np.float64)
        self.b1 = np.zeros(n_hid, dtype=np.float64)
        self.w2 = np.zeros(n_hid, dtype=np.float64)
        self.b2 = 0.0

    def _unpack(self, theta: np.ndarray):
        i, h = self.n_in, self.n_hid
        n1 = i * h
        w1 = theta[:n1].reshape(i, h)
        b1 = theta[n1 : n1 + h]
        w2 = theta[n1 + h : n1 + 2 * h]
        b2 = theta[-1]
        return w1, b1, w2, b2

    def fit(self, X: np.ndarray, y: np.ndarray, seed: int = 42) -> "TinyMLP":
        X = np.asarray(X, dtype=np.float64)
        y = np.asarray(y, dtype=np.float64)
        self.mu = X.mean(axis=0).astype(np.float32)
        self.sd = np.maximum(X.std(axis=0), 1e-4).astype(np.float32)
        Xn = (X - self.mu) / self.sd
        # Class-balanced sample weights
        n_pos = max(float((y == 1).sum()), 1.0)
        n_neg = max(float((y == 0).sum()), 1.0)
        sw = np.where(y == 1, 0.5 / n_pos, 0.5 / n_neg)

        rng = np.random.default_rng(seed)
        n_par = self.n_in * self.n_hid + self.n_hid + self.n_hid + 1
        theta0 = rng.normal(0.0, 0.2, size=n_par)

        def loss_grad(th):
            w1, b1, w2, b2 = self._unpack(th)
            h_pre = Xn @ w1 + b1
            h_act = np.tanh(h_pre)
            logits = np.clip(h_act @ w2 + b2, -30.0, 30.0)
            p = 1.0 / (1.0 + np.exp(-logits))
            loss = -np.sum(sw * (y * np.log(p + 1e-12) + (1.0 - y) * np.log(1.0 - p + 1e-12)))
            loss += 0.5 * self.l2 * (np.sum(w1 * w1) + np.sum(w2 * w2))

            dlog = sw * (p - y)
            dw2 = h_act.T @ dlog + self.l2 * w2
            db2 = float(np.sum(dlog))
            dh = np.outer(dlog, w2) * (1.0 - h_act * h_act)
            dw1 = Xn.T @ dh + self.l2 * w1
            db1 = np.sum(dh, axis=0)
            grad = np.concatenate([dw1.ravel(), db1, dw2, [db2]])
            return float(loss), grad

        res = minimize(loss_grad, theta0, jac=True, method="L-BFGS-B", options={"maxiter": 120})
        self.w1, self.b1, self.w2, self.b2 = self._unpack(res.x)
        return self

    def predict_proba(self, X: np.ndarray) -> np.ndarray:
        Xn = (np.asarray(X, dtype=np.float32) - self.mu) / self.sd
        h_act = np.tanh(Xn @ self.w1.astype(np.float32) + self.b1.astype(np.float32))
        logits = np.clip(h_act @ self.w2.astype(np.float32) + np.float32(self.b2), -20.0, 20.0)
        return (1.0 / (1.0 + np.exp(-logits))).astype(np.float32)


def _sample_field_training_data(fdir: Path, max_per_class: int = 3000) -> tuple[np.ndarray, np.ndarray]:
    """Extract real injected PSF cores (y=1) vs clean-sky high-SNR artifacts (y=0)."""
    ndir = fdir / "native"
    truth = json.loads((fdir / "truth.json").read_text())
    with np.load(ndir / "nightly_native.npz") as zc:
        feats_c, z_c, _ = extract_pixel_features(zc["psi"], zc["phi"])
    with np.load(ndir / "nightly_native_fakes150.npz") as zi:
        feats_i, z_i, _ = extract_pixel_features(zi["psi"], zi["phi"])
        mjd = zi["mjd"]
        pix = float(zi["pix"])
        h, w = zi["psi"].shape[1], zi["psi"].shape[2]

    # Negatives: clean-sky high-SNR artifacts (z >= 4.0)
    neg_mask = z_c >= 4.0
    X_neg = feats_c[neg_mask]
    rng = np.random.default_rng(101)
    if len(X_neg) > max_per_class:
        X_neg = X_neg[rng.choice(len(X_neg), size=max_per_class, replace=False)]

    # Positives: injected real-star PSF cores (z >= 2.5) at truth positions
    wcs = WCS(naxis=2)
    wcs.wcs.ctype = ["RA---TAN", "DEC--TAN"]
    wcs.wcs.crval = [float(truth["meta"]["field_ra"]), float(truth["meta"]["field_dec"])]
    wcs.wcs.crpix = [w / 2.0 + 0.5, h / 2.0 + 0.5]
    wcs.wcs.cdelt = [-pix / 3600.0, pix / 3600.0]

    pos_list = []
    for f in truth["fakes"]:
        # Match each night by closest exposure MJD
        exps = f["exposures"]
        for t_idx, tm in enumerate(mjd):
            # Find any exposure within 0.5d of night mjd
            ra_t, dec_t = None, None
            for k, v in exps.items():
                if len(v) >= 4 and abs(float(v[3]) - float(tm)) < 0.5:
                    ra_t, dec_t = float(v[0]), float(v[1])
                    break
            if ra_t is None:
                # Fallback: use ra0, dec0 if exposure timestamps not stored in v[3]
                ra_t, dec_t = float(f["ra0"]), float(f["dec0"])
            px, py = wcs.all_world2pix(ra_t, dec_t, 0)
            ix, iy = int(round(float(px))), int(round(float(py)))
            if 5 <= ix < w - 5 and 5 <= iy < h - 5 and z_i[t_idx, iy, ix] >= 2.5:
                pos_list.append(feats_i[t_idx, iy, ix])
    X_pos = np.asarray(pos_list, dtype=np.float32) if pos_list else np.zeros((0, N_FEAT), dtype=np.float32)
    if len(X_pos) > max_per_class:
        X_pos = X_pos[rng.choice(len(X_pos), size=max_per_class, replace=False)]
    return X_pos, X_neg


def apply_learned_llr(psi: np.ndarray, phi: np.ndarray, model: TinyMLP) -> tuple[np.ndarray, np.ndarray]:
    """Weight (psi, phi) by learned P(clean_PSF | local_features) on active pixels."""
    feats, _, active = extract_pixel_features(psi, phi)
    w = np.ones(psi.shape, dtype=np.float32)
    if np.any(active):
        p_clean = model.predict_proba(feats[active])
        w[active] = p_clean
    return (psi * w).astype(np.float32), (phi * w).astype(np.float32)


def run_learned_llr_suite(fields: list[str], shuffles: int = 5, name: str = "v14_learned_llr") -> dict:
    suite_dir = REPO_ROOT / "data" / "decam_multi_season" / "bench" / "suite_v1"
    # Pre-extract training samples per field once
    field_samples = {f: _sample_field_training_data(suite_dir / f) for f in fields}
    reports = []

    for field in fields:
        # Strict Leave-One-Field-Out CV: train ONLY on fields != field
        X_pos = np.concatenate([field_samples[f][0] for f in fields if f != field], axis=0)
        X_neg = np.concatenate([field_samples[f][1] for f in fields if f != field], axis=0)
        X_tr = np.concatenate([X_pos, X_neg], axis=0)
        y_tr = np.concatenate([np.ones(len(X_pos)), np.zeros(len(X_neg))])
        model = TinyMLP().fit(X_tr, y_tr, seed=2027)

        # Evaluate held-out pixel-level ROC-AUC
        vp, vn = field_samples[field]
        auc = roc_auc(model.predict_proba(vp).tolist(), model.predict_proba(vn).tolist()) if (len(vp) and len(vn)) else float("nan")
        print(f"[{name}] LOFO-CV held-out {field}: train=({len(X_pos)}+, {len(X_neg)}-) | val_AUC={auc:.4f}", flush=True)

        fdir = suite_dir / field
        ndir = fdir / "native"
        rdir = fdir / "runs" / name
        rdir.mkdir(parents=True, exist_ok=True)
        code_dir = fdir / "code"
        truth = json.loads((fdir / "truth.json").read_text())
        t0 = time.perf_counter()

        with tempfile.TemporaryDirectory() as tmp:
            tmp_p = Path(tmp)
            maps = {}
            for tag, fname in [("clean", "nightly_native.npz"), ("inj", "nightly_native_fakes150.npz")]:
                with np.load(ndir / fname) as z:
                    p_w, f_w = apply_learned_llr(z["psi"], z["phi"], model)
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
            timings={"total": round(elapsed, 2), "lofo_val_auc": round(float(auc), 4)},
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
    parser.add_argument("--name", default="v14_learned_llr")
    args = parser.parse_args()
    run_learned_llr_suite(args.fields, shuffles=args.shuffles, name=args.name)
