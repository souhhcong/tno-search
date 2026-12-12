"""Shift-and-stack search of one DECam CCD night (output of decam_diff.py).

Velocity grid (arcsec/hr) in ecliptic-aligned axes: v_al = retrograde speed along the ecliptic
(science: +vmin..+vmax; null: the same speeds prograde, which no real TNO near opposition has),
v_pp = perpendicular, +-vperp. Steps keep trajectory error <= 0.5 binned px at the night's ends.
Uses the C engine of scripts/ztf_shift_stack.c. Threshold follows ztf_sweep.py:
thresh = max(6.8, max vetted null SNR + 0.8), on the trimmed SNR.
Validation: injected fakes (completeness vs magnitude) and known objects (SkyBoT + MPC Distant).

Usage: decam_search.py --work data/decam_bulge/f1_58696_work [--threads 10]
"""
import argparse
import json
import os
import sys
import time

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import requests
from astropy.io import fits
from astropy.wcs import WCS
from scipy import ndimage

sys.path.insert(0, os.path.dirname(__file__))
from ztf_sweep import (bilinear_sample_series, ensure_c_lib, load_c_lib, load_mpc_distant, run_stack,  # noqa: E402
                       sep_arcsec)


def skybot_field(ra, dec, jd, radius_deg):
    url = (f"https://ssp.imcce.fr/webservices/skybot/api/conesearch.php?-ep={jd:.6f}&-ra={ra:.6f}&-dec={dec:.6f}"
           f"&-sr={radius_deg:.4f}&-mime=text&-output=all")
    out = []
    try:
        r = requests.get(url, timeout=90)
        for line in r.text.splitlines():
            if line.startswith("#") or "|" not in line:
                continue
            p = [x.strip() for x in line.split("|")]
            ra_h = [float(v) for v in p[2].split()]
            de = p[3].split()
            sgn = -1 if de[0].startswith("-") else 1
            dd = [abs(float(v)) for v in de]
            out.append(dict(name=p[1], ra=15 * (ra_h[0] + ra_h[1] / 60 + ra_h[2] / 3600),
                            dec=sgn * (dd[0] + dd[1] / 60 + dd[2] / 3600), cls=p[4], mv=float(p[5]),
                            dra=float(p[8]), ddec=float(p[9])))
    except Exception as ex:  # noqa: BLE001
        print("SkyBoT error:", ex)
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--work", required=True)
    ap.add_argument("--threads", type=int, default=os.cpu_count() or 4)
    ap.add_argument("--vmin", type=float, default=0.8)
    ap.add_argument("--vmax", type=float, default=5.5)
    ap.add_argument("--vperp", type=float, default=0.6)
    ap.add_argument("--snr-cut", type=float, default=5.5)
    ap.add_argument("--max-peaks", type=int, default=4000)
    ap.add_argument("--lib", default="scripts/libztfstack.so")
    ap.add_argument("--c-src", default="scripts/ztf_shift_stack.c")
    a = ap.parse_args()
    t_start = time.time()
    meta = json.load(open(os.path.join(a.work, "meta.json")))
    ex = pd.DataFrame(meta["exposures"])
    tidx = ex.t.values.astype(int)
    psi = np.load(os.path.join(a.work, "cube_psi.npy"), mmap_mode="r")[tidx].astype(np.float32)
    phi = np.load(os.path.join(a.work, "cube_phi.npy"), mmap_mode="r")[tidx].astype(np.float32)
    diff = np.load(os.path.join(a.work, "cube_diff.npy"), mmap_mode="r")
    T, H, W = psi.shape
    dt = ex.dt_h.values.astype(np.float32)
    B = meta["bin"]
    pix = 0.263 * B
    grid = WCS(fits.Header.fromstring(meta["wcs"]))
    u_al, u_pp, J = np.array(meta["u_al"]), np.array(meta["u_pp"]), np.array(meta["J"]) / B   # binned px per arcsec
    print(f"T={T} frames, {W}x{H} binned px ({pix:.3f}\"), span {dt.min():.2f}..{dt.max():.2f} h", flush=True)

    # ---- static mask: persistent residuals / variables ----
    z = np.where(phi > 0, psi / np.sqrt(np.maximum(phi, 1e-20)), np.nan)
    medz = np.nanmedian(z, axis=0)
    madz = 1.4826 * np.nanmedian(np.abs(z - medz), axis=0)
    fval = np.isfinite(z).mean(0)
    del z
    bad = (np.abs(medz) > 0.5) | (madz > 1.4) | (fval < 0.5) | ~np.isfinite(medz)
    bad = ndimage.binary_dilation(bad, iterations=1)
    psi[:, bad] = 0
    phi[:, bad] = 0
    mask_frac = float(bad.mean())
    tot_phi = phi.sum(0)
    static_snr = psi.sum(0) / np.sqrt(np.maximum(tot_phi, 1e-20))
    min_phi = 0.5 * float(np.median(tot_phi[~bad]))
    depth_stack = 25 - 2.5 * np.log10(5 / np.sqrt(np.median(tot_phi[~bad])))
    print(f"static mask {mask_frac:.1%}; ideal 5-sigma stacked depth (r-equiv) {depth_stack:.2f}", flush=True)

    # ---- velocity grid ----
    dv = 0.5 * pix / np.abs(dt).max()
    v_al = np.arange(a.vmin, a.vmax + 1e-9, dv)
    v_pp = np.arange(-a.vperp, a.vperp + 1e-9, dv)
    AL, PP = np.meshgrid(v_al, v_pp, indexing="ij")
    AL, PP = AL.ravel(), PP.ravel()

    def to_pix(al, pp):
        e = al[:, None] * u_al[None, :] + pp[:, None] * u_pp[None, :]   # (N,2) east,north arcsec/hr
        v = (J @ e.T).astype(np.float32)
        return np.ascontiguousarray(v[0]), np.ascontiguousarray(v[1])

    vx_s, vy_s = to_pix(AL, PP)
    vx_n, vy_n = to_pix(-AL, PP)
    print(f"{len(AL)} velocities per sign (dv={dv:.3f}\"/hr)", flush=True)
    lib = load_c_lib(ensure_c_lib(a.c_src, a.lib))
    snr_s, vi_s, _, t_s = run_stack(lib, psi, phi, dt, vx_s, vy_s, min_phi, a.threads)
    snr_n, vi_n, _, t_n = run_stack(lib, psi, phi, dt, vx_n, vy_n, min_phi, a.threads)
    print(f"stack: science {t_s:.0f}s, null {t_n:.0f}s", flush=True)
    np.save(os.path.join(a.work, "best_snr_sci.npy"), snr_s)
    np.save(os.path.join(a.work, "best_snr_null.npy"), snr_n)

    bands = ex.band.values
    idx = np.arange(T)

    def series(x0, y0, vx, vy):
        ps = bilinear_sample_series(psi, x0, y0, vx, vy, dt)
        qs = bilinear_sample_series(phi, x0, y0, vx, vy, dt)
        return ps, qs

    def vet(x0, y0, al0, pp0, sign):
        best = (-1e9, al0, pp0)
        for step, half in ((dv, 1), (dv / 2, 1)):
            al_c, pp_c = best[1], best[2]
            for al in al_c + step * np.arange(-half, half + 1):
                for pp in pp_c + step * np.arange(-half, half + 1):
                    vx, vy = to_pix(np.array([sign * al]), np.array([pp]))
                    ps, qs = series(x0, y0, float(vx[0]), float(vy[0]))
                    q = qs.sum()
                    if q > 0 and ps.sum() / np.sqrt(q) > best[0]:
                        best = (ps.sum() / np.sqrt(q), al, pp)
        _, al, pp = best
        vx, vy = to_pix(np.array([sign * al]), np.array([pp]))
        vx, vy = float(vx[0]), float(vy[0])
        ps, qs = series(x0, y0, vx, vy)
        valid = qs > 0
        nv = int(valid.sum())
        if nv < 0.5 * T:
            return None
        snr = ps[valid].sum() / np.sqrt(qs[valid].sum())
        zz = ps[valid] / np.sqrt(qs[valid])
        o = np.argsort(zz)
        k = 2 if nv > 20 else 1
        keep = o[k:-k]
        snr_trim = ps[valid][keep].sum() / np.sqrt(qs[valid][keep].sum())

        def sub(m):
            m = valid & m
            q = qs[m].sum()
            return float(ps[m].sum() / np.sqrt(q)) if q > 0 else 0.0
        h1, h2 = sub(dt < 0), sub(dt >= 0)
        ev, od = sub(idx % 2 == 0), sub(idx % 2 == 1)
        bsnr = {b: sub(bands == b) for b in sorted(set(bands))}
        ys_t = np.clip(np.round(y0 + vy * dt).astype(int), 0, H - 1)
        xs_t = np.clip(np.round(x0 + vx * dt).astype(int), 0, W - 1)
        traj_static = float(np.median(static_snr[ys_t, xs_t]))
        # largest single-frame share of the signal (cosmic rays / one-frame artefacts)
        maxfrac = float(np.max(ps[valid]) / max(ps[valid].sum(), 1e-12)) if ps[valid].sum() > 0 else 1.0
        ok = (h1 >= 3) and (h2 >= 3) and (ev >= 3) and (od >= 3) and snr > 0 and (snr_trim / snr >= 0.75) \
            and (snr > max(traj_static, 0) + 3) and maxfrac < 0.25
        ra, dec = grid.pixel_to_world_values(B * x0 + (B - 1) / 2, B * y0 + (B - 1) / 2)
        flux = ps[valid].sum() / qs[valid].sum()
        return dict(x=float(x0), y=float(y0), ra=float(ra), dec=float(dec), v_al=float(sign * al), v_pp=float(pp),
                    vx=vx, vy=vy, snr=float(snr), snr_trim=float(snr_trim), h1=h1, h2=h2, even=ev, odd=od,
                    traj_static=traj_static, maxfrac=maxfrac, n_valid=nv, passed=bool(ok),
                    mag=float(25 - 2.5 * np.log10(flux)) if flux > 0 else np.nan,
                    **{f"snr_{b}": v for b, v in bsnr.items()})

    def peaks(best, vi, AL_, sign):
        lm = (best == ndimage.maximum_filter(best, size=9)) & (best >= a.snr_cut)
        lm[:8], lm[-8:], lm[:, :8], lm[:, -8:] = False, False, False, False
        ys, xs = np.nonzero(lm)
        o = np.argsort(best[ys, xs])[::-1][:a.max_peaks]
        rows = []
        for k in o:
            y0, x0 = int(ys[k]), int(xs[k])
            v = int(vi[y0, x0])
            if v < 0:
                continue
            r = vet(x0, y0, AL[v], PP[v], sign)
            if r is not None:
                r["snr_raw"] = float(best[y0, x0])
                rows.append(r)
        return pd.DataFrame(rows), len(ys)

    t0 = time.time()
    sci, nraw_s = peaks(snr_s, vi_s, AL, +1)
    null, nraw_n = peaks(snr_n, vi_n, AL, -1)
    print(f"vetting {time.time() - t0:.0f}s: raw peaks >= {a.snr_cut}: sci {nraw_s}, null {nraw_n}; "
          f"passed: sci {int(sci.passed.sum())}, null {int(null.passed.sum())}", flush=True)
    vnull = null[null.passed] if len(null) else null
    null_max = float(vnull.snr_trim.max()) if len(vnull) else 0.0
    thresh = max(6.8, null_max + 0.8)
    vsci = sci[sci.passed].copy()
    print(f"null max vetted trimmed SNR {null_max:.2f} -> threshold {thresh:.2f}", flush=True)
    for nm, df in (("null", vnull), ("sci", vsci)):
        if len(df):
            print(f"  top {nm}:")
            print(df.sort_values("snr_trim", ascending=False).head(8)[
                ["x", "y", "v_al", "v_pp", "snr", "snr_trim", "h1", "h2", "traj_static", "maxfrac", "mag"]].round(2).to_string(index=False))

    # ---- fakes ----
    fk = json.load(open(os.path.join(a.work, "fakes.json")))["fakes"]
    frows = []
    for f in fk:
        fx, fy = (f["x0"] - (B - 1) / 2) / B, (f["y0"] - (B - 1) / 2) / B
        # fraction of the fake's trajectory on unmasked pixels
        xs_t = np.clip(np.round(fx + f["vx"] / B * dt).astype(int), 0, W - 1)
        ys_t = np.clip(np.round(fy + f["vy"] / B * dt).astype(int), 0, H - 1)
        unmasked = float((~bad[ys_t, xs_t]).mean())
        rec = dict(f, bx=fx, by=fy, unmasked=unmasked, recovered=False, snr_trim=np.nan, snr_raw=float(snr_s[int(round(fy)), int(round(fx))]))
        if len(sci):
            d = np.hypot(sci.x - fx, sci.y - fy)
            dvv = np.hypot(sci.v_al - f["v_al"], sci.v_pp - f["v_pp"])
            m = (d < 3) & (dvv < 0.4)
            if m.any():
                j = sci[m].snr_trim.idxmax()
                rec.update(snr_trim=float(sci.snr_trim[j]), passed=bool(sci.passed[j]), mag_meas=float(sci.mag[j]),
                           recovered=bool(sci.passed[j] and sci.snr_trim[j] >= thresh))
                sci.loc[m, "fake_id"] = f["id"]
        frows.append(rec)
    fr = pd.DataFrame(frows)
    fr.to_csv(os.path.join(a.work, "fakes_recovery.csv"), index=False)
    edges = np.arange(np.floor(fr.mag.min() * 4) / 4, fr.mag.max() + 0.25, 0.25)
    comp = []
    for lo, hi in zip(edges[:-1], edges[1:]):
        s = fr[(fr.mag >= lo) & (fr.mag < hi)]
        if len(s):
            comp.append(dict(mag=0.5 * (lo + hi), n=len(s), eff=float(s.recovered.mean()),
                             eff_unmasked=float(s[s.unmasked > 0.7].recovered.mean()) if (s.unmasked > 0.7).any() else np.nan))
    comp = pd.DataFrame(comp)
    print("completeness vs r-equivalent mag:\n" + comp.round(2).to_string(index=False), flush=True)
    from scipy.optimize import curve_fit
    try:
        (m50, wdt, emax), _ = curve_fit(lambda m, m50, w, e: e / (1 + np.exp((m - m50) / w)),
                                        fr.mag.values, fr.recovered.values.astype(float), p0=(24, 0.3, 0.9),
                                        bounds=([20, 0.02, 0.1], [27, 2, 1]))
    except Exception:  # noqa: BLE001
        m50, wdt, emax = np.nan, np.nan, np.nan
    print(f"logistic fit: m50={m50:.2f}, width={wdt:.2f}, plateau={emax:.2f}", flush=True)
    fig, ax = plt.subplots(figsize=(6, 4))
    ax.plot(comp.mag, comp.eff, "o-", label="all fakes")
    ax.plot(comp.mag, comp.eff_unmasked, "s--", label="fakes >70% on unmasked px")
    mm_ = np.linspace(fr.mag.min(), fr.mag.max(), 200)
    if np.isfinite(m50):
        ax.plot(mm_, emax / (1 + np.exp((mm_ - m50) / wdt)), "k:", label=f"fit m50={m50:.2f}")
    ax.set_xlabel("r-equivalent mag (r-z=0.5, VR=r+0.1)")
    ax.set_ylabel("recovered (vetted, >= threshold)")
    ax.set_title(f"DECam bulge pilot: threshold SNR {thresh:.2f}")
    ax.legend()
    ax.grid(alpha=0.3)
    plt.tight_layout()
    plt.savefig(os.path.join(a.work, "completeness.png"), dpi=130)

    # ---- known objects ----
    jd_mid = meta["mjd_mid"] + 2400000.5
    cra, cdec = grid.pixel_to_world_values(meta["W"] / 2, meta["H"] / 2)
    sb = skybot_field(float(cra), float(cdec), jd_mid, 0.2)
    known = []
    for o in sb:
        x, y = grid.world_to_pixel_values(o["ra"], o["dec"])
        bx, by = (x - (B - 1) / 2) / B, (y - (B - 1) / 2) / B
        if not (0 <= bx < W and 0 <= by < H):
            continue
        rate = np.hypot(o["dra"], o["ddec"])
        rec = dict(o, bx=float(bx), by=float(by), rate=float(rate))
        if len(sci):
            d = np.hypot(sci.x - bx, sci.y - by)
            j = d.idxmin()
            rec.update(nearest_px=float(d[j]), cand_snr_trim=float(sci.snr_trim[j]), cand_passed=bool(sci.passed[j]),
                       cand_mag=float(sci.mag[j]), cand_v_al=float(sci.v_al[j]))
            if d[j] < 4:
                sci.loc[j, "known"] = o["name"]
        known.append(rec)
    kn = pd.DataFrame(known)
    if len(kn):
        print("known objects on the CCD (SkyBoT):\n" + kn.round(2).to_string(index=False), flush=True)
    mra, mdec, mnames, mv = load_mpc_distant(a.work, jd_mid)
    dd = sep_arcsec(float(cra), float(cdec), mra, mdec)
    print("MPC Distant objects within 0.2 deg of CCD centre:",
          [(mnames[i], round(float(mv[i]), 1), round(float(dd[i]), 0)) for i in np.nonzero(dd < 720)[0]], flush=True)

    # ---- survivors ----
    surv = vsci[vsci.snr_trim >= thresh].copy()
    surv["fake_id"] = sci.loc[surv.index, "fake_id"] if "fake_id" in sci else np.nan
    surv["known"] = sci.loc[surv.index, "known"] if "known" in sci else None
    surv = surv.sort_values("snr_trim", ascending=False)
    unk = surv[surv.fake_id.isna() & surv.known.isna()]
    print(f"survivors >= {thresh:.2f}: {len(surv)} (fakes {int(surv.fake_id.notna().sum())}, known "
          f"{int(surv.known.notna().sum())}, unexplained {len(unk)})", flush=True)
    if len(unk):
        print(unk.head(20).round(2).to_string(index=False))
    sci.to_csv(os.path.join(a.work, "peaks_sci.csv"), index=False)
    null.to_csv(os.path.join(a.work, "peaks_null.csv"), index=False)
    surv.to_csv(os.path.join(a.work, "survivors.csv"), index=False)

    # stamps of unexplained survivors + known objects
    show = [("UNK", r) for _, r in unk.head(8).iterrows()]
    for _, k in (kn.iterrows() if len(kn) else []):
        if k.get("nearest_px", 99) < 4:
            j = np.hypot(sci.x - k.bx, sci.y - k.by).idxmin()
            show.append((k["name"], sci.loc[j]))
    if show:
        fig, axs = plt.subplots(len(show), 3, figsize=(7, 2.3 * len(show)), squeeze=False)
        for i, (lbl, r) in enumerate(show):
            st = []
            for t in range(T):
                xc, yc = int(round(r.x + r.vx * dt[t])), int(round(r.y + r.vy * dt[t]))
                if 10 <= xc < W - 10 and 10 <= yc < H - 10:
                    st.append(diff[tidx[t], yc - 10:yc + 11, xc - 10:xc + 11])
            st = np.array(st)
            for j, (img, ttl) in enumerate(((st.mean(0), "mean"), (st[:len(st) // 2].mean(0), "1st half"),
                                            (st[len(st) // 2:].mean(0), "2nd half"))):
                axs[i, j].imshow(img, origin="lower", cmap="gray", vmin=-0.3, vmax=1.0)
                axs[i, j].set_xticks([]), axs[i, j].set_yticks([])
                if i == 0:
                    axs[i, j].set_title(ttl)
            axs[i, 0].set_ylabel(f"{lbl}\nSNR {r.snr_trim:.1f} m={r.mag:.2f}", fontsize=8)
        plt.tight_layout()
        plt.savefig(os.path.join(a.work, "stamps.png"), dpi=120)

    res = dict(T=T, span_h=float(dt.max() - dt.min()), mask_frac=mask_frac, depth_stack_ideal=float(depth_stack),
               n_vel=int(len(AL)), dv=float(dv), stack_s=[t_s, t_n], raw_peaks=[nraw_s, nraw_n],
               vetted_sci=int(len(vsci)), vetted_null=int(len(vnull)), null_max=null_max, thresh=thresh,
               n_survivors=int(len(surv)), n_unexplained=int(len(unk)), m50=float(m50), width=float(wdt), plateau=float(emax),
               completeness=comp.to_dict("records"), known=kn.to_dict("records") if len(kn) else [],
               runtime_s=time.time() - t_start)
    json.dump(res, open(os.path.join(a.work, "results.json"), "w"), indent=1, default=float)
    print(f"done in {time.time() - t_start:.0f}s")


if __name__ == "__main__":
    main()
