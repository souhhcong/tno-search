"""KBMOD on the tuning tile, matched to v10_baseline and v17 (2016 season only).

    .venv/bin/python -B scripts/kbmod_compare/kbmod_bench.py prepare   # plan + cropped maps for Modal
    modal run scripts/kbmod_compare/kbmod_modal.py --upload             # send them to the Modal volume
    modal run --detach scripts/kbmod_compare/kbmod_modal.py --run       # all 36 searches on Modal GPUs
    modal run scripts/kbmod_compare/kbmod_modal.py --fetch              # results back to data/decam_multi_season/bench/.../kbmod/results
    .venv/bin/python -B scripts/kbmod_compare/kbmod_bench.py score     # matched cutoffs, paired comparison

KBMOD gets the same nightly matched-filter maps that v10_baseline and v17 search: each night becomes one KBMOD
image with sci = psi / phi, var = 1 / phi and a one-pixel PSF, so KBMOD's own psi and phi equal ours. What is
compared is the search and its statistic: KBMOD's velocity grid, its likelihood and its sigma-G filter.

Earth's parallax is removed per distance slice before KBMOD runs (the per-image affine resample of our old
S2 notebook, nearest pixel here). KBMOD then searches straight-line motion for what is left. Controls are the
ones v10_baseline used: anti-parallax and the same 30 night shuffles. Peaks within 4" are merged, as v10 does.
"""

from __future__ import annotations

import argparse
import json
import sys
import types
from pathlib import Path

import numpy as np
sys.path.insert(0, str(next(p for p in Path(__file__).resolve().parents if p.name == "scripts")))
import codepaths  # noqa: E402

codepaths.add()

import fake_tiles  # noqa: E402

fake_tiles.use("e1_kbo")
ROOT = fake_tiles.ROOT
OUT = ROOT / "kbmod"
NAME = "kbmod"

D_MIN, D_MAX = 250.0, 2000.0  # as v10_baseline; the 600 fakes are 250-2000 AU
SLICE_DINV = 1.5e-4  # step in 1/d between slices, as in the S2 notebook (24 slices)
VEL_TOL_PX = 2.0  # velocity-grid spacing gives at most 1" error at the arc ends
BOX = 300.0  # half-size of the search box at the reference date, arcsec (v10: BOX_ARCMIN = 10)
NMS_ARCSEC = 4.0  # v10 merges peaks within 4 search pixels of 1"
LH_COLLECT = 5.0  # keep KBMOD results above this; the cutoffs come from the controls
NUM_OBS = 4  # half of the 8 nights, as in the S2 notebook
KBMOD_COMMIT = "2f478b1a213da48e2930d859bd69aab9a9d807cb"

COMPARE = ("v10_baseline", NAME, "v17_tier1_v2_d12_1s")
# Written before any KBMOD result existed (15 December 2026). Nothing here is a pass/fail gate for a version;
# it fixes what is reported so the comparison cannot be chosen after the fact.
PROTOCOL = dict(
    question="Does KBMOD's search find more of the same 600 fakes than our single-season searches, at the same "
             "false-alarm rate on the same controls?",
    primary="fakes found at far_5 (5 false alarms per deg2 from anti-parallax + 30 night shuffles), KBMOD against "
            "v10_baseline and against v17_tier1_v2_d12_1s, paired one-sided binomial test each way",
    also_reported=["zero_ctrl and far_10 operating points", "m50", "clean-sky peaks above each cutoff",
                   "GPU time per tile"],
    caveats=["KBMOD searches 250-2000 AU and v17_tier1_v2_d12_1s 180-2000 AU; the fakes are all 250-2000 AU",
             "KBMOD sees our nightly maps, not its own difference images, so only the search is compared"],
)


def _s2_common():
    sys.path.insert(0, str(fake_tiles.REPO_ROOT / "scripts" / "common" / "v9" / "code"))
    f = types.ModuleType("fields")
    f.RA, f.DEC, f.LO, f.HI, f.RAW_DIR, f.OUT = fake_tiles.RA, fake_tiles.DEC, fake_tiles.LO, fake_tiles.HI, "", ""
    sys.modules["fields"] = f
    import s2_common

    return s2_common


def _affines(s2, wcs, mjd, ref, inv_d, nx, ny, pix, anti, step=600.0):
    """Per-night (M, off): input map pixel (row, col) = M @ output map pixel + off, which holds a body at
    distance 1/inv_d still at its reference-date pixel. Anti mirrors Earth's path about the reference date,
    exactly as the v10 anti-parallax control does."""
    orig = s2.earth_xyz
    if anti:
        e_ref = orig(ref)[0]
        s2.earth_xyz = lambda m: 2.0 * e_ref - orig(m)
    try:
        cx, cy = nx / 2.0 - 0.5, ny / 2.0 - 0.5

        def shift_px(px, py):
            ra, dec = wcs.pixel_to_world_values(px, py)
            o = s2.offsets(mjd, ref, inv_d, (0.0, 0.0), float(ra), float(dec))
            return -o[:, 0] / pix, o[:, 1] / pix  # x grows west, y north

        d0x, d0y = shift_px(cx, cy)
        d1x, d1y = shift_px(cx + step, cy)
        d2x, d2y = shift_px(cx, cy + step)
    finally:
        s2.earth_xyz = orig
    dxx, dyx_ = (d1x - d0x) / step, (d1y - d0y) / step  # d(dx)/dx, d(dy)/dx
    dxy_, dyy = (d2x - d0x) / step, (d2y - d0y) / step  # d(dx)/dy, d(dy)/dy
    out = []
    for i in range(len(mjd)):
        m = [[1 + dyy[i], dyx_[i]], [dxy_[i], 1 + dxx[i]]]
        off = [d0y[i] - dyx_[i] * cx - dyy[i] * cy, d0x[i] - dxx[i] * cx - dxy_[i] * cy]
        out.append(dict(M=m, off=off))
    return out, float(np.abs(d0x).max()), float(np.abs(d0y).max())


def prepare() -> None:
    from controls import make_derangements
    from metrics import _make_wcs

    s2 = _s2_common()
    clean = fake_tiles.maps_path(0, "2016")
    with np.load(clean) as z:
        mjd, ref, pix, nx, ny = z["mjd"].astype(float), float(z["ref"]), float(z["pix"]), int(z["nx"]), int(z["ny"])
    wcs = _make_wcs(fake_tiles.RA, fake_tiles.DEC, nx, ny, pix)
    edges = np.linspace(1 / D_MAX, 1 / D_MIN, int(np.ceil((1 / D_MIN - 1 / D_MAX) / SLICE_DINV)) + 1)
    centers, half_w = 0.5 * (edges[1:] + edges[:-1]), 0.5 * (edges[1] - edges[0])
    o = s2.offsets([ref - 0.5, ref + 0.5], ref, 1 / 500.0)
    r1 = float(np.hypot(*(o[1] - o[0])) * 500.0)  # reflex rate per unit 1/d, arcsec/day
    span, lead = float(mjd.max() - mjd.min()), float(ref - mjd[0])
    lever = float(max(ref - mjd.min(), mjd.max() - ref))
    slices, vmax_all, shift_x, shift_y = [], 0.0, 0.0, 0.0
    for c in centers:
        vmax = 1.1 * (r1 * half_w + float(s2.escape_speed(c + half_w))) / pix  # px/day per axis
        nsteps = int(np.ceil(2 * vmax * span / VEL_TOL_PX)) + 1
        sl = dict(inv_d=float(c), dist_au=float(1 / c), vmax_px=vmax, nsteps=nsteps)
        for mode in ("normal", "anti"):
            aff, sx, sy = _affines(s2, wcs, mjd, ref, c, nx, ny, pix, anti=(mode == "anti"))
            sl[mode] = aff
            shift_x, shift_y = max(shift_x, sx), max(shift_y, sy)
        slices.append(sl)
        vmax_all = max(vmax_all, vmax)
    cx, cy = nx / 2.0 - 0.5, ny / 2.0 - 0.5
    half_out = int(np.ceil(BOX / pix + vmax_all * lever + 5))
    x0, y0 = int(np.floor(cx - half_out)), int(np.floor(cy - half_out))
    size = 2 * half_out + 2
    # source crop: the output crop plus the largest parallax shift, clipped to the map
    sx0, sx1 = max(0, int(x0 - shift_x - 8)), min(nx, int(x0 + size + shift_x + 8))
    sy0, sy1 = max(0, int(y0 - shift_y - 8)), min(ny, int(y0 + size + shift_y + 8))
    (OUT / "maps").mkdir(parents=True, exist_ok=True)
    sources = {"clean": clean, **{f"fakes_{s}": fake_tiles.maps_path(s, "2016") for s in fake_tiles.SEEDS}}
    for name, path in sources.items():
        dest = OUT / "maps" / f"{name}.npz"
        if dest.is_file():
            continue
        with np.load(path) as z:
            if not np.allclose(z["mjd"], mjd):
                raise ValueError(f"{path}: nights differ from the clean maps")
            np.savez(dest, psi=z["psi"][:, sy0:sy1, sx0:sx1], phi=z["phi"][:, sy0:sy1, sx0:sx1])
        print(f"wrote {dest} ({dest.stat().st_size / 1e6:.0f} MB)")
    perms = make_derangements(mjd, fake_tiles.SHUFFLES, seed=fake_tiles.SHUFFLE_SEED)
    parts = {"clean": dict(source="clean", perm=None, anti=False), "anti": dict(source="clean", perm=None, anti=True)}
    parts |= {f"fakes_{s}": dict(source=f"fakes_{s}", perm=None, anti=False) for s in fake_tiles.SEEDS}
    parts |= {f"shuffle_{i}": dict(source="clean", perm=[int(v) for v in p], anti=False) for i, p in enumerate(perms)}
    plan = dict(
        tile="e1/t-04+02 (e1_kbo)", kbmod_commit=KBMOD_COMMIT, mjd=mjd.tolist(), ref=ref, pix=pix, nx=nx, ny=ny,
        box_arcsec=BOX, nms_arcsec=NMS_ARCSEC, lh_collect=LH_COLLECT, num_obs=NUM_OBS, lead_days=lead,
        out_origin=[x0, y0], out_size=[size, size], src_origin=[sx0, sy0],
        x_bounds=[int(cx - x0 - BOX / pix - vmax_all * lead - 2), int(cx - x0 + BOX / pix + vmax_all * lead + 2)],
        y_bounds=[int(cy - y0 - BOX / pix - vmax_all * lead - 2), int(cy - y0 + BOX / pix + vmax_all * lead + 2)],
        slices=slices, parts=parts, protocol=PROTOCOL,
    )
    (OUT / "plan.json").write_text(json.dumps(plan))
    nvel = sum(s["nsteps"] ** 2 for s in slices)
    starts = (plan["x_bounds"][1] - plan["x_bounds"][0]) * (plan["y_bounds"][1] - plan["y_bounds"][0])
    print(f"{len(slices)} slices {D_MIN:.0f}-{D_MAX:.0f} AU, {nvel} velocities, {starts} start pixels, "
          f"{nvel * starts:.2e} trajectories per search, {len(parts)} searches; output crop {size} px, "
          f"source crop {sx1 - sx0}x{sy1 - sy0} px")


def export() -> None:
    """Rebuild the 2016 maps of every round in OUT/diffbuild with --export-diffs. The rebuilt nightly maps must
    equal the ones v10 and v17 searched, which shows the fakes and processing are the same."""
    from field_registry import check_disk_reserve
    from common.orbits import draw_population
    from prepare import _run_process

    plans = [p for layer in fake_tiles.LAYERS for p in json.loads((fake_tiles.raw_dir(layer) / "plan.json").read_text())]
    common = dict(field_ra=fake_tiles.RA, field_dec=fake_tiles.DEC, mjd_ref=fake_tiles.REF, exp_keys=[p[0] for p in plans],
                  mjds=np.array([p[1]["mjd_obs"] for p in plans], dtype=float),
                  bands=[p[1]["ifilter"][0] for p in plans], mag_range=fake_tiles.MAG_RANGE, color_mode=fake_tiles.T.color_mode)
    for seed in (0, *fake_tiles.SEEDS):
        folder = OUT / "diffbuild" / f"round_{seed}"
        name = "diffs" + (f"_fakes{fake_tiles.N_FAKES}" if seed else "")
        got = folder / f"seed_{seed}" / f"{name}.npz"
        if not got.is_file():
            check_disk_reserve(22_000_000_000)
            truth = draw_population(n=fake_tiles.N_FAKES if seed else 0, seed=seed, dist_range=(250.0, 2000.0), **common)
            code = fake_tiles.stage(folder, "2016", truth)
            args = ["--seed", str(seed), "--export-diffs"]
            args += ["--fakes-file", str(folder / "fakes_input.json")] if seed else ["--fakes", "0"]
            sec = _run_process(code, args, folder / "process.log", keep_dq7=False)
            print(f"round {seed}: {sec:.0f} s", flush=True)
        night = got.with_name(fake_tiles.maps_path(seed, "2016").name)
        with np.load(night) as a, np.load(fake_tiles.maps_path(seed, "2016")) as b:
            same = all(np.array_equal(a[k], b[k], equal_nan=True) for k in ("mjd", "psi", "phi"))
            worst = float(np.nanmax(np.abs(a["psi"] - b["psi"])))
        with np.load(got) as d:
            print(f"round {seed}: {len(d['mjd'])} exposures, bands {''.join(d['band'])}, nightly maps identical: {same} "
                  f"(max |psi| difference {worst:.2e})", flush=True)


PSF_SIGMA_PX = 1.6 / 2.3548 / 0.5  # the difference images are matched to a 1.6" Gaussian (TARGET_FWHM)


def _noise_scale(path: str) -> list[float]:
    """Per exposure, the robust spread of PSF-filtered SNR on blank sky in the central 500" when the variance is
    the exported pixel sigma squared. Resampling and PSF matching correlate the noise, so the spread is 1.7-3.2,
    not 1. KBMOD is given var = (sigma * scale)^2, as our map builder rescales each night."""
    from scipy import ndimage

    s = PSF_SIGMA_PX
    r = int(np.ceil(4 * s))
    g = np.exp(-0.5 * ((np.arange(-r, r + 1)[:, None]) ** 2 + (np.arange(-r, r + 1)[None]) ** 2) / s**2)
    g /= g.sum()
    out = []
    with np.load(path) as z:
        sci, sig = z["sci"], z["sigma"]
    cy, cx = sci.shape[1] // 2, sci.shape[2] // 2
    for i in range(len(sci)):
        d = sci[i, cy - 500:cy + 500, cx - 500:cx + 500]
        ok = np.isfinite(d)
        psi = ndimage.convolve(np.where(ok, d, 0) / sig[i] ** 2, g)
        phi = ndimage.convolve(ok / sig[i] ** 2, g**2)
        snr = psi / np.sqrt(np.maximum(phi, 1e-30))
        m = phi > 0.5 * np.median(phi[phi > 0])
        out.append(float(1.4826 * np.median(np.abs(snr[m] - np.median(snr[m])))))
    return out


def prepare_exp() -> None:
    """Plan for KBMOD on the per-exposure difference images with a Gaussian PSF. Night shuffles move every
    exposure of a night to the slot of another night, as v10's shuffles move nightly maps."""
    from controls import make_derangements
    from metrics import _make_wcs

    s2 = _s2_common()
    base = json.loads((OUT / "plan.json").read_text())  # geometry of the nightly-map run
    ref, pix, nx, ny = base["ref"], base["pix"], base["nx"], base["ny"]
    wcs = _make_wcs(fake_tiles.RA, fake_tiles.DEC, nx, ny, pix)
    meta, files = None, {}
    for name, seed in {"clean": 0, **{f"fakes_{s}": s for s in fake_tiles.SEEDS}}.items():
        src = OUT / "diffbuild" / f"round_{seed}" / f"seed_{seed}" / ("diffs" + (f"_fakes{fake_tiles.N_FAKES}" if seed else "") + ".npz")
        with np.load(src) as z:  # uploaded whole and cropped on Modal: no second local copy
            m = dict(mjd=z["mjd"].astype(float), band=[str(b) for b in z["band"]], shape=list(z["sci"].shape))
        if meta is None:
            meta = m
        elif not np.array_equal(meta["mjd"], m["mjd"]):
            raise ValueError(f"{src}: exposures differ from the clean round")
        if m["shape"][1:] != [ny, nx]:
            raise ValueError(f"{src}: grid {m['shape']} is not {ny}x{nx}")
        files[name] = str(src)
    noise_scale = _noise_scale(files["clean"])
    mjd = meta["mjd"]
    night = np.floor(mjd - 0.625).astype(int)
    nights = sorted(set(night))
    nmean = np.array([mjd[night == n].mean() for n in nights])
    with np.load(fake_tiles.maps_path(0, "2016")) as z:
        if not np.allclose(z["mjd"], nmean):
            raise ValueError("nightly means differ from the nightly maps' dates")
    perms = make_derangements(nmean, fake_tiles.SHUFFLES, seed=fake_tiles.SHUFFLE_SEED)
    slot = {n: i for i, n in enumerate(nights)}

    def part(source, perm, anti):
        times = mjd.copy()
        if perm is not None:
            for i, j in enumerate(perm):  # night j's exposures take night i's place
                sel = night == nights[j]
                times[sel] = mjd[sel] + (nmean[i] - nmean[j])
        order = np.argsort(times, kind="stable")
        aff = [_affines(s2, wcs, times[order], ref, sl["inv_d"], nx, ny, pix, anti)[0] for sl in base["slices"]]
        return dict(source=source, order=order.tolist(), times=times[order].tolist(), anti=anti, aff=aff)

    parts = {"clean": part("clean", None, False), "anti": part("clean", None, True)}
    parts |= {f"fakes_{s}": part(f"fakes_{s}", None, False) for s in fake_tiles.SEEDS}
    parts |= {f"shuffle_{i}": part("clean", list(p), False) for i, p in enumerate(perms)}
    plan = {k: v for k, v in base.items() if k not in ("parts", "mjd", "lead_days")}
    lead = float(ref - mjd.min())
    vmax_all = max(sl["vmax_px"] for sl in base["slices"])
    cx, cy = nx / 2.0 - 0.5, ny / 2.0 - 0.5
    x0, y0 = base["out_origin"]
    plan |= dict(
        mode="exposures", lh_collect=LH_COLLECT_EXP, noise_scale=noise_scale, files=files, src_origin=[0, 0], psf_sigma_px=PSF_SIGMA_PX, num_obs=10, nights=[int(n) for n in nights],
        bands=meta["band"], lead_days=lead, parts=parts,
        x_bounds=[int(cx - x0 - BOX / pix - vmax_all * lead - 2), int(cx - x0 + BOX / pix + vmax_all * lead + 2)],
        y_bounds=[int(cy - y0 - BOX / pix - vmax_all * lead - 2), int(cy - y0 + BOX / pix + vmax_all * lead + 2)],
        peak_offset_max=6, pred_line_params=[4.0, 2, 60], stamp_radius=10, stamp_lh=STAMP_LH,
    )
    plan["slices"] = [{k: v for k, v in sl.items() if k not in ("normal", "anti")} for sl in base["slices"]]
    (OUT / "plan_exp.json").write_text(json.dumps(plan))
    print(f"{len(mjd)} exposures on {len(nights)} nights ({''.join(meta['band'])}), {len(parts)} searches, "
          f"plan {(OUT / 'plan_exp.json').stat().st_size / 1e6:.1f} MB")


STAMP_LH = 7.0  # rows at or above this likelihood keep their 21x21 mean coadd, for the CNN
LH_COLLECT_EXP = 6.0  # below KBMOD's default 10, so the control tail sets the cutoff (variance corrected by noise_scale)


def _nms(rows: list[dict], r: float) -> list[dict]:
    from scipy.spatial import cKDTree

    rows = sorted(rows, key=lambda c: -c["score"])
    if not rows:
        return rows
    pts = np.array([[c["e0"], c["n0"]] for c in rows])
    tree, taken, keep = cKDTree(pts), np.zeros(len(rows), bool), []
    for i, c in enumerate(rows):
        if taken[i]:
            continue
        keep.append(c)
        taken[tree.query_ball_point(pts[i], r)] = True
    return keep


def score() -> dict:
    from scipy.stats import binomtest

    plan = json.loads((OUT / "plan.json").read_text())
    runs = ROOT / "runs" / NAME
    runs.mkdir(parents=True, exist_ok=True)
    gpu_seconds = {}
    for part in plan["parts"]:
        files = sorted((OUT / "results" / part).glob("slice_*.json"))
        if len(files) != len(plan["slices"]):
            raise SystemExit(f"{part}: {len(files)} of {len(plan['slices'])} slices fetched")
        rows, sec = [], 0.0
        for f in files:
            d = json.loads(f.read_text())
            rows += d["candidates"]
            sec += d["seconds"]
        cands = _nms([c for c in rows if abs(c["e0"]) <= BOX and abs(c["n0"]) <= BOX], NMS_ARCSEC)
        (runs / f"{part}.json").write_text(json.dumps(dict(seconds=round(sec, 1), candidates=cands)))
        gpu_seconds[part] = sec
    scored = {n: fake_tiles.score(n, light_time=True) for n in COMPARE}  # where images show the fakes
    out = dict(tile=plan["tile"], protocol=plan["protocol"], gpu_seconds_per_search=float(np.median(list(gpu_seconds.values()))),
               detectors={})
    for n, (rows, rep) in scored.items():
        for other in COMPARE:
            if other == n:
                continue
            orows, orep = scored[other]
            for op, _ in fake_tiles.OPS:
                a = [f["best_score"] is not None and f["best_score"] > orep["operating_points"][op]["threshold"] for f in orows]
                b = [f["best_score"] is not None and f["best_score"] > rep["operating_points"][op]["threshold"] for f in rows]
                g, l = sum(y and not x for x, y in zip(a, b)), sum(x and not y for x, y in zip(a, b))
                p = binomtest(g, g + l, 0.5, alternative="greater").pvalue if g + l else 1.0
                rep["operating_points"][op].setdefault("vs", {})[other] = dict(gained=g, lost=l, p=float(p))
        out["detectors"][n] = rep
    (runs / "compare.json").write_text(json.dumps(out, indent=1))
    for op, _ in fake_tiles.OPS:
        for n, rep in out["detectors"].items():
            o = rep["operating_points"][op]
            vs = "  ".join(f"vs {k}: +{v['gained']} -{v['lost']} p={v['p']:.2g}" for k, v in o["vs"].items())
            print(f"{op:10s}{n:22s} thr {o['threshold']:7.3f} ctrl {o['ctrl_fp']:2d} clean {o['clean_above']:2d} "
                  f"hits {o['overall']['hits']:3d}/600 m50 {o['m50']}  {vs}")
    print(f"KBMOD GPU seconds per search (median): {out['gpu_seconds_per_search']:.0f}")
    return out


EXP_VARIANTS = ("kbmod_exp", "kbmod_exp_peak", "kbmod_exp_line", "kbmod_exp_cnn")
FOLDS = {"A": [f"fakes_{s}" for s in fake_tiles.SEEDS[:2]] + ["anti"] + [f"shuffle_{i}" for i in range(15)],
         "B": [f"fakes_{s}" for s in fake_tiles.SEEDS[2:]] + ["clean"] + [f"shuffle_{i}" for i in range(15, 30)]}


def cnn_inputs() -> None:
    """Where the images show each fake, and the two folds, for train_cnn on Modal."""
    fakes: dict[str, list] = {}
    for f in fake_tiles.fake_rows(light_time=True):
        fakes.setdefault(f"fakes_{f['seed']}", []).append([f["e0"], f["n0"]])
    (OUT / "cnn_inputs.json").write_text(json.dumps(dict(fakes=fakes, folds=FOLDS)))
    print({k: len(v) for k, v in fakes.items()}, {k: len(v) for k, v in FOLDS.items()})


def _compare(names: tuple[str, ...], out_path: Path, extra: dict | None = None) -> dict:
    from scipy.stats import binomtest

    scored = {n: fake_tiles.score(n, light_time=True) for n in names}
    out = dict(extra or {}, detectors={})
    for n, (rows, rep) in scored.items():
        for other in names:
            if other == n:
                continue
            orows, orep = scored[other]
            for op, _ in fake_tiles.OPS:
                a = [f["best_score"] is not None and f["best_score"] > orep["operating_points"][op]["threshold"] for f in orows]
                b = [f["best_score"] is not None and f["best_score"] > rep["operating_points"][op]["threshold"] for f in rows]
                g, l = sum(y and not x for x, y in zip(a, b)), sum(x and not y for x, y in zip(a, b))
                p = binomtest(g, g + l, 0.5, alternative="greater").pvalue if g + l else 1.0
                rep["operating_points"][op].setdefault("vs", {})[other] = dict(gained=g, lost=l, p=float(p))
        out["detectors"][n] = rep
    out_path.write_text(json.dumps(out, indent=1))
    return out


def score_exp() -> dict:
    plan = json.loads((OUT / "plan_exp.json").read_text())
    have_cnn = (OUT / "cnn" / "clean.npz").is_file()
    variants = EXP_VARIANTS if have_cnn else EXP_VARIANTS[:3]
    gpu = {}
    for part in plan["parts"]:
        files = sorted((OUT / "results_exp" / part).glob("slice_*.npz"))
        if len(files) != len(plan["slices"]):
            raise SystemExit(f"{part}: {len(files)} of {len(plan['slices'])} slices fetched")
        cnn = {}
        if have_cnn:
            with np.load(OUT / "cnn" / f"{part}.npz") as c:
                for k, r, ok in zip(c["slice"], c["row"], c["cnn_class"]):
                    cnn[(int(k), int(r))] = bool(ok)
        rows = {v: [] for v in variants}
        sec = 0.0
        for f in files:
            k = int(f.stem.split("_")[1])
            with np.load(f) as z:
                sec += float(z["seconds"][0])
                n = len(z["score"])
                masks = {"kbmod_exp": np.ones(n, bool), "kbmod_exp_peak": z["in_peak"], "kbmod_exp_line": z["in_line"]}
                if have_cnn:
                    m = np.zeros(n, bool)
                    for i in z["stamp_index"]:
                        m[i] = cnn[(k, int(i))]
                    masks["kbmod_exp_cnn"] = m
                for v in variants:
                    for i in np.flatnonzero(masks[v] & (np.abs(z["e0"]) <= BOX) & (np.abs(z["n0"]) <= BOX)):
                        rows[v].append(dict(score=float(z["score"][i]), e0=float(z["e0"][i]), n0=float(z["n0"][i]),
                                            dist_au=float(z["dist_au"]), ve=float(z["ve"][i]), vn=float(z["vn"][i])))
        gpu[part] = sec
        for v in variants:
            d = ROOT / "runs" / v
            d.mkdir(parents=True, exist_ok=True)
            (d / f"{part}.json").write_text(json.dumps(dict(seconds=round(sec, 1), candidates=_nms(rows[v], NMS_ARCSEC))))
    names = ("v10_baseline", "v17_tier1_v2_d12_1s", NAME, *variants)
    out = _compare(names, ROOT / "runs" / "kbmod_exp" / "compare.json",
                   dict(tile=plan["tile"], gpu_seconds_per_search=float(np.median(list(gpu.values()))),
                        stamp_lh=plan["stamp_lh"]))
    for op, _ in fake_tiles.OPS:
        for n, rep in out["detectors"].items():
            o = rep["operating_points"][op]
            vs = "  ".join(f"vs {k}: +{v['gained']} -{v['lost']}" for k, v in o["vs"].items() if k in ("v10_baseline", "v17_tier1_v2_d12_1s"))
            print(f"{op:10s}{n:22s} thr {o['threshold']:7.3f} clean {o['clean_above']:2d} hits {o['overall']['hits']:3d}/600 "
                  f"m50 {o['m50']}  {vs}")
    print(f"GPU seconds per search (median): {out['gpu_seconds_per_search']:.0f}")
    return out


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("action", choices=("export", "prepare", "prepare_exp", "cnn_inputs", "score", "score_exp"))
    args = ap.parse_args()
    {"export": export, "prepare": prepare, "prepare_exp": prepare_exp, "cnn_inputs": cnn_inputs, "score": score, "score_exp": score_exp}[args.action]()
