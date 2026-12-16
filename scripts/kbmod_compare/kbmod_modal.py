"""KBMOD searches of the tuning tile on Modal GPUs. Inputs come from `kbmod_bench.py prepare`.

    modal run scripts/kbmod_compare/kbmod_modal.py --smoke-test            # GPU, CUDA build, files on the volume
    modal run scripts/kbmod_compare/kbmod_modal.py --upload             # plan + cropped maps -> volume
    modal run scripts/kbmod_compare/kbmod_modal.py --one clean --slices 23   # one slice of one search, for timing
    modal run --detach scripts/kbmod_compare/kbmod_modal.py --run       # every search; finished slices are skipped
    modal run scripts/kbmod_compare/kbmod_modal.py --fetch              # slice results -> data/decam_multi_season/bench/.../kbmod/results
    Add --exp to upload, --one, --run and --fetch for the per-exposure difference images (plan_exp.json);
    --cnn trains the cross-fitted CNN on those results (inputs from `kbmod_bench.py cnn_inputs`).

Each slice runs in a fresh process, because KBMOD holds GPU and host memory between searches. KBMOD falls back
to the CPU when it was built without CUDA; here that is an error.
"""
import json
import os
import subprocess
import sys
import time

import modal

KBMOD_COMMIT = "2f478b1a213da48e2930d859bd69aab9a9d807cb"  # same as scripts/kbmod_compare/modal_run.py
GPU = os.environ.get("MODAL_GPU", "T4")
VOL = "/vol"
SUB = "e1_kbo"
HERE = os.path.dirname(os.path.abspath(__file__))
LOCAL = os.path.join(os.path.dirname(os.path.dirname(HERE)), "data", "decam_multi_season", "bench", "tune_e1_t-04+02_kbo", "kbmod")

image = (
    modal.Image.from_registry("nvidia/cuda:12.6.3-devel-ubuntu22.04", add_python="3.12")
    .apt_install("git", "build-essential")
    .pip_install("cmake>=3.23", "pybind11>=2.10", "setuptools_scm>=8", "packaging", "wheel")
    .run_commands(
        "git clone -q https://github.com/dirac-institute/kbmod.git /content/kbmod",
        f"cd /content/kbmod && git checkout -q {KBMOD_COMMIT} && git submodule update -q --init --recursive",
        "pip install /content/kbmod",
    )
    .pip_install("scipy")
    .env({"PYTHONUNBUFFERED": "1"})
)
app = modal.App("tno-kbmod-bench", image=image)
vol = modal.Volume.from_name("tno-kbmod-bench", create_if_missing=True)


def slice_main(part: str, k: int) -> None:
    """One distance slice of one search, in its own process. Writes results/<part>/slice_KK.json."""
    import logging

    import numpy as np
    from scipy import ndimage
    from scipy.spatial import cKDTree

    import kbmod.search as kb
    from kbmod.configuration import SearchConfiguration
    from kbmod.core.image_stack_py import ImageStackPy
    from kbmod.run_search import SearchRunner

    if not kb.HAS_CUDA:
        raise SystemExit("KBMOD was built without CUDA; refusing to run on the CPU")
    logging.getLogger("kbmod").setLevel(logging.WARNING)
    base = f"{VOL}/{SUB}"
    plan = json.load(open(f"{base}/plan.json"))
    p, sl = plan["parts"][part], plan["slices"][k]
    mjd, ref, pix = np.array(plan["mjd"]), plan["ref"], plan["pix"]
    nx, ny = plan["nx"], plan["ny"]
    x0, y0 = plan["out_origin"]
    sx0, sy0 = plan["src_origin"]
    shape = tuple(plan["out_size"][::-1])
    t0 = time.time()
    with np.load(f"{base}/maps/{p['source']}.npz") as z:
        psi, phi = z["psi"], z["phi"]
    if p["perm"] is not None:
        psi, phi = psi[p["perm"]], phi[p["perm"]]
    sci, var = [], []
    for i, a in enumerate(sl["anti" if p["anti"] else "normal"]):
        m = np.array(a["M"])
        off = m @ np.array([y0, x0], float) + np.array(a["off"]) - np.array([sy0, sx0], float)
        good = phi[i] > 0
        s = np.where(good, psi[i] / np.where(good, phi[i], 1.0), np.nan).astype(np.float32)
        v = np.where(good, 1.0 / np.where(good, phi[i], 1.0), np.nan).astype(np.float32)
        sci.append(ndimage.affine_transform(s, m, off, output_shape=shape, order=0, cval=np.nan, output=np.float32))
        var.append(ndimage.affine_transform(v, m, off, output_shape=shape, order=0, cval=np.nan, output=np.float32))
    t_shift = time.time() - t0
    vmax, n = sl["vmax_px"], sl["nsteps"]
    cfg = SearchConfiguration.from_dict({
        "generator_config": {"name": "VelocityGridSearch", "vx_steps": n, "min_vx": -vmax, "max_vx": vmax,
                             "vy_steps": n, "min_vy": -vmax, "max_vy": vmax},
        "num_obs": plan["num_obs"], "lh_level": plan["lh_collect"],
        "sigmaG_filter": True, "sigmaG_lims": [25, 75],  # KBMOD defaults
        "cpu_only": False, "max_masked_pixels": 1.0,  # keep every night, as v10 does
        "x_pixel_bounds": plan["x_bounds"], "y_pixel_bounds": plan["y_bounds"],
        # DBSCAN off: it chains dense result sets (S2 notebook); peaks are merged within 4" instead, as in v10
        "do_clustering": False, "results_per_pixel": 2, "max_results": 200_000,
        "coadds": [], "stamp_type": None, "save_all_stamps": False, "compute_ra_dec": False, "result_filename": None,
    })
    stack = ImageStackPy(times=mjd, sci=sci, var=var, psfs=[np.ones((1, 1), np.float32)] * len(mjd))
    t1 = time.time()
    t = SearchRunner().run_search(cfg, stack).table
    t_search = time.time() - t1
    x, y = np.asarray(t["x"], float), np.asarray(t["y"], float)
    vx, vy = np.asarray(t["vx"], float), np.asarray(t["vy"], float)
    lh, nobs = np.asarray(t["likelihood"], float), np.asarray(t["obs_count"], int)
    xr, yr = x + vx * (ref - mjd[0]) + x0, y + vy * (ref - mjd[0]) + y0  # map pixels on the reference date
    e0, n0 = (nx / 2.0 - 0.5 - xr) * pix, (yr - (ny / 2.0 - 0.5)) * pix
    box = plan["box_arcsec"] + plan["nms_arcsec"]
    keep = np.flatnonzero((np.abs(e0) <= box) & (np.abs(n0) <= box))
    keep = keep[np.argsort(-lh[keep])]
    rows = []
    if len(keep):
        pts = np.column_stack([e0[keep], n0[keep]])
        tree, taken = cKDTree(pts), np.zeros(len(keep), bool)
        for j, i in enumerate(keep):
            if taken[j]:
                continue
            taken[tree.query_ball_point(pts[j], plan["nms_arcsec"])] = True
            rows.append(dict(score=float(lh[i]), e0=float(e0[i]), n0=float(n0[i]), dist_au=sl["dist_au"],
                             ve=float(-vx[i] * pix), vn=float(vy[i] * pix), obs=int(nobs[i])))
    out = f"{base}/results/{part}"
    os.makedirs(out, exist_ok=True)
    masked = [float(np.isnan(s).mean()) for s in sci]
    json.dump(dict(seconds=round(time.time() - t0, 1), shift_s=round(t_shift, 1), search_s=round(t_search, 1),
                   raw_results=len(t), masked_fraction=masked, candidates=rows), open(f"{out}/slice_{k:02d}.json", "w"))
    print(f"{part} slice {k:02d} d={sl['dist_au']:5.0f} AU {n}x{n} vel: {len(t)} results, {len(rows)} peaks, "
          f"best {max((r['score'] for r in rows), default=0):.1f}, shift {t_shift:.0f}s search {t_search:.0f}s",
          flush=True)


def slice_exp(part: str, k: int) -> None:
    """KBMOD on the 30 per-exposure difference images with its Gaussian PSF, one distance slice.

    Runs KBMOD's search once, then marks which rows its peak-offset filter and its predictive line clustering
    keep, so every filter is judged on the same search. Writes results_exp/<part>/slice_KK.npz with all rows
    in the box and the 21x21 mean coadd of rows at or above stamp_lh (for the CNN)."""
    import logging

    import numpy as np
    from scipy import ndimage

    import kbmod.search as kb
    from kbmod.configuration import SearchConfiguration
    from kbmod.core.image_stack_py import ImageStackPy
    from kbmod.core.psf import PSF
    from kbmod.filters.sns_filters import peak_offset_filter, predictive_line_cluster
    from kbmod.run_search import SearchRunner

    if not kb.HAS_CUDA:
        raise SystemExit("KBMOD was built without CUDA; refusing to run on the CPU")
    logging.getLogger("kbmod").setLevel(logging.WARNING)
    base = f"{VOL}/{SUB}/exp"
    plan = json.load(open(f"{base}/plan_exp.json"))
    p, sl = plan["parts"][part], plan["slices"][k]
    times = np.array(p["times"])
    ref, pix, nx, ny = plan["ref"], plan["pix"], plan["nx"], plan["ny"]
    x0, y0 = plan["out_origin"]
    shape = tuple(plan["out_size"][::-1])
    t0 = time.time()
    with np.load(f"{base}/maps/{p['source']}.npz") as z:
        sci_all, sigma = z["sci"], z["sigma"]
    sci, var = [], []
    for j, i in enumerate(p["order"]):
        a = p["aff"][k][j]
        m = np.array(a["M"])
        off = m @ np.array([y0, x0], float) + np.array(a["off"])
        s = ndimage.affine_transform(sci_all[i], m, off, output_shape=shape, order=0, cval=np.nan, output=np.float32)
        sci.append(s)
        v = (float(sigma[i]) * plan["noise_scale"][i]) ** 2  # corrected for correlated noise, see _noise_scale
        var.append(np.where(np.isfinite(s), np.float32(v), np.nan).astype(np.float32))
    del sci_all
    t_shift = time.time() - t0
    vmax, n = sl["vmax_px"], sl["nsteps"]
    cfg = SearchConfiguration.from_dict({
        "generator_config": {"name": "VelocityGridSearch", "vx_steps": n, "min_vx": -vmax, "max_vx": vmax,
                             "vy_steps": n, "min_vy": -vmax, "max_vy": vmax},
        "num_obs": plan["num_obs"], "lh_level": plan["lh_collect"],  # num_obs: KBMOD's default, 10 of 30
        "sigmaG_filter": True, "sigmaG_lims": [25, 75],
        "cpu_only": False, "max_masked_pixels": 1.0,
        "x_pixel_bounds": plan["x_bounds"], "y_pixel_bounds": plan["y_bounds"],
        "do_clustering": False, "results_per_pixel": 2, "max_results": 200_000,
        "coadds": ["mean"], "stamp_radius": plan["stamp_radius"], "stamp_type": None, "save_all_stamps": False,
        "compute_ra_dec": False, "result_filename": None,
    })
    psf = PSF.make_gaussian_kernel(plan["psf_sigma_px"])
    stack = ImageStackPy(times=times, sci=sci, var=var, psfs=[psf] * len(times))
    t1 = time.time()
    res = SearchRunner().run_search(cfg, stack)
    t_search = time.time() - t1
    nrow = len(res)
    res.table["row"] = np.arange(nrow)
    in_peak, in_line = np.zeros(nrow, bool), np.zeros(nrow, bool)
    t2 = time.time()
    if nrow:
        r = res.copy()
        peak_offset_filter(r, plan["peak_offset_max"])
        in_peak[np.asarray(r["row"], int)] = True
        r = res.copy()
        predictive_line_cluster(r, np.asarray(stack.zeroed_times), *plan["pred_line_params"])
        in_line[np.asarray(r["row"], int)] = True
    t_filter = time.time() - t2
    t = res.table
    col = lambda c, dt=float: np.asarray(t[c], dt) if nrow else np.zeros(0, dt)  # noqa: E731
    x, y, vx, vy, lh = col("x"), col("y"), col("vx"), col("vy"), col("likelihood")
    xr, yr = x + vx * (ref - times[0]) + x0, y + vy * (ref - times[0]) + y0
    e0, n0 = (nx / 2.0 - 0.5 - xr) * pix, (yr - (ny / 2.0 - 0.5)) * pix
    box = plan["box_arcsec"] + plan["nms_arcsec"]
    keep = (np.abs(e0) <= box) & (np.abs(n0) <= box)
    stamp_rows = keep & (lh >= plan["stamp_lh"])
    stamps = np.asarray(t["coadd_mean"], np.float32)[stamp_rows] if nrow else np.zeros((0, 21, 21), np.float32)
    out = f"{VOL}/{SUB}/results_exp/{part}"
    os.makedirs(out, exist_ok=True)
    np.savez_compressed(
        f"{out}/slice_{k:02d}.npz", score=lh[keep], e0=e0[keep], n0=n0[keep], ve=-vx[keep] * pix, vn=vy[keep] * pix,
        obs=col("obs_count", int)[keep], in_peak=in_peak[keep], in_line=in_line[keep],
        stamp_index=np.flatnonzero(stamp_rows[keep]), stamps=stamps, dist_au=sl["dist_au"],
        seconds=np.array([time.time() - t0, t_shift, t_search, t_filter]), raw_results=nrow,
    )
    print(f"{part} slice {k:02d} d={sl['dist_au']:5.0f} AU {n}x{n} vel: {nrow} rows, {keep.sum()} in box, "
          f"peak keeps {in_peak[keep].sum()}, line keeps {in_line[keep].sum()}, {len(stamps)} stamps, "
          f"best {lh[keep].max() if keep.any() else 0:.1f}; shift {t_shift:.0f}s search {t_search:.0f}s "
          f"filters {t_filter:.0f}s", flush=True)


@app.function(gpu=GPU, cpu=4.0, memory=16384, timeout=24 * 3600, volumes={VOL: vol}, retries=1)
def run_part(part: str, slices: list | None = None, exp: bool = False) -> str:
    plan = json.load(open(f"{VOL}/{SUB}/" + ("exp/plan_exp.json" if exp else "plan.json")))
    todo = range(len(plan["slices"])) if slices is None else slices
    t0 = time.time()
    for k in todo:
        done = f"{VOL}/{SUB}/results_exp/{part}/slice_{k:02d}.npz" if exp else f"{VOL}/{SUB}/results/{part}/slice_{k:02d}.json"
        if os.path.exists(done):
            continue
        flag = "--slice-exp" if exp else "--slice"
        r = subprocess.run([sys.executable, __file__, flag, part, str(k)], capture_output=True, text=True)
        print(r.stdout.strip(), flush=True)
        if r.returncode:
            raise RuntimeError(f"{part} slice {k} failed ({r.returncode}):\n{r.stderr[-4000:]}")
        vol.commit()
    return f"{part}: done in {time.time() - t0:.0f} s"


@app.function(gpu=GPU, cpu=8.0, memory=49152, timeout=6 * 3600, volumes={VOL: vol})
def train_cnn(fakes: dict, folds: dict, epochs: int = 8, seed: int = 20261215) -> str:
    """Cross-fitted CNN for KBMOD's own cnn_filter, which needs a model and ships none.

    fakes: {part: [[e0, n0], ...]} where each fake round's images show its fakes. folds: {"A": [parts], "B": [parts]}.
    A ResNet-18 (KBMOD's _KBMLModel, 1 channel, 21x21 mean coadds normalised by KBMOD's _normalize_stamps) is
    trained on one fold: rows within 2" of a fake are real, rows of anti-parallax and shuffle searches are bogus.
    Each fold is then classified by KBMOD's filter_stamps_by_cnn with the model trained on the other fold.
    Writes cnn/<part>.npz (slice, stamp row, cnn_class, prob_real)."""
    import glob

    import numpy as np
    import torch
    import torch.nn as nn
    import torchvision.models as models

    from kbmod.filters.stamp_filters import _KBMLModel, _normalize_stamps, filter_stamps_by_cnn
    from kbmod.results import Results

    if not torch.cuda.is_available():
        raise SystemExit("no CUDA for torch; refusing to train on the CPU")
    torch.manual_seed(seed)
    rng = np.random.default_rng(seed)
    root = f"{VOL}/{SUB}/results_exp"
    os.makedirs(f"{VOL}/{SUB}/cnn", exist_ok=True)

    def load(part):
        st, pos, ks, idx = [], [], [], []
        for f in sorted(glob.glob(f"{root}/{part}/slice_*.npz")):
            with np.load(f) as z:
                i = z["stamp_index"]
                st.append(z["stamps"])
                pos.append(np.column_stack([z["e0"][i], z["n0"][i]]))
                ks.append(np.full(len(i), int(f[-6:-4])))
                idx.append(i)
        return (np.concatenate(st), np.concatenate(pos), np.concatenate(ks), np.concatenate(idx))

    data = {p: load(p) for fold in folds.values() for p in fold}

    def labels(part, pos):
        if part in fakes:
            f = np.array(fakes[part])
            d = np.min(np.hypot(pos[:, None, 0] - f[None, :, 0], pos[:, None, 1] - f[None, :, 1]), axis=1)
            return np.where(d < 2.0, 1, np.where(d > 10.0, -1, -2))  # -1: neither (real sky), -2: near a fake
        return np.where(part == "clean", -1, 0) * np.ones(len(pos), int)

    log = []
    for train, test in (("A", "B"), ("B", "A")):
        xs, ys = [], []
        for p in folds[train]:
            st, pos, _, _ = data[p]
            y = labels(p, pos)
            m = y >= 0
            xs.append(st[m])
            ys.append(y[m])
        x = _normalize_stamps(np.concatenate(xs), 21)[:, None].astype(np.float32)
        y = np.concatenate(ys)
        n_pos, n_neg = int(y.sum()), int((y == 0).sum())
        net = _KBMLModel(model=models.resnet18(num_classes=2), weights=None, shape=(1, 21, 21)).cuda()
        opt = torch.optim.Adam(net.parameters(), lr=1e-3)
        loss_fn = nn.CrossEntropyLoss(weight=torch.tensor([1.0, n_neg / max(n_pos, 1)], device="cuda"))
        xt, yt = torch.from_numpy(x), torch.from_numpy(y.astype(np.int64))
        net.train()
        for ep in range(epochs):
            perm = torch.from_numpy(rng.permutation(len(y)))
            tot = 0.0
            for b in range(0, len(y), 512):
                i = perm[b:b + 512]
                opt.zero_grad()
                loss = loss_fn(net(xt[i].cuda()), yt[i].cuda())
                loss.backward()
                opt.step()
                tot += float(loss) * len(i)
            log.append(f"fold {train}: epoch {ep + 1} loss {tot / len(y):.4f} ({n_pos} real, {n_neg} bogus)")
            print(log[-1], flush=True)
        path = f"{VOL}/{SUB}/cnn/model_{train}.pth"
        torch.save({k: v.cpu() for k, v in net.state_dict().items()}, path)
        for p in folds[test]:
            st, pos, ks, idx = data[p]
            cls, prob = np.zeros(len(st), bool), np.zeros(len(st), np.float32)
            for b in range(0, len(st), 20000):
                nb = len(st[b:b + 20000])
                r = Results({c: np.zeros(nb) for c in ("x", "y", "vx", "vy", "likelihood", "flux")}
                            | {"obs_count": np.zeros(nb, int)})
                r.table["coadd_mean"] = st[b:b + 20000]
                filter_stamps_by_cnn(r, path, coadd_type="mean", stamp_radius=10, coadd_radius=10)
                cls[b:b + 20000] = np.asarray(r.table["cnn_class"], bool)
                prob[b:b + 20000] = np.asarray(r.table["prob_real"], np.float32)
            y = labels(p, pos)
            np.savez(f"{VOL}/{SUB}/cnn/{p}.npz", slice=ks, row=idx, cnn_class=cls, prob_real=prob)
            msg = f"{p} (model {train}): {cls.mean():.3f} of {len(cls)} stamps pass"
            if (y == 1).any():
                msg += f"; real {cls[y == 1].mean():.3f} of {(y == 1).sum()}"
            log.append(msg)
            print(msg, flush=True)
        vol.commit()
    return "\n".join(log)


@app.function(gpu=GPU, timeout=600, volumes={VOL: vol})
def smoke() -> str:
    import kbmod
    import kbmod.search as kb

    smi = subprocess.run(["nvidia-smi", "-L"], capture_output=True, text=True).stdout.strip()
    files = sorted(os.listdir(f"{VOL}/{SUB}/maps")) if os.path.isdir(f"{VOL}/{SUB}/maps") else []
    return f"{smi}\nkbmod from {kbmod.__file__}, HAS_CUDA={kb.HAS_CUDA}\nthis file: {__file__}\nmaps on volume: {files}"


@app.function(volumes={VOL: vol}, timeout=1800)
def collect(sub: str = "results", only: str = "") -> dict:
    """Files under sub (one level of folders), or only those under sub/only."""
    out = {}
    root = f"{VOL}/{SUB}/{sub}"
    for name in sorted(os.listdir(root)) if os.path.isdir(root) else []:
        if only and name != only:
            continue
        path = f"{root}/{name}"
        if os.path.isfile(path):
            out[name] = open(path, "rb").read()
            continue
        for f in sorted(os.listdir(path)):
            out[f"{name}/{f}"] = open(f"{path}/{f}", "rb").read()
    return out


@app.local_entrypoint()
def main(smoke_test: bool = False, upload: bool = False, run: bool = False, fetch: bool = False,
         one: str = "", slices: str = "", exp: bool = False, cnn: bool = False):
    """--exp switches every step to the per-exposure difference images (plan_exp.json)."""
    if smoke_test:
        print(smoke.remote())
    if upload and exp:
        plan = json.load(open(os.path.join(LOCAL, "plan_exp.json")))
        with vol.batch_upload(force=True) as b:
            b.put_file(os.path.join(LOCAL, "plan_exp.json"), f"/{SUB}/exp/plan_exp.json")
            for name, path in plan["files"].items():
                b.put_file(path, f"/{SUB}/exp/maps/{name}.npz")
        print("uploaded the exposure plan and difference images")
    elif upload:
        with vol.batch_upload(force=True) as b:
            b.put_file(os.path.join(LOCAL, "plan.json"), f"/{SUB}/plan.json")
            for f in sorted(os.listdir(os.path.join(LOCAL, "maps"))):
                b.put_file(os.path.join(LOCAL, "maps", f), f"/{SUB}/maps/{f}")
        print("uploaded plan and maps")
    if one:
        ks = [int(s) for s in slices.split(",")] if slices else None
        print(run_part.remote(one, ks, exp))
    if run:
        parts = list(json.load(open(os.path.join(LOCAL, "plan_exp.json" if exp else "plan.json")))["parts"])
        for r in run_part.map(parts, kwargs={"exp": exp}, return_exceptions=True):
            print(r)
    if cnn:  # inputs from `kbmod_bench.py cnn_inputs`
        inp = json.load(open(os.path.join(LOCAL, "cnn_inputs.json")))
        print(train_cnn.remote(inp["fakes"], inp["folds"]))
        files = collect.remote("cnn")
        os.makedirs(os.path.join(LOCAL, "cnn"), exist_ok=True)
        for name, data in files.items():
            open(os.path.join(LOCAL, "cnn", name), "wb").write(data)
        print(f"fetched {len(files)} CNN files")
    if fetch:
        sub = "results_exp" if exp else "results"
        parts = list(json.load(open(os.path.join(LOCAL, "plan_exp.json" if exp else "plan.json")))["parts"])
        count = 0
        for part in parts:  # one part per call keeps each transfer small
            for name, data in collect.remote(sub, part).items():
                path = os.path.join(LOCAL, sub, name)
                os.makedirs(os.path.dirname(path), exist_ok=True)
                open(path, "wb").write(data)
                count += 1
        print(f"fetched {count} slice files")


if __name__ == "__main__" and len(sys.argv) == 4 and sys.argv[1] == "--slice":
    slice_main(sys.argv[2], int(sys.argv[3]))
if __name__ == "__main__" and len(sys.argv) == 4 and sys.argv[1] == "--slice-exp":
    slice_exp(sys.argv[2], int(sys.argv[3]))
