"""Generate notebooks/kbmod_s2_colab.ipynb: a self-contained Colab notebook that runs the
DES SN-S2 distant-object search with KBMOD on a GPU.

The notebook embeds this project's own s2_common.py / s2_download.py / s2_process.py
(via %%writefile) so preprocessing is identical to the local pipeline. Re-run this
script after changing those files.
"""
import json
import glob
import os

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
KBMOD_COMMIT = "2f478b1a213da48e2930d859bd69aab9a9d807cb"  # main as of 2026-12-03


def src(name):
    return open(*glob.glob(os.path.join(ROOT, "scripts", "*", name))).read()  # common/ or decam_single_season/


cells = []


def md(text):
    cells.append({"cell_type": "markdown", "metadata": {}, "source": text.strip("\n")})


def code(text, tags=None):
    cells.append({"cell_type": "code", "metadata": {"tags": tags} if tags else {}, "execution_count": None, "outputs": [],
                  "source": text.strip("\n")})


md(r"""
# KBMOD search for distant bodies (Planet Nine range) in DES SN field S2

Self-contained GPU version of the `tno-search` shift-and-stack search.

**Before running:** *Runtime → Change runtime type → T4 GPU* (any NVIDIA GPU works), then *Runtime → Run all*.

What it does:
1. Installs [KBMOD](https://github.com/dirac-institute/kbmod) (pinned commit) — builds its CUDA code, ~5–10 min.
2. Downloads ~0.7 GB of calibrated DECam CCDs (51 exposures, 10 nights, 2016-10-20 → 2016-12-01) of DES SN field S2 from the public NOIRLab Astro Data Archive.
3. Builds PSF-homogenised difference images on a common grid and **injects fake moving objects** (22.5–25.5 mag, 250–2000 AU) for validation.
4. For a grid of trial distances, resamples each image to remove Earth's parallax (fast affine version of KBMOD's EBD idea, same parallax model as the CPU pipeline), then runs KBMOD's GPU velocity-grid search for the residual (orbital) motion.
5. Repeats the search on **negated** images (no real source can appear there) to set the false-alarm threshold, measures fake recovery vs. magnitude, and lists surviving candidates.

Search: 10′×10′ box at the S2 centre, 250–2000 AU, orbital drift ≤ 0.5″/day per axis. Expect roughly 1.5–2 h end to end on a T4 (install ~10 min, download+preprocessing ~25 min, search ~1 h).
""")

KNOBS = r"""
# ---- knobs ------------------------------------------------------------------
KBMOD_COMMIT = "%s"
N_FAKES = 40          # fake movers injected before templating
SLICE_DINV = 1.5e-4   # step in 1/d (1/AU) between EBD distance slices (keeps residual curvature < ~0.3")
VEL_TOL_PX = 2.0      # max position error (px = 0.5") at the arc end from velocity-grid spacing (PSF FWHM = 3.2 px)
LH_COLLECT = 7.0      # keep KBMOD results above this likelihood; the real threshold comes from the null run
NULL_EVERY = 3        # run the negated-image null search on every Nth distance slice
USE_DRIVE = False     # True: keep downloads/results in Google Drive (survives runtime resets)
CPU_ONLY = False      # True only if no GPU is available (much slower)
""" % KBMOD_COMMIT
code(KNOBS)

code(r"""
!nvidia-smi -L || echo "No NVIDIA GPU found: set Runtime -> Change runtime type -> T4 GPU (or CPU_ONLY=True)"
!nvcc --version | tail -1
""")

code(r"""
%%capture install_log
![ -d /content/kbmod ] || git clone -q https://github.com/dirac-institute/kbmod.git /content/kbmod
!cd /content/kbmod && git checkout -q {KBMOD_COMMIT} && git submodule update -q --init --recursive
!pip install -q /content/kbmod reproject
""", tags=["colab-install"])  # skipped by scripts/kbmod_compare/modal_run.py, whose image already has KBMOD

code(r"""
import importlib, subprocess
try:
    import kbmod
    from kbmod.search import StackSearch  # compiled extension
    print("KBMOD installed from", kbmod.__file__)
except Exception as e:
    print(install_log.stdout[-3000:], install_log.stderr[-3000:])
    raise
""")

code(r"""
import os
if USE_DRIVE:
    from google.colab import drive
    drive.mount("/content/drive")
    BASE = "/content/drive/MyDrive/tno-search"
else:
    BASE = "/content/tno-search"
os.makedirs(os.path.join(BASE, "scripts"), exist_ok=True)
os.chdir(BASE)
print("working in", os.getcwd())
""")

md("## Project scripts (identical to the local `tno-search/scripts/`)")
for name in ("s2_common.py", "s2_download.py", "s2_process.py"):
    code(f"%%writefile scripts/{name}\n" + src(name))

md("## Download and preprocess (≈0.7 GB download; preprocessing ~10–15 min)")
code(r"""
!python -u scripts/decam_single_season/s2_download.py 2>&1 | grep -v -i warning | tail -5
""")
code(r"""
!python -u scripts/decam_single_season/s2_process.py --fakes {N_FAKES} --export-diffs 2>&1 | grep -v -i warning | tail -25
""")

md("## Load difference images")
LOAD = r"""
import sys, json, time, logging
import numpy as np
import matplotlib.pyplot as plt
from scipy import ndimage
from astropy.io import fits
from astropy.wcs import WCS
from astropy.table import Table, vstack

sys.path.insert(0, "scripts")
from s2_common import *

from kbmod.core.image_stack_py import ImageStackPy
from kbmod.core.psf import PSF
from kbmod.configuration import SearchConfiguration
from kbmod.run_search import SearchRunner
logging.getLogger("kbmod").setLevel(logging.WARNING)

z = np.load(f"{WORK}/diffs_fakes{N_FAKES}.npz")
mjd, sci, sig = z["mjd"], z["sci"], z["sigma"]
N, H, W = sci.shape
grid_wcs = WCS(fits.Header.fromstring(str(z["wcs_header"])))
psf_sigma = float(z["psf_sigma_pix"])
kern = PSF.make_gaussian_kernel(psf_sigma)
var0 = [np.where(np.isfinite(s), g**2, np.nan).astype(np.float32) for s, g in zip(sci, sig)]
fakes = json.load(open(f"{WORK}/fakes.json"))
REF = 0.5 * (MJD_LO + MJD_HI)
cx, cy = W / 2 - 0.5, H / 2 - 0.5          # grid centre (0-based px); x grows west, y north
print(f"{N} difference images, {W}x{H} px at {PIX}\"/px, PSF sigma {psf_sigma:.2f} px, {len(fakes)} fakes")
"""
code(LOAD)

md("""## Parallax removal per distance slice

For a trial distance, each image is resampled so that a body at that distance (fixed barycentric position, seen at the reference epoch) stays on the same pixel. It uses the same parallax model as the local CPU pipeline (`s2_common.offsets`). Across this 20′ field the correction is a shift plus a small linear term, so a fast affine resample does the job. That replaces KBMOD's general EBD reprojection, which took ~23 min per slice on Colab's 2 CPUs. A body elsewhere in the slice keeps a small residual parallax drift plus its orbital motion, and KBMOD's velocity grid covers both.""")
SETUP = r"""
edges = np.linspace(1 / D_MAX, 1 / D_MIN, int(np.ceil((1 / D_MIN - 1 / D_MAX) / SLICE_DINV)) + 1)
centers = 0.5 * (edges[1:] + edges[:-1])
half_w = 0.5 * (edges[1] - edges[0])
span = mjd.max() - mjd.min()
o = offsets([REF - 0.5, REF + 0.5], REF, 1 / 500.0)
R1 = np.hypot(*(o[1] - o[0])) * 500.0            # reflex rate per unit 1/d, arcsec/day
vmax_px = 1.1 * (R1 * half_w + V_ORB_MAX) / PIX
nsteps = int(np.ceil(2 * vmax_px * span / VEL_TOL_PX)) + 1
dev = offsets(mjd, REF, centers[0] + half_w) - offsets(mjd, REF, centers[0])
slope, icpt = np.polyfit(mjd - REF, dev, 1)
curv = np.abs(dev - (np.outer(mjd - REF, slope) + icpt)).max()
print(f"{len(centers)} slices ({1/centers[-1]:.0f}-{1/centers[0]:.0f} AU), |v| <= {vmax_px:.2f} px/day, "
      f"{nsteps}x{nsteps} velocities, residual curvature <= {curv:.2f}\"")


def shift_px(inv_d, px, py):
    # per-image pixel displacement (dx, dy) of a body at grid pixel (px, py) at REF
    ra, dec = grid_wcs.pixel_to_world_values(px, py)
    oo = offsets(mjd, REF, inv_d, (0.0, 0.0), float(ra), float(dec))
    return -oo[:, 0] / PIX, oo[:, 1] / PIX


def affines(inv_d, step=600.0):
    d0x, d0y = shift_px(inv_d, cx, cy)
    d1x, d1y = shift_px(inv_d, cx + step, cy)
    d2x, d2y = shift_px(inv_d, cx, cy + step)
    Dxx, Dxy = (d1x - d0x) / step, (d1y - d0y) / step   # d(dx)/dx, d(dy)/dx
    Dyx, Dyy = (d2x - d0x) / step, (d2y - d0y) / step   # d(dx)/dy, d(dy)/dy
    out = []
    for i in range(N):   # ndimage order: (row=y, col=x); input = M @ output + offset
        M = np.array([[1 + Dyy[i], Dxy[i]], [Dyx[i], 1 + Dxx[i]]])
        off = np.array([d0y[i] - Dxy[i] * cx - Dyy[i] * cy, d0x[i] - Dxx[i] * cx - Dyx[i] * cy])
        out.append((M, off))
    return out


halfbox = BOX_ARCMIN * 30 / PIX
buf = vmax_px * (REF - mjd[0]) + 5
xb = [int(cx - halfbox - buf), int(cx + halfbox + buf)]
yb = [int(cy - halfbox - buf), int(cy + halfbox + buf)]
cfg = SearchConfiguration.from_dict({
    "generator_config": {"name": "VelocityGridSearch",
                         "vx_steps": nsteps, "min_vx": -vmax_px, "max_vx": vmax_px,
                         "vy_steps": nsteps, "min_vy": -vmax_px, "max_vy": vmax_px},
    "num_obs": int(0.5 * N),
    "lh_level": LH_COLLECT,
    "sigmaG_filter": True, "sigmaG_lims": [25, 75], "clip_negative": True,
    "gpu_filter": not CPU_ONLY, "cpu_only": CPU_ONLY,
    "x_pixel_bounds": xb, "y_pixel_bounds": yb,
    "psf_val": psf_sigma,
    # KBMOD's DBSCAN clustering is off: the default (eps=20 px in position+velocity) chains dense
    # result sets into a few giant clusters, and a tight eps takes >1 h per slice. run_slice()
    # dedupes instead by binning reference-epoch positions (1.5" bins, best likelihood kept).
    "do_clustering": False, "near_dup_thresh": 10,
    "coadds": [], "save_all_stamps": False,   # stamps for final candidates only (below): per-result
                                             # coadds of 100k+ results per slice exhaust the 12 GB VM
    "compute_ra_dec": False, "result_filename": None,
    "max_results": 30000, "results_per_pixel": 2,
})
"""
code(SETUP)

RUNSLICE = r"""
def run_slice(sign, inv_c):
    t0 = time.time()
    mats = affines(inv_c)
    sc = [ndimage.affine_transform(sign * sci[i], M, off, order=1, cval=np.nan, output=np.float32)
          for i, (M, off) in enumerate(mats)]
    vr = [ndimage.affine_transform(var0[i], M, off, order=1, cval=np.nan, output=np.float32)
          for i, (M, off) in enumerate(mats)]
    t1 = time.time()
    stack = ImageStackPy(times=mjd, sci=sc, var=vr, psfs=[kern] * N)
    res = SearchRunner().run_search(cfg, stack)
    t = res.table
    keep = [c for c in ("x", "y", "vx", "vy", "likelihood", "flux", "obs_count", "coadd_mean") if c in t.colnames]
    t = t[keep]
    # shifted frame == grid frame at REF, so the reference-epoch position is a straight extrapolation
    t["x_ref"] = np.asarray(t["x"], float) + np.asarray(t["vx"], float) * (REF - mjd[0])
    t["y_ref"] = np.asarray(t["y"], float) + np.asarray(t["vy"], float) * (REF - mjd[0])
    t["dist_au"] = 1.0 / inv_c
    if len(t):
        key = np.floor(np.asarray(t["x_ref"]) / 3.0).astype(np.int64) * 100000 + np.floor(np.asarray(t["y_ref"]) / 3.0).astype(np.int64)
        order = np.argsort(-np.asarray(t["likelihood"], float))
        _, first = np.unique(key[order], return_index=True)
        t = t[np.sort(order[first])]
    return t, t1 - t0, time.time() - t1
"""
CHILD = r"""
sign, k = int(sys.argv[1]), int(sys.argv[2])
t, tr, ts = run_slice(sign, centers[k])
t.write(f"results/slices/{sign:+d}_{k:02d}.ecsv", overwrite=True)
print(f"{'search' if sign > 0 else 'null  '} slice {k+1}/{len(centers)} d={1/centers[k]:6.0f} AU: "
      f"{len(t):6d} results, max lh {np.max(t['likelihood']) if len(t) else 0:6.1f} (shift {tr:.0f}s, search {ts:.0f}s)", flush=True)
"""
md("""## Run KBMOD over all slices (search + null)

Each slice runs in its own Python process: KBMOD keeps ~3 GB per search alive in-process, which would exhaust the 12 GB Colab VM after a few slices. Finished slices are saved under `results/slices/`, so re-running this cell resumes where it stopped.""")
code("%%writefile scripts/kbmod_slice.py\n# one KBMOD slice: python scripts/kbmod_slice.py SIGN K\nimport os\n" + KNOBS + "\n" + LOAD + "\n" + SETUP + "\n" + RUNSLICE + "\n" + CHILD)
code(r"""
import subprocess
os.makedirs("results/slices", exist_ok=True)
out = {+1: [], -1: []}
for sign in (+1, -1):
    for k in range(len(centers)):
        if sign < 0 and k % NULL_EVERY:
            continue
        f = f"results/slices/{sign:+d}_{k:02d}.ecsv"
        if not os.path.exists(f):
            r = subprocess.run([sys.executable, "-u", "scripts/kbmod_slice.py", str(sign), str(k)], capture_output=True, text=True)
            print("\n".join(l for l in r.stdout.splitlines() if " slice " in l), flush=True)
            if r.returncode:
                raise RuntimeError(f"slice {sign:+d} {k} failed ({r.returncode}):\n{r.stderr[-3000:]}")
        out[sign].append(Table.read(f))
res = vstack(out[+1]) if out[+1] else Table()
null = vstack(out[-1]) if out[-1] else Table()
for name, tab in (("search", res), ("null", null)):
    tab.write(f"results/kbmod_{name}_raw.ecsv", overwrite=True)
print(f"{len(out[+1])} search + {len(out[-1])} null slices done")
""")

md("## Threshold, fake recovery, candidates")
code(r"""
null_max = float(np.max(null["likelihood"])) if len(null) else 0.0
THRESH = max(7.0, null_max)
print(f"null max likelihood {null_max:.2f} over {len(out[-1])} slices -> detection threshold {THRESH:.2f}")

xr, yr, lh = (np.asarray(res[c], float) for c in ("x_ref", "y_ref", "likelihood"))
fx = np.array([cx - f["e0"] / PIX for f in fakes]); fy = np.array([cy + f["n0"] / PIX for f in fakes])
f_mag = np.array([f["mag"] for f in fakes])
best_f = np.full(len(fakes), -np.inf)
is_fake = np.zeros(len(res), bool)
for i in range(len(fakes)):
    r = np.hypot(xr - fx[i], yr - fy[i]) * PIX
    m = r < 2.0
    if m.any():
        best_f[i] = lh[m].max()
    is_fake |= r < 10.0
recovered = best_f >= THRESH
print(f"recovered {recovered.sum()}/{len(fakes)} fakes above threshold")
bins = np.arange(22.5, 26.01, 0.5)
for lo, hi in zip(bins[:-1], bins[1:]):
    sel = (f_mag >= lo) & (f_mag < hi)
    if sel.any():
        print(f"  {lo:.1f}-{hi:.1f} mag: {recovered[sel].sum()}/{sel.sum()} recovered "
              f"(best lh {', '.join(f'{v:.1f}' for v in best_f[sel])})")

c = res[(lh >= THRESH) & ~is_fake]
c.sort("likelihood", reverse=True)
keep = []
for i in range(len(c)):
    if all(np.hypot(c["x_ref"][i] - c["x_ref"][j], c["y_ref"][i] - c["y_ref"][j]) * PIX > 3.0 for j in keep):
        keep.append(i)
cands = c[keep]
print(f"{len(cands)} candidate(s) above threshold that are not injected fakes")
if len(cands):
    ra, dec = grid_wcs.pixel_to_world_values(np.asarray(cands["x_ref"], float), np.asarray(cands["y_ref"], float))
    tab = Table({"ra_ref": ra, "dec_ref": dec, "mjd_ref": np.full(len(cands), REF),
                 "likelihood": cands["likelihood"], "flux": cands["flux"],
                 "mag": 25 - 2.5 * np.log10(np.clip(np.asarray(cands["flux"], float), 1e-9, None)),
                 "dist_au": cands["dist_au"], "vx_px_day": cands["vx"], "vy_px_day": cands["vy"],
                 "obs_count": cands["obs_count"]})
    tab.write("results/kbmod_candidates.csv", overwrite=True)
    print(tab[:25])
json.dump(dict(threshold=THRESH, null_max=null_max,
               fakes=[dict(mag=float(m), best_lh=float(b), recovered=bool(r)) for m, b, r in zip(f_mag, best_f, recovered)]),
          open("results/kbmod_summary.json", "w"), indent=1)
""")

code(r"""
# mean stamps of the top candidates along their trajectories (parallax-removed frame of their slice)
if len(cands):
    n = min(len(cands), 12)
    fig, axs = plt.subplots(2, 6, figsize=(14, 5))
    for ax in axs.flat:
        ax.axis("off")
    for i in range(n):
        inv = 1.0 / float(cands["dist_au"][i])
        mats = affines(inv)
        st = []
        for k, (M, off) in enumerate(mats):
            im = ndimage.affine_transform(sci[k], M, off, order=1, cval=np.nan, output=np.float32)
            x = float(cands["x"][i]) + float(cands["vx"][i]) * (mjd[k] - mjd[0])
            y = float(cands["y"][i]) + float(cands["vy"][i]) * (mjd[k] - mjd[0])
            xi, yi = int(round(x)), int(round(y))
            if 12 <= xi < W - 12 and 12 <= yi < H - 12:
                st.append(im[yi - 12:yi + 13, xi - 12:xi + 13])
        st = np.nanmean(st, axis=0)
        ax = axs.flat[i]
        ax.imshow(st, origin="lower", cmap="gray", vmin=np.nanpercentile(st, 5), vmax=np.nanpercentile(st, 99.5))
        ax.set_title(f"lh {cands['likelihood'][i]:.1f}, {cands['dist_au'][i]:.0f} AU", fontsize=8)
    plt.tight_layout(); plt.savefig("results/kbmod_candidate_stamps.png", dpi=100); plt.show()
print("Results saved under", os.path.join(BASE, "results"))
""")


md("""## Reading the result

- **Fake recovery** shows the depth actually reached (the magnitude where recovery drops below ~50%).
- A **candidate** needs a likelihood above the null-derived threshold and a clean, point-like coadd stamp. It also needs confirmation: check SkyBoT/MPC for known objects, look for it in other seasons of DES SN-S2 data (its position at another epoch follows from the fitted distance and velocity), and reject image artefacts near masked stars or CCD edges.
- With no candidates, this field and season rule out a body brighter than the 50% recovery magnitude, anywhere in the 10′×10′ box at 250–2000 AU.""")

nb = {"cells": cells, "metadata": {"accelerator": "GPU", "colab": {"provenance": [], "gpuType": "T4"},
                                   "kernelspec": {"name": "python3", "display_name": "Python 3"},
                                   "language_info": {"name": "python"}},
      "nbformat": 4, "nbformat_minor": 0}
for c in nb["cells"]:
    c["source"] = [l + "\n" for l in c["source"].split("\n")]
    c["source"][-1] = c["source"][-1].rstrip("\n")
os.makedirs(os.path.join(ROOT, "notebooks"), exist_ok=True)
out = os.path.join(ROOT, "notebooks", "kbmod_s2_colab.ipynb")
json.dump(nb, open(out, "w"), indent=1)
print("wrote", out, f"({len(cells)} cells)")
