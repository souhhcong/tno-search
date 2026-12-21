"""Development sweep of v24 speed knobs on retired development tiles. Exploratory, not a validation.

    V10_DEVICE=metal .venv/bin/python -B scripts/decam_multi_season/v24_dev.py run c2_t-04+00 c2_t+02+06
    .venv/bin/python -B scripts/decam_multi_season/v24_dev.py report
    V10_DEVICE=metal .venv/bin/python -B scripts/decam_multi_season/v24_dev.py time TILE... [--only=a,b]   # kept maps

Every knob setting runs on the same maps: per tile one clean round (real search, anti-parallax and the 30 night
shuffles, timed, giving that setting's own cutoff at 5 false alarms per deg²) and four fake rounds of 150
raw-image fakes (gravity orbits, KBO colours, 250-2000 AU), matched within 2 arcsec at their light-time
positions. The baseline is v17_fast with the v23 anchor scan, which has the same outputs as v17.
These tiles are development tiles; nothing here may be used as validation or evaluation evidence.
"""
from __future__ import annotations

import functools
import gc
import json
import sys
import time
from contextlib import contextmanager
from dataclasses import asdict, replace
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import os  # noqa: E402

import v23_gpu  # noqa: E402

if os.environ.get("V24_LIBRARY", "v23") == "v23":  # V24_LIBRARY=v17 times the original anchor scan
    v23_gpu.install()
import dev_tiles  # noqa: E402
import multiseason_search_v17 as night  # noqa: E402
from decam_multi_season import v17_gpu, v17_search  # noqa: E402

t5 = night.t5
OUT = night.HOME.parent / "bench" / "v24_dev"
DEVELOPMENT = dev_tiles.load()
FAKE_SEEDS = (20291101, 20291102, 20291103, 20291104)  # fixed draw and noise seeds, 150 fakes each
MATCH_ARCSEC = 2.0

VARIANTS = {
    "base": {},
    "seeds8k": {"max_seeds": 8000},
    "seeds4k": {"max_seeds": 4000},
    "seeds2k": {"max_seeds": 2000},
    "k0_4": {"k0": 4},
    "tol2": {"tol": 2.0},
    "tol3": {"tol": 3.0},
    "s4k_tol2": {"max_seeds": 4000, "tol": 2.0},
    "step3": {"step": 3},
    "s8k_step3": {"max_seeds": 8000, "step": 3},
    "s4k_step3": {"max_seeds": 4000, "step": 3},
    "step3_t40": {"step": 3, "seed_thr": 4.0},
    "step3_ref2": {"step": 3, "refine": 2},
    "step3_tol1": {"step": 3, "tol": 1.0},
    "step3_tol1_ref2": {"step": 3, "tol": 1.0, "refine": 2},
    "s8k_step3_ref2": {"max_seeds": 8000, "step": 3, "refine": 2},
    "s8k_step3_t38": {"max_seeds": 8000, "step": 3, "seed_thr": 3.8},
    "s2k_step3": {"max_seeds": 2000, "step": 3},
}


@contextmanager
def knobs(v: dict):
    """The run config for this setting, with the linker and anchor-grid knobs patched for the duration."""
    cfg = V17 = v17_search.V17Config(**(asdict(night.CFG) | {"static_mask": False}))
    cfg = replace(V17, **{k: v[k] for k in ("max_seeds", "seed_thr") if k in v})
    link, anchor = v17_gpu.link_seeds_gpu, v17_search._extract_anchor_and_map
    if "k0" in v:
        v17_gpu.link_seeds_gpu = functools.partial(link, k0=v["k0"])
    if "tol" in v or "step" in v or "refine" in v:
        def wide(*a, tol=1.5, step=2, **k):
            seeds, info = anchor(*a, tol=v.get("tol", tol) if tol == 1.5 else tol, step=v.get("step", step), **k)
            if v.get("refine") and seeds:
                refine_seeds(a[0], seeds, info, v["refine"])
            return seeds, info
        v17_search._extract_anchor_and_map = wide
    try:
        yield cfg
    finally:
        v17_gpu.link_seeds_gpu, v17_search._extract_anchor_and_map = link, anchor


def night_maps(a, k):
    """Night k of a layer's psi or phi, also for night-shuffled (NightIndexed) maps."""
    return a.source[a.order[k]] if isinstance(a, v17_search.NightIndexed) else a[k]


def refine_seeds(L, seeds, info, radius: int) -> None:
    """K6: move each seed to the best full-resolution position within +-radius pixels, scoring its own track
    model with the anchor scan's clipped sum, so the linker starts from a full-resolution position."""
    best, arg, params, models, x0, y0, step, cx, cy = info
    n = len(L.mjd)
    h, w = L.psi.shape[1], L.psi.shape[2]
    psi = [night_maps(L.psi, k) for k in range(n)]
    phi = [night_maps(L.phi, k) for k in range(n)]
    # seed pixel and track of each seed, recovered from its stored position and velocity
    xs = np.array([cx - (s["e"] - L.origin_e) / L.pix for s in seeds])
    ys = np.array([cy + (s["n"] - L.origin_n) / L.pix for s in seeds])
    tr = arg[np.rint(ys / step - y0).astype(np.int64), np.rint(xs / step - x0).astype(np.int64)]
    d = np.arange(-radius, radius + 1)
    dx, dy = (a.ravel() for a in np.meshgrid(d, d))
    P = np.zeros((len(seeds), len(dx)))
    F = np.zeros_like(P)
    for k in range(n):
        mx = models[tr, 0, k] / L.pix
        my = models[tr, 1, k] / L.pix
        x = np.rint(xs[:, None] + mx[:, None] + dx[None, :]).astype(np.int64)
        y = np.rint(ys[:, None] + my[:, None] + dy[None, :]).astype(np.int64)
        inside = (x >= 0) & (x < w) & (y >= 0) & (y < h)
        xc, yc = np.clip(x, 0, w - 1), np.clip(y, 0, h - 1)
        a, b = psi[k][yc, xc], phi[k][yc, xc]
        ok = inside & np.isfinite(a) & np.isfinite(b) & (b > 0)
        b = np.where(ok, b, 0.0)
        lim = v17_search.CAP * np.sqrt(b)
        P += np.where(ok, np.clip(np.nan_to_num(a), -lim, lim), 0.0)
        F += b
    score = np.where(F > 0, P / np.sqrt(np.maximum(F, 1e-30)), -np.inf)
    j = np.argmax(score, axis=1)
    for i, s in enumerate(seeds):
        x, y = xs[i] + dx[j[i]], ys[i] + dy[j[i]]
        s["e"] = float(L.origin_e + (cx - x) * L.pix)
        s["n"] = float(L.origin_n + (y - cy) * L.pix)


def rows(cands) -> list[dict]:
    return [dict(score=round(float(c["score"]), 4), e0=round(float(c["e0"]), 3), n0=round(float(c["n0"]), 3))
            for c in cands]


def run_tile(name: str, builder, only: list[str]) -> None:
    row = next(r for r in json.loads((night.HOME / "tiles.json").read_text()) if f"{r['field']}_{r['tile']}" == name)
    folder = OUT / name
    night.use(row, folder=str(folder / "rounds"))
    for seed in (0, *FAKE_SEEDS):
        todo = [v for v in only if not (folder / v / f"round_{seed}.json").is_file()]
        if not todo:
            continue
        paths = night.build_maps(row, fixture_seed=seed, builder=builder)
        cfg0 = night.CFG
        masked, _ = night.mask_static_residuals(
            night.load_fast(paths), z_thr=cfg0.static_z_thr, dilate_px=cfg0.static_dilate_px,
            var_slack=cfg0.static_var_slack, in_place=True)
        covered = float(night._covered_fraction(row, masked[0]))
        perms = t5.layer_perms(masked)
        for v in todo:
            with knobs(VARIANTS[v]) as cfg:
                t = time.perf_counter()
                with night.ControlBatch(masked) as batch:
                    out = dict(real=rows(night._run_v17(masked, cfg, batch=batch)))
                    if seed == 0:
                        out["anti"] = rows(night._run_v17(masked, cfg, anti=True, batch=batch))
                        for i, order in enumerate(perms):
                            out[f"shuffle_{i}"] = rows(night._run_v17(masked, cfg, order=order, batch=batch))
                sec = time.perf_counter() - t
            (folder / v).mkdir(parents=True, exist_ok=True)
            (folder / v / f"round_{seed}.json").write_text(json.dumps(dict(seconds=round(sec, 2), covered=covered, parts=out)))
            print(name, seed, v, round(sec, 1), "s", len(out["real"]), "real candidates", flush=True)
        del masked
        night.v17_maps.unlink_maps(paths)
        gc.collect()


def time_tiles(tiles: list[str], only: list[str]) -> None:
    """Re-time clean rounds (real search plus 31 controls) on maps kept by v17_profile.py --maps keep."""
    maps = night.HOME.parent / "bench" / "v17_profile" / "maps"
    out = {}
    for name in tiles:
        row = next(r for r in json.loads((night.HOME / "tiles.json").read_text()) if f"{r['field']}_{r['tile']}" == name)
        night.use(row, folder=str(OUT / name / "rounds"))
        paths = {L: maps / f"{name}_s{row['seasons']}_0_{L}.npz" for L in t5.LAYERS}
        masked, _ = night.mask_static_residuals(night.load_fast(paths), z_thr=night.CFG.static_z_thr,
                                                dilate_px=night.CFG.static_dilate_px,
                                                var_slack=night.CFG.static_var_slack, in_place=True)
        perms = t5.layer_perms(masked)
        for v in only:
            with knobs(VARIANTS[v]) as cfg:
                t = time.perf_counter()
                with night.ControlBatch(masked) as batch:
                    n = len(night._run_v17(masked, cfg, batch=batch))
                    night._run_v17(masked, cfg, anti=True, batch=batch)
                    for order in perms:
                        night._run_v17(masked, cfg, order=order, batch=batch)
                sec = time.perf_counter() - t
            out.setdefault(name, {})[v] = round(sec, 2)
            print(name, v, round(sec, 1), "s", n, "real candidates", flush=True)
        del masked
        gc.collect()
    path = OUT / f"timing_{time.strftime('%H%M%S')}.json"
    path.write_text(json.dumps(out, indent=1) + "\n")
    print("saved", path)


def report() -> dict:
    from harness import paired
    from decam_multi_season.metrics import BOX_AREA_DEG2, far_threshold

    tiles = sorted(p.name for p in OUT.iterdir() if p.is_dir())
    names = [v for v in VARIANTS if all((OUT / t / v / f"round_{s}.json").is_file() for t in tiles for s in (0, *FAKE_SEEDS))]
    found = {v: [] for v in names}
    summary = {v: dict(seconds=0.0, real_above=0, cutoffs=[]) for v in names}
    mags = []
    for tile in tiles:
        row = next(r for r in json.loads((night.HOME / "tiles.json").read_text()) if f"{r['field']}_{r['tile']}" == tile)
        night.use(row, folder=str(OUT / tile / "rounds"))
        fakes = t5.fake_rows(FAKE_SEEDS, light_time=True)
        mags += [f["mag_r"] for f in fakes]
        for v in names:
            clean = json.loads((OUT / tile / v / "round_0.json").read_text())
            ctrl = [c["score"] for p, cs in clean["parts"].items() if p != "real" for c in cs]
            cut = far_threshold(ctrl, 31 * clean["covered"] * BOX_AREA_DEG2, night.OP_FAR)[0]
            s = summary[v]
            s["seconds"] += clean["seconds"]
            s["real_above"] += sum(c["score"] > cut for c in clean["parts"]["real"])
            s["cutoffs"].append(round(float(cut), 3))
            by_seed = {seed: json.loads((OUT / tile / v / f"round_{seed}.json").read_text())["parts"]["real"]
                       for seed in FAKE_SEEDS}
            for f in fakes:
                found[v].append(any(c["score"] > cut and np.hypot(c["e0"] - f["e0"], c["n0"] - f["n0"]) < MATCH_ARCSEC
                                    for c in by_seed[f["seed"]]))
    base = np.array(found["base"], dtype=bool)
    out = dict(tiles=tiles, fakes=len(base), variants={})
    for v in names:
        new = np.array(found[v], dtype=bool)
        out["variants"][v] = dict(summary[v], speedup=round(summary["base"]["seconds"] / summary[v]["seconds"], 2),
                                  found=int(new.sum()), **({} if v == "base" else {"vs_base": paired(base, new, np.array(mags))}))
    (OUT / "report.json").write_text(json.dumps(out, indent=1) + "\n")
    for v, s in out["variants"].items():
        print(f"{v:10s} found {s['found']:4d}/{out['fakes']}  speedup {s['speedup']:5.2f}x  clean-sky {s['real_above']}  "
              f"cutoffs {s['cutoffs']}  {s.get('vs_base', '')}")
    return out


if __name__ == "__main__":
    if sys.argv[1:2] == ["report"]:
        report()
    elif sys.argv[1:2] == ["time"]:
        only = [a.split("=", 1)[1] for a in sys.argv[2:] if a.startswith("--only=")]
        time_tiles([t for t in sys.argv[2:] if not t.startswith("--")], only[0].split(",") if only else list(VARIANTS))
    elif sys.argv[1:2] == ["run"]:
        tiles = [t for t in sys.argv[2:] if not t.startswith("--")]
        only = [a.split("=", 1)[1] for a in sys.argv[2:] if a.startswith("--only=")]
        only = only[0].split(",") if only else list(VARIANTS)
        for t in tiles:
            if t not in DEVELOPMENT:
                raise SystemExit(f"{t} is not a registered development tile")
        builder = night.Builder(keep=True)
        try:
            for t in tiles:
                run_tile(t, builder, only)
        finally:
            builder.close()
    else:
        raise SystemExit(__doc__)
