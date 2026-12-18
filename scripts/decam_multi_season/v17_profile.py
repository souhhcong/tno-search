"""Where a v17_fast night search spends its time, on retired development tiles only. Exploratory.

    V10_DEVICE=metal .venv/bin/python -B scripts/decam_multi_season/v17_profile.py e1_t-04+02
    V10_DEVICE=metal .venv/bin/python -B scripts/decam_multi_season/v17_profile.py e1_t+03-02 --seasons 3 --fixture-seed 20261216
    V10_DEVICE=metal .venv/bin/python -B scripts/decam_multi_season/v17_profile.py e1_t-04+02 e1_t-02+02 --runner worker

Runs the same steps as multiseason_search_v17.search(fast=True), from image preflight to merged detections,
with timers wrapped around each stage. Nothing is written to the night-search results; the maps go to a
temporary folder that is removed afterwards. Times are wall seconds on the calling thread, except entries
named *_cpu or listed under "worker", which add up time on other threads. The JSON report goes to
data/decam_multi_season/bench/v17_profile/.
"""
from __future__ import annotations

import time

START = time.perf_counter()

import argparse  # noqa: E402
import json  # noqa: E402
import os  # noqa: E402
import resource  # noqa: E402
import shutil  # noqa: E402
import subprocess  # noqa: E402
import tempfile  # noqa: E402
import threading  # noqa: E402
from collections import defaultdict  # noqa: E402
from contextlib import contextmanager  # noqa: E402
from pathlib import Path  # noqa: E402

import multiseason_search_v17 as night  # noqa: E402
from decam_multi_season import v17_gpu, v17_search  # noqa: E402

IMPORTED = time.perf_counter()
t5 = night.t5
OUT = night.HOME.parent / "bench" / "v17_profile"
MAPS = OUT / "maps"  # kept only with --maps keep: clean or fixture maps of development tiles, about 4 GB a tile
DEVELOPMENT = json.loads((Path(__file__).with_name("development.json")).read_text())


class Timers:
    def __init__(self):
        self.sec = defaultdict(float)
        self.calls = defaultdict(int)
        self.lock = threading.Lock()
        self.main = threading.main_thread()

    def add(self, name, dt):
        if threading.current_thread() is not self.main:
            name = "worker." + name
        with self.lock:
            self.sec[name] += dt
            self.calls[name] += 1

    @contextmanager
    def __call__(self, name):
        t = time.perf_counter()
        try:
            yield
        finally:
            self.add(name, time.perf_counter() - t)

    def wrap(self, owner, attr, name=None):
        orig = getattr(owner, attr)

        def timed(*a, **k):
            t = time.perf_counter()
            try:
                return orig(*a, **k)
            finally:
                self.add(name or attr, time.perf_counter() - t)

        setattr(owner, attr, timed)
        return orig

    def report(self):
        return {k: dict(s=round(v, 3), n=self.calls[k]) for k, v in sorted(self.sec.items(), key=lambda x: -x[1])}


def swap_used_mb() -> float:
    out = subprocess.run(["sysctl", "-n", "vm.swapusage"], capture_output=True, text=True).stdout
    return float(out.split("used = ")[1].split("M")[0])


def swapouts() -> int:
    out = subprocess.run(["vm_stat"], capture_output=True, text=True).stdout
    return int(next(line for line in out.splitlines() if line.startswith("Swapouts")).split()[-1].rstrip("."))


class Memory(threading.Thread):
    """Peak RSS of this process and of children, and swap growth, sampled once a second."""

    def __init__(self):
        super().__init__(daemon=True)
        self.stop = threading.Event()
        self.swap0, self.swapouts0 = swap_used_mb(), swapouts()
        self.swap_max = self.swap0
        self.rss_max = 0

    def run(self):
        while not self.stop.wait(1.0):
            self.swap_max = max(self.swap_max, swap_used_mb())
            out = subprocess.run(["ps", "-o", "rss=", "-p", str(os.getpid())], capture_output=True, text=True).stdout
            self.rss_max = max(self.rss_max, int(out.strip() or 0) * 1024)

    def report(self):
        self.stop.set()
        self.join()
        return dict(
            self_peak_rss_gb=round(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1e9, 2),
            children_peak_rss_gb=round(resource.getrusage(resource.RUSAGE_CHILDREN).ru_maxrss / 1e9, 2),
            swap_used_start_mb=self.swap0,
            swap_used_max_mb=self.swap_max,
            swap_growth_mb=round(self.swap_max - self.swap0, 1),
            swapouts_pages=swapouts() - self.swapouts0,
        )


def timed_cache(T: Timers, fn, name):
    def timed(*a, **k):
        t = time.perf_counter()
        r = fn(*a, **k)
        T.add(name, time.perf_counter() - t)
        return r

    return timed


def instrument(T: Timers, per_search: list):
    """Timers around the search internals. Returns nothing; patches are process-wide for this run."""
    lib = v17_gpu._load_metal()
    if lib is None:
        raise RuntimeError("Metal is unavailable")
    T.wrap(lib, "v17_link_seeds_4stage", "link.gpu_call")
    T.wrap(lib, "v17_scan_anchor_u8", "anchor.gpu_call")
    orig_link = v17_gpu.link_seeds_gpu

    def link(se, *a, **k):
        t = time.perf_counter()
        r = orig_link(se, *a, **k)
        dt = time.perf_counter() - t
        T.add("link.total", dt)
        per_search.append(dict(link_s=round(dt, 3), seeds=len(se)))
        return r

    v17_gpu.link_seeds_gpu = link
    from decam_multi_season import v13_multiseason
    v17_search._cached_grid_tracks = timed_cache(T, v17_search._cached_grid_tracks, "anchor.grid_tracks")
    T.wrap(v17_gpu, "_get_anchor_groups", "anchor.groups")
    T.wrap(v17_gpu, "scan_anchor_gpu", "anchor.scan_total")
    T.wrap(v17_search, "_extract_anchor_and_map", "anchor.total_with_seeds")
    T.wrap(v17_search, "_extract_1season_candidates", "single_season.refine")
    T.wrap(v17_search, "refine_and_vet_v17", "multi.refine_and_vet")
    T.wrap(v17_search, "_dedup_candidates_grid", "dedup")
    T.wrap(v17_search.ControlBatch, "shuffle_anchor", "anchor.shuffle_copy")
    T.wrap(v17_search, "mask_static_residuals", "mask_in_search")
    orig = v17_search.search_v17

    def search(*a, **k):
        t = time.perf_counter()
        r = orig(*a, **k)
        per_search.append(dict(s=round(time.perf_counter() - t, 3), anti=k.get("anti_parallax", False),
                               shuffled=k.get("order") is not None, candidates=len(r)))
        T.add("search_v17", time.perf_counter() - t)
        return r

    night.search_v17 = search


def instrument_build(T: Timers, layers_out: list):
    orig_run = night._run_process

    def run_process(code, args, log, keep_dq7, process=None):
        t = time.perf_counter()
        r = orig_run(code, args, log, keep_dq7, process)
        outer = time.perf_counter() - t
        seed = args[args.index("--seed") + 1]
        prof = json.loads((code.parent / f"seed_{seed}" / "profile.json").read_text())
        layers_out.append(dict(layer=code.parent.name, outer_s=round(outer, 3), inner_wall_s=round(prof["wall"], 3),
                               setup_s=round(prof["setup"], 3), startup_and_exit_s=round(outer - prof["wall"], 3),
                               stages_cpu_s={k: round(v, 3) for k, v in prof["seconds"].items()}))
        T.add("build.subprocess", outer)
        return r

    night._run_process = run_process
    orig_build = night.Builder.build

    def build(self, driver, code, args, log):
        outer = orig_build(self, driver, code, args, log)
        seed = args[args.index("--seed") + 1]
        prof = json.loads((code.parent / f"seed_{seed}" / "profile.json").read_text())
        layers_out.append(dict(layer=code.parent.name, outer_s=round(outer, 3), inner_wall_s=round(prof["wall"], 3),
                               setup_s=round(prof["setup"], 3), startup_and_exit_s=round(outer - prof["wall"], 3),
                               stages_cpu_s={k: round(v, 3) for k, v in prof["seconds"].items()}))
        T.add("build.worker_job", outer)
        return outer

    night.Builder.build = build
    T.wrap(t5, "stage", "build.stage_code")
    T.wrap(t5, "raw_dir", "build.raw_dir")
    T.wrap(night, "draw_population", "build.draw_population")


def profile_tile(name: str, seasons: int | None, fixture_seed: int, T: Timers, per_search: list, layers_out: list,
                 builder=None, keep_maps: bool = False) -> dict:
    if name not in DEVELOPMENT:
        raise SystemExit(f"{name} is not a registered development tile")
    rows = json.loads((night.HOME / "tiles.json").read_text())
    row = next(r for r in rows if f"{r['field']}_{r['tile']}" == name)
    if seasons:
        row = dict(row, seasons=seasons)
    tile = {}
    with tempfile.TemporaryDirectory(dir=night.HOME.parent) as folder:
        night.use(row, folder=folder)
        t0 = time.perf_counter()
        kept = {L: MAPS / f"{name}_s{row['seasons']}_{fixture_seed}_{L}.npz" for L in t5.LAYERS}
        if keep_maps and all(p.is_file() for p in kept.values()):
            paths = kept
        else:
            with T("build.total"):
                paths = night.build_maps(row, fixture_seed=fixture_seed, builder=builder)
            if keep_maps:
                MAPS.mkdir(parents=True, exist_ok=True)
                for L, p in paths.items():
                    shutil.move(p, kept[L])
                paths = kept
        how = dict(z_thr=night.CFG.static_z_thr, dilate_px=night.CFG.static_dilate_px,
                   var_slack=night.CFG.static_var_slack)
        # As night.search: the fast runner masks the loaded maps in place and reads the clean ones again only
        # for cutouts, after the search.
        with T("load_npz"):
            clean = night.load_fast(paths) if builder else night._load_layers_from_paths(paths)
        with T("mask_static"):
            masked, _ = night.mask_static_residuals(clean, **how, in_place=builder is not None)
        with T("layer_perms"):
            perms = t5.layer_perms(clean)
        n_before = len(per_search)
        with T("fast_search"):
            cands, thr, info = night.fast_search(row, masked, perms)
        with T("merge"):
            import numpy as np
            mjd = np.concatenate([L.mjd for L in clean])
            found = night.merge([c for c in cands if thr is not None and c["score"] > thr], mjd)
        nights = {L.name: len(L.mjd) for L in clean}
        map_gb = round(sum(L.psi.nbytes + L.phi.nbytes for L in clean) / 1e9, 2)
        if builder:
            masked = clean = None
            with T("load_for_cutouts"):
                clean = night.load_fast(paths) if found else []
        with T("look_no_png"):
            [night.look(c, clean) for c in found]
        tile.update(
            seconds_to_decision=round(time.perf_counter() - t0, 2),
            controls_run=info["controls_run"], early_stopped=info["early_stopped"],
            real_candidates=len(cands), detections=len(found),
            nights=nights,
            map_gb=map_gb,
            searches=per_search[n_before:],
        )
        if not keep_maps:
            with T("unlink_npz"):
                (night.v17_maps.unlink_maps if builder else night._unlink_npz)(paths)
        del clean, masked
    return tile


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("tiles", nargs="+", help="development tiles, e.g. e1_t-04+02")
    ap.add_argument("--seasons", type=int, choices=(3, 5))
    ap.add_argument("--fixture-seed", type=int, default=0, help="150 raw-image fakes with this seed (0: clean)")
    ap.add_argument("--label", default="")
    ap.add_argument("--keep-worker", action="store_true", help="one build process for all tiles")
    ap.add_argument("--maps", choices=("build", "keep"), default="build",
                    help="keep: build once into bench/v17_profile/maps and reuse, to time the search alone")
    ap.add_argument("--runner", choices=("original", "fast"), default="fast",
                    help="original: a build process per layer and np.load; fast: one build worker and read_npz")
    a = ap.parse_args()
    if os.environ.get("V10_DEVICE") != "metal":
        raise SystemExit("set V10_DEVICE=metal")
    T, per_search, layers_out = Timers(), [], []
    mem = Memory()
    mem.start()
    t_setup = time.perf_counter()
    instrument(T, per_search)
    T.add("metal_and_c_compile", time.perf_counter() - t_setup)
    with T("c_kernel_compile"):
        v17_search._load_v17_kernel()
    instrument_build(T, layers_out)
    tiles = {}
    builder = night.Builder(keep=a.keep_worker) if a.runner == "fast" else None
    try:
        for name in a.tiles:
            t = time.perf_counter()
            tiles[name] = profile_tile(name, a.seasons, a.fixture_seed, T, per_search, layers_out, builder,
                                       keep_maps=a.maps == "keep")
            tiles[name]["seconds_total"] = round(time.perf_counter() - t, 2)
            print(name, json.dumps({k: v for k, v in tiles[name].items() if k != "searches"}), flush=True)
    finally:
        if builder:
            builder.close()
    stage_ms = None
    if os.environ.get("V17_STAGE_TIMES"):
        import ctypes
        out = (ctypes.c_double * 7)()
        v17_gpu._load_metal().v17_stage_times(out)
        stage_ms = dict(zip(("link_pyramid", "link_stage1ab", "link_stage1b", "link_stage23",
                             "anchor_crop", "anchor_windows", "anchor_score"), (round(x, 1) for x in out)))
        print("GPU ms", stage_ms)
    report = dict(
        stage_gpu_ms=stage_ms,
        label=a.label, runner=a.runner, keep_worker=a.keep_worker, tiles=tiles, seasons=a.seasons, fixture_seed=a.fixture_seed,
        imports_s=round(IMPORTED - START, 3), timers=T.report(), build_layers=layers_out, memory=mem.report(),
        wall_s=round(time.perf_counter() - START, 2), when=time.strftime("%Y-%m-%dT%H:%M:%S"),
    )
    OUT.mkdir(parents=True, exist_ok=True)
    path = OUT / f"{'_'.join(a.tiles)}{'_s' + str(a.seasons) if a.seasons else ''}_{a.fixture_seed}_{a.runner}_{a.label or 'run'}_{time.strftime('%H%M%S')}.json"
    path.write_text(json.dumps(report, indent=1) + "\n")
    for k, v in report["timers"].items():
        print(f"{k:32s} {v['s']:9.3f} s  {v['n']:5d}")
    for L in layers_out:
        print(L["layer"], "outer", L["outer_s"], "inner", L["inner_wall_s"], "setup", L["setup_s"], "start/exit", L["startup_and_exit_s"])
    print(json.dumps(report["memory"]), "imports", report["imports_s"], "wall", report["wall_s"])
    print("saved", path)


if __name__ == "__main__":
    main()
