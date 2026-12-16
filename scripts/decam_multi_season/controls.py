"""Tier 2 positive-sign null controls (anti-parallax & time-shuffle) and pluggable detector runner."""

from __future__ import annotations

import json
import os
import runpy
import subprocess
import sys
import time
from pathlib import Path

import numpy as np
sys.path.insert(0, str(next(p for p in Path(__file__).resolve().parents if p.name == "scripts")))
import codepaths  # noqa: E402

REPO_ROOT = Path(__file__).resolve().parents[2]


def make_derangements(mjd: np.ndarray, k: int, seed: int = 20270301) -> list[list[int]]:
    """Generate k distinct derangements of [0..N-1] with low temporal correlation."""
    mjd = np.asarray(mjd, dtype=float)
    n = len(mjd)
    if n < 3:
        raise ValueError(f"need at least 3 nights for time-shuffle derangements, got {n}")
    rng = np.random.default_rng(int(seed))
    corr_limit = 0.35 if n >= 6 else 0.55
    perms: list[list[int]] = []
    seen: set[tuple[int, ...]] = set()
    attempts = 0
    max_attempts = max(2000, k * 500)
    while len(perms) < k and attempts < max_attempts:
        attempts += 1
        p = rng.permutation(n)
        if np.any(p == np.arange(n)):
            continue
        key = tuple(int(x) for x in p)
        if key in seen:
            continue
        corr = float(np.corrcoef(mjd, mjd[p])[0, 1])
        if abs(corr) >= corr_limit and attempts < max_attempts // 2:
            continue
        seen.add(key)
        perms.append(list(key))
    if len(perms) < k:
        raise RuntimeError(f"could only generate {len(perms)}/{k} derangements for N={n}")
    return perms


def _exec_detector(
    detector_name: str,
    code_dir: Path,
    maps_path: Path,
    anti_parallax: bool = False,
    ref_mjd: float | None = None,
) -> None:
    """In-process execution of a staged detector with optional anti-parallax monkey-patch."""
    codepaths.add()
    sys.path.insert(0, str(code_dir))

    if detector_name in ("v11_dist", "v11_llr", "v11_morph"):
        from decam_multi_season.v11_algos import run_v11_stack

        run_v11_stack(detector_name, code_dir, maps_path, anti_parallax=anti_parallax, ref_mjd=ref_mjd)
        return

    if anti_parallax:
        if ref_mjd is None:
            with np.load(maps_path) as z:
                ref_mjd = float(z["ref"])
        import s2_common

        orig_earth_xyz = s2_common.earth_xyz
        e_ref = orig_earth_xyz(ref_mjd)[0]

        def anti_earth_xyz(mjd):
            return 2.0 * e_ref - orig_earth_xyz(mjd)

        s2_common.earth_xyz = anti_earth_xyz

    import fast_stack

    cpu_search = fast_stack.search
    if detector_name == "v10":
        device = os.getenv("V10_DEVICE", "metal")

        def dispatch(*args, **kwargs):
            if device != "cpu":  # a GPU failure stops the run; it never moves to the CPU
                from v10_gpu import Unavailable, grid_search, scan_library

                try:
                    return grid_search(*args, floor=4.99, **kwargs)
                except (Unavailable, OSError, subprocess.CalledProcessError):
                    raise
                except RuntimeError:
                    scan_library.cache_clear()
                    return grid_search(*args, floor=4.99, **kwargs)
            return cpu_search(*args, **kwargs)

        fast_stack.search = dispatch
    elif detector_name != "v9_cpu":
        raise ValueError(f"unknown detector {detector_name!r}; registered: {', '.join(sorted(DETECTORS))}")

    old_argv = sys.argv
    sys.argv = [str(code_dir / "s2_stack.py"), str(maps_path)]
    try:
        runpy.run_path(str(code_dir / "s2_stack.py"), run_name="__main__")
    finally:
        sys.argv = old_argv
        fast_stack.search = cpu_search


class _MemNpz:
    """Minimal np.load context-manager wrapper over an in-memory dict of arrays."""

    def __init__(self, data: dict):
        self._data = data
        self.files = list(data.keys())

    def __getitem__(self, key: str):
        return self._data[key]

    def __contains__(self, key: str) -> bool:
        return key in self._data

    def __enter__(self):
        return self

    def __exit__(self, *args):
        return False

    def close(self) -> None:
        pass


def _exec_detector_batch(
    detector_name: str,
    code_dir: Path,
    maps_path: Path,
    out_dir: Path,
    perms: list[list[int]],
) -> None:
    """Run all shuffles in-process on a single loaded Metal GPU session without disk npz writes."""
    if detector_name not in ("v10", "v9_cpu"):
        raise ValueError(f"batch mode supports v10/v9_cpu, got {detector_name!r}")
    codepaths.add()
    sys.path.insert(0, str(code_dir))

    with np.load(maps_path) as z:
        d16 = {k: z[k] for k in z.files}

    import fast_stack

    cpu_search = fast_stack.search
    if detector_name == "v10":
        device = os.getenv("V10_DEVICE", "metal")

        def dispatch(*args, **kwargs):
            if device != "cpu":
                from v10_gpu import Unavailable, grid_search, scan_library

                try:
                    return grid_search(*args, floor=4.99, **kwargs)
                except (Unavailable, OSError, subprocess.CalledProcessError):
                    raise
                except RuntimeError:
                    scan_library.cache_clear()
                    return grid_search(*args, floor=4.99, **kwargs)
            return cpu_search(*args, **kwargs)

        fast_stack.search = dispatch

    out_dir.mkdir(parents=True, exist_ok=True)
    orig_np_load = np.load
    orig_argv = sys.argv
    timings: list[float] = []
    try:
        for i, perm in enumerate(perms):
            virt_path = (out_dir / f"shuffle_{i}.npz").resolve()
            mem = _MemNpz({
                **d16,
                "psi": np.ascontiguousarray(d16["psi"][perm]),
                "phi": np.ascontiguousarray(d16["phi"][perm]),
            })

            def _wrapped_load(file, *args, _vp=virt_path, _m=mem, **kwargs):
                if Path(file).resolve() == _vp:
                    return _m
                return orig_np_load(file, *args, **kwargs)

            np.load = _wrapped_load
            sys.argv = [str(code_dir / "s2_stack.py"), str(virt_path)]
            t0 = time.perf_counter()
            runpy.run_path(str(code_dir / "s2_stack.py"), run_name="__main__")
            timings.append(round(time.perf_counter() - t0, 4))
    finally:
        np.load = orig_np_load
        sys.argv = orig_argv
        fast_stack.search = cpu_search

    (out_dir / "batch_timings.json").write_text(json.dumps(timings))


def run_detector_shuffles_batch(
    detector_name: str,
    code_dir: Path,
    maps_path: Path,
    out_dir: Path,
    perms: list[list[int]],
) -> list[tuple[Path, float]]:
    """Run all shuffles in a single subprocess in memory; return [(cand_path, sec), ...]."""
    out_dir = Path(out_dir).resolve()
    out_dir.mkdir(parents=True, exist_ok=True)
    perms_path = out_dir / "perms.json"
    perms_path.write_text(json.dumps([list(map(int, p)) for p in perms]))
    cmd = [
        sys.executable,
        "-B",
        "-m",
        "scripts.decam_multi_season.controls",
        detector_name,
        str(Path(code_dir).resolve()),
        str(Path(maps_path).resolve()),
        "--perms-json",
        str(perms_path),
        "--batch-out",
        str(out_dir),
    ]
    log_path = out_dir / "batch_stack.log"
    env = dict(os.environ, S2_THREADS="8")
    with log_path.open("w") as stream:
        subprocess.run(cmd, env=env, stdout=stream, stderr=subprocess.STDOUT, check=True, cwd=str(REPO_ROOT))
    timings = json.loads((out_dir / "batch_timings.json").read_text())
    out: list[tuple[Path, float]] = []
    for i, sec in enumerate(timings):
        cand_path = out_dir / f"candidates_wide_shuffle_{i}.json"
        if not cand_path.is_file():
            raise FileNotFoundError(f"batch shuffle missing {cand_path}; see {log_path}")
        out.append((cand_path, float(sec)))
    return out


DETECTORS: dict[str, str] = {
    "v10": "V10 Metal-accelerated shift-and-stack",
    "v9_cpu": "V9 CPU shift-and-stack",
    "v11_dist": "V10 + analytical distance-stratified trials calibration (Idea #5)",
    "v11_llr": "Redescending outlier-mixture LLR replacing CAP=+-4 & binary chi2 (Idea #2A)",
    "v11_morph": "v11_llr + 2D stacked-PSF opposing-sector streak & dipole filter (Idea #2B)",
}


def run_detector(
    detector_name: str,
    code_dir: Path,
    maps_path: Path,
    out_dir: Path,
    anti_parallax: bool = False,
    ref_mjd: float | None = None,
) -> tuple[Path, float]:
    """Run detector in an isolated subprocess, symlinking maps into out_dir so outputs never collide."""
    if detector_name not in DETECTORS:
        raise ValueError(f"unknown detector {detector_name!r}; registered: {', '.join(sorted(DETECTORS))}")
    out_dir = Path(out_dir).resolve()
    out_dir.mkdir(parents=True, exist_ok=True)
    maps_path = Path(maps_path).resolve()
    local_maps = out_dir / maps_path.name
    if local_maps != maps_path:
        if local_maps.is_symlink() or local_maps.exists():
            local_maps.unlink()
        local_maps.symlink_to(maps_path)

    cmd = [
        sys.executable,
        "-B",
        "-m",
        "scripts.decam_multi_season.controls",
        detector_name,
        str(Path(code_dir).resolve()),
        str(local_maps),
    ]
    if anti_parallax:
        cmd.append("--anti-parallax")
        if ref_mjd is not None:
            cmd.extend(["--ref-mjd", str(float(ref_mjd))])

    log_path = out_dir / "stack.log"
    env = dict(os.environ, S2_THREADS="8")
    t0 = time.perf_counter()
    with log_path.open("w") as stream:
        subprocess.run(cmd, env=env, stdout=stream, stderr=subprocess.STDOUT, check=True, cwd=str(REPO_ROOT))
    elapsed = time.perf_counter() - t0
    cand_path = out_dir / f"candidates_wide_{local_maps.stem}.json"
    if not cand_path.is_file():
        raise FileNotFoundError(f"detector did not produce {cand_path}; see {log_path}")
    return cand_path, elapsed


def run_benchmark_suite(
    bench_dir: str | Path,
    detector_name: str,
    run_name: str,
    shuffles: int = 3,
    shuffle_seed: int = 20270301,
) -> dict:
    """Run detector on injected, clean, anti-parallax, and K time-shuffled positive controls."""
    bench_dir = Path(bench_dir).resolve()
    manifest = json.loads((bench_dir / "manifest.json").read_text())
    code_dir = bench_dir / "code"
    clean_maps = Path(manifest["clean_maps"])
    inj_maps = Path(manifest["injected_maps"])

    run_dir = bench_dir / "runs" / run_name
    run_dir.mkdir(parents=True, exist_ok=True)

    timings: dict[str, float] = {}
    inj_cand, timings["injected"] = run_detector(detector_name, code_dir, inj_maps, run_dir / "injected")
    clean_cand, timings["clean"] = run_detector(detector_name, code_dir, clean_maps, run_dir / "clean")

    with np.load(clean_maps) as z:
        mjd = z["mjd"].copy()
        ref = float(z["ref"])
        psi = z["psi"].copy()
        phi = z["phi"].copy()
        meta_npz = {k: z[k] for k in z.files if k not in ("psi", "phi")}

    anti_cand, timings["anti_parallax"] = run_detector(
        detector_name, code_dir, clean_maps, run_dir / "anti_parallax", anti_parallax=True, ref_mjd=ref
    )

    perms = make_derangements(mjd, shuffles, seed=shuffle_seed) if shuffles > 0 else []
    shuffle_cands: list[str] = []
    shuffle_times: list[float] = []
    for i, perm in enumerate(perms):
        sdir = run_dir / "controls" / f"shuffle_{i}"
        sdir.mkdir(parents=True, exist_ok=True)
        tmp_npz = sdir / "nightly.npz"
        np.savez(tmp_npz, psi=psi[perm], phi=phi[perm], **meta_npz)
        try:
            scand, stime = run_detector(detector_name, code_dir, tmp_npz, sdir)
        finally:
            if tmp_npz.exists():
                tmp_npz.unlink()
        shuffle_cands.append(str(scand))
        shuffle_times.append(round(stime, 2))

    timings["shuffles"] = round(sum(shuffle_times), 2)
    timings["total"] = round(
        timings["injected"] + timings["clean"] + timings["anti_parallax"] + timings["shuffles"], 2
    )

    run_meta = dict(
        detector=detector_name,
        run_name=run_name,
        bench_dir=str(bench_dir),
        injected_candidates=str(inj_cand),
        clean_candidates=str(clean_cand),
        anti_parallax_candidates=str(anti_cand),
        shuffle_candidates=shuffle_cands,
        shuffle_perms=perms,
        timings=timings,
    )
    (run_dir / "run_meta.json").write_text(json.dumps(run_meta, indent=2))
    return run_meta


if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser()
    parser.add_argument("detector")
    parser.add_argument("code_dir")
    parser.add_argument("maps_path")
    parser.add_argument("--anti-parallax", action="store_true")
    parser.add_argument("--ref-mjd", type=float, default=None)
    parser.add_argument("--perms-json", type=str, default=None)
    parser.add_argument("--batch-out", type=str, default=None)
    ns = parser.parse_args()
    if ns.perms_json is not None:
        if ns.batch_out is None:
            raise SystemExit("--batch-out is required with --perms-json")
        perms = json.loads(Path(ns.perms_json).read_text())
        _exec_detector_batch(ns.detector, Path(ns.code_dir), Path(ns.maps_path), Path(ns.batch_out), perms)
    else:
        _exec_detector(ns.detector, Path(ns.code_dir), Path(ns.maps_path), ns.anti_parallax, ns.ref_mjd)
