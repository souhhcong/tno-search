"""Paired timings of two code trees with v17_profile.py, in ABBA order, on kept maps of development tiles.

    V10_DEVICE=metal .venv/bin/python -B scripts/decam_multi_season/v17_paired.py BASELINE_REPO e1_t-04+02 --pairs 2
    V10_DEVICE=metal .venv/bin/python -B scripts/decam_multi_season/v17_paired.py BASELINE_REPO e1_t+03-02 --seasons 3 --fixture-seed 20261216
    V10_DEVICE=metal .venv/bin/python -B scripts/decam_multi_season/v17_paired.py BASELINE_REPO e1_t-04+02 --maps build

BASELINE_REPO is a copy of the repository's scripts folder (with data linked) holding the earlier code. Each run
is a fresh process of v17_profile.py. With --maps keep (the default) both trees read the same kept maps and the
same shuffle schedule; with --maps build each run builds its maps from the local images, end to end.
The baseline defaults to --runner original (np.load and copy). Use --baseline-runner fast to compare two
versions of the fast worker. This tree always runs with --runner fast. Reports the median
and range of each timer and every run's candidate and control counts, which must agree.
"""
from __future__ import annotations

import argparse
import json
import os
import statistics
import subprocess
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
REPO = HERE.parents[1]
OUT = REPO / "data" / "decam_multi_season" / "bench" / "v17_profile"
KEYS = ("wall_s", "build.total", "fast_search", "link.total", "anchor.total_with_seeds", "anchor.scan_total", "anchor.shuffle_copy",
        "mask_static", "load_npz", "worker.single_season.refine", "multi.refine_and_vet")


def run(tree: Path, runner: str, args, label: str) -> dict:
    before = set(OUT.glob("*.json"))
    cmd = [sys.executable, "-B", str(tree / "scripts/decam_multi_season/v17_profile.py"), *args.tiles,
           "--maps", args.maps, "--runner", runner, "--label", label, "--fixture-seed", str(args.fixture_seed)]
    if args.seasons:
        cmd += ["--seasons", str(args.seasons)]
    subprocess.run(cmd, check=True, cwd=str(tree), stdout=subprocess.DEVNULL, env=dict(os.environ, V10_DEVICE="metal"))
    (new,) = set(OUT.glob("*.json")) - before
    return json.loads(new.read_text())


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("baseline", type=Path)
    ap.add_argument("tiles", nargs="+")
    ap.add_argument("--seasons", type=int, choices=(3, 5))
    ap.add_argument("--fixture-seed", type=int, default=0)
    ap.add_argument("--pairs", type=int, default=2, help="ABBA blocks")
    ap.add_argument("--baseline-runner", choices=("original", "fast"), default="original")
    ap.add_argument("--maps", choices=("keep", "build"), default="keep")
    a = ap.parse_args()
    runs = {"baseline": [], "new": []}
    order = []
    for _ in range(a.pairs):
        order += ["baseline", "new", "new", "baseline"]
    for i, which in enumerate(order):
        tree, runner = (a.baseline, a.baseline_runner) if which == "baseline" else (REPO, "fast")
        r = run(tree, runner, a, f"paired_{which}")
        runs[which].append(r)
        r["timers"]["wall_s"] = {"s": r["wall_s"], "n": 1}
        t = r["timers"]
        print(i, which, {k: t[k]["s"] for k in KEYS if k in t}, flush=True)
    summary = {}
    for which, rs in runs.items():
        summary[which] = {k: dict(median=round(statistics.median(r["timers"].get(k, {"s": 0})["s"] for r in rs), 3),
                                  low=min(r["timers"].get(k, {"s": 0})["s"] for r in rs),
                                  high=max(r["timers"].get(k, {"s": 0})["s"] for r in rs)) for k in KEYS}
        summary[which]["outcomes"] = sorted({json.dumps({n: [t["controls_run"], t["real_candidates"], t["detections"],
                                                         [s.get("candidates") for s in t["searches"] if "candidates" in s]]
                                                     for n, t in r["tiles"].items()}) for r in rs})
        for k in ("self_peak_rss_gb", "children_peak_rss_gb", "swap_growth_mb"):
            summary[which][k] = max(r["memory"][k] for r in rs)
    same = summary["baseline"]["outcomes"] == summary["new"]["outcomes"] and len(summary["new"]["outcomes"]) == 1
    name = f"paired_{'_'.join(a.tiles)}_s{a.seasons or 'all'}_{a.fixture_seed}_{a.maps}.json"
    if a.baseline_runner == "fast":
        name = "fast_vs_" + name
    (OUT / name).write_text(json.dumps(dict(args=vars(a) | {"baseline": str(a.baseline)}, summary=summary,
                                            same_outcomes=same), indent=1) + "\n")
    for k in KEYS:
        b, n = summary["baseline"][k], summary["new"][k]
        if b["median"] or n["median"]:
            print(f"{k:30s} {b['median']:8.3f} [{b['low']:.3f}-{b['high']:.3f}]  {n['median']:8.3f} [{n['low']:.3f}-{n['high']:.3f}]")
    for k in ("self_peak_rss_gb", "children_peak_rss_gb", "swap_growth_mb"):
        print(f"{k:30s} {summary['baseline'][k]:8} (max)  {summary['new'][k]:8} (max)")
    print("candidate and control counts agree" if same else "COUNTS DIFFER", summary["new"]["outcomes"][:1])


if __name__ == "__main__":
    main()
