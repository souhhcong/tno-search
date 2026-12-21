"""CLI entry point for the Tier 1 + Tier 2 offline benchmark harness.

Examples:
  .venv/bin/python -B scripts/decam_multi_season/runner.py build --field s1 --seed 20270301 --n 120 --out data/decam_multi_season/bench/s1_smoke
  .venv/bin/python -B scripts/decam_multi_season/runner.py run --bench-dir data/decam_multi_season/bench/s1_smoke --detector v10 --shuffles 3 --name v10_baseline
  .venv/bin/python -B scripts/decam_multi_season/runner.py compare data/decam_multi_season/bench/s1_smoke/runs/a/report.json data/decam_multi_season/bench/s1_smoke/runs/b/report.json
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
sys.path.insert(0, str(next(p for p in Path(__file__).resolve().parents if p.name == "scripts")))
import codepaths  # noqa: E402

codepaths.add()

from decam_multi_season.controls import DETECTORS, run_benchmark_suite
from decam_multi_season.metrics import compare_reports, evaluate_run, pool_reports
from decam_multi_season.prepare import build_benchmark
from decam_multi_season.tier3 import SCORERS, compare_tier3, run_tier3


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Tier 1 + Tier 2 offline TNO benchmark harness")
    sub = parser.add_subparsers(dest="cmd", required=True)

    p_build = sub.add_parser("build", help="Build clean + empirically injected nightly maps")
    p_build.add_argument("--field", required=True, help="Cached field name (s1, s2, x1, x2, c1, c2, e1; e2 blocked)")
    p_build.add_argument("--seed", type=int, default=20270301)
    p_build.add_argument("--n", type=int, default=120, help="Number of realistic fakes to inject")
    p_build.add_argument("--out", type=Path, required=True, help="Output benchmark directory under data/decam_multi_season/bench/")
    p_build.add_argument("--mag-lo", type=float, default=22.5)
    p_build.add_argument("--mag-hi", type=float, default=26.0)
    p_build.add_argument("--dist-mode", choices=("log", "inv_d"), default="log")
    p_build.add_argument("--color-mode", choices=("realistic", "flat"), default="realistic")
    p_build.add_argument("--rotation-mode", choices=("realistic", "constant"), default="realistic")
    p_build.add_argument("--jitter", type=float, default=0.04, help="Per-exposure astrometric jitter (arcsec)")
    p_build.add_argument("--keep-dq7", action="store_true", help="Keep DQ code 7 pixels unmasked")

    p_run = sub.add_parser("run", help="Run a detector on injected, clean, anti-parallax, and time-shuffled maps")
    p_run.add_argument("--bench-dir", type=Path, required=True)
    p_run.add_argument("--detector", choices=sorted(DETECTORS), default="v10")
    p_run.add_argument("--shuffles", type=int, default=3)
    p_run.add_argument("--shuffle-seed", type=int, default=20270301)
    p_run.add_argument("--name", default="v10_baseline")

    p_cmp = sub.add_parser("compare", help="Compare two benchmark report.json files at matched FAR")
    p_cmp.add_argument("report_a", type=Path)
    p_cmp.add_argument("report_b", type=Path)
    p_cmp.add_argument("--op", default="zero_ctrl", choices=("zero_ctrl", "far_10", "far_30", "legacy_neg"))

    p_pool = sub.add_parser("pool", help="Pool multiple per-field report.json files into one matched-FAR report")
    p_pool.add_argument("--reports", nargs="+", type=Path, required=True)
    p_pool.add_argument("--out", type=Path, required=True)
    p_pool.add_argument("--title", default="v10_baseline")

    p_t3 = sub.add_parser("tier3", help="Run Tier 3 real-sky sanity checks (known KBOs + artifact replay)")
    p_t3.add_argument("--scorer", choices=sorted(SCORERS), default="v10")
    p_t3.add_argument("--out", type=Path, required=True)

    p_t3c = sub.add_parser("tier3-compare", help="Compare two Tier 3 tier3_report.json files")
    p_t3c.add_argument("report_a", type=Path)
    p_t3c.add_argument("report_b", type=Path)

    args = parser.parse_args(argv)
    if args.cmd == "build":
        manifest = build_benchmark(
            field_name=args.field,
            seed=args.seed,
            n_fakes=args.n,
            out_dir=args.out,
            mag_range=(args.mag_lo, args.mag_hi),
            dist_mode=args.dist_mode,
            color_mode=args.color_mode,
            rotation_mode=args.rotation_mode,
            astrom_jitter_arcsec=args.jitter,
            keep_dq7=args.keep_dq7,
        )
        print(json.dumps(manifest, indent=2))
        return 0

    if args.cmd == "run":
        run_benchmark_suite(
            bench_dir=args.bench_dir,
            detector_name=args.detector,
            run_name=args.name,
            shuffles=args.shuffles,
            shuffle_seed=args.shuffle_seed,
        )
        report = evaluate_run(args.bench_dir, args.name)
        print((args.bench_dir / "runs" / args.name / "REPORT.md").read_text())
        return 0

    if args.cmd == "compare":
        print(compare_reports(args.report_a, args.report_b, op_name=args.op))
        return 0

    if args.cmd == "pool":
        pool_reports(args.reports, args.out, title=args.title)
        print((args.out / "POOLED_REPORT.md").read_text())
        return 0

    if args.cmd == "tier3":
        run_tier3(args.scorer, args.out)
        print((args.out / "TIER3_REPORT.md").read_text())
        return 0

    if args.cmd == "tier3-compare":
        print(compare_tier3(args.report_a, args.report_b))
        return 0

    return 1


if __name__ == "__main__":
    raise SystemExit(main())
