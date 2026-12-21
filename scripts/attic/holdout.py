"""Frozen out-of-sample comparison of v10/v11/v12/v14 with identical shuffles for every detector.

  .venv/bin/python -B scripts/decam_multi_season/holdout.py freeze
  .venv/bin/python -B scripts/decam_multi_season/holdout.py run --field x2
  .venv/bin/python -B scripts/decam_multi_season/holdout.py report
  .venv/bin/python -B scripts/decam_multi_season/holdout.py rescore-suite   # v14 on suite_v1, matched shuffles

x2 and c1 were development data for v2-v9. They are unseen by the v11-v14 selection, not blind.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import sys
import tempfile
import time
from pathlib import Path

import numpy as np
from scipy.stats import binomtest
sys.path.insert(0, str(next(p for p in Path(__file__).resolve().parents if p.name == "scripts")))
import codepaths  # noqa: E402

REPO_ROOT = Path(__file__).resolve().parents[2]
codepaths.add()
sys.path.insert(0, str(REPO_ROOT / "scripts" / "common" / "v9" / "code"))

from decam_multi_season.controls import make_derangements, run_benchmark_suite, run_detector
from decam_multi_season.fields import check_disk_reserve
from decam_multi_season.metrics import evaluate_run, pool_reports
from decam_multi_season.prepare import build_benchmark
from decam_multi_season.v12_native import build_native_maps, run_native_ablation
from decam_multi_season.v14_klip_paco import whiten_klip_paco

SUITE = REPO_ROOT / "data" / "decam_multi_season" / "bench" / "suite_v1"
ROOT = REPO_ROOT / "data" / "decam_multi_season" / "bench" / "holdout_v1"
SEEDS = {"x2": 20270405, "c1": 20270406}
N_FAKES = 150
SHUFFLES = 15
SHUFFLE_SEED = 20270301  # same seed the v10/v11/v12 suite runs used
BASELINE = "v10_baseline"
PRIMARY = "v14_klip_paco"
DETECTOR_NAMES = [BASELINE, "v11_dist", "v12_native_dist", "v12_color", PRIMARY]
PROTOCOL = dict(
    fields=SEEDS,
    n_fakes_per_field=N_FAKES,
    shuffles=SHUFFLES,
    shuffle_seed=SHUFFLE_SEED,
    detectors=DETECTOR_NAMES,
    status="out-of-sample for v11-v14 selection; x2 and c1 were development data for v2-v9, so not blind",
    primary=f"{PRIMARY} vs {BASELINE}, pooled, matched FAR",
    pass_criteria=[
        "more pooled recoveries than baseline at zero_ctrl",
        "more pooled recoveries than baseline at far_5, one-sided exact McNemar p < 0.05",
        "no more clean peaks than baseline at far_5",
    ],
    secondary="all other detectors and operating points are descriptive",
)


def code_hashes() -> dict[str, str]:
    files = sorted((REPO_ROOT / "scripts" / "decam_multi_season").glob("*.*")) + sorted(
        (REPO_ROOT / "scripts" / "common" / "v9" / "code").glob("*.py")
    ) + sorted((REPO_ROOT / "scripts").glob("v10_*.py"))
    return {
        str(p.relative_to(REPO_ROOT)): hashlib.sha256(p.read_bytes()).hexdigest()
        for p in files
        if p.suffix in (".py", ".c", ".m", ".metal")
    }


def freeze() -> None:
    path = ROOT / "freeze.json"
    if path.exists():
        raise SystemExit(f"already frozen: {path}")
    ROOT.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(dict(protocol=PROTOCOL, sha256=code_hashes()), indent=2))
    print(f"froze {path}")


def check_frozen() -> None:
    saved = json.loads((ROOT / "freeze.json").read_text())
    if saved != json.loads(json.dumps(dict(protocol=PROTOCOL, sha256=code_hashes()))):
        raise SystemExit("code or protocol changed since freeze")


def run_v14(bench_dir: Path, name: str, shuffles: int) -> dict:
    """v14 exactly as in v14_klip_paco.py, but with the shuffle seed every other detector uses."""
    n_man = json.loads((bench_dir / "native" / "native_manifest.json").read_text())
    code_dir, rdir = bench_dir / "code", bench_dir / "runs" / name
    rdir.mkdir(parents=True, exist_ok=True)
    t0 = time.perf_counter()
    with tempfile.TemporaryDirectory() as tmp:

        def whitened(arm: str) -> tuple[Path, dict]:
            with np.load(n_man[arm]["gray_maps"]) as z:
                d = {k: z[k] for k in z.files}
            d["psi"], d["phi"] = whiten_klip_paco(d["psi"], d["phi"])
            out = Path(tmp) / f"{arm}.npz"
            np.savez(out, **d)
            return out, d

        inj_maps, _ = whitened("injected")
        inj, _ = run_detector("v11_dist", code_dir, inj_maps, rdir / "injected")
        inj_maps.unlink()
        clean_maps, d = whitened("clean")
        clean, _ = run_detector("v11_dist", code_dir, clean_maps, rdir / "clean")
        anti, _ = run_detector(
            "v11_dist", code_dir, clean_maps, rdir / "anti_parallax", anti_parallax=True, ref_mjd=float(d["ref"])
        )
        clean_maps.unlink()
        perms = make_derangements(d["mjd"], shuffles, seed=SHUFFLE_SEED)
        shuf = []
        for i, perm in enumerate(perms):
            sp = Path(tmp) / "shuffle.npz"
            np.savez(sp, **{**d, "psi": d["psi"][perm], "phi": d["phi"][perm]})
            shuf.append(str(run_detector("v11_dist", code_dir, sp, rdir / "controls" / f"shuffle_{i}")[0]))
    meta = dict(
        detector=PRIMARY, run_name=name, bench_dir=str(bench_dir),
        injected_candidates=str(inj), clean_candidates=str(clean), anti_parallax_candidates=str(anti),
        shuffle_candidates=shuf, shuffle_perms=perms, timings={"total": round(time.perf_counter() - t0, 2)},
    )
    (rdir / "run_meta.json").write_text(json.dumps(meta, indent=2))
    return evaluate_run(bench_dir, name)


def run_field(field: str) -> None:
    check_frozen()
    bdir = ROOT / field
    if bdir.exists():
        raise SystemExit(f"{bdir} exists; the holdout is scored once")
    build_benchmark(field, SEEDS[field], N_FAKES, bdir)
    build_native_maps(bdir)
    for det in ("v10", "v11_dist"):
        name = BASELINE if det == "v10" else det
        run_benchmark_suite(bdir, det, name, shuffles=SHUFFLES, shuffle_seed=SHUFFLE_SEED)
        evaluate_run(bdir, name)
        print(f"{field} {name} done", flush=True)
    for name, color in (("v12_native_dist", False), ("v12_color", True)):
        run_native_ablation(bdir, name, "v11_dist", color, SHUFFLES, SHUFFLE_SEED)
        print(f"{field} {name} done", flush=True)
    run_v14(bdir, PRIMARY, SHUFFLES)
    print(f"{field} {PRIMARY} done", flush=True)
    for p in (bdir / "native").glob("nightly_*.npz"):  # rebuildable from raw + truth.json
        p.unlink()
    check_disk_reserve()


def paired(a: Path, b: Path, op: str) -> dict:
    """Exact one-sided McNemar for b beating a, each at its own pooled threshold."""

    def hits(run: Path) -> dict:
        pooled = json.loads((run / "pooled_report.json").read_text())
        thr = pooled["operating_points"][op]["threshold"]
        out = {}
        for field in pooled["fields"]:
            rep = json.loads((run.parent / field / "runs" / run.name / "report.json").read_text())
            for f in rep["fakes"]:
                out[field, f["id"]] = f["best_score"] is not None and f["best_score"] > thr
        return out

    ha, hb = hits(a), hits(b)
    if ha.keys() != hb.keys():
        raise ValueError("runs scored different fakes")
    gained = sum(hb[k] and not ha[k] for k in ha)
    lost = sum(ha[k] and not hb[k] for k in ha)
    p = binomtest(gained, gained + lost, 0.5, alternative="greater").pvalue if gained + lost else 1.0
    return dict(base_hits=sum(ha.values()), hits=sum(hb.values()), n=len(ha), gained=gained, lost=lost, p=float(p))


def summarize(root: Path, names: list[str]) -> dict:
    out = {}
    for name in names:
        ops = json.loads((root / name / "pooled_report.json").read_text())["operating_points"]
        out[name] = {
            op: dict(
                threshold=ops[op]["threshold"], m50=ops[op]["m50"], ctrl_fp=ops[op]["ctrl_fp"],
                clean=ops[op]["clean_above"], **paired(root / BASELINE, root / name, op),
            )
            for op in ("zero_ctrl", "far_5", "far_10", "far_30")
        }
    return out


def report() -> None:
    check_frozen()
    for name in DETECTOR_NAMES:
        metas = [json.loads((ROOT / f / "runs" / name / "run_meta.json").read_text()) for f in SEEDS]
        base = [json.loads((ROOT / f / "runs" / BASELINE / "run_meta.json").read_text()) for f in SEEDS]
        same = [m["shuffle_perms"] == b["shuffle_perms"] for m, b in zip(metas, base)]
        print(f"{name}: shuffles match baseline {same}")
        pool_reports([ROOT / f / "runs" / name / "report.json" for f in SEEDS], ROOT / name, title=name)
    res = summarize(ROOT, DETECTOR_NAMES)
    v, b = res[PRIMARY], res[BASELINE]
    checks = [
        v["zero_ctrl"]["hits"] > b["zero_ctrl"]["hits"],
        v["far_5"]["hits"] > b["far_5"]["hits"] and v["far_5"]["p"] < 0.05,
        v["far_5"]["clean"] <= b["far_5"]["clean"],
    ]
    out = dict(results=res, checks=dict(zip(PROTOCOL["pass_criteria"], checks)), passed=all(checks))
    (ROOT / "result.json").write_text(json.dumps(out, indent=2))
    print(json.dumps(out, indent=1))


def rescore_suite() -> None:
    name = "v14_klip_paco_matched"
    fields = ["s1", "x1", "c2", "e1"]
    for f in fields:
        run_v14(SUITE / f, name, 5)
        a, b = (json.loads((SUITE / f / "runs" / n / "run_meta.json").read_text()) for n in (name, BASELINE))
        print(f, "perms match baseline:", a["shuffle_perms"] == b["shuffle_perms"], flush=True)
    pool_reports([SUITE / f / "runs" / name / "report.json" for f in fields], SUITE / name, title=name)
    print(json.dumps(summarize(SUITE, [BASELINE, PRIMARY, name]), indent=1))


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("action", choices=("freeze", "run", "report", "rescore-suite"))
    ap.add_argument("--field", choices=sorted(SEEDS))
    args = ap.parse_args()
    if args.action == "freeze":
        freeze()
    elif args.action == "run":
        if not args.field:
            ap.error("run needs --field")
        run_field(args.field)
    elif args.action == "report":
        report()
    else:
        rescore_suite()
