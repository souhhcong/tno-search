"""Benchmark old vs. new verify_leads (with 3 stamp physics checks) on fakes, controls, and real leads.

Runs on three already-retired / already-searched tiles (no fresh sky spent):
  1. DES 5-season retired tile e1_t-04+02 (clean + 2 fake rounds)
  2. Planet X2 f209-01 t+02+03 (clean + 2 fake rounds) + re-score f209-01 t-02+03 & t-01-01 real leads
  3. Planet X2 f208-01 t-02-02 (clean + 2 fake rounds + its real-sky detections)

Outputs JSON summary to data/decam_multi_season/bench/verify_physics/summary.json.
"""

from __future__ import annotations

from collections import Counter
from contextlib import nullcontext
from dataclasses import asdict
import gc
import json
import os
from pathlib import Path
import sys
import tempfile
import time

import numpy as np

HERE = Path(__file__).resolve().parent
REPO = HERE.parents[1]
SCRIPTS = REPO / "scripts"
if str(SCRIPTS) not in sys.path:
    sys.path.insert(0, str(SCRIPTS))
import codepaths  # noqa: E402

codepaths.add()

from decam_multi_season import tile5 as t5  # noqa: E402
from decam_multi_season import verify_leads as vl  # noqa: E402
from decam_multi_season.metrics import BOX_AREA_DEG2, far_threshold  # noqa: E402
import x2_three as x3  # noqa: E402
import v20_builder  # noqa: E402

OUT = REPO / "data" / "decam_multi_season" / "bench" / "verify_physics"
PHYS_KEYS = ("edge_mask_frac", "edge_mask_max", "dipole_ratio", "stamp_min_z", "psf_rchi2", "psf_sigma", "psf_bg_med")
FLAG_NAMES = ("single_season", "unsteady", "high_ring_med", "noisy_ring", "single_night_spike", "low_margin", "edge_masked", "dipole", "bad_psf")


def _summarize_group(label: str, items: list[dict]) -> dict:
    n = len(items)
    if not n:
        return {"n": 0}
    old_t = vl.triage_leads(items, use_physics=False)
    new_t = vl.triage_leads(items, use_physics=True)

    def _counts(rows):
        c = Counter(r["tier"] for r in rows)
        return {
            "priority": c.get("priority", 0),
            "secondary": c.get("secondary", 0),
            "likely_noise": c.get("likely_noise", 0),
            "kept_ps": c.get("priority", 0) + c.get("secondary", 0),
            "flags": {f: sum(f in r["flags"] for r in rows) for f in FLAG_NAMES},
        }

    quantiles = {}
    for k in PHYS_KEYS:
        vals = np.array([float(r[k]) for r in items if k in r], dtype=float)
        if len(vals):
            quantiles[k] = {
                "p50": round(float(np.percentile(vals, 50)), 4),
                "p90": round(float(np.percentile(vals, 90)), 4),
                "p95": round(float(np.percentile(vals, 95)), 4),
            }
    return {"label": label, "n": n, "old": _counts(old_t), "new": _counts(new_t), "quantiles": quantiles}


def _eval_tile(name: str, row: dict, seeds: tuple[int, ...], ctx_factory, on, tmp_dir: Path, *, max_ctrl: int = 40, check_real: bool = False) -> dict:
    fakes_all, fakes_faint, ctrl_all, real_all = [], [], [], []
    with ctx_factory() as ns, on(), v20_builder.Builder(keep=True) as builder:
        ns.use(row, folder=str(tmp_dir / name))
        how = dict(z_thr=ns.CFG.static_z_thr, dilate_px=ns.CFG.static_dilate_px, var_slack=ns.CFG.static_var_slack)
        cfg = ns.V17Config(**(asdict(ns.CFG) | {"static_mask": False}))

        paths = ns.build_maps(row, fixture_seed=0, builder=builder)
        clean_ls = ns.load_fast(paths)
        masked_ls, _ = ns.mask_static_residuals(ns.load_fast(paths), **how, in_place=True)
        perms = t5.layer_perms(masked_ls)
        mjd_all = np.concatenate([L.mjd for L in masked_ls])
        covered = float(ns._covered_fraction(row, masked_ls[0]))

        ctrl_scores = []
        ctrl_cands = []
        with ns.ControlBatch(masked_ls) as batch:
            real_cands = ns._run_v17(masked_ls, cfg, batch=batch)
            for tag, order in [("anti", None), *((f"s{i}", p) for i, p in enumerate(perms))]:
                hits = ns._run_v17(masked_ls, cfg, batch=batch, anti=(tag == "anti"), order=order)
                ctrl_scores.extend(float(c["score"]) for c in hits)
                if hits:
                    ctrl_cands.append((tag, order, hits))

        thr, _, _ = far_threshold(ctrl_scores, (len(perms) + 1) * covered * BOX_AREA_DEG2, 5.0)
        thr = float(thr)

        if check_real:
            merged_real = ns.merge([c for c in real_cands if c["score"] > thr], mjd_all)
            for c in merged_real:
                det = ns.look(c, clean_ls)
                det.update(tile=name, cutoff=thr, margin=round(float(det["score"]) - thr, 4))
                real_all.append(det)

        # Collect control peaks above thr - 0.5 (bogus / noise sample)
        ctrl_pick = []
        for tag, order, hits in ctrl_cands:
            for c in sorted(hits, key=lambda x: -float(x["score"])):
                if float(c["score"]) > thr - 0.5:
                    ctrl_pick.append((tag, order, c))
        ctrl_pick.sort(key=lambda x: -float(x[2]["score"]))
        for tag, order, c in ctrl_pick[:max_ctrl]:
            # Look up peak on the matching clean layers (or masked_ls with same night order)
            if order is None:
                layers_use = clean_ls
            else:
                from decam_multi_season.v13_multiseason import SeasonLayer
                layers_use = [
                    SeasonLayer(L.name, L.mjd, L.psi[o], L.phi[o], L.origin_e, L.origin_n, L.pix, L.season_ids)
                    for L, o in zip(clean_ls, order)
                ]
            det = ns.look(c, layers_use)
            det.update(tile=name, cutoff=thr, margin=round(float(det["score"]) - thr, 4), ctrl_tag=tag)
            ctrl_all.append(det)

        del clean_ls, masked_ls
        ns.v17_maps.unlink_maps(paths)
        gc.collect()

        # Injected fake rounds
        for seed in seeds:
            paths = ns.build_maps(row, fixture_seed=seed, builder=builder)
            truth = json.loads((t5.ROOT / f"round_{seed}" / "2016" / "truth.json").read_text())["fakes"]
            clean_ls = ns.load_fast(paths)
            masked_ls, _ = ns.mask_static_residuals(ns.load_fast(paths), **how, in_place=True)
            with ns.ControlBatch(masked_ls) as batch:
                found = [c for c in ns._run_v17(masked_ls, cfg, batch=batch) if float(c["score"]) > thr]
            merged = ns.merge(found, np.concatenate([L.mjd for L in masked_ls]))
            for f in truth:
                near = [c for c in merged if np.hypot(c["e0"] - f["e0"], c["n0"] - f["n0"]) < 2.0]
                if not near:
                    continue
                best = max(near, key=lambda c: float(c["score"]))
                det = ns.look(best, clean_ls)
                det.update(tile=name, cutoff=thr, margin=round(float(det["score"]) - thr, 4), seed=seed)
                fakes_all.append(det)
                if float(det["score"]) <= thr + 2.5:
                    fakes_faint.append(det)
            del clean_ls, masked_ls
            ns.v17_maps.unlink_maps(paths)
            gc.collect()

    print(f"[{name}] thr={thr:.3f} fakes={len(fakes_all)} (faint={len(fakes_faint)}) ctrl={len(ctrl_all)} real={len(real_all)}", flush=True)
    return {
        "tile": name,
        "cutoff": round(thr, 3),
        "fakes_all": fakes_all,
        "fakes_faint": fakes_faint,
        "controls": ctrl_all,
        "real": real_all,
    }


def _rescore_saved_lead(field: str, tile: str, tmp_dir: Path) -> list[dict]:
    """Re-run look() (with new stamp_physics) on saved real-sky detections from search/<field>_<tile>/result.json."""
    res_p = x3.OUT / field / "search" / f"{field}_{tile}" / "result.json"
    saved = json.loads(res_p.read_text())
    rows = json.loads((x3.OUT / field / "tiles.json").read_text())
    row = next(r for r in rows if r["tile"] == tile)
    out = []
    with x3.ported(field) as ns, v20_builder.Builder(keep=True) as builder:
        ns.use(row, folder=str(tmp_dir / f"rescore_{field}_{tile}"))
        paths = ns.build_maps(row, fixture_seed=0, builder=builder)
        clean_ls = ns.load_fast(paths)
        thr = float(saved["cutoff"])
        for c in saved["found"]:
            det = ns.look(c, clean_ls)
            det.update(tile=f"{field}_{tile}", cutoff=thr, margin=round(float(det["score"]) - thr, 4))
            out.append(det)
        del clean_ls
        ns.v17_maps.unlink_maps(paths)
    return out


def main() -> None:
    if os.environ.get("V10_DEVICE") != "metal":
        raise SystemExit("V10_DEVICE=metal required")
    OUT.mkdir(parents=True, exist_ok=True)
    t0 = time.perf_counter()

    fakes_all, fakes_faint, ctrls = [], [], []
    f208_real = []

    on = x3.three()
    with tempfile.TemporaryDirectory() as tmp:
        tmp_p = Path(tmp)

        # 1. DES 5-season retired tile e1_t-04+02 (only if already local in cache)
        import multiseason_search_v17 as v17
        des_rows = {f"{r['field']}_{r['tile']}": r for r in json.loads((v17.HOME / "tiles.json").read_text())}
        class _DesCtx:
            def __enter__(self): return v17
            def __exit__(self, *a): return False
        try:
            r1 = _eval_tile("e1_t-04+02", des_rows["e1_t-04+02"], (20310101, 20310102), _DesCtx, on, tmp_p)
            fakes_all += r1["fakes_all"]; fakes_faint += r1["fakes_faint"]; ctrls += r1["controls"]
        except FileNotFoundError:
            print("[e1_t-04+02] skipped (not currently local in cache)", flush=True)

        # 2. Planet X2 f209-01 t+02+03 and t-02+03
        f209_rows = {r["tile"]: r for r in json.loads((x3.OUT / "f209-01" / "tiles.json").read_text())}
        for tname, sds in (("t+02+03", (20310201, 20310202)), ("t-02+03", (20310203, 20310204))):
            r2 = _eval_tile(f"f209-01_{tname}", f209_rows[tname], sds, lambda: x3.ported("f209-01"), on, tmp_p)
            fakes_all += r2["fakes_all"]; fakes_faint += r2["fakes_faint"]; ctrls += r2["controls"]

        # 3. Planet X2 f208-01 t-02-02 (including its real-sky detections) and t-01+00
        f208_rows = {r["tile"]: r for r in json.loads((x3.OUT / "f208-01" / "tiles.json").read_text())}
        r3 = _eval_tile("f208-01_t-02-02", f208_rows["t-02-02"], (20310301, 20310302), lambda: x3.ported("f208-01"), on, tmp_p, check_real=True)
        fakes_all += r3["fakes_all"]; fakes_faint += r3["fakes_faint"]; ctrls += r3["controls"]
        f208_real = r3["real"]
        r4 = _eval_tile("f208-01_t-01+00", f208_rows["t-01+00"], (20310303, 20310304), lambda: x3.ported("f208-01"), on, tmp_p, check_real=True)
        fakes_all += r4["fakes_all"]; fakes_faint += r4["fakes_faint"]; ctrls += r4["controls"]
        f208_real += r4["real"]

        # Re-score the two eye-inspected f209-01 leads
        f209_clean = _rescore_saved_lead("f209-01", "t-02+03", tmp_p)
        f209_edge = _rescore_saved_lead("f209-01", "t-01-01", tmp_p)

    summary = {
        "elapsed_s": round(time.perf_counter() - t0, 1),
        "groups": {
            "fakes_all": _summarize_group("Injected fakes (all above cutoff)", fakes_all),
            "fakes_faint": _summarize_group("Injected fakes (faint: cutoff..cutoff+2.5)", fakes_faint),
            "controls": _summarize_group("Control peaks (shuffled + anti, > cutoff-0.5)", ctrls),
            "f208_real": _summarize_group("f208-01 t-02-02 real detections", f208_real),
        },
        "f209_spot_checks": {
            "clean_lead_t-02+03": {
                "old": vl.triage_leads(f209_clean, use_physics=False),
                "new": vl.triage_leads(f209_clean, use_physics=True),
            },
            "edge_artifact_t-01-01": {
                "old": vl.triage_leads(f209_edge, use_physics=False),
                "new": vl.triage_leads(f209_edge, use_physics=True),
            },
        },
    }
    (OUT / "items.json").write_text(
        json.dumps(
            {
                "fakes_all": fakes_all,
                "fakes_faint": fakes_faint,
                "controls": ctrls,
                "f208_real": f208_real,
                "f209_clean": f209_clean,
                "f209_edge": f209_edge,
            }
        )
        + "\n"
    )
    (OUT / "summary.json").write_text(json.dumps(summary, indent=2) + "\n")

    print("\n=== SUMMARY ===")
    for k, g in summary["groups"].items():
        if g["n"] == 0:
            continue
        o, nw = g["old"], g["new"]
        print(
            f"{k:12s} n={g['n']:3d} | "
            f"OLD priority={o['priority']:3d} ({100*o['priority']/g['n']:5.1f}%) kept={o['kept_ps']:3d} ({100*o['kept_ps']/g['n']:5.1f}%) noise={o['likely_noise']:3d} | "
            f"NEW priority={nw['priority']:3d} ({100*nw['priority']/g['n']:5.1f}%) kept={nw['kept_ps']:3d} ({100*nw['kept_ps']/g['n']:5.1f}%) noise={nw['likely_noise']:3d}"
        )
        print(f"   flags: { {fk: fv for fk, fv in nw['flags'].items() if fv} }")
        for pk, qv in g["quantiles"].items():
            print(f"   {pk:16s} p50={qv['p50']:.4f} p90={qv['p90']:.4f} p95={qv['p95']:.4f}")

    print("\n=== f209-01 SPOT CHECKS ===")
    for name, d in summary["f209_spot_checks"].items():
        o = d["old"][0]
        nw = d["new"][0]
        print(f"{name}: OLD={o['tier']} ({o['flags']}) -> NEW={nw['tier']} ({nw['flags']})")
    print("Saved", OUT / "summary.json")


if __name__ == "__main__":
    main()
