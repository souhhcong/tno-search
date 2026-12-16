"""Grand Combined v14 Benchmark: KLIP+PACO (#3) + 5-Season Hierarchical GPU Linker (#1) + Morph Veto (#2B)."""

from __future__ import annotations

import json
import sys
import time
from pathlib import Path

import numpy as np
sys.path.insert(0, str(next(p for p in Path(__file__).resolve().parents if p.name == "scripts")))
import codepaths  # noqa: E402

REPO_ROOT = Path(__file__).resolve().parents[2]
codepaths.add()
sys.path.insert(0, str(REPO_ROOT / "scripts" / "common" / "v9" / "code"))

from decam_multi_season.metrics import clopper_pearson, far_threshold, fit_m50
from decam_multi_season.v13_multiseason import (
    BOX_E,
    BOX_N,
    SeasonLayer,
    _shuffle_layers,
    inject_5season_fakes,
    load_5season_e1,
    search_5season_v13,
    search_single_season_2016,
)
from decam_multi_season.v14_klip_paco import whiten_klip_paco


def _whiten_layers(layers: list[SeasonLayer]) -> list[SeasonLayer]:
    out: list[SeasonLayer] = []
    for L in layers:
        pw, fw = whiten_klip_paco(L.psi, L.phi)
        out.append(
            SeasonLayer(
                name=L.name,
                mjd=L.mjd.copy(),
                psi=pw,
                phi=fw,
                origin_e=L.origin_e,
                origin_n=L.origin_n,
                pix=L.pix,
                season_ids=L.season_ids.copy(),
            )
        )
    return out


def run_combined_5season(out_dir: str | Path, n_fakes: int = 200, seed: int = 20270501, device: str = "gpu") -> dict:
    out_dir = Path(out_dir).resolve()
    out_dir.mkdir(parents=True, exist_ok=True)

    clean_raw = load_5season_e1()
    inj_raw, truth = inject_5season_fakes(clean_raw, n_fakes=n_fakes, seed=seed)

    # Apply KLIP+PACO whitening identically to clean and injected 5-season layers
    t_w0 = time.perf_counter()
    clean_kp = _whiten_layers(clean_raw)
    inj_kp = _whiten_layers(inj_raw)
    t_whiten = time.perf_counter() - t_w0
    print(f"[v14_combined] KLIP+PACO whitened 27-night clean+inj layers in {t_whiten:.1f}s", flush=True)

    box_area = ((BOX_E[1] - BOX_E[0]) / 3600.0) * ((BOX_N[1] - BOX_N[0]) / 3600.0)
    ctrl_area = 4.0 * box_area

    shuf_raw = [_shuffle_layers(clean_raw, seed + 1000 * i) for i in range(3)]
    shuf_kp = [_shuffle_layers(clean_kp, seed + 1000 * i) for i in range(3)]

    configs = [
        ("single_season_2016", clean_raw, inj_raw, shuf_raw, lambda ls, anti: search_single_season_2016(ls, anti_parallax=anti, device=device)),
        ("v13_multiseason", clean_raw, inj_raw, shuf_raw, lambda ls, anti: search_5season_v13(ls, anti_parallax=anti, device=device, apply_morph=False)),
        ("v14_klip_paco_5season", clean_kp, inj_kp, shuf_kp, lambda ls, anti: search_5season_v13(ls, anti_parallax=anti, device=device, apply_morph=False)),
        ("v14_klip_paco_5season_morph", clean_kp, inj_kp, shuf_kp, lambda ls, anti: search_5season_v13(ls, anti_parallax=anti, device=device, apply_morph=True)),
    ]

    results = {}
    for name, c_ls, i_ls, s_ls, fn in configs:
        t0 = time.perf_counter()
        inj_c = fn(i_ls, False)
        clean_c = fn(c_ls, False)
        anti_c = fn(c_ls, True)
        shuf_c = [c for sl in s_ls for c in fn(sl, False)]
        elapsed = time.perf_counter() - t0

        ctrl_scores = [c["score"] for c in anti_c] + [c["score"] for c in shuf_c]
        thr0, far0, n0 = far_threshold(ctrl_scores, ctrl_area, 0.0)
        best_scores = [
            max((c["score"] for c in inj_c if np.hypot(c["e0"] - f["e0"], c["n0"] - f["n0"]) < 2.5), default=-np.inf)
            for f in truth
        ]
        hits = np.array([1.0 if s > thr0 else 0.0 for s in best_scores])
        mags = np.array([f["mag_r"] for f in truth])
        m50 = fit_m50(mags, hits)

        by_mag = {}
        for lo, hi in [(23.5, 24.0), (24.0, 24.5), (24.5, 25.0), (25.0, 25.5), (25.5, 26.0), (26.0, 26.51)]:
            m = (mags >= lo) & (mags < hi)
            if np.any(m):
                k, n = int(hits[m].sum()), int(m.sum())
                c_lo, c_hi = clopper_pearson(k, n)
                by_mag[f"{lo:.1f}-{min(hi, 26.5):.1f}"] = dict(hits=k, total=n, recall=round(k / n, 4), ci95=[round(c_lo, 4), round(c_hi, 4)])

        results[name] = dict(
            runtime_sec=round(elapsed, 2),
            zero_ctrl_thr=round(thr0, 4),
            anti_max=round(max((c["score"] for c in anti_c), default=0.0), 4),
            shuf_max=round(max((c["score"] for c in shuf_c), default=0.0), 4),
            clean_above=sum(1 for c in clean_c if c["score"] > thr0),
            m50=None if m50 is None else round(m50, 3),
            hits=int(hits.sum()),
            total=len(truth),
            recall=round(float(hits.mean()), 4),
            by_mag=by_mag,
        )
        print(
            f"[v14_combined] {name:28s}: zero_ctrl thr={thr0:.3f} m50={results[name]['m50']} "
            f"recall={results[name]['hits']}/{len(truth)} ({100*results[name]['recall']:.1f}%) "
            f"clean={results[name]['clean_above']} in {elapsed:.1f}s",
            flush=True,
        )

    report = dict(tile="e1/t+03+01", n_fakes=len(truth), whiten_sec=round(t_whiten, 2), results=results)
    (out_dir / "report.json").write_text(json.dumps(report, indent=2))
    lines = [
        "# Grand Combined v14 5-Season Benchmark (`e1/t+03+01`, 27 nights, Apple M5 GPU)",
        "",
        "| Config | `zero_ctrl` thr | `m50` (mag) | Gain vs 1-season | Recall (`23.5–26.5`) | `25.0–25.5` | Clean peaks | Time (6 runs) |",
        "|---|---:|---:|---:|---:|---:|---:|---:|",
    ]
    base_m50 = results["single_season_2016"]["m50"]
    for name in ["single_season_2016", "v13_multiseason", "v14_klip_paco_5season", "v14_klip_paco_5season_morph"]:
        r = results[name]
        dm = r["m50"] - base_m50 if (r["m50"] and base_m50) else 0.0
        b25 = r["by_mag"]["25.0-25.5"]
        lines.append(
            f"| `{name}` | {r['zero_ctrl_thr']:.3f} | {r['m50']} | {dm:+.2f} mag | "
            f"{r['hits']}/{r['total']} ({100*r['recall']:.1f}%) | {b25['hits']}/{b25['total']} ({100*b25['recall']:.1f}%) | "
            f"{r['clean_above']} | {r['runtime_sec']:.1f} s |"
        )
    lines.append("")
    md = "\n".join(lines)
    (out_dir / "COMBINED_REPORT.md").write_text(md)
    print(md)
    return report


if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser()
    parser.add_argument("--out", type=Path, default=REPO_ROOT / "data" / "decam_multi_season" / "bench" / "v14_combined_5season")
    parser.add_argument("--n", type=int, default=200)
    parser.add_argument("--seed", type=int, default=20270501)
    parser.add_argument("--device", choices=["auto", "gpu", "cpu"], default="gpu")
    args = parser.parse_args()
    run_combined_5season(args.out, n_fakes=args.n, seed=args.seed, device=args.device)
