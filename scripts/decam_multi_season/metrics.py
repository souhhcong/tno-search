"""Matched-FAR evaluation, completeness curves, and ablation diff for Tier 1 + Tier 2 benchmarks."""

from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
from astropy.wcs import WCS
from scipy.optimize import minimize
from scipy.stats import beta, binomtest
sys.path.insert(0, str(next(p for p in Path(__file__).resolve().parents if p.name == "scripts")))
import codepaths; codepaths.add()  # noqa: E401,E402

REPO_ROOT = Path(__file__).resolve().parents[2]
BOX_AREA_DEG2 = (10.0 / 60.0) ** 2  # 10' x 10' box = 0.027778 deg^2


def clopper_pearson(k: int, n: int, alpha: float = 0.05) -> tuple[float, float]:
    """Exact two-sided (1 - alpha) Clopper-Pearson confidence interval."""
    if n <= 0:
        return 0.0, 1.0
    lo = 0.0 if k == 0 else float(beta.ppf(alpha / 2.0, k, n - k + 1))
    hi = 1.0 if k == n else float(beta.ppf(1.0 - alpha / 2.0, k + 1, n - k))
    return lo, hi


def fit_m50(mags: np.ndarray, hits: np.ndarray) -> float | None:
    """Fit monotone logistic completeness p(m) = 1 / (1 + exp(k * (m - m50))) with k > 0."""
    mags = np.asarray(mags, dtype=float)
    hits = np.asarray(hits, dtype=float)
    if len(mags) < 5 or hits.sum() == 0 or hits.sum() == len(hits):
        return None

    def nll(params: np.ndarray) -> float:
        m50, log_k = params
        k = np.exp(np.clip(log_k, -4.0, 4.0))
        z = np.clip(k * (mags - m50), -40.0, 40.0)
        # log(1/(1+e^z)) = -log(1+e^z); log(1 - p) = z - log(1+e^z)
        log1p = np.logaddexp(0.0, z)
        ll = -hits * log1p + (1.0 - hits) * (z - log1p)
        # Gentle prior on log_k to prevent degenerate step fits
        return -float(ll.sum()) + 0.05 * (log_k - np.log(4.0)) ** 2

    m_init = float(np.median(mags))
    res = minimize(nll, np.array([m_init, np.log(4.0)]), method="Nelder-Mead")
    m50 = float(res.x[0])
    if not np.isfinite(m50) or m50 < mags.min() - 2.0 or m50 > mags.max() + 2.0:
        return None
    return m50


def far_threshold(
    ctrl_scores: list[float],
    ctrl_area_deg2: float,
    target_far: float,
    *,
    floor: float = 5.0,
) -> tuple[float, float, int]:
    """Return (threshold, achieved_far_per_deg2, n_ctrl_above) for target FAR (FP/deg^2)."""
    floor_f = float(floor)
    scores = sorted((float(s) for s in ctrl_scores if np.isfinite(s)), reverse=True)
    if ctrl_area_deg2 <= 0:
        return float("inf"), 0.0, 0
    if not scores:
        return floor_f, 0.0, 0
    max_allowed = int(np.floor(target_far * ctrl_area_deg2 + 1e-12))
    if max_allowed <= 0:
        thr = scores[0] + 1e-6
        return thr, 0.0, 0
    if max_allowed >= len(scores):
        thr = max(floor_f, scores[-1] - 1e-6)
        n_above = sum(1 for s in scores if s > thr)
        return thr, n_above / ctrl_area_deg2, n_above
    thr = scores[max_allowed] + 1e-6
    n_above = sum(1 for s in scores if s > thr)
    return thr, n_above / ctrl_area_deg2, n_above


def _make_wcs(field_ra: float, field_dec: float, nx: int, ny: int, pix: float) -> WCS:
    w = WCS(naxis=2)
    w.wcs.ctype = ["RA---TAN", "DEC--TAN"]
    w.wcs.crval = [field_ra, field_dec]
    w.wcs.crpix = [nx / 2.0 + 0.5, ny / 2.0 + 0.5]
    w.wcs.cdelt = [-pix / 3600.0, pix / 3600.0]
    return w


def _en_from_radec(w: WCS, nx: int, ny: int, pix: float, ra: np.ndarray, dec: np.ndarray) -> np.ndarray:
    x, y = w.all_world2pix(ra, dec, 0)
    e = (nx / 2.0 - 0.5 - np.asarray(x)) * pix
    n = (np.asarray(y) - (ny / 2.0 - 0.5)) * pix
    return np.column_stack([e, n])


def _bin_summary(records: list[dict], key: str) -> dict:
    n = len(records)
    k = sum(1 for r in records if r[key])
    lo, hi = clopper_pearson(k, n)
    return dict(hits=k, total=n, recall=round(k / n, 4) if n else 0.0, ci95=[round(lo, 4), round(hi, 4)])


def evaluate_run(bench_dir: str | Path, run_name: str) -> dict:
    """Evaluate a completed benchmark run across all matched-FAR operating points."""
    bench_dir = Path(bench_dir).resolve()
    manifest = json.loads((bench_dir / "manifest.json").read_text())
    truth = json.loads(Path(manifest["truth"]).read_text())
    run_dir = bench_dir / "runs" / run_name
    run_meta = json.loads((run_dir / "run_meta.json").read_text())

    inj_data = json.loads(Path(run_meta["injected_candidates"]).read_text())
    clean_data = json.loads(Path(run_meta["clean_candidates"]).read_text())
    anti_data = json.loads(Path(run_meta["anti_parallax_candidates"]).read_text())
    shuf_datas = [json.loads(Path(p).read_text()) for p in run_meta["shuffle_candidates"]]

    metric = inj_data.get("metric", "score")
    with np.load(manifest["clean_maps"]) as z:
        mjd = z["mjd"]
        ref = float(z["ref"])
        pix = float(z["pix"])
        nx, ny = int(z["nx"]), int(z["ny"])

    field_ra, field_dec = float(manifest["config"][0]), float(manifest["config"][1])
    w = _make_wcs(field_ra, field_dec, nx, ny, pix)

    # Covered sky area per box
    covered = float(clean_data["boxes"][0]["covered"]) if clean_data.get("boxes") else 1.0
    box_area = covered * BOX_AREA_DEG2

    # Pool positive-sign control scores
    anti_scores = [float(c[metric]) for c in anti_data.get("candidates", [])]
    shuf_scores = [float(c[metric]) for sd in shuf_datas for c in sd.get("candidates", [])]
    ctrl_scores = anti_scores + shuf_scores
    n_ctrl_runs = 1 + len(shuf_datas)
    ctrl_area = n_ctrl_runs * box_area

    legacy_neg_thr = float(clean_data.get("threshold", 7.1))
    legacy_neg_max = float(clean_data.get("null_max", 0.0))

    zero_thr, zero_far, zero_n = far_threshold(ctrl_scores, ctrl_area, 0.0)
    f10_thr, f10_far, f10_n = far_threshold(ctrl_scores, ctrl_area, 10.0)
    f30_thr, f30_far, f30_n = far_threshold(ctrl_scores, ctrl_area, 30.0)

    operating_points = dict(
        zero_ctrl=dict(threshold=round(zero_thr, 4), far_per_deg2=round(zero_far, 2), ctrl_fp=zero_n),
        far_10=dict(threshold=round(f10_thr, 4), far_per_deg2=round(f10_far, 2), ctrl_fp=f10_n),
        far_30=dict(threshold=round(f30_thr, 4), far_per_deg2=round(f30_far, 2), ctrl_fp=f30_n),
        legacy_neg=dict(
            threshold=round(legacy_neg_thr, 4),
            far_per_deg2=round(sum(1 for s in ctrl_scores if s > legacy_neg_thr) / max(ctrl_area, 1e-12), 2),
            ctrl_fp=sum(1 for s in ctrl_scores if s > legacy_neg_thr),
        ),
    )

    # Eligibility from dq_audit.json (count distinct nights on silicon vs unmasked)
    dq_audit_path = Path(manifest["dq_audit"])
    dq_rows = json.loads(dq_audit_path.read_text()) if dq_audit_path.is_file() else []
    nights_on_ccd: dict[int, set[int]] = {}
    nights_unmasked: dict[int, set[int]] = {}
    for row in dq_rows:
        fid = int(row["fake_id"])
        night = int(np.floor(float(row["mjd"]) - 0.625))
        nights_on_ccd.setdefault(fid, set()).add(night)
        if int(row["dq"]) == 0:
            nights_unmasked.setdefault(fid, set()).add(night)

    # Build candidate tracks for RMS matching using s2_common.offsets
    sys.path.insert(0, str(bench_dir / "code"))
    import s2_common

    inj_cands = inj_data.get("candidates", [])
    cand_en = (
        _en_from_radec(
            w, nx, ny, pix,
            np.array([c["ra"] for c in inj_cands]),
            np.array([c["dec"] for c in inj_cands]),
        )
        if inj_cands
        else np.zeros((0, 2))
    )

    # True nightly positions for each fake: average exposure (ra, dec) per night bin
    plan = json.loads((Path(manifest["config"][4]) / "plan.json").read_text())
    exp_mjd = {entry[0]: float(entry[1]["mjd_obs"]) for entry in plan}
    night_bins = [int(np.floor(float(t) - 0.625)) for t in mjd]

    fake_eval: list[dict] = []
    for f in truth["fakes"]:
        fid = int(f["id"])
        # Build true (e, n) at each nightly timestamp
        per_night_pts: dict[int, list[tuple[float, float]]] = {}
        for k, (ra_e, dec_e, _m) in f["exposures"].items():
            nb = int(np.floor(exp_mjd[k] - 0.625))
            per_night_pts.setdefault(nb, []).append((ra_e, dec_e))
        truth_ra = []
        truth_dec = []
        valid_night_idx = []
        for ni, nb in enumerate(night_bins):
            pts = per_night_pts.get(nb)
            if pts:
                truth_ra.append(float(np.mean([p[0] for p in pts])))
                truth_dec.append(float(np.mean([p[1] for p in pts])))
                valid_night_idx.append(ni)
        truth_en = (
            _en_from_radec(w, nx, ny, pix, np.array(truth_ra), np.array(truth_dec))
            if valid_night_idx
            else np.zeros((0, 2))
        )

        best_score = -np.inf
        best_track_score = -np.inf
        best_rms = None
        for c, (ce, cn) in zip(inj_cands, cand_en):
            if np.hypot(ce - f["e0"], cn - f["n0"]) >= 2.0:
                continue
            sc = float(c[metric])
            if sc > best_score:
                best_score = sc
            if valid_night_idx:
                o = s2_common.offsets(mjd[valid_night_idx], ref, 1.0 / c["dist_au"], (c["v_e"], c["v_n"]), field_ra, field_dec)
                tr = np.column_stack([ce + o[:, 0], cn + o[:, 1]])
                rms = float(np.sqrt(np.mean(np.sum((tr - truth_en) ** 2, axis=1))))
                if rms < 2.0 and sc > best_track_score:
                    best_track_score = sc
                    best_rms = rms

        rec = dict(
            id=fid,
            mag_r=float(f["mag_r"]),
            dist_au=float(f["dist_au"]),
            color_ri=float(f["color_ri"]),
            rot_amp=float(f["rot_amp"]),
            nights_on_ccd=len(nights_on_ccd.get(fid, set())),
            nights_unmasked=len(nights_unmasked.get(fid, set())),
            best_score=None if not np.isfinite(best_score) else round(best_score, 4),
            best_track_score=None if not np.isfinite(best_track_score) else round(best_track_score, 4),
            best_rms=None if best_rms is None else round(best_rms, 4),
        )
        for op_name, op in operating_points.items():
            thr = op["threshold"]
            rec[f"hit_{op_name}"] = bool(np.isfinite(best_score) and best_score > thr)
            rec[f"track_{op_name}"] = bool(np.isfinite(best_track_score) and best_track_score > thr)
        fake_eval.append(rec)

    clean_scores = [float(c[metric]) for c in clean_data.get("candidates", [])]

    def summarize_op(op_name: str) -> dict:
        hk = f"hit_{op_name}"
        tk = f"track_{op_name}"
        thr = operating_points[op_name]["threshold"]
        elig = [r for r in fake_eval if r["nights_on_ccd"] >= 5]

        mag_bins = {}
        for lo, hi in [(22.5, 23.0), (23.0, 23.5), (23.5, 24.0), (24.0, 24.5), (24.5, 25.0), (25.0, 25.5), (25.5, 26.01)]:
            sub = [r for r in fake_eval if lo <= r["mag_r"] < hi]
            if sub:
                mag_bins[f"{lo:.1f}-{min(hi, 26.0):.1f}"] = _bin_summary(sub, hk)

        dist_bins = {}
        for lo, hi in [(180, 250), (250, 400), (400, 800), (800, 2001)]:
            sub = [r for r in fake_eval if lo <= r["dist_au"] < hi]
            if sub:
                dist_bins[f"{lo}-{min(hi, 2000)}"] = _bin_summary(sub, hk)

        color_bins = {
            "neutral (r-i<0.4)": _bin_summary([r for r in fake_eval if r["color_ri"] < 0.4], hk),
            "red (r-i>=0.4)": _bin_summary([r for r in fake_eval if r["color_ri"] >= 0.4], hk),
        }
        rot_bins = {
            "steady (amp<0.2)": _bin_summary([r for r in fake_eval if r["rot_amp"] < 0.2], hk),
            "variable (amp>=0.2)": _bin_summary([r for r in fake_eval if r["rot_amp"] >= 0.2], hk),
        }
        m50 = fit_m50(
            np.array([r["mag_r"] for r in fake_eval]),
            np.array([1.0 if r[hk] else 0.0 for r in fake_eval]),
        )
        return dict(
            threshold=thr,
            far_per_deg2=operating_points[op_name]["far_per_deg2"],
            ctrl_fp=operating_points[op_name]["ctrl_fp"],
            clean_above=sum(1 for s in clean_scores if s > thr),
            m50=None if m50 is None else round(m50, 3),
            overall=_bin_summary(fake_eval, hk),
            track=_bin_summary(fake_eval, tk),
            eligible=_bin_summary(elig, hk),
            by_mag=mag_bins,
            by_dist=dist_bins,
            by_color=color_bins,
            by_rotation=rot_bins,
        )

    report = dict(
        field=manifest["field"],
        detector=run_meta["detector"],
        run_name=run_name,
        n_fakes=len(fake_eval),
        box_area_deg2=round(box_area, 5),
        ctrl_area_deg2=round(ctrl_area, 5),
        controls=dict(
            legacy_neg_max=round(legacy_neg_max, 4),
            legacy_neg_threshold=round(legacy_neg_thr, 4),
            anti_parallax_max=round(max(anti_scores), 4) if anti_scores else None,
            anti_parallax_count=len(anti_scores),
            shuffle_max=round(max(shuf_scores), 4) if shuf_scores else None,
            shuffle_count=len(shuf_scores),
            pooled_ctrl_max=round(max(ctrl_scores), 4) if ctrl_scores else None,
        ),
        timings=run_meta["timings"],
        operating_points={name: summarize_op(name) for name in operating_points},
        fakes=fake_eval,
    )

    (run_dir / "report.json").write_text(json.dumps(report, indent=2))
    (run_dir / "REPORT.md").write_text(format_report_md(report))
    return report


def format_report_md(report: dict) -> str:
    """Format a concise Markdown summary of a benchmark run."""
    c = report["controls"]
    lines = [
        f"# Benchmark Report: {report['run_name']} ({report['field']}, {report['detector']})",
        "",
        f"- **Fakes:** {report['n_fakes']} (empirical real-star PSF, Keplerian orbits, color + rotation)",
        f"- **Sky area:** {report['box_area_deg2']:.4f} deg²/run · **Positive-control area:** {report['ctrl_area_deg2']:.4f} deg²",
        f"- **Null comparison:** legacy `-psi` max = `{c['legacy_neg_max']}` (cut `{c['legacy_neg_threshold']}`) · "
        f"anti-parallax max = `{c['anti_parallax_max']}` · time-shuffle max = `{c['shuffle_max']}` · "
        f"pooled positive-ctrl max = `{c['pooled_ctrl_max']}`",
        f"- **Total search runtime:** {report['timings']['total']:.2f} s",
        "",
        "## Operating Points (Matched FAR)",
        "",
        "| Operating point | Threshold | Ctrl FAR (FP/deg²) | Clean peaks | m50 | Overall recall | Track recall |",
        "|---|---:|---:|---:|---:|---:|---:|",
    ]
    for name, op in report["operating_points"].items():
        ov, tr = op["overall"], op["track"]
        m50_s = f"{op['m50']:.2f}" if op["m50"] is not None else "—"
        lines.append(
            f"| `{name}` | {op['threshold']:.3f} | {op['far_per_deg2']:.1f} | {op['clean_above']} | "
            f"{m50_s} | {ov['hits']}/{ov['total']} ({100*ov['recall']:.1f}%) | "
            f"{tr['hits']}/{tr['total']} ({100*tr['recall']:.1f}%) |"
        )

    zc = report["operating_points"]["zero_ctrl"]
    lines.extend(["", "## Breakdown at `zero_ctrl` (0 FP on positive controls)", "", "### By Magnitude", ""])
    lines.append("| mag_r | Recall | 95% CI |")
    lines.append("|---|---:|---:|")
    for k, v in zc["by_mag"].items():
        lines.append(f"| {k} | {v['hits']}/{v['total']} ({100*v['recall']:.1f}%) | {100*v['ci95'][0]:.1f}–{100*v['ci95'][1]:.1f}% |")

    lines.extend(["", "### By Distance (AU), Color, and Rotation", ""])
    lines.append("| Slice | Recall |")
    lines.append("|---|---:|")
    for group in (zc["by_dist"], zc["by_color"], zc["by_rotation"]):
        for k, v in group.items():
            lines.append(f"| {k} | {v['hits']}/{v['total']} ({100*v['recall']:.1f}%) |")
    lines.append("")
    return "\n".join(lines)


def compare_reports(path_a: str | Path, path_b: str | Path, op_name: str = "zero_ctrl") -> str:
    """Return a Markdown ablation diff table comparing two benchmark report.json files."""
    a = json.loads(Path(path_a).read_text())
    b = json.loads(Path(path_b).read_text())
    oa, ob = a["operating_points"][op_name], b["operating_points"][op_name]

    def fmt_delta(va: float | None, vb: float | None, pct: bool = False) -> str:
        if va is None or vb is None:
            return "—"
        d = vb - va
        return f"{100*d:+.1f} pp" if pct else f"{d:+.3f}"

    lines = [
        f"# Ablation Comparison (`{op_name}`): `{a['run_name']}` vs `{b['run_name']}`",
        "",
        "| Metric | Baseline | Trial | Delta |",
        "|---|---:|---:|---:|",
        f"| m50 (mag_r) | {oa['m50']} | {ob['m50']} | {fmt_delta(oa['m50'], ob['m50'])} |",
        f"| Overall recall | {100*oa['overall']['recall']:.1f}% | {100*ob['overall']['recall']:.1f}% | {fmt_delta(oa['overall']['recall'], ob['overall']['recall'], True)} |",
        f"| Track recall | {100*oa['track']['recall']:.1f}% | {100*ob['track']['recall']:.1f}% | {fmt_delta(oa['track']['recall'], ob['track']['recall'], True)} |",
        f"| 800-2000 AU recall | {100*oa['by_dist'].get('800-2000', {}).get('recall', 0):.1f}% | {100*ob['by_dist'].get('800-2000', {}).get('recall', 0):.1f}% | {fmt_delta(oa['by_dist'].get('800-2000', {}).get('recall', 0), ob['by_dist'].get('800-2000', {}).get('recall', 0), True)} |",
        f"| Red (r-i>=0.4) recall | {100*oa['by_color']['red (r-i>=0.4)']['recall']:.1f}% | {100*ob['by_color']['red (r-i>=0.4)']['recall']:.1f}% | {fmt_delta(oa['by_color']['red (r-i>=0.4)']['recall'], ob['by_color']['red (r-i>=0.4)']['recall'], True)} |",
        f"| Variable (amp>=0.2) recall | {100*oa['by_rotation']['variable (amp>=0.2)']['recall']:.1f}% | {100*ob['by_rotation']['variable (amp>=0.2)']['recall']:.1f}% | {fmt_delta(oa['by_rotation']['variable (amp>=0.2)']['recall'], ob['by_rotation']['variable (amp>=0.2)']['recall'], True)} |",
        f"| Positive-ctrl max | {a['controls']['pooled_ctrl_max']} | {b['controls']['pooled_ctrl_max']} | {fmt_delta(a['controls']['pooled_ctrl_max'], b['controls']['pooled_ctrl_max'])} |",
        f"| Clean-sky peaks | {oa['clean_above']} | {ob['clean_above']} | {ob['clean_above'] - oa['clean_above']:+d} |",
        f"| Runtime (s) | {a['timings']['total']:.2f} | {b['timings']['total']:.2f} | {b['timings']['total'] - a['timings']['total']:+.2f} |",
        "",
    ]
    return "\n".join(lines)


def _summarize_pooled_op(
    fakes: list[dict],
    thr: float | None,
    far_per_deg2: float,
    ctrl_fp: int,
    clean_above: int,
    use_per_field_legacy: bool = False,
) -> dict:
    """Summarize pooled fake recovery at a given pooled threshold (or per-field legacy_neg)."""
    rows = []
    for f in fakes:
        if use_per_field_legacy:
            hit = bool(f.get("hit_legacy_neg", False))
            trk = bool(f.get("track_legacy_neg", False))
        else:
            bs = f.get("best_score")
            bts = f.get("best_track_score")
            hit = bool(bs is not None and bs > thr)
            trk = bool(bts is not None and bts > thr)
        rows.append((f, hit, trk))

    def bsumm(subset: list[tuple[dict, bool, bool]], idx: int = 1) -> dict:
        n = len(subset)
        k = sum(1 for r in subset if r[idx])
        lo, hi = clopper_pearson(k, n)
        return dict(hits=k, total=n, recall=round(k / n, 4) if n else 0.0, ci95=[round(lo, 4), round(hi, 4)])

    elig = [r for r in rows if r[0]["nights_on_ccd"] >= 5]
    mag_bins = {}
    for lo, hi in [(22.5, 23.0), (23.0, 23.5), (23.5, 24.0), (24.0, 24.5), (24.5, 25.0), (25.0, 25.5), (25.5, 26.01)]:
        sub = [r for r in rows if lo <= r[0]["mag_r"] < hi]
        if sub:
            mag_bins[f"{lo:.1f}-{min(hi, 26.0):.1f}"] = bsumm(sub)

    dist_bins = {}
    dist_m50 = {}
    for lo, hi in [(180, 250), (250, 400), (400, 800), (800, 2001)]:
        label = f"{lo}-{min(hi, 2000)}"
        sub = [r for r in rows if lo <= r[0]["dist_au"] < hi]
        if sub:
            dist_bins[label] = bsumm(sub)
            dm = fit_m50(np.array([r[0]["mag_r"] for r in sub]), np.array([1.0 if r[1] else 0.0 for r in sub]))
            dist_m50[label] = None if dm is None else round(dm, 3)

    color_bins = {
        "neutral (r-i<0.4)": bsumm([r for r in rows if r[0]["color_ri"] < 0.4]),
        "red (r-i>=0.4)": bsumm([r for r in rows if r[0]["color_ri"] >= 0.4]),
    }
    rot_bins = {
        "steady (amp<0.2)": bsumm([r for r in rows if r[0]["rot_amp"] < 0.2]),
        "variable (amp>=0.2)": bsumm([r for r in rows if r[0]["rot_amp"] >= 0.2]),
    }
    m50 = fit_m50(np.array([r[0]["mag_r"] for r in rows]), np.array([1.0 if r[1] else 0.0 for r in rows]))
    return dict(
        threshold=None if thr is None else round(thr, 4),
        far_per_deg2=round(far_per_deg2, 2),
        ctrl_fp=int(ctrl_fp),
        clean_above=int(clean_above),
        m50=None if m50 is None else round(m50, 3),
        m50_by_dist=dist_m50,
        overall=bsumm(rows, 1),
        track=bsumm(rows, 2),
        eligible=bsumm(elig, 1),
        by_mag=mag_bins,
        by_dist=dist_bins,
        by_color=color_bins,
        by_rotation=rot_bins,
    )


def pool_reports(report_paths: list[str | Path], out_dir: str | Path, title: str = "v10_baseline") -> dict:
    """Pool multiple per-field benchmark report.json files into a unified matched-FAR report."""
    out_dir = Path(out_dir).resolve()
    out_dir.mkdir(parents=True, exist_ok=True)

    all_fakes: list[dict] = []
    anti_scores: list[float] = []
    shuf_scores: list[float] = []
    clean_scores: list[float] = []
    per_field: list[dict] = []
    total_box_area = 0.0
    total_ctrl_area = 0.0
    total_runtime = 0.0
    legacy_ctrl_fp = 0
    legacy_clean_above = 0

    for rp in report_paths:
        rp = Path(rp).resolve()
        rep = json.loads(rp.read_text())
        run_dir = rp.parent
        run_meta = json.loads((run_dir / "run_meta.json").read_text())
        bench_dir = Path(run_meta["bench_dir"])
        psf_path = bench_dir / "psf_summary.json"
        psf_fb = json.loads(psf_path.read_text()).get("fallbacks", 0) if psf_path.is_file() else None

        clean_d = json.loads(Path(run_meta["clean_candidates"]).read_text())
        anti_d = json.loads(Path(run_meta["anti_parallax_candidates"]).read_text())
        shuf_ds = [json.loads(Path(p).read_text()) for p in run_meta["shuffle_candidates"]]
        metric = clean_d.get("metric", "score")

        f_anti = [float(c[metric]) for c in anti_d.get("candidates", [])]
        f_shuf = [float(c[metric]) for sd in shuf_ds for c in sd.get("candidates", [])]
        f_clean = [float(c[metric]) for c in clean_d.get("candidates", [])]

        anti_scores.extend(f_anti)
        shuf_scores.extend(f_shuf)
        clean_scores.extend(f_clean)

        total_box_area += float(rep["box_area_deg2"])
        total_ctrl_area += float(rep["ctrl_area_deg2"])
        total_runtime += float(rep["timings"]["total"])

        leg_op = rep["operating_points"]["legacy_neg"]
        legacy_ctrl_fp += int(leg_op["ctrl_fp"])
        legacy_clean_above += int(leg_op["clean_above"])

        zc = rep["operating_points"]["zero_ctrl"]
        per_field.append(
            dict(
                field=rep["field"],
                n_fakes=rep["n_fakes"],
                psf_fallbacks=psf_fb,
                legacy_neg_max=rep["controls"]["legacy_neg_max"],
                anti_parallax_max=rep["controls"]["anti_parallax_max"],
                shuffle_max=rep["controls"]["shuffle_max"],
                zero_ctrl_thr=zc["threshold"],
                zero_ctrl_m50=zc["m50"],
                zero_ctrl_recall=zc["overall"]["recall"],
                clean_above_zero_ctrl=zc["clean_above"],
            )
        )
        for f in rep["fakes"]:
            row = dict(f)
            row["field"] = rep["field"]
            all_fakes.append(row)

    pooled_ctrl = anti_scores + shuf_scores
    ops = {}
    for name, target in [("zero_ctrl", 0.0), ("far_5", 5.0), ("far_10", 10.0), ("far_30", 30.0)]:
        thr, far_val, n_fp = far_threshold(pooled_ctrl, total_ctrl_area, target)
        c_above = sum(1 for s in clean_scores if s > thr)
        ops[name] = _summarize_pooled_op(all_fakes, thr, far_val, n_fp, c_above)

    ops["legacy_neg"] = _summarize_pooled_op(
        all_fakes,
        None,
        legacy_ctrl_fp / max(total_ctrl_area, 1e-12),
        legacy_ctrl_fp,
        legacy_clean_above,
        use_per_field_legacy=True,
    )

    # Loss audit on bright eligible misses at pooled zero_ctrl
    z_thr = ops["zero_ctrl"]["threshold"]
    bright_elig = [f for f in all_fakes if f["mag_r"] < 24.0 and f["nights_on_ccd"] >= 5]
    bright_miss = [f for f in bright_elig if f["best_score"] is None or f["best_score"] <= z_thr]
    loss_audit = dict(
        bright_eligible_total=len(bright_elig),
        bright_eligible_missed=len(bright_miss),
        dq_masked_below_5_nights=sum(1 for f in bright_miss if f["nights_unmasked"] < 5),
        red_color=sum(1 for f in bright_miss if f["color_ri"] >= 0.4),
        variable_rotation=sum(1 for f in bright_miss if f["rot_amp"] >= 0.2),
        distant_800_2000=sum(1 for f in bright_miss if f["dist_au"] >= 800.0),
    )

    pooled = dict(
        title=title,
        fields=[p["field"] for p in per_field],
        n_fakes=len(all_fakes),
        total_box_area_deg2=round(total_box_area, 5),
        total_ctrl_area_deg2=round(total_ctrl_area, 5),
        total_runtime_sec=round(total_runtime, 2),
        controls=dict(
            anti_parallax_max=round(max(anti_scores), 4) if anti_scores else None,
            shuffle_max=round(max(shuf_scores), 4) if shuf_scores else None,
            pooled_ctrl_max=round(max(pooled_ctrl), 4) if pooled_ctrl else None,
            n_ctrl_candidates=len(pooled_ctrl),
        ),
        per_field=per_field,
        operating_points=ops,
        bright_loss_audit=loss_audit,
    )
    (out_dir / "pooled_report.json").write_text(json.dumps(pooled, indent=2))
    (out_dir / "POOLED_REPORT.md").write_text(format_pooled_md(pooled))
    return pooled


def format_pooled_md(pooled: dict) -> str:
    """Format a pooled multi-field Markdown benchmark report."""
    c = pooled["controls"]
    lines = [
        f"# Pooled Multi-Field Benchmark Report: {pooled['title']}",
        "",
        f"- **Fields:** {', '.join(pooled['fields'])} ({pooled['n_fakes']} realistic fakes total)",
        f"- **Total sky area:** {pooled['total_box_area_deg2']:.4f} deg² · **Total positive-control area:** {pooled['total_ctrl_area_deg2']:.4f} deg²",
        f"- **Positive-sign controls:** anti-parallax max = `{c['anti_parallax_max']}` · time-shuffle max = `{c['shuffle_max']}` · pooled max = `{c['pooled_ctrl_max']}`",
        f"- **Total search runtime:** {pooled['total_runtime_sec']:.1f} s",
        "",
        "## Pooled Operating Points (Matched FAR)",
        "",
        "| Operating point | Threshold | Ctrl FAR (FP/deg²) | Ctrl FP | Clean peaks | m50 | Overall recall | Track recall | Eligible (≥5n) |",
        "|---|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for name, op in pooled["operating_points"].items():
        thr_s = f"{op['threshold']:.3f}" if op["threshold"] is not None else "per-field"
        m50_s = f"{op['m50']:.2f}" if op["m50"] is not None else "—"
        ov, tr, el = op["overall"], op["track"], op["eligible"]
        lines.append(
            f"| `{name}` | {thr_s} | {op['far_per_deg2']:.1f} | {op['ctrl_fp']} | {op['clean_above']} | "
            f"{m50_s} | {ov['hits']}/{ov['total']} ({100*ov['recall']:.1f}%) | "
            f"{tr['hits']}/{tr['total']} ({100*tr['recall']:.1f}%) | "
            f"{el['hits']}/{el['total']} ({100*el['recall']:.1f}%) |"
        )

    zc = pooled["operating_points"]["zero_ctrl"]
    lines.extend(["", "## Pooled Breakdown at `zero_ctrl` (0 FP on all positive controls)", "", "### By Magnitude", ""])
    lines.append("| mag_r | Recall | 95% CI |")
    lines.append("|---|---:|---:|")
    for k, v in zc["by_mag"].items():
        lines.append(f"| {k} | {v['hits']}/{v['total']} ({100*v['recall']:.1f}%) | {100*v['ci95'][0]:.1f}–{100*v['ci95'][1]:.1f}% |")

    lines.extend(["", "### By Distance (AU), Color, and Rotation", ""])
    lines.append("| Slice | Recall | m50 |")
    lines.append("|---|---:|---:|")
    for k, v in zc["by_dist"].items():
        dm = zc["m50_by_dist"].get(k)
        lines.append(f"| {k} AU | {v['hits']}/{v['total']} ({100*v['recall']:.1f}%) | {f'{dm:.2f}' if dm is not None else '—'} |")
    for group in (zc["by_color"], zc["by_rotation"]):
        for k, v in group.items():
            lines.append(f"| {k} | {v['hits']}/{v['total']} ({100*v['recall']:.1f}%) | — |")

    lines.extend(["", "## Per-Field Summary", ""])
    lines.append("| Field | Legacy `-psi` max | Anti-parallax max | Shuffle max | `zero_ctrl` m50 | `zero_ctrl` recall | Clean peaks | PSF fallbacks |")
    lines.append("|---|---:|---:|---:|---:|---:|---:|---:|")
    for pf in pooled["per_field"]:
        m50_s = f"{pf['zero_ctrl_m50']:.2f}" if pf["zero_ctrl_m50"] is not None else "—"
        lines.append(
            f"| `{pf['field']}` | {pf['legacy_neg_max']} | {pf['anti_parallax_max']} | {pf['shuffle_max']} | "
            f"{m50_s} | {100*pf['zero_ctrl_recall']:.1f}% | {pf['clean_above_zero_ctrl']} | {pf['psf_fallbacks']} |"
        )

    la = pooled["bright_loss_audit"]
    lines.extend([
        "",
        "## Bright Eligible Misses (`mag_r < 24.0`, ≥5 nights on CCD, missed at `zero_ctrl`)",
        "",
        f"- **Missed:** {la['bright_eligible_missed']}/{la['bright_eligible_total']}",
        f"- **DQ-masked (<5 unmasked nights):** {la['dq_masked_below_5_nights']}",
        f"- **Red (`r-i >= 0.4`):** {la['red_color']} · **Variable (`amp >= 0.2`):** {la['variable_rotation']} · **Distant (`800–2000 AU`):** {la['distant_800_2000']}",
        "",
    ])
    return "\n".join(lines)


def paired(base: np.ndarray, new: np.ndarray, mag: np.ndarray) -> dict:
    gained, lost = int((new & ~base).sum()), int((base & ~new).sum())

    def p(x: int, y: int) -> float:
        return float(binomtest(x, x + y, 0.5, alternative="greater").pvalue) if x + y else 1.0

    depth = [fit_m50(mag, a.astype(float)) if len(a) else None for a in (base, new)]
    depth = [None if d is None else round(float(d), 3) for d in depth]
    return dict(fakes=len(base), base=int(base.sum()), new=int(new.sum()), gained=gained, lost=lost, p=p(gained, lost),
                p_worse=p(lost, gained), m50_base=depth[0], m50_new=depth[1],
                dm50=None if None in depth else round(depth[1] - depth[0], 3))
