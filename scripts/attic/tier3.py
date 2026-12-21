"""Tier 3 real-sky sanity checks: known KBOs, borderline sub-arcs, and real-sky artifact replay."""

from __future__ import annotations

import itertools
import json
import sys
from pathlib import Path
from typing import Callable

import numpy as np
from astropy.table import Table
from astropy.wcs import WCS
from scipy.stats import chi2
sys.path.insert(0, str(next(p for p in Path(__file__).resolve().parents if p.name == "scripts")))
import codepaths  # noqa: E402

REPO_ROOT = Path(__file__).resolve().parents[2]
codepaths.add()
sys.path.insert(0, str(REPO_ROOT / "scripts" / "common" / "v9" / "code"))

import known_horizons
import s2_common

TARGET_FWHM = 1.6
CAP = 4.0
WIDE_RULED_OUT = frozenset(
    {
        ("x2", "t-03+02", 1),
        ("x1", "t+02+01", 0),
        ("c3", "t+00+00", 0),
        ("c3", "t+03-04", 1),
        ("x3", "t+05-01", 0),
    }
)


def _extended_ring(
    psi: np.ndarray,
    phi: np.ndarray,
    xy: np.ndarray,
    pix: float,
    fwhm: float = TARGET_FWHM,
    max_fraction: float = 0.2,
    min_nights: int = 5,
) -> bool:
    """Exact V9/V10 16-point ring extendedness test at 2*fwhm radius."""
    n, h, w = psi.shape
    angle = np.arange(16) * np.pi / 8.0
    dx = np.rint(2.0 * fwhm / pix * np.cos(angle)).astype(int)
    dy = np.rint(2.0 * fwhm / pix * np.sin(angle)).astype(int)
    x = np.clip(xy[0], 0, w - 1)
    y = np.clip(xy[1], 0, h - 1)
    k = np.arange(n)

    rx = x[:, None] + dx[None, :]
    ry = y[:, None] + dy[None, :]
    inside = (rx >= 0) & (rx < w) & (ry >= 0) & (ry < h)
    p = psi[k[:, None], np.clip(ry, 0, h - 1), np.clip(rx, 0, w - 1)]
    f = phi[k[:, None], np.clip(ry, 0, h - 1), np.clip(rx, 0, w - 1)]
    valid = inside & (f > 0) & np.isfinite(p) & np.isfinite(f)
    count = valid.sum(axis=-1)

    core_p = psi[k, y, x]
    core_f = phi[k, y, x]
    use = (count >= 12) & (core_f > 0) & np.isfinite(core_p) & np.isfinite(core_f)
    if int(use.sum()) < min_nights:
        return False
    ring_p = np.where(valid, p, 0.0).sum(axis=-1)
    ring_f = np.where(valid, f, 0.0).sum(axis=-1)
    ring_flux = ring_p / np.maximum(ring_f, 1e-30)
    core = float(np.where(use, core_p, 0.0).sum())
    wings = float(np.where(use, ring_flux * core_f, 0.0).sum())
    return bool(wings > core * max_fraction)


def score_v10(
    psi: np.ndarray,
    phi: np.ndarray,
    xy: np.ndarray,
    pix: float,
    fwhm: float = TARGET_FWHM,
    min_nights: int = 5,
) -> dict:
    """Exact V9/V10 capped matched-filter score + flux consistency + extended ring check."""
    n, h, w = psi.shape
    x = np.asarray(xy[0], dtype=int)
    y = np.asarray(xy[1], dtype=int)
    in_bounds = (x >= 0) & (x < w) & (y >= 0) & (y < h)
    p_all = np.full(n, np.nan, dtype=float)
    f_all = np.full(n, 0.0, dtype=float)
    for k in range(n):
        if in_bounds[k]:
            p_all[k] = float(psi[k, y[k], x[k]])
            f_all[k] = float(phi[k, y[k], x[k]])

    good = (f_all > 0) & np.isfinite(p_all) & np.isfinite(f_all)
    n_valid = int(good.sum())
    if n_valid < min_nights:
        return dict(
            score=None,
            effective_score=float("-inf"),
            raw_snr=None,
            n_valid=n_valid,
            flux=None,
            chisq=None,
            consistent=False,
            extended=False,
            passed=False,
            per_night_snr=[],
        )

    ps = p_all[good]
    fs = f_all[good]
    lim = CAP * np.sqrt(fs)
    capped = np.clip(ps, -lim, lim)
    denom = float(np.sqrt(fs.sum()))
    score = float(capped.sum() / denom)
    raw_snr = float(ps.sum() / denom)
    sn = ps / np.sqrt(fs)
    flux = float(ps.sum() / fs.sum())
    resid = sn - flux * np.sqrt(fs)
    chisq = float(np.sum(resid**2 / (1.0 + 0.25**2 * flux**2 * fs)))
    consistent = bool(chisq <= float(chi2.isf(0.001, max(n_valid - 1, 1))))
    ext = _extended_ring(psi, phi, xy, pix, fwhm=fwhm, max_fraction=0.2, min_nights=min_nights)
    passed = bool(consistent and (not ext))
    return dict(
        score=round(score, 4),
        effective_score=round(score, 4) if passed else float("-inf"),
        raw_snr=round(raw_snr, 4),
        n_valid=n_valid,
        flux=round(flux, 4),
        chisq=round(chisq, 4),
        consistent=consistent,
        extended=ext,
        passed=passed,
        per_night_snr=[round(float(v), 2) for v in sn],
    )


from decam_multi_season.v11_algos import score_v11_llr, score_v11_morph

SCORERS: dict[str, Callable] = {
    "v10": score_v10,
    "v11_llr": score_v11_llr,
    "v11_morph": score_v11_morph,
}


def roc_auc(pos_scores: list[float], neg_scores: list[float]) -> float | None:
    """Exact Mann-Whitney ROC AUC handling -inf/ties cleanly."""
    if not pos_scores or not neg_scores:
        return None
    pos = np.asarray(pos_scores, dtype=float)
    neg = np.asarray(neg_scores, dtype=float)
    wins = 0.0
    for p in pos:
        wins += float(np.sum(p > neg)) + 0.5 * float(np.sum(p == neg))
    return float(wins / (len(pos) * len(neg)))


def _best_local_xy(
    psi: np.ndarray,
    phi: np.ndarray,
    xy_base: np.ndarray,
    pix: float,
    scorer: Callable,
    shift_px: int = 2,
    min_nights: int = 5,
) -> tuple[np.ndarray, dict]:
    """Find best shared translation within +-shift_px around xy_base (handles tiny WCS offsets)."""
    best_xy = xy_base
    best_res = scorer(psi, phi, xy_base, pix, min_nights=min_nights)
    best_val = best_res["score"] if best_res["score"] is not None else float("-inf")
    for dy in range(-shift_px, shift_px + 1):
        for dx in range(-shift_px, shift_px + 1):
            if dx == 0 and dy == 0:
                continue
            cand_xy = np.vstack([xy_base[0] + dx, xy_base[1] + dy])
            res = scorer(psi, phi, cand_xy, pix, min_nights=min_nights)
            val = res["score"] if res["score"] is not None else float("-inf")
            if val > best_val:
                best_val = val
                best_xy = cand_xy
                best_res = res
    return best_xy, best_res


def _deterministic_subsets(n: int, k: int, max_sets: int = 10) -> list[tuple[int, ...]]:
    combos = list(itertools.combinations(range(n), k))
    if len(combos) <= max_sets:
        return combos
    idx = np.linspace(0, len(combos) - 1, max_sets, dtype=int)
    return [combos[i] for i in idx]


def eval_known_objects(scorer: Callable) -> dict:
    """Panel A: Evaluate all eligible real KBOs/Centaurs in S2 (known_bench) and S1 (validation_s1)."""
    sources = [
        ("s2", REPO_ROOT / "data" / "decam_single_season" / "known_bench"),
        ("s1", REPO_ROOT / "data" / "decam_single_season" / "validation_s1"),
    ]
    full_objects = []
    sub_5n = []
    sub_4n = []
    offtrack = []

    off_arcsec = [
        (40, 0), (-40, 0), (0, 40), (0, -40),
        (40, 40), (40, -40), (-40, 40), (-40, -40),
        (80, 0), (-80, 0), (0, 80), (0, -80),
    ]

    for field, root in sources:
        hits_path = root / "hits.ecsv"
        stamps_dir = root / "stamps"
        if not hits_path.is_file() or not stamps_dir.is_dir():
            continue
        hits = Table.read(hits_path)
        for npz_path in sorted(stamps_dir.glob("*.npz")):
            stem = npz_path.stem
            name = stem.replace("_", " ")
            hor_path = root / f"{stem}_horizons.txt"
            if not hor_path.is_file():
                continue
            rows = hits[hits["name"] == name]
            if not len(rows):
                continue
            with np.load(npz_path) as z:
                psi = z["psi"]
                phi = z["phi"]
                mjd = z["mjd"]
                pix = float(z["pix"])
            if len(mjd) < 5:
                continue
            delta, jpl_err = known_horizons.compare(hor_path, rows, mjd)
            max_off = float(np.linalg.norm(delta, axis=1).max())
            if max_off > 15.0 or (jpl_err is not None and jpl_err > 15.0):
                continue

            c = (psi.shape[1] - 1) / 2.0
            xy_hor = np.rint(np.vstack([c - delta[:, 0] / pix, c + delta[:, 1] / pix])).astype(int)
            forced = scorer(psi, phi, xy_hor, pix, min_nights=5)
            xy_peak, peak = _best_local_xy(psi, phi, xy_hor, pix, scorer, shift_px=2, min_nights=5)

            cls_str = str(rows["cls"][0]) if "cls" in rows.colnames else "KBO"
            mv = float(np.min(rows["mv"])) if "mv" in rows.colnames else None
            full_objects.append(
                dict(
                    field=field,
                    name=name,
                    classification=cls_str,
                    mag_v=mv,
                    nights=len(mjd),
                    forced_score=forced["score"],
                    peak_score=peak["score"],
                    effective_score=peak["effective_score"],
                    passed=peak["passed"],
                    consistent=peak["consistent"],
                    extended=peak["extended"],
                    per_night_snr=peak["per_night_snr"],
                )
            )

            # Borderline sub-arc drops (5-night and 4-night)
            if len(mjd) >= 6:
                for sub in _deterministic_subsets(len(mjd), 5, max_sets=10):
                    idx = list(sub)
                    res5 = scorer(psi[idx], phi[idx], xy_peak[:, idx], pix, min_nights=5)
                    sub_5n.append(dict(field=field, name=name, nights=5, **res5))
                for sub in _deterministic_subsets(len(mjd), 4, max_sets=10):
                    idx = list(sub)
                    res4 = scorer(psi[idx], phi[idx], xy_peak[:, idx], pix, min_nights=4)
                    sub_4n.append(dict(field=field, name=name, nights=4, **res4))

            # Off-track real-sky positive controls
            h_img, w_img = psi.shape[1], psi.shape[2]
            for oe, on in off_arcsec:
                ox = xy_peak[0] - int(round(oe / pix))
                oy = xy_peak[1] + int(round(on / pix))
                if ox.min() < 10 or ox.max() >= w_img - 10 or oy.min() < 10 or oy.max() >= h_img - 10:
                    continue
                res_o = scorer(psi, phi, np.vstack([ox, oy]), pix, min_nights=5)
                if res_o["score"] is not None:
                    offtrack.append(dict(field=field, name=name, offset=[oe, on], **res_o))

    return dict(
        full_objects=full_objects,
        sub_5n=sub_5n,
        sub_4n=sub_4n,
        offtrack=offtrack,
    )


def _eval_s2_artifacts(scorer: Callable) -> list[dict]:
    """Gallery B1: 14 archived S2 artifact tracks (G1 extended, G2 mask/halo, Gaia G=9.34 halo)."""
    clean_npz = REPO_ROOT / "data" / "decam_single_season" / "s2_work" / "seed_0" / "nightly.npz"
    vet_path = REPO_ROOT / "data" / "kbmod_compare" / "kbmod_results" / "vet.json"
    halo_path = REPO_ROOT / "data" / "decam_single_season" / "s2_work" / "evaluation_plain_nightly_fakes40.json"
    if not (clean_npz.is_file() and vet_path.is_file() and halo_path.is_file()):
        return []

    kb = json.loads(vet_path.read_text())["candidates_above"]
    halos = json.loads(halo_path.read_text())["candidates"]
    groups = {
        "G1 extended residual": [c for c in kb if c["ra"] > 41.22],
        "G2 mask and halo": [c for c in kb if c["ra"] <= 41.22],
        "Gaia G=9.34 halo": halos,
    }

    with np.load(clean_npz) as z:
        psi, phi = z["psi"], z["phi"]
        mjd, ref, pix = z["mjd"], float(z["ref"]), float(z["pix"])

    grid = WCS(naxis=2)
    grid.wcs.ctype = ["RA---TAN", "DEC--TAN"]
    grid.wcs.crval = [41.1937, -0.9884]
    grid.wcs.crpix = [(psi.shape[2] + 1) / 2.0, (psi.shape[1] + 1) / 2.0]
    grid.wcs.cdelt = [-pix / 3600.0, pix / 3600.0]

    rows = []
    for label, examples in groups.items():
        for i, c in enumerate(examples):
            vel = (-c["vx"] * pix, c["vy"] * pix) if "vx" in c else (c["v_e"], c["v_n"])
            x, y = grid.world_to_pixel_values(c["ra"], c["dec"])
            de, dn = s2_common.offsets(mjd, ref, 1.0 / c["dist_au"], vel, 41.1937, -0.9884).T
            xy = np.rint(np.vstack([x - de / pix, y + dn / pix])).astype(int)
            res = scorer(psi, phi, xy, pix, min_nights=5)
            rows.append(dict(gallery="s2_archived", group=label, index=i, ra=c["ra"], dec=c["dec"], **res))
    return rows


def _eval_overnight_artifacts(scorer: Callable) -> list[dict]:
    """Gallery B2: All cached overnight priority detections (unconfirmed real-sky false alarms)."""
    root = REPO_ROOT / "data" / "decam_single_season" / "overnight"
    if not root.is_dir():
        return []

    rows = []
    for field_dir in sorted(root.iterdir()):
        if not field_dir.is_dir():
            continue
        field = field_dir.name.lower()
        if field == "e2" or field not in ("s1", "s2", "x1", "x2", "c1", "c2", "c3", "x3"):
            continue
        tiles_dir = field_dir / "field" / "tiles"
        if not tiles_dir.is_dir():
            continue
        for tile_dir in sorted(tiles_dir.iterdir()):
            seed_dir = tile_dir / "seed_0"
            npz_path = seed_dir / "nightly.npz"
            cand_path = seed_dir / "candidates_wide_nightly.json"
            rev_path = seed_dir / "review.json"
            inp_path = seed_dir / "input.json"
            if not (npz_path.is_file() and cand_path.is_file() and rev_path.is_file()):
                continue

            review = json.loads(rev_path.read_text())
            prios = [r for r in review if r.get("priority")]
            if not prios:
                continue

            cands_data = json.loads(cand_path.read_text())
            cands = cands_data["candidates"]
            if inp_path.is_file():
                inp = json.loads(inp_path.read_text())
                ra_c, dec_c = float(inp["config"][0]), float(inp["config"][1])
            else:
                ra_c, dec_c = float(cands_data["boxes"][0]["ra"]), float(cands_data["boxes"][0]["dec"])

            with np.load(npz_path) as z:
                psi, phi = z["psi"], z["phi"]
                mjd, ref, pix = z["mjd"], float(z["ref"]), float(z["pix"])

            grid = WCS(naxis=2)
            grid.wcs.ctype = ["RA---TAN", "DEC--TAN"]
            grid.wcs.crval = [ra_c, dec_c]
            grid.wcs.crpix = [psi.shape[2] / 2.0 + 0.5, psi.shape[1] / 2.0 + 0.5]
            grid.wcs.cdelt = [-pix / 3600.0, pix / 3600.0]

            for r in prios:
                idx = int(r["index"])
                c = cands[idx]
                x, y = grid.world_to_pixel_values(c["ra"], c["dec"])
                de, dn = s2_common.offsets(mjd, ref, 1.0 / c["dist_au"], (c["v_e"], c["v_n"]), ra_c, dec_c).T
                xy = np.rint(np.vstack([x - de / pix, y + dn / pix])).astype(int)
                _xy_best, res = _best_local_xy(psi, phi, xy, pix, scorer, shift_px=1, min_nights=5)
                rows.append(
                    dict(
                        gallery="overnight_priority",
                        field=field,
                        tile=tile_dir.name,
                        index=idx,
                        wide_ruled_out=(field, tile_dir.name, idx) in WIDE_RULED_OUT,
                        saved_v10_score=round(float(c["score"]), 4),
                        dist_au=round(float(c["dist_au"]), 1),
                        **res,
                    )
                )
    return rows


def run_tier3(scorer_name: str, out_dir: str | Path) -> dict:
    """Run all Tier 3 real-sky sanity checks and write tier3_report.json + TIER3_REPORT.md."""
    if scorer_name not in SCORERS:
        raise ValueError(f"unknown scorer {scorer_name!r}; registered: {', '.join(sorted(SCORERS))}")
    scorer = SCORERS[scorer_name]
    out_dir = Path(out_dir).resolve()
    out_dir.mkdir(parents=True, exist_ok=True)

    panel_a = eval_known_objects(scorer)
    s2_art = _eval_s2_artifacts(scorer)
    ov_art = _eval_overnight_artifacts(scorer)

    kbo_full_eff = [o["effective_score"] for o in panel_a["full_objects"]]
    kbo_full_raw = [o["peak_score"] for o in panel_a["full_objects"] if o["peak_score"] is not None]
    kbo_5n_eff = [o["effective_score"] for o in panel_a["sub_5n"]]
    kbo_5n_raw = [o["score"] for o in panel_a["sub_5n"] if o["score"] is not None]
    kbo_4n_raw = [o["score"] for o in panel_a["sub_4n"] if o["score"] is not None]

    off_eff = [o["effective_score"] for o in panel_a["offtrack"]]
    s2_eff = [o["effective_score"] for o in s2_art]
    ov_eff = [o["effective_score"] for o in ov_art]
    ov_raw = [o["score"] for o in ov_art if o["score"] is not None]
    wide_eff = [o["effective_score"] for o in ov_art if o["wide_ruled_out"]]

    # Threshold keeping 90% of 5-night real KBO sub-arcs (and 100% of full-arc real KBOs)
    kbo_5n_sorted = sorted(kbo_5n_eff)
    thr_90_5n = kbo_5n_sorted[max(0, int(np.floor(0.10 * len(kbo_5n_sorted))))] if kbo_5n_sorted else float("inf")
    thr_100_full = min(kbo_full_eff) if kbo_full_eff else float("inf")

    def leak_rate(scores: list[float], thr: float) -> dict:
        n = len(scores)
        k = sum(1 for s in scores if np.isfinite(s) and s >= thr)
        return dict(surviving=k, total=n, rate=round(k / n, 4) if n else 0.0)

    score_diffs = [abs(o["score"] - o["saved_v10_score"]) for o in ov_art if o["score"] is not None]

    summary = dict(
        scorer=scorer_name,
        n_real_objects=len(panel_a["full_objects"]),
        n_real_passed=sum(1 for o in panel_a["full_objects"] if o["passed"]),
        n_sub_5n=len(panel_a["sub_5n"]),
        n_sub_5n_passed=sum(1 for o in panel_a["sub_5n"] if o["passed"]),
        n_sub_4n=len(panel_a["sub_4n"]),
        n_offtrack=len(panel_a["offtrack"]),
        n_s2_artifacts=len(s2_art),
        n_s2_artifacts_passed=sum(1 for o in s2_art if o["passed"]),
        n_overnight_artifacts=len(ov_art),
        n_overnight_artifacts_passed=sum(1 for o in ov_art if o["passed"]),
        n_wide_ruled_out=len(wide_eff),
        median_kbo_full_score=round(float(np.median(kbo_full_raw)), 3) if kbo_full_raw else None,
        median_kbo_5n_score=round(float(np.median(kbo_5n_raw)), 3) if kbo_5n_raw else None,
        median_kbo_4n_score=round(float(np.median(kbo_4n_raw)), 3) if kbo_4n_raw else None,
        median_overnight_score=round(float(np.median(ov_raw)), 3) if ov_raw else None,
        overnight_v10_score_max_diff=round(float(max(score_diffs)), 3) if score_diffs else None,
        auc=dict(
            kbo_full_vs_overnight=round(roc_auc(kbo_full_eff, ov_eff), 4) if roc_auc(kbo_full_eff, ov_eff) is not None else None,
            kbo_5n_vs_overnight=round(roc_auc(kbo_5n_eff, ov_eff), 4) if roc_auc(kbo_5n_eff, ov_eff) is not None else None,
            kbo_5n_vs_s2_artifacts=round(roc_auc(kbo_5n_eff, s2_eff), 4) if roc_auc(kbo_5n_eff, s2_eff) is not None else None,
            kbo_5n_vs_offtrack=round(roc_auc(kbo_5n_eff, off_eff), 4) if roc_auc(kbo_5n_eff, off_eff) is not None else None,
        ),
        leakage_at_90pct_5n_kbo=dict(
            threshold=round(float(thr_90_5n), 4) if np.isfinite(thr_90_5n) else None,
            s2_artifacts=leak_rate(s2_eff, thr_90_5n),
            overnight_priority=leak_rate(ov_eff, thr_90_5n),
            wide_ruled_out=leak_rate(wide_eff, thr_90_5n),
            offtrack_sky=leak_rate(off_eff, thr_90_5n),
        ),
        leakage_at_100pct_full_kbo=dict(
            threshold=round(float(thr_100_full), 4) if np.isfinite(thr_100_full) else None,
            s2_artifacts=leak_rate(s2_eff, thr_100_full),
            overnight_priority=leak_rate(ov_eff, thr_100_full),
            wide_ruled_out=leak_rate(wide_eff, thr_100_full),
        ),
    )

    report = dict(
        summary=summary,
        known_objects=panel_a["full_objects"],
        s2_artifacts=s2_art,
        overnight_artifacts=ov_art,
    )
    (out_dir / "tier3_report.json").write_text(json.dumps(report, indent=2))
    (out_dir / "TIER3_REPORT.md").write_text(format_tier3_md(report))
    return report


def format_tier3_md(report: dict) -> str:
    s = report["summary"]
    a = s["auc"]
    l90 = s["leakage_at_90pct_5n_kbo"]
    lines = [
        f"# Tier 3 Real-Sky Sanity Report: `{s['scorer']}`",
        "",
        "## Panel A: Real Known Moving Bodies (S2 + S1)",
        f"- **Full-arc eligible real objects:** {s['n_real_objects']} (passed filters: {s['n_real_passed']}/{s['n_real_objects']}, median score: `{s['median_kbo_full_score']}`)",
        f"- **Borderline 5-night sub-arcs:** {s['n_sub_5n']} (passed filters: {s['n_sub_5n_passed']}/{s['n_sub_5n']}, median score: `{s['median_kbo_5n_score']}`)",
        f"- **Borderline 4-night sub-arcs:** {s['n_sub_4n']} (median score: `{s['median_kbo_4n_score']}`)",
        f"- **Off-track positive sky controls:** {s['n_offtrack']}",
        "",
        "| Field | Object | Class | Nights | Forced | Peak | Passed |",
        "|---|---|---|---:|---:|---:|---|",
    ]
    for o in report["known_objects"]:
        lines.append(
            f"| `{o['field']}` | {o['name']} | {o['classification']} | {o['nights']} | "
            f"{o['forced_score']} | {o['peak_score']} | {'yes' if o['passed'] else 'NO'} |"
        )

    lines.extend([
        "",
        "## Panel B: Real-Sky Artifact Galleries",
        f"- **S2 archived artifacts (G1/G2/Gaia halo):** {s['n_s2_artifacts_passed']}/{s['n_s2_artifacts']} passed filters",
        f"- **Overnight priority false alarms:** {s['n_overnight_artifacts_passed']}/{s['n_overnight_artifacts']} passed filters "
        f"(median score: `{s['median_overnight_score']}`, max diff vs saved V10: `{s['overnight_v10_score_max_diff']}`)",
        f"- **Wide-rechecked ruled-out 5:** {l90['wide_ruled_out']['surviving']}/{l90['wide_ruled_out']['total']} survive at 90% 5n KBO recall",
        "",
        "## Panel C: Scale-Invariant Real-vs-Artifact Separation",
        "",
        "| Metric | Value |",
        "|---|---:|",
        f"| ROC AUC: Full-arc KBOs vs Overnight false alarms | `{a['kbo_full_vs_overnight']}` |",
        f"| ROC AUC: 5-night KBOs vs Overnight false alarms | `{a['kbo_5n_vs_overnight']}` |",
        f"| ROC AUC: 5-night KBOs vs S2 archived artifacts | `{a['kbo_5n_vs_s2_artifacts']}` |",
        f"| ROC AUC: 5-night KBOs vs Off-track positive sky | `{a['kbo_5n_vs_offtrack']}` |",
        f"| Leakage @ 90% 5n KBO recall (`thr={l90['threshold']}`): S2 artifacts | {l90['s2_artifacts']['surviving']}/{l90['s2_artifacts']['total']} ({100*l90['s2_artifacts']['rate']:.1f}%) |",
        f"| Leakage @ 90% 5n KBO recall (`thr={l90['threshold']}`): Overnight priority | {l90['overnight_priority']['surviving']}/{l90['overnight_priority']['total']} ({100*l90['overnight_priority']['rate']:.1f}%) |",
        f"| Leakage @ 90% 5n KBO recall (`thr={l90['threshold']}`): Wide-ruled-out 5 | {l90['wide_ruled_out']['surviving']}/{l90['wide_ruled_out']['total']} ({100*l90['wide_ruled_out']['rate']:.1f}%) |",
        f"| Leakage @ 90% 5n KBO recall (`thr={l90['threshold']}`): Off-track sky | {l90['offtrack_sky']['surviving']}/{l90['offtrack_sky']['total']} ({100*l90['offtrack_sky']['rate']:.1f}%) |",
        "",
    ])
    return "\n".join(lines)


def compare_tier3(path_a: str | Path, path_b: str | Path) -> str:
    """Compare two Tier 3 report JSONs side by side."""
    a = json.loads(Path(path_a).read_text())["summary"]
    b = json.loads(Path(path_b).read_text())["summary"]

    def dfmt(va, vb, pct=False):
        if va is None or vb is None:
            return "—"
        d = vb - va
        return f"{100*d:+.1f} pp" if pct else f"{d:+.4f}"

    lines = [
        f"# Tier 3 Comparison: `{a['scorer']}` vs `{b['scorer']}`",
        "",
        "| Metric | Baseline | Trial | Delta |",
        "|---|---:|---:|---:|",
        f"| AUC (5n KBO vs Overnight FA) | {a['auc']['kbo_5n_vs_overnight']} | {b['auc']['kbo_5n_vs_overnight']} | {dfmt(a['auc']['kbo_5n_vs_overnight'], b['auc']['kbo_5n_vs_overnight'])} |",
        f"| AUC (5n KBO vs S2 artifacts) | {a['auc']['kbo_5n_vs_s2_artifacts']} | {b['auc']['kbo_5n_vs_s2_artifacts']} | {dfmt(a['auc']['kbo_5n_vs_s2_artifacts'], b['auc']['kbo_5n_vs_s2_artifacts'])} |",
        f"| AUC (5n KBO vs Off-track sky) | {a['auc']['kbo_5n_vs_offtrack']} | {b['auc']['kbo_5n_vs_offtrack']} | {dfmt(a['auc']['kbo_5n_vs_offtrack'], b['auc']['kbo_5n_vs_offtrack'])} |",
        f"| Overnight leakage @ 90% 5n KBO | {100*a['leakage_at_90pct_5n_kbo']['overnight_priority']['rate']:.1f}% | {100*b['leakage_at_90pct_5n_kbo']['overnight_priority']['rate']:.1f}% | {dfmt(a['leakage_at_90pct_5n_kbo']['overnight_priority']['rate'], b['leakage_at_90pct_5n_kbo']['overnight_priority']['rate'], True)} |",
        f"| S2 artifact leakage @ 90% 5n KBO | {100*a['leakage_at_90pct_5n_kbo']['s2_artifacts']['rate']:.1f}% | {100*b['leakage_at_90pct_5n_kbo']['s2_artifacts']['rate']:.1f}% | {dfmt(a['leakage_at_90pct_5n_kbo']['s2_artifacts']['rate'], b['leakage_at_90pct_5n_kbo']['s2_artifacts']['rate'], True)} |",
        "",
    ]
    return "\n".join(lines)
