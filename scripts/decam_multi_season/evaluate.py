"""Evaluation step: run the validated v13_d180 once on tiles it was never tuned or validated on.

    python -B scripts/decam_multi_season/evaluate.py check     # image lists only, no search
    python -B scripts/decam_multi_season/evaluate.py freeze    # tiles, seeds, criteria and code, before any result
    python -B scripts/decam_multi_season/evaluate.py run       # every tile once; finished tiles are skipped
    python -B scripts/decam_multi_season/evaluate.py report    # pooled verdict

It drives tile5.py unchanged and refuses to run unless every file that validation 2
froze is still byte for byte the same. Each tile is searched at its own cutoff, as in
the validation. Generated maps are deleted after each tile; raw images are only read.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import sys
from pathlib import Path

import numpy as np
sys.path.insert(0, str(next(p for p in Path(__file__).resolve().parents if p.name == "scripts")))
import codepaths  # noqa: E402

codepaths.add()

from scipy.stats import binomtest

from decam_multi_season import tile5 as t5
from decam_multi_season.metrics import fit_m50

ROOT = t5.BENCH / "evaluate_v13_d180"
VALIDATED = t5.BENCH / "validate_x2_t-03+02_d180"
NEW, BASE, OP = "v13_d180", "v10_baseline", "far_5"
E1_15_17 = ("15_17", "decam_single_season/cross_season/t-04+02_0_adjacent.json", "decam_single_season/cross_season/raw")  # exposure lists cover the whole field
E1_14_18 = ("14_18", "decam_single_season/cross_season/t-04+02_0_reserve.json", "decam_single_season/cross_season/raw")


def _other(field: str, plan: str) -> tuple[tuple[str, str, str], ...]:
    return (("15_17", f"decam_single_season/overnight/seasons/{plan}", f"decam_single_season/overnight/seasons/{field}/raw"),)


X1 = _other("x1", "wide_x1_t+02+01_0/t+02+01_0_adjacent.json")
X3 = _other("x3", "wide_x3_t+05-01_0/t+05-01_0_adjacent.json")
C3 = _other("c3", "wide_c3_t+03-04_1/t+03-04_1_adjacent.json")

# field, tile, RA, Dec, other seasons. Picked on season coverage alone, before any search.
PICKED = (
    ("x1", "t+02+01", 34.8101883450724, -4.762833333333333, X1),
    ("x1", "t+03+01", 34.9774325176086, -4.762833333333333, X1),
    ("x3", "t+05-01", 37.286225526013844, -4.766666666666667, X3),
    ("c3", "t+03-04", 53.21879416672085, -28.76666666666667, C3),
    ("c3", "t+00+00", 52.6484, -28.1, C3),
    ("e1", "t-04+04", 6.972434511962941, -42.342933333333335, (E1_15_17, E1_14_18)),  # the noisy one
    ("e1", "t+05-02", 9.020255512052943, -43.342933333333335, (E1_15_17, E1_14_18)),
    ("e1", "t-01+02", 7.647702911039102, -42.67626666666666, (E1_15_17,)),
)
PICK_RULE = (
    "Season coverage only, measured from image headers. Best-covered tiles of X1, X3 and C3, plus one more from X1 "
    "and C3; the noisy E1 t-04+04 named in AGENTS.md; the best five-season and best three-season E1 tile not touching "
    "a tuning tile. C2 left out: its other-season images are not on this Mac or on Drive. S1, S2 and C1 have 2016 only."
)
CRITERIA = {
    "more_fakes": "all tiles pooled: v13_d180 finds more fakes than v10_baseline at far_5, one-sided paired p < 0.05",
    "useful_depth": "all tiles pooled: v13_d180 is at least 0.10 mag deeper (m50) at far_5",
    "holds_outside_e1": "the X1, X3 and C3 tiles pooled meet both conditions above on their own",
    "steady": "v13_d180 finds more fakes on at least 6 of 8 tiles, and on no tile significantly fewer (one-sided paired p < 0.05)",
    "clean_sky": "v13_d180 has at most 3 clean-sky peaks above its far_5 cutoffs over all tiles (about 1 expected by chance)",
    "note": "Judged on the 250-2000 AU fakes. The 180-250 AU round of each tile is reported and does not affect the verdict.",
}


def tiles() -> dict[str, t5.Tile]:
    out = {}
    for i, (field, name, ra, dec, others) in enumerate(PICKED):
        base = 20281000 + 10 * i
        raw = f"common/field_runs/e1/tiles/{name}/raw" if field == "e1" else f"decam_single_season/overnight/{field}/field/tiles/{name}/raw"
        out[f"{field}_{name}"] = t5.Tile(
            field, name, ra, dec, raw, others, tuple(base + k for k in (1, 2, 3, 4)),
            f"{ROOT.name}/{field}_{name}", near_seeds=(base + 5,), new=NEW, d_min=180.0,
        )
    return out


def use(key: str) -> None:
    t5.TILES[key] = tiles()[key]
    t5.use(key)


def check_validated() -> None:
    """Every file frozen for validation 2 must be unchanged."""
    for name, want in json.loads((VALIDATED / "freeze.json").read_text())["sha256"].items():
        if hashlib.sha256((t5.REPO_ROOT / name).read_bytes()).hexdigest() != want:
            raise SystemExit(f"{name} differs from the code that passed validation")


def protocol() -> dict:
    check_validated()
    out = dict(pick_rule=PICK_RULE, criteria=CRITERIA, tiles={})
    for key in tiles():
        use(key)
        p = t5.protocol()
        out["sha256"] = p.pop("sha256")
        p.pop("criteria")
        plans = {L: json.loads((t5.raw_dir(L) / "plan.json").read_text()) for L in t5.LAYERS}
        p["images"] = {L: hashlib.sha256(json.dumps([[r[0], r[3]] for r in plan]).encode()).hexdigest() for L, plan in plans.items()}
        out["tiles"][key] = p
    return json.loads(json.dumps(out))


def check() -> None:
    """Image lists per tile and season. Opens headers only."""
    for key in tiles():
        use(key)
        for layer in t5.LAYERS:
            folder = t5.raw_dir(layer)
            plan = json.loads((folder / "plan.json").read_text())
            missing = [f for r in plan for _, e in r[3] for f in (f"{r[0]}_{e}_img.fits", f"{r[0]}_{e}_dqm.fits") if not (folder / f).exists()]
            nights: dict[str, int] = {}
            for n in {int(r[1]["mjd_obs"] - 0.625) for r in plan}:
                season = str(2014 + int((n - 56800) // 365.25))
                nights[season] = nights.get(season, 0) + 1
            print(f"{key:12s} {layer:6s} exposures {len(plan):3d}  CCD images {sum(len(r[3]) for r in plan):4d}  nights {nights}  missing {len(missing)}")


def clean_up() -> None:
    """Delete this tile's generated maps. build recreates them from the raw images."""
    for path in t5.ROOT.glob("round_*/*/seed_*/nightly*.npz"):
        path.unlink()


def run() -> None:
    if json.loads((ROOT / "freeze.json").read_text()) != protocol():
        raise SystemExit("code, tiles or criteria changed since the freeze")
    for key in tiles():
        use(key)
        if (t5.ROOT / "report.json").exists():
            print(f"{key}: done already", flush=True)
            continue
        if (t5.ROOT / "runs").exists():
            raise SystemExit(f"{key} stopped part-way; look at it before running again")
        print(f"=== {key}", flush=True)
        t5.build()
        t5.run_single()
        t5.run_multi(NEW, d_min=t5.T.d_min)
        t5.report(t5.searches())
        clean_up()


def pooled(rows: list[dict]) -> dict:
    """Paired comparison over fakes that carry both searches' hits at each tile's own cutoff."""
    a, b = (np.array([r[k] for r in rows], bool) for k in ("base", "new"))
    mag = np.array([r["mag_r"] for r in rows])
    gained, lost = int((b & ~a).sum()), int((a & ~b).sum())
    test = lambda x, y: float(binomtest(x, x + y, 0.5, alternative="greater").pvalue) if x + y else 1.0  # noqa: E731
    m = [fit_m50(mag, v.astype(float)) for v in (a, b)]
    return dict(fakes=len(rows), base=int(a.sum()), new=int(b.sum()), gained=gained, lost=lost, p=test(gained, lost),
                p_worse=test(lost, gained), m50_base=m[0] and round(float(m[0]), 3), m50_new=m[1] and round(float(m[1]), 3))


def tile_rows(kind: str, op: str = OP) -> tuple[list[dict], dict]:
    rep = json.loads((t5.ROOT / "report.json").read_text())["detectors"]
    thr = {n: rep[n]["operating_points"][op]["threshold"] for n in (BASE, NEW)}
    got = {n: json.loads((t5.ROOT / "runs" / n / f"{kind}.json").read_text()) for n in (BASE, NEW)}
    hit = lambda f, n: f["best_score"] is not None and f["best_score"] > thr[n]  # noqa: E731
    return [{**f, "tile": t5.T.folder.split("/")[1], "base": hit(f, BASE), "new": hit(g, NEW)} for f, g in zip(got[BASE], got[NEW])], rep


def report() -> dict:
    per, rows, near, zero = {}, [], [], []
    for key in tiles():
        use(key)
        r, rep = tile_rows("fakes")
        rows += r
        near += tile_rows("fakes_near")[0]
        zero += tile_rows("fakes", "zero_ctrl")[0]
        per[key] = pooled(r) | dict(
            near_new=sum(f["new"] for f in tile_rows("fakes_near")[0]),
            **{f"{w}_{k}": rep[n]["operating_points"][OP][k] for w, n in (("base", BASE), ("new", NEW)) for k in ("threshold", "clean_above")},
            base_seconds=rep[BASE]["seconds_per_tile"], new_seconds=rep[NEW]["seconds_per_tile"])
    everything, outside = pooled(rows), pooled([r for r in rows if not r["tile"].startswith("e1")])
    better = lambda s: s["new"] > s["base"] and s["p"] < 0.05  # noqa: E731
    deeper = lambda s: s["m50_new"] - s["m50_base"] >= 0.10  # noqa: E731
    checks = dict(
        more_fakes=better(everything), useful_depth=deeper(everything), holds_outside_e1=better(outside) and deeper(outside),
        steady=sum(s["new"] > s["base"] for s in per.values()) >= 6 and all(s["p_worse"] >= 0.05 for s in per.values()),
        clean_sky=sum(s["new_clean_above"] for s in per.values()) <= 3,
    )
    mags = {f"{lo}-{hi}": pooled([r for r in rows if lo <= r["mag_r"] < hi]) for lo, hi in ((23, 24), (24, 24.5), (24.5, 25), (25, 25.5), (25.5, 26.01))}
    seasons = {str(n): pooled([r for r in rows if r["seasons"] == n]) for n in range(6) if any(r["seasons"] == n for r in rows)}
    out = dict(tiles=per, pooled=everything, outside_e1=outside, zero_ctrl=pooled(zero), near_180_250=pooled(near),
               by_magnitude=mags, by_seasons=seasons, verdict=dict(checks=checks, passed=all(checks.values())))
    (ROOT / "report.json").write_text(json.dumps(out, indent=1))
    line = lambda n, s: print(f"{n:14s} {s['base']:4d} -> {s['new']:4d} of {s['fakes']:4d}  +{s['gained']} -{s['lost']}  p={s['p']:.2g}  m50 {s['m50_base']} -> {s['m50_new']}", end="")  # noqa: E731
    for key, s in per.items():
        line(key, s)
        print(f"  cutoff {s['base_threshold']:.2f}/{s['new_threshold']:.2f}  clean {s['base_clean_above']}/{s['new_clean_above']}  {s['base_seconds']}/{s['new_seconds']} s")
    for name, s in (("ALL", everything), ("OUTSIDE E1", outside), ("zero alarms", out["zero_ctrl"]), ("180-250 AU", out["near_180_250"]),
                    *mags.items(), *((f"{n} seasons", s) for n, s in seasons.items())):
        line(name, s)
        print()
    print(json.dumps(out["verdict"], indent=1))
    return out


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("action", choices=("check", "freeze", "run", "report"))
    action = ap.parse_args().action
    if action == "freeze":
        path = ROOT / "freeze.json"
        if path.exists():
            raise SystemExit("already frozen")
        ROOT.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps(protocol(), indent=1))
        print(f"froze {path}")
    else:
        dict(check=check, run=run, report=report)[action]()
