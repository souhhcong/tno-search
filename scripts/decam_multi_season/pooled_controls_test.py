"""Can 5 control runs per tile, pooled over similar tiles, replace 31? Rule: data/decam_multi_season/multiseason/pooled_controls_rule.json."""
import json, sys
from pathlib import Path
import numpy as np
sys.path.insert(0, str(next(p for p in Path(__file__).resolve().parents if p.name == "scripts")))
import codepaths  # noqa: E402

codepaths.add()
from decam_multi_season.metrics import BOX_AREA_DEG2, far_threshold  # noqa: E402

HOME = Path(__file__).resolve().parents[2] / "data/decam_multi_season/multiseason"
R = [json.loads(p.read_text()) for p in sorted(HOME.glob("*/result.json"))]
groups: dict = {}
for r in R:
    groups.setdefault((r["field"], r["seasons"], r["coverage"] >= 0.6), []).append(r)
rows = []
for g, tiles in sorted(groups.items()):
    if len(tiles) < 6:
        print(g, len(tiles), "tiles: too few, keep 31 runs")
        continue
    thr, _, _ = far_threshold([s for r in tiles for run in r["controls"][:5] for s in run],
                              5 * sum(r["covered"] for r in tiles) * BOX_AREA_DEG2, 5.0)
    own = []
    for r in tiles:
        five = [s for run in r["controls"][:5] for s in run]
        held = [s for run in r["controls"][5:] for s in run]
        if sum(s > thr for s in five) >= 3:
            own.append(r["tile"] + " noisy")
        elif max(five, default=0.0) < thr - 0.5:
            own.append(r["tile"] + " quiet")
        else:
            area = 26 * r["covered"] * BOX_AREA_DEG2
            rows.append(dict(g=g, tile=r["tile"], thr=thr, own=r["cutoff"], n=sum(s > thr for s in held), area=area))
    q = [x for x in rows if x["g"] == g]
    if not q:
        print(g, f"{len(tiles)} tiles, cutoff {thr:.2f}, pooled 0; keep 31: {own}")
        continue
    print(g, f"{len(tiles)} tiles, cutoff {thr:.2f}, pooled {len(q)}, held out {sum(x['n'] for x in q) / sum(x['area'] for x in q):.1f}/deg2, "
          f"own cutoffs {min(x['own'] for x in q):.2f}..{max(x['own'] for x in q):.2f}; keep 31: {own}")
rate = sum(x["n"] for x in rows) / sum(x["area"] for x in rows)
per = np.array([x["n"] / x["area"] for x in rows])
diff = np.array([x["thr"] - x["own"] for x in rows])
checks = dict(rate=3 <= rate <= 7, no_bad_tile=np.mean(per > 15) <= 0.05,
              depth=abs(np.median(diff)) <= 0.10 and np.mean(abs(diff) > 0.40) <= 0.10, worth_it=len(rows) >= len(R) / 2)
out = dict(tiles=len(R), pooled=len(rows), rate=round(rate, 2), bad_tiles=round(float(np.mean(per > 15)), 3), median_diff=round(float(np.median(diff)), 3),
           far_off=round(float(np.mean(abs(diff) > 0.40)), 3), checks={k: bool(v) for k, v in checks.items()}, passed=bool(all(checks.values())))
print(json.dumps(out, indent=1))
print("worst tiles:", [(x["g"][0], x["tile"], round(x["n"] / x["area"], 1), round(x["thr"] - x["own"], 2)) for x in sorted(rows, key=lambda x: -x["n"] / x["area"])[:8]])
(HOME / "pooled_controls_result.json").write_text(json.dumps(out, indent=1))
