"""Evaluation of x2_shortstack on fresh fields: plans for field_validate.py, depth-scaled pass criteria, verdict.

    .venv/bin/python -B scripts/x2_shortstack/field_evaluate.py plan EVAL FIELD CHUNK FIRST INDEX   # write a draft plan
    .venv/bin/python -B scripts/x2_shortstack/field_evaluate.py criteria EVAL                         # records only
    .venv/bin/python -B scripts/x2_shortstack/field_evaluate.py freeze EVAL     # field_validate freeze + criteria hash
    .venv/bin/python -B scripts/x2_shortstack/field_validate.py run PLAN --device metal               # each field
    .venv/bin/python -B scripts/x2_shortstack/field_evaluate.py verdict EVAL

The search, maps, fakes, controls and scoring are field_validate.py, unchanged from the f217-01 validation; each
field gets its own plan file and output folder. Only the magnitude limits of the pass criteria differ. Validation
required 80% recovery at r <= 24.5 (400-800 AU) and r <= 24.0 (200-400 AU) on f217-01. A fresh field's windows may
be shallower or deeper, so each limit moves by the difference in record depth between the field's chosen tiles and
the f217-01 validation tiles. Record depth of a tile and window: 23 + 1.25 log10 sum 10^(0.8 (m5_r - 23)) over the
exposures whose CCD footprints cover the tile centre (layout file, headers only), median over the chosen tiles.
m5_r is each exposure's depth from its image headers (field_layout.m5). Evaluation 1 used the inventory's m5V,
a placeholder for most 40 s VR exposures, which hid that f199-02 was 0.7 mag shallower than f217-01.
P1 uses the 500-800 AU window, P2 the mean of the 200-300 and 300-400 AU windows. The fakes' r range moves with
the limits (P2 limit - 1.0 to P1 limit + 2.5, as 23-27 was around 24.0 and 24.5). The criteria file is written
before any pixel is read and is hashed into each plan's freeze.
"""
import argparse
import hashlib
import json
from pathlib import Path
import sys

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
ROOT = HERE.parents[1]
PLANS = HERE/"plans"
OUT = ROOT/"data/x2_shortstack"
REFERENCE = PLANS/"f217_validation_1.json"
SPANS = [("200-300 AU", 200, 300, 4), ("300-400 AU", 300, 400, 8), ("400-500 AU", 400, 500, 16),
         ("500-800 AU", 500, 800, 28)]
MIN_FAKES = 30       # a criterion with fewer fakes cannot be passed


def depth(plan):
    layout = json.loads((ROOT/plan["layout"]).read_text())
    rows = layout["rows"]
    tiles = {t["name"]: t for t in layout["tiles"]}
    out = {}
    for w in plan["windows"]:
        vals = []
        for name in plan["tiles"]["chosen"]:
            m5 = np.array([rows[k]["m5_r"] for k in tiles[name]["exposures"] if rows[k]["night"] <= w["last_night"]])
            vals.append(23 + 1.25*np.log10(np.sum(10**(0.8*(m5 - 23)))) if len(m5) else -np.inf)
        out[w["band"]] = float(np.median(vals))
    return out


def limits(plan, ref):
    d, r = depth(plan), depth(ref)
    p1 = 24.5 + d["500-800 AU"] - r["500-800 AU"]
    p2 = 24.0 + (d["200-300 AU"] + d["300-400 AU"] - r["200-300 AU"] - r["300-400 AU"])/2
    return dict(depth=d, reference_depth=r, P1_r_max=round(p1, 2), P2_r_max=round(p2, 2))


def write_plan(name, field, chunk, first, index):
    """Draft plan with the windows from the chunk's layout (the chunk holds only the window's exposures)."""
    layout = json.loads((OUT/f"layout_{field}_{chunk}.json").read_text())
    nights = pd.to_datetime(layout["nights"])
    start = pd.Timestamp(first)
    windows = [dict(band=b, lo=lo, hi=hi, last_night=str(nights[nights <= start + pd.Timedelta(days=sp)].max().date()))
               for b, lo, hi, sp in SPANS]
    plan = json.loads(REFERENCE.read_text())
    for k in ("freeze_history",):
        plan.pop(k, None)
    plan.update(name=f"{name}_{field}", written="2026-12-17", field=field, chunk=chunk,
                layout=f"data/x2_shortstack/layout_{field}_{chunk}.json",
                status=f"evaluation {name}; draft until field_validate.py freeze; no {field} pixels read before freezing",
                question="Does the validated x2_shortstack search (code unchanged since the f217-01 validation) reach "
                         "the depth its records predict on a fresh field?",
                windows=windows, evaluation=name, outputs=f"data/x2_shortstack/{name}_{field}/ (local only)")
    plan["tiles"] = dict(plan["tiles"], seed=26121700 + index, chosen=[], eligible=None,
                         rule=f"Draw 2 tiles without replacement, numpy default_rng({26121700 + index}).choice over "
                              "the names, sorted, of layout tiles whose centre has >=7 exposures on >=3 nights in each "
                              "window below. Chosen from header coverage only.")
    plan["window_rules"] = (f"Exposures of the tile from {first} to last_night (the folder holds only bands r, i, z, VR "
                            f"from {first} to the last window night). A window is scanned only with >=7 exposures on >=3 "
                            "nights and its midpoint within 30 deg of opposition. A trial needs >=7 valid samples on "
                            ">=3 nights. Window chosen from records only: ranked by stack depth among starts where "
                            ">=50% of the field qualifies in all four windows.")
    plan["fakes"] = dict(plan["fakes"], seed_rule="26121800 + 10*tile_index + k for k=1..4 (field_validate.run, "
                         "unchanged: the same seeds as validation, drawn on a different field and times)",
                         reference_epoch=f"midpoint of the tile's exposures in the window")
    plan["pass_criteria"] = dict(
        P1="Fakes at 400-800 AU with r <= P1_r_max: recovered fraction >= 0.80, both tiles pooled",
        P2="Fakes at 200-400 AU with r <= P2_r_max: recovered fraction >= 0.80, both tiles pooled",
        limits=f"plans/{name}_criteria.json (field_evaluate.py criteria, records only)",
        pass_=f"P1 and P2, each with >= {MIN_FAKES} fakes; the evaluation passes only if every field passes",
        reported_without_threshold=plan["pass_criteria"]["reported_without_threshold"],
        note="field_validate.py report prints P1 and P2 at the validation limits 24.5 and 24.0; those are reported "
             "only. The verdict is field_evaluate.py verdict.")
    path = PLANS/f"{name}_{field}.json"
    if path.exists():
        raise SystemExit(f"{path} exists")
    path.write_text(json.dumps(plan, indent=2) + "\n")
    print(path, windows)


def plans_of(name):
    return sorted(p for p in PLANS.glob(f"{name}_f*.json"))


def criteria(name):
    ref = json.loads(REFERENCE.read_text())
    out = {}
    for p in plans_of(name):
        plan = json.loads(p.read_text())
        if not plan["tiles"]["chosen"]:
            raise SystemExit(f"{p.name}: choose tiles first")
        if (OUT/plan["name"]/"freeze.json").exists():
            raise SystemExit(f"{p.name} is already frozen")
        lim = limits(plan, ref)
        lim["r_mag"] = [round(lim["P2_r_max"] - 1.0, 2), round(lim["P1_r_max"] + 2.5, 2)]
        plan["fakes"]["r_mag"] = lim["r_mag"]
        plan["fakes"]["r_mag_rule"] = ("P2_r_max - 1.0 to P1_r_max + 2.5, the validation's 23-27 around its limits 24.0 and "
                                       "24.5, so each criterion holds about as many fakes as in validation")
        p.write_text(json.dumps(plan, indent=2) + "\n")
        out[plan["field"]] = dict(plan=p.name, **lim)
    path = PLANS/f"{name}_criteria.json"
    if path.exists():
        raise SystemExit(f"{path} exists")
    path.write_text(json.dumps(dict(evaluation=name, min_fakes=MIN_FAKES, recovery=0.8, fields=out), indent=2) + "\n")
    print(json.dumps(out, indent=1))


def freeze(name):
    import field_validate
    sha = lambda p: hashlib.sha256(Path(p).read_bytes()).hexdigest()  # noqa: E731
    crit = PLANS/f"{name}_criteria.json"
    for p in plans_of(name):
        plan = json.loads(p.read_text())
        field_validate.freeze(p)
        f = OUT/plan["name"]/"freeze.json"
        fz = json.loads(f.read_text())
        fz.update(criteria=str(crit.relative_to(ROOT)), criteria_sha256=sha(crit),
                  evaluate_code={str(q.relative_to(ROOT)): sha(q) for q in (Path(__file__), HERE/"field_fetch.py")})
        f.write_text(json.dumps(fz, indent=1))


def verdict(name):
    crit = json.loads((PLANS/f"{name}_criteria.json").read_text())
    sha = hashlib.sha256((PLANS/f"{name}_criteria.json").read_bytes()).hexdigest()
    res = {}
    for field, c in crit["fields"].items():
        plan = json.loads((PLANS/c["plan"]).read_text())
        fz = json.loads((OUT/plan["name"]/"freeze.json").read_text())
        if fz.get("criteria_sha256") != sha:
            raise SystemExit(f"{field}: criteria file changed since the freeze")
        fakes = json.loads((OUT/plan["name"]/"report.json").read_text())["per_fake"]
        r = {}
        for k, lo, hi, mag in (("P1", 400, 800, c["P1_r_max"]), ("P2", 200, 400, c["P2_r_max"])):
            sel = [f for f in fakes if lo <= f["d"] < hi and f["mag"] <= mag]
            got = sum(bool(f["found"]) for f in sel)
            r[k] = dict(r_max=mag, recovered=got, fakes=len(sel),
                        passed=len(sel) >= crit["min_fakes"] and got >= crit["recovery"]*len(sel))
        r["passed"] = r["P1"]["passed"] and r["P2"]["passed"]
        res[field] = r
    res["passed"] = all(v["passed"] for v in res.values())
    (OUT/f"{name}_verdict.json").write_text(json.dumps(res, indent=1))
    print(json.dumps(res, indent=1))


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("action", choices=("plan", "criteria", "freeze", "verdict"))
    ap.add_argument("args", nargs="*")
    a = ap.parse_args()
    if a.action == "plan":
        name, field, chunk, first, index = a.args
        write_plan(name, field, chunk, first, int(index))
    else:
        dict(criteria=criteria, freeze=freeze, verdict=verdict)[a.action](*a.args)


if __name__ == "__main__":
    main()
