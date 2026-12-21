"""Paired density diagnostic on retired E1 t+03-02. Run with --limit 15 or --limit 150.

One object per realization of the original three-season tile. Reuse the actual
night runner, including anti-parallax, indexed shuffles, early stop and merge.
No results from other tiles are read. Check the two raw sources before use.
"""
import argparse
import hashlib
import json
import math
import tempfile
import time
from pathlib import Path
from unittest.mock import patch

import numpy as np

import multiseason_search_v17 as night

t5 = night.t5
SEED = 20261216
BENCH = night.HOME.parent / "bench"
REFERENCE = BENCH / "v17_misses_dz0j5bvj"
OUT = BENCH / "v17_single_e1_t+03-02_20261216"


def hook(target):
    """Reproduce the dense realization's CCD RNG stream through target.

    Earlier stamps go to a private scratch array. Never change the PSF library,
    WCS input vector or order of Poisson draws. Later stamps can be skipped.
    """
    template = night.bp.HOOK_TEMPLATE
    for before, after in [
        ("if not np.any(in_ccd):", f"if not in_ccd[{target}]:"),
        ("    for i in range(len(_FAKES)):",
         f"    scratch = np.zeros_like(data)\n    for i in range({target+1}):"),
        ("if render_star_stamp(\n            data,", f"if render_star_stamp(\n            data if i == {target} else scratch,"),
        ("            injected += 1", f"            injected += int(i == {target})"),
        ("for fid, code in dq_hits.items():", f"for fid, code in dq_hits.items():\n            if fid != {target}: continue"),
    ]:
        if template.count(before) != 1:
            raise RuntimeError(f"Unexpected injection hook near {before}")
        template = template.replace(before, after)
    return template


def matches(fake, peaks):
    return any(math.hypot(p["e0"] - fake["e0"], p["n0"] - fake["n0"]) < t5.MATCH_ARCSEC for p in peaks)


def one(row, fake):
    target = fake["id"]
    build = night.build_maps
    stats = {}
    def inject(*args, **kwargs):
        paths = build(*args, **kwargs, fixture_seed=SEED)
        audit = t5.fake_rows((SEED,), light_time=True)[target]
        for key in ("id", "e0", "n0", "mag_r", "dist_au", "nights_all", "nights_on_ccd", "seasons"):
            if fake[key] != audit[key]:
                raise RuntimeError(f"Unpaired {key}: {fake[key]} vs {audit[key]}")
        for layer in t5.LAYERS:
            folder = t5.ROOT / f"round_{SEED}" / layer
            logs = json.loads((folder / "psf_summary.json").read_text())["per_ccd"]
            if any(c["injected"] not in (0, 1) for c in logs):
                raise RuntimeError("multiple stamps per CCD")
            stats[layer] = sum(c["injected"] for c in logs)
        return paths

    with tempfile.TemporaryDirectory(dir=OUT) as tmp, patch.object(night, "HOME", Path(tmp) / "base"), \
            patch.object(night.bp, "HOOK_TEMPLATE", hook(target)), patch.object(night, "build_maps", inject):
        result = night.search(row, fast=True)
    return dict(id=target, hit=matches(fake, result["found"]), stamps=stats,
                detections=len(result["found"]), **{k:result[k] for k in
                ("cutoff", "cutoff_lower_bound", "controls_run", "early_stopped", "seconds", "best")})


def report(rows):
    print(f"{len(rows)} paired, {sum(r['hit'] for r in rows)} recovered, "
          f"{sum(r['early_stopped'] for r in rows)} stopped early", flush=True)
    for col in ("packed", "clean_controls"):
        print(col, sum(r[col] for r in rows), "gains", sum(r["hit"] and not r[col] for r in rows),
              "losses", sum(r[col] and not r["hit"] for r in rows), flush=True)


def main(limit, report_only):
    data = json.loads((REFERENCE / "scores.json").read_text())
    clean = json.loads((REFERENCE / "clean.json").read_text())
    row = data["row"]
    if (row["field"], row["tile"], row["seasons"]) != ("e1", "t+03-02", 3):
        raise ValueError("wrong tile")
    night.use(row)
    mjd = np.array(data["mjd"])
    truth = data["truth"]
    if [r["id"] for r in truth] != list(range(150)):
        raise ValueError("unexpected injection IDs")
    baseline = {}
    for col, thr, expected in [("packed", data["thr"], 115), ("clean_controls", clean["thr"], 118)]:
        peaks = night.merge([c for c in data["real"] if c["score"] > thr], mjd)
        baseline[col] = [matches(f, peaks) for f in truth]
        if sum(baseline[col]) != expected:
            raise RuntimeError("dense benchmark changed")
    OUT.mkdir(exist_ok=True)
    rows = []
    order = np.random.default_rng(SEED).permutation(150).tolist()
    fingerprint = hashlib.sha256(Path(__file__).read_bytes() + night.bp.HOOK_TEMPLATE.encode()
                                 + Path(night.__file__).read_bytes()).hexdigest()
    # A report can read a homogeneous historical run. Resuming still
    # requires the current code to match every completed case.
    saved_code = None
    for i in order[:limit]:
        dest = OUT / f"single_{i:03}.json"
        if dest.exists():
            r = json.loads(dest.read_text())
            if saved_code is None:
                saved_code = r["code"]
            if r["id"] != i or r["code"] != saved_code or (not report_only and saved_code != fingerprint):
                raise RuntimeError("incompatible saved run")
        elif report_only:
            continue
        else:
            night.check_disk_reserve(24_000_000_000)
            print(time.strftime("%H:%M:%S"), "starting", len(rows)+1, "id", i, flush=True)
            r = one(row, truth[i])
            r.update(code=fingerprint, **{col:v[i] for col,v in baseline.items()})
            part = dest.with_suffix(".part")
            part.write_text(json.dumps(r, indent=2)+"\n")
            part.replace(dest)
            print("hit", r["hit"], "controls", r["controls_run"], "seconds", r["seconds"], flush=True)
        rows.append(r)
        if not report_only and len(rows) % 15 == 0:
            report(rows)
    if report_only and saved_code and saved_code != fingerprint:
        print("Historical results from earlier code")
    report(rows)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--limit", type=int, default=150, choices=range(1,151), metavar="N")
    parser.add_argument("--report", action="store_true")
    args = parser.parse_args()
    main(args.limit, args.report)
