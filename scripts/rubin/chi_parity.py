"""Equivalence and speed of rubin_chi_gpu on real patches (exploratory, docs/rubin.md).

    .venv/bin/python -B -m scripts.rubin.chi_parity --step pos --patch 1767 1307 ...

Reruns each patch with the wider window and the GPU chi-square (survey_merge.run_patch) and compares its links and
shuffle results with the stored NumPy run in merge_win_dev/. Prints both run times.
"""
from __future__ import annotations

import argparse
import json
import time

from scripts.rubin import rubin_chi_gpu as C
from scripts.rubin import survey_merge as M
from scripts.rubin.survey_link import OUT


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--step", default="pos")
    ap.add_argument("--patch", type=int, nargs="+", required=True)
    a = ap.parse_args()
    col, plist = M.step_input(a.step)
    kw = M.step_kw(a.step)
    passed = True
    for idx in a.patch:
        p = next(q for q in plist if q["index"] == idx)
        old = json.loads((OUT / "merge_win_dev" / f"patch{idx:05d}_{a.step}.json").read_text())
        C.STATS.update(rows=0, rechecked=0, seeds=0, skipped=0)
        start = time.time()
        new = M.run_patch(col, p, "metal", shuffles=kw.get("shuffles", 0), near=kw.get("known", False), window="all")
        took = time.time() - start
        same = M.same_result(new, old)
        passed &= same
        print(f"patch {idx} {a.step}: {'same' if same else 'DIFFERENT'} links and shuffles; "
              f"{old.get('seconds')} s NumPy, {took:.1f} s GPU; rows {C.STATS["rows"]:,}, rechecked {C.STATS["rechecked"]:,}, seeds {C.STATS["seeds"]:,}, skipped {C.STATS["skipped"]:,}",
              flush=True)
    if not passed:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
