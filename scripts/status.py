"""Where the project stands, read from the result files. Check before heavy work or changing active code.

    python3 scripts/status.py          # jobs, disk, newest tests, searches
    python3 scripts/status.py --all    # every validation and evaluation

It only reads, needs no packages and does not touch the GPU, so it is safe while a search runs.
"code changed" means a file differs from the copy recorded when the test was frozen. Freezes do not
list every file a version uses, so "code unchanged" covers the listed files only.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import re
import shutil
import subprocess
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
FLOOR_GB = 20.0
SHOWN = 4


def load(path: Path):
    try:
        return json.loads(path.read_text())
    except (OSError, ValueError):
        return None


def parse_jobs(text: str, own: int) -> list[tuple[int, str, str]]:
    """Project Python programs in `ps -axo pid=,etime=,command=` output."""
    jobs = []
    for line in text.splitlines():
        parts = line.split(None, 2)
        if len(parts) < 3 or int(parts[0]) == own:
            continue
        words = parts[2].split()
        if "python" not in Path(words[0]).name.lower():
            continue
        if not re.search(r"(^|[\s/])scripts[/.]|\bunittest\b", parts[2]):
            continue
        if "progress.py" in parts[2]:  # the web page only reads
            continue
        jobs.append((int(parts[0]), parts[1], " ".join(w for w in words[1:] if w not in ("-B", "-I")).replace(f"{ROOT}/", "")))
    return jobs


def jobs() -> list[tuple[int, str, str]]:
    out = subprocess.run(["ps", "-axo", "pid=,etime=,command="], capture_output=True, text=True, check=True).stdout
    return parse_jobs(out, os.getpid())


def code_path(root: Path, rel: str) -> Path:
    """Resolve a pre-regroup name only if the destination is unambiguous."""
    path = root / rel
    if path.is_file():
        return path
    old = Path(rel).relative_to("scripts")
    if old.parts[0] == "bench":
        old = old.relative_to("bench")
        groups = ("decam_multi_season", "common")
    else:
        groups = ("common", "decam_multi_season")
    matches = [root / "scripts" / g / old for g in groups if (root / "scripts" / g / old).is_file()]
    return matches[0] if len(matches) == 1 else path


def changed_files(freeze: dict, root: Path) -> tuple[list[str], int]:
    """Frozen code files that now differ or are gone, and how many were frozen."""
    frozen = {}
    for value in freeze.values():
        if isinstance(value, dict):
            frozen |= {k: v for k, v in value.items() if k.startswith("scripts/") and isinstance(v, str)}
    # Field validation records paths relative to scripts in its code table.
    code = freeze.get("code")
    if isinstance(code, dict):
        frozen.update({f"scripts/{k}": v for k, v in code.items()
                       if k.startswith(("common/", "decam_multi_season/")) and isinstance(v, str)})
    bad = []
    for rel, want in sorted(frozen.items()):
        path = code_path(root, rel)
        if not path.is_file() or hashlib.sha256(path.read_bytes()).hexdigest() != want:
            bad.append(rel)
    return bad, len(frozen)


def outcome(report: dict) -> tuple[bool | None, list[str]]:
    """Whether a test passed, and the checks it failed."""
    verdict = report.get("verdict") or {}
    checks = verdict.get("checks") or report.get("criteria") or {}
    passed = verdict.get("passed", report.get("pass", report.get("passed")))
    return passed, [k for k, ok in checks.items() if ok is False]


def fakes(report: dict) -> str:
    """Fakes found by the baseline and by the new version, where the report has both."""
    paired = report.get("paired")
    if isinstance(paired, dict) and all(isinstance(paired.get(b), dict) and
                                        {"base", "new", "fakes"} <= paired[b].keys() for b in ("main", "near")):
        return ", ".join(f"{b} {paired[b]['base']} -> {paired[b]['new']} of {paired[b]['fakes']}"
                         for b in ("main", "near"))
    row = report.get("pooled") or report.get("vs_v10_far_5") or {}
    if {"base", "new", "fakes"} <= row.keys():
        summary = f"{row['base']} -> {row['new']} of {row['fakes']} fakes"
        if report.get("version") == "v18":
            summary = f"250–2000 AU vs v10 {summary}"
            for name, groups in report.get("against", {}).items():
                if near := groups.get("near"):
                    summary += f", 180–250 AU vs {name} {near['base']} -> {near['new']} of {near['fakes']}"
        return summary
    return ""


def tests(root: Path) -> list[dict]:
    """Every frozen validation and evaluation, newest first."""
    rows = []
    for path in (root / "data" / "decam_multi_season" / "bench").glob("*/freeze.json"):
        folder = path.parent
        if not folder.name.startswith(("validate_", "evaluate_", "holdout_")):
            continue
        freeze, report = load(path) or {}, load(folder / "report.json")
        changed, total = changed_files(freeze, root)
        row = dict(name=folder.name, changed=changed, frozen=total, done=report is not None, git=freeze.get("git"))
        if report is None:
            row["time"] = path.stat().st_mtime
            row["tiles"] = (len(list(folder.glob("*/report.json"))), len(freeze.get("tiles") or [1]))
            tiles = freeze.get("tiles")
            if isinstance(tiles, dict) and tiles and all(isinstance(v, dict) and
                    {"main", "near", "context"} <= v.keys() for v in tiles.values()):
                done = sum(all((folder / tile / f"{arm}_{seed}.json").is_file()
                               for seed in [0, *spec["main"], *spec["near"]] for arm in ("tile", "field"))
                           for tile, spec in tiles.items())
                row["tiles"] = (done, len(tiles))
        else:
            row["time"] = (folder / "report.json").stat().st_mtime
            row["passed"], row["failed"] = outcome(report)
            row["fakes"] = fakes(report)
        rows.append(row)
    return sorted(rows, key=lambda r: -r["time"])


def searches(root: Path) -> list[tuple[str, int, int]]:
    """(folder, tiles with a result, tiles planned) for each multi-season night search."""
    rows = []
    for path in sorted((root / "data" / "decam_multi_season").glob("multiseason*/tiles.json")):
        plan = load(path) or []
        done = sum((path.parent / f"{t['field']}_{t['tile']}" / "result.json").is_file() for t in plan)
        rows.append((path.parent.name, done, len(plan)))
    return rows


def show_test(row: dict) -> None:
    when = time.strftime("%d %b %H:%M", time.localtime(row["time"]))
    if not row["done"]:
        state = f"NO REPORT YET, {row['tiles'][0]} of {row['tiles'][1]} tiles done"
    else:
        state = {True: "passed", False: "FAILED"}.get(row["passed"], "no verdict")
        if row["failed"]:
            state += f" ({', '.join(row['failed'])})"
    print(f"  {when}  {row['name']}: {state}" + (f", {row['fakes']}" if row.get("fakes") else ""))
    if not row["frozen"]:
        git = row.get("git")
        if isinstance(git, dict) and git.get("head"):
            suffix = " (dirty)" if git.get("dirty") else ""
            print(f"      git {git['head'][:10]}{suffix}")
        else:
            print("      no code files recorded in the freeze")
    elif row["changed"]:
        names = ", ".join(row["changed"][:4]) + (" ..." if len(row["changed"]) > 4 else "")
        print(f"      changed or unresolved since freeze: {len(row['changed'])} of {row['frozen']} files: {names}")
    else:
        print(f"      code unchanged ({row['frozen']} listed files)")


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--all", action="store_true", help="show every validation and evaluation")
    a = ap.parse_args()

    try:
        running = jobs()
    except (OSError, subprocess.CalledProcessError) as exc:
        print(f"Running jobs unknown ({exc}). Verify before heavy work or editing active code.")
        running = None
    else:
        print("Running now" if running else "Running now: nothing")
    for pid, age, command in running or []:
        print(f"  {pid}  {age.strip()}  {command[:110]}")
    if running:
        print("  Do not edit code these use, or start other GPU or disk-heavy work beside them.")

    free = shutil.disk_usage(ROOT).free / 1e9
    print(f"\nDisk: {free:.1f} GB free, {free - FLOOR_GB:.1f} GB above the {FLOOR_GB:.0f} GB reserve")

    rows = tests(ROOT)
    shown = rows if a.all else rows[:SHOWN]
    print("\nHoldouts, validations and evaluations, newest first" + ("" if len(shown) == len(rows) else f" ({len(shown)} of {len(rows)}, --all for the rest)"))
    for row in shown:
        show_test(row)

    print("\nNight searches")
    for name, done, total in searches(ROOT):
        print(f"  data/decam_multi_season/{name}: {done} of {total} tiles have a result")

    print("\nRules: AGENTS.md. Results: docs/status.md. Live scripts: scripts/README.md")
    if running is None:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
