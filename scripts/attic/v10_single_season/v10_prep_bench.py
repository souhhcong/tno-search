"""Replay V10 discovery preparation into isolated directories."""

import argparse
import filecmp
import json
import os
import shutil
import subprocess
import sys
import time
from pathlib import Path
sys.path.insert(0, str(next(p for p in Path(__file__).resolve().parents if p.name == "scripts")))
import codepaths; codepaths.add()  # noqa: E401,E402

from v9_search import SOURCE
from v10_prepare import FIELDS, discovery

FIELDS = {**FIELDS, "s1": 20270121}


def original(tile):
    seed = FIELDS[tile]
    if tile == "s1":
        return Path("data/decam_single_season/v9/strict/accuracy_s1_20270121/seed_20270121")
    return discovery(tile, seed)


OUT = Path("data/decam_single_season/v10_1")


def replay(tile, mode):
    if shutil.disk_usage(".").free < 25_000_000_000:
        raise RuntimeError("disk reserve")
    seed = FIELDS[tile]
    ref = original(tile)
    folder = OUT / tile / mode
    code = folder / "code"
    shutil.copytree(
        SOURCE, code, dirs_exist_ok=True, ignore=shutil.ignore_patterns("__pycache__")
    )
    (code / "fields.py").write_text(
        (ref.parent / "code/fields.py").read_text() + f"\nOUT={str(folder)!r}\n"
    )
    path = folder / f"seed_{seed}"
    start = time.monotonic()
    with (folder / "process.log").open("w") as log:
        subprocess.run(
            [
                sys.executable,
                "-B",
                "scripts/common/v10_process.py",
                str(code / "s2_process.py"),
                "--seed",
                str(seed),
                "--fakes",
                "120",
            ],
            env=dict(os.environ, S2_PREP_THREADS="3", V10_PREP=mode),
            stdout=log,
            stderr=subprocess.STDOUT,
            check=True,
        )
    wall = time.monotonic() - start
    (folder / "wall.json").write_text(json.dumps(wall))
    print(tile, mode, round(wall, 2), flush=True)
    print(json.loads((path / "profile.json").read_text())["seconds"], flush=True)


def verify(tile):
    seed = FIELDS[tile]
    ref = original(tile)
    base = OUT / tile
    cpu, metal = [base / mode / f"seed_{seed}" for mode in ("cpu", "metal")]

    def same(a, b):
        if not filecmp.cmp(a, b, shallow=False):
            raise ValueError(f"nonidentical outputs {a} {b}")

    maps = "nightly_fakes120.npz"
    for name in [maps, "fakes.json"]:
        same(cpu / name, ref / name)
        same(cpu / name, metal / name)
    print(tile, "exact maps and injection inputs", flush=True)
    for step, filename in [("stack", "candidates"), ("evaluate", "evaluation")]:
        with (metal / (step + ".log")).open("w") as log:
            subprocess.run(
                [
                    sys.executable,
                    "-B",
                    str(metal.parent / "code" / f"s2_{step}.py"),
                    str(metal / maps),
                ],
                env=dict(os.environ, S2_THREADS="8"),
                check=True,
                stdout=log,
                stderr=subprocess.STDOUT,
            )
        file = filename + "_wide_nightly_fakes120.json"
        same(metal / file, ref / file)
    results = json.loads((metal / file).read_text())["recovery"]
    summary = dict(
        injected=len(results),
        recovered=sum(r["recovered"] for r in results),
        tracks=sum(r["track_recovered"] for r in results),
    )
    print(tile, "exact candidates and recovery", summary, flush=True)
    (base / "verified.json").write_text(json.dumps(summary, indent=2))


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("mode", choices=["cpu", "metal", "verify"])
    p.add_argument("--tile", choices=FIELDS)
    a = p.parse_args()
    for tile in FIELDS:
        if not a.tile or a.tile == tile:
            if a.mode == "verify":
                verify(tile)
            else:
                replay(tile, a.mode)
