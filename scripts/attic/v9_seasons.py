"""Paired E1 development data for optional cross-season ranking."""

import json
import os
import shutil
import subprocess
import sys
from pathlib import Path

from v9_search import FIELDS, ROOT, read, run


def paired(tile, seed):
    field = Path("data/field_runs/e1/tiles") / tile
    d = read(field / "done.json")
    FIELDS[tile] = (d["ra"], d["dec"], 57680.0, 57724.0, str(field / "raw"))
    name = f"pair_{tile}_{seed}"
    arm = ROOT / name / f"seed_{seed}"
    if not arm.exists():
        run(name, tile, seed)
    tag = read(arm / "input.json")["tag"]
    if not (arm / f"evaluation_wide_{tag}.json").exists():
        raise RuntimeError("incomplete discovery search")
    season = arm / "season"
    if (season / "done").exists():
        return
    raw = season / "raw"
    raw.mkdir(parents=True, exist_ok=True)
    plan = []
    for cache in ("seasons", "august"):
        src = Path("data/candidate_a") / cache
        for row in read(src / "plan.json"):
            assert abs(row[1]["mjd_obs"] - 57702) > 180
            for _, ext in row[3]:
                for kind in ("img", "dqm"):
                    fn = f"{row[0]}_{ext}_{kind}.fits"
                    if not (raw / fn).is_symlink():
                        (raw / fn).symlink_to((src / fn).resolve(strict=True))
            plan.append(row)
    (raw / "plan.json").write_text(json.dumps(plan))
    code = season / "code"
    shutil.copytree(arm.parent / "code", code, dirs_exist_ok=True)
    cfg = (*FIELDS[tile][:4], str(raw))
    (code / "fields.py").write_text(
        f"RA, DEC, LO, HI, RAW_DIR = {cfg!r}\nOUT = {str(season)!r}\nBLOCK = 1\n"
    )
    with (season / "process.log").open("w") as stream:
        subprocess.run(
            [
                sys.executable,
                "-B",
                str(code / "s2_process.py"),
                "--fakes-file",
                str(arm / "fakes.json"),
            ],
            env=dict(os.environ, S2_PREP_THREADS="2"),
            stdout=stream,
            stderr=subprocess.STDOUT,
            check=True,
        )
    (season / "done").touch()
    print("paired", tile, seed, flush=True)


if __name__ == "__main__":
    for tile, seed in [
        ("t+02+03", 20270103),
        ("t+03+03", 20270104),
        ("t+02+03", 0),
        ("t+03+03", 0),
    ]:
        paired(tile, seed)
