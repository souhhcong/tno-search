"""Build fresh paired native-image injections on the cached E1 footprints."""

import os
import shutil
import sys
from pathlib import Path
sys.path.insert(0, str(next(p for p in Path(__file__).resolve().parents if p.name == "scripts")))
import codepaths; codepaths.add()  # noqa: E401,E402

import logged
import v9_search as v9
from cross_archive import ROOT as CROSS
from cross_archive import read
from cross_maps import build

OUT = Path("data/decam_single_season/v10")
FIELDS = {"t-04+02": 20271201, "t+03+01": 20271202}
PROCESS = Path(__file__).with_name("v10_process.py")
STAGES = ("adjacent", "reserve")


def discovery(tile, seed):
    return OUT / f"{tile}_{seed}" / f"seed_{seed}"


def prepare(tile, seed):
    job = next(j for j in read(CROSS / "queue.json") if j["name"] == tile + "_0")
    raw = Path("data/common/field_runs/e1/tiles") / tile / "raw"
    v9.FIELDS[tile] = (*job["point"], 57680.0, 57724.0, str(raw))
    v9.ROOT = OUT
    for s in (seed, 0):
        folder = discovery(tile, s)
        tag = "nightly_fakes120" if s else "nightly"
        if not (folder / f"evaluation_wide_{tag}.json").exists():
            v9.run(
                f"{tile}_{s}",
                tile,
                s,
                process_driver=PROCESS,
                stack_driver=Path(__file__).with_name("v10_stack.py"),
            )
        if not s:
            continue
        for stage in STAGES:
            dest = folder / stage
            if (dest / "done").exists():
                continue
            src = build(job, stage)[0].parent
            if shutil.disk_usage(".").free < 25_000_000_000:
                raise RuntimeError("disk reserve")
            code = dest / "code"
            shutil.copytree(src / "code", code, dirs_exist_ok=True)
            cfg = code / "fields.py"
            cfg.write_text(cfg.read_text() + f"\nOUT = {str(dest)!r}\n")
            print("Injecting", dest, flush=True)
            logged.run(
                [
                    sys.executable,
                    "-B",
                    str(PROCESS),
                    str(code / "s2_process.py"),
                    "--fakes-file",
                    str(folder / "fakes.json"),
                ],
                dest / "prepare.log",
                env=dict(os.environ, S2_PREP_THREADS="6"),
            )
            if read(dest / "fakes.json") != read(folder / "fakes.json"):
                raise ValueError("inconsistent injection")
            (dest / "done").touch()


if __name__ == "__main__":
    for tile, seed in FIELDS.items():
        prepare(tile, seed)
