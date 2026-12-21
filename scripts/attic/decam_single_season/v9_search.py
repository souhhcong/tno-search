"""Offline single-box V9 search and reproducible benchmark. Run from project root."""

import argparse
import json
import os
import shutil
import sys
from pathlib import Path
sys.path.insert(0, str(next(p for p in Path(__file__).resolve().parents if p.name == "scripts")))
import codepaths; codepaths.add()  # noqa: E401,E402

import logged
from validated_search import FIELDS

FIELDS = dict(
    FIELDS,
    c1=(54.2743, -27.1116, 57680.0, 57724.0, "data/decam_single_season/v3/c1/raw"),
    c2=(54.2743, -29.0884, 57680.0, 57724.0, "data/decam_single_season/v4/c2/short/raw"),
    e1=(7.8744, -43.0096, 57680.0, 57724.0, "data/decam_single_season/v5/e1/raw"),
)
ROOT = Path("data/decam_single_season/v9/strict")
SOURCE = Path("scripts/common/v9/code")


def read(p):
    return json.loads(p.read_text())


def run(
    name, field, seed=0, cached=None, model=None, stack_driver=None, process_driver=None
):
    if not name or not all(c.isalnum() or c in "_+-" for c in name) or seed < 0:
        raise ValueError("use an unused simple name and nonnegative seed")
    folder = ROOT / name
    if shutil.disk_usage(".").free < 25_000_000_000:
        raise RuntimeError("disk reserve")
    cfg = FIELDS[field]
    if not cached:
        raw = Path(cfg[-1])
        for key, _, _, want in read(raw / "plan.json"):
            for _, ext in want:
                for kind in ("img", "dqm"):
                    p = raw / f"{key}_{ext}_{kind}.fits"
                    if not p.is_file():
                        raise FileNotFoundError(p)
    folder.mkdir(parents=True)
    code = folder / "code"
    shutil.copytree(SOURCE, code, ignore=shutil.ignore_patterns("__pycache__"))
    (code / "fields.py").write_text(
        f"RA, DEC, LO, HI, RAW_DIR = {cfg!r}\nOUT = {str(folder)!r}\nBLOCK = 1\n"
    )
    work = folder / f"seed_{seed}"
    work.mkdir()
    tag = "nightly_fakes120" if seed else "nightly"
    maps = work / (tag + ".npz")
    (work / "input.json").write_text(
        json.dumps(
            {"field": field, "config": cfg, "seed": seed, "tag": tag, "cached": cached}
        )
    )

    def step(cmd, *args):
        hook = {"stack": stack_driver, "process": process_driver}.get(cmd)
        driver = [str(hook)] if hook else []
        logged.run(
            [sys.executable, "-B", *driver, str(code / f"s2_{cmd}.py"), *args],
            work / (cmd + ".log"),
            # The V10 driver decodes without the GIL, so it can use more workers.
            env=dict(
                os.environ,
                S2_THREADS="8",
                S2_PREP_THREADS="6" if process_driver else "3",
            ),
        )

    if cached:
        src = Path(cached)
        maps.symlink_to((src / maps.name).resolve(strict=True))
        shutil.copyfile(src / "fakes.json", work / "fakes.json")
    else:
        step("process", "--seed", str(seed), "--fakes", "120" if seed else "0")
    step("stack", str(maps))
    step("evaluate", str(maps))
    result = read(work / f"evaluation_wide_{tag}.json")
    print(
        name,
        sum(p["recovered"] for p in result["recovery"]),
        len(result["candidates"]),
        flush=True,
    )
    if model:
        from v9_rank import rank

        rank(work, model)
    return work


def suite():
    for tile in sorted(Path("data/decam_single_season/v9/speed").glob("t*")):
        src = next((tile / "new").glob("seed_*"))
        info = read(Path("data/common/field_runs/e1/tiles") / tile.name / "done.json")
        FIELDS[tile.name] = (
            info["ra"],
            info["dec"],
            57680.0,
            57724.0,
            str(tile / "raw"),
        )
        yield "e1_" + tile.name, tile.name, int(src.name[5:]), str(src)
    for field, seeds in [
        ("x1", (20270101, 20270102)),
        ("c1", (20270101, 20270102)),
        ("x2", (20270105, 20270106)),
        ("c2", (20270107, 20270108)),
    ]:
        for seed in seeds:
            yield field + "_" + str(seed), field, seed, None
        yield field + "_clean", field, 0, None


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("field", choices=[*FIELDS, "benchmark"])
    parser.add_argument("name", nargs="?")
    parser.add_argument(
        "--seed", type=int, default=0, help="positive seed injects 120 bound movers"
    )
    parser.add_argument("--model", type=Path)
    args = parser.parse_args()
    if args.field == "benchmark":
        for name, field, seed, cached in suite():
            if not list((ROOT / name / f"seed_{seed}").glob("evaluation_wide_*.json")):
                run(name, field, seed, cached)
    else:
        model = args.model or Path("scripts/common/v9/model.json")
        if not model.is_file():
            parser.error("model missing, run benchmark and train first")
        run(args.name, args.field, args.seed, model=model)
