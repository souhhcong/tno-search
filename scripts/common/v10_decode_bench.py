"""Time full V10 preparation per decoder and worker count, checking every map.

Each run is a fresh process on cached exposures. Runs are interleaved and the
first round is discarded, so all measured runs see a warm disk cache.
"""

import argparse
import filecmp
import json
import os
import re
import shutil
import statistics
import subprocess
import sys
import time
from pathlib import Path
sys.path.insert(0, str(next(p for p in Path(__file__).resolve().parents if p.name == "scripts")))
import codepaths; codepaths.add()  # noqa: E401,E402

from v9_search import SOURCE
from v10_prep_bench import FIELDS, original

OUT = Path("data/decam_single_season/v10_2")


def run(tile, decoder, threads, device):
    if shutil.disk_usage(".").free < 25_000_000_000:
        raise RuntimeError("disk reserve")
    seed, ref = FIELDS[tile], original(tile)
    folder = OUT / tile / f"{device}_{decoder}_{threads}"
    code = folder / "code"
    shutil.copytree(
        SOURCE, code, dirs_exist_ok=True, ignore=shutil.ignore_patterns("__pycache__")
    )
    (code / "fields.py").write_text(
        (ref.parent / "code/fields.py").read_text() + f"\nOUT={str(folder)!r}\n"
    )
    cmd = ["/usr/bin/time", "-l", sys.executable, "-B", "scripts/common/v10_process.py"]
    cmd += [str(code / "s2_process.py"), "--seed", str(seed), "--fakes", "120"]
    env = dict(
        os.environ,
        S2_PREP_THREADS=str(threads),
        V10_PREP=device,
        V10_DECODE=decoder,
    )
    start = time.monotonic()
    with (folder / "process.log").open("w") as log:
        subprocess.run(cmd, env=env, stdout=log, stderr=subprocess.STDOUT, check=True)
    wall = time.monotonic() - start
    text = (folder / "process.log").read_text()
    path = folder / f"seed_{seed}"
    for name in ("nightly_fakes120.npz", "fakes.json"):
        if not filecmp.cmp(path / name, ref / name, shallow=False):
            raise ValueError(f"nonidentical output {path / name}")
    profile = json.loads((path / "profile.json").read_text())
    if (profile["device"], profile["decoder"]) != (device, decoder):
        raise ValueError("unexpected fallback")
    return dict(
        wall=wall,
        exposures=profile["seconds"]["exposures_wall"],
        decode=sum(v for k, v in profile["seconds"].items() if "decode" in k),
        # macOS footprint counts compressed memory, unlike resident size.
        peak_gb=int(re.search(r"(\d+)\s+peak memory footprint", text)[1]) / 1e9,
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--tiles", nargs="+", choices=FIELDS, default=list(FIELDS)[:2])
    p.add_argument("--device", default="metal", choices=["metal", "cpu"])
    p.add_argument("--rounds", type=int, default=3)
    p.add_argument("--arms", nargs="+", default=["astropy:3", "native:3"])
    p.add_argument("--name", default="bench")
    a = p.parse_args()
    results = {}
    for n in range(a.rounds + 1):
        for tile in a.tiles:
            for arm in a.arms if n % 2 else a.arms[::-1]:
                decoder, threads = arm.split(":")
                r = run(tile, decoder, int(threads), a.device)
                print(n, tile, arm, {k: round(v, 2) for k, v in r.items()}, flush=True)
                if n:
                    results.setdefault(f"{tile} {arm}", []).append(r)
    (OUT / f"{a.name}.json").write_text(json.dumps(results, indent=1))
    print("\nmedian of", a.rounds)
    for k, rows in results.items():
        med = {m: round(statistics.median(r[m] for r in rows), 2) for m in rows[0]}
        print(k, med, "wall range", [round(f(r["wall"] for r in rows), 2) for f in (min, max)])
