"""Build independent map sets for each frozen E1 candidate and phase."""

import hashlib
import os
import shutil
import subprocess
import sys

import numpy as np
from cross_archive import RAW, ROOT, read, save
from v9_search import SOURCE


def inputs(plan):
    for key, _, _, want in plan:
        for _, ext in want:
            for kind in ("img", "dqm"):
                yield RAW / f"{key}_{ext}_{kind}.fits"


def build(job, stage):
    manifest = ROOT / f"{job['name']}_{stage}.json"
    cfg = read(manifest)
    folder = ROOT / job["name"] / stage
    raw = folder / "raw"
    code = folder / "code"
    dest = folder / "nightly.npz"
    marker = folder / "maps.json"
    raw.mkdir(exist_ok=True, parents=True)
    params = (*job["point"], job["ref"] - 22, job["ref"] + 22, str(raw))
    settings = f"""RA, DEC, LO, HI, RAW_DIR = {params!r}
OUT = {str(folder)!r}
BLOCK = 1
MAP_ORIGIN = {cfg["origin"]!r}
MAP_EXTENT = {cfg["extent"]!r}
"""
    signature = hashlib.sha256(settings.encode() + manifest.read_bytes())
    for file in sorted(SOURCE.glob("*.py")):
        signature.update(file.read_bytes())
    driver = SOURCE.parent.parent / "v10_process.py"
    for name in (
        "v10_process.py",
        "v10_prep_gpu.py",
        "v10_prep.m",
        "v10_prep.metal",
        "v10_interpolate.c",
    ):
        signature.update(driver.with_name(name).read_bytes())
    for src in inputs(cfg["plan"]):
        stat = src.stat()
        signature.update(str((src.name, stat.st_size, stat.st_mtime_ns)).encode())
        path = raw / src.name
        if path.resolve() != src.resolve():
            path.symlink_to(src.resolve())
    token = signature.hexdigest()
    if (
        marker.exists()
        and dest.exists()
        and read(marker) == [token, dest.stat().st_size]
    ):
        return dest, cfg["origin"]
    if shutil.disk_usage(".").free < 25_000_000_000:
        raise RuntimeError("disk reserve")
    print("Building", folder, flush=True)
    marker.unlink(missing_ok=True)
    save(raw / "plan.json", cfg["plan"])
    shutil.copytree(
        SOURCE, code, dirs_exist_ok=True, ignore=shutil.ignore_patterns("__pycache__")
    )
    (code / "fields.py").write_text(settings)
    with (folder / "prepare.log").open("w") as log:
        subprocess.run(
            [sys.executable, "-B", str(driver), str(code / "s2_process.py")],
            check=True,
            stdout=log,
            stderr=subprocess.STDOUT,
            env=dict(os.environ, S2_PREP_THREADS="3"),
        )
    with np.load(dest) as z:
        if (
            read(folder / "fakes.json")
            or float(z["ref"]) != job["ref"]
            or np.any(abs(z["mjd"] - job["ref"]) < 180)
        ):
            raise ValueError("invalid follow-up maps")
        if not all(np.isfinite(z[k]).all() for k in ("psi", "phi")):
            raise ValueError("invalid weights")
    save(marker, [token, dest.stat().st_size])
    return dest, cfg["origin"]
