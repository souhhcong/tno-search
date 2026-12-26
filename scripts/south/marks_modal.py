"""Measures masked marks of whole exposures on Modal workers in US West; only the measurements come to this Mac.

    uv run --no-project --with modal==1.6.3 python -B scripts/south/marks_modal.py JOBS.json FOLDER MOST_GB

mark_jobs.py writes JOBS.json, a list of [key, "marks", picture's md5, its size, [chip, ...], mask's md5, its size]. For
each exposure a worker reads the header, then the mask, then the pictures of just the chips with marks, runs marks.py on
them and returns FOLDER/KEY_marks.npz. Workers, checks, retries and the way back are those of common/modal_ccds.py.
Exposures already in FOLDER are skipped, so the same command resumes a stopped run. Modal gets the worker code, public file
checksums and chip names, never a place on the sky.

MOST_GB caps what is read from the archive. A first try of everything must fit, as if all chips had marks; the rest is for
retries.
"""
from __future__ import annotations

import json
import re
import shutil
import subprocess
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "common"))
import modal_ccds as M  # noqa: E402

PACKAGES = "numpy==2.5.5", "scipy==1.18.1", "astropy==8.0.3"        # as on this Mac
CODE = "modal_ccds", "marks"
RESOURCES = dict(cpu=4, memory=6144, timeout=5400)      # MiB, s; one worker has M.STREAMS exposures in hand
MEASURE_S = 900                                         # longest that one exposure may take to measure


def validate(jobs: list) -> list:
    M.validate([[key, "img", md5, size, [[i, c] for i, c in enumerate(chips, 1)]] for key, _, md5, size, chips, _, _ in jobs])
    for key, kind, _, size, _, mask_md5, mask_size in jobs:
        if kind != "marks" or not size or not re.fullmatch("[a-f0-9]{32}", mask_md5) or type(mask_size) is not int or mask_size <= 0:
            raise ValueError(f"bad job {key}")
    return jobs


def most_read(job: list) -> int:
    """Bytes of the exposure if every chip has marks."""
    _, _, _, size, chips, _, mask_size = job
    return mask_size + (size * len(chips) // 60 if M.mode_of(job) == "hdus" else size)


def marks(step: str, *arguments) -> str:
    """Runs marks.py by itself, so that the exposures of a worker are measured side by side."""
    import marks as code

    got = subprocess.run([sys.executable, code.__file__, step, *map(str, arguments)], capture_output=True, text=True, timeout=MEASURE_S)
    if got.returncode:
        raise RuntimeError(f"marks.py {step}: {got.stderr[-200:]}")
    return got.stdout


def measured(job, ip, context, ns, times=None):
    """What M.worker does with a job: (bundle, index, bytes read)."""
    key, _, md5, size, chips, mask_md5, mask_size = job
    folder = M.PARTS / M.job_id(job)
    shutil.rmtree(folder, ignore_errors=True)       # left by a failed try
    folder.mkdir(parents=True)

    def fetch(kind: str, file_md5: str, file_size: int | None, want: list) -> int:
        bundle, index, got = M.fetch_one([key, kind, file_md5, file_size, want], ip, context, ns, times)
        M.unpack(bundle, index, folder)
        shutil.rmtree(bundle.parent)
        return got

    read = fetch("hdr", md5, None, [])
    header = json.loads((folder / f"{key}_hdr.json").read_text())
    number = {h.get("EXTNAME"): i for i, h in enumerate(header)}
    here = [[number[c], c] for c in chips if c in number]       # early exposures lack a chip or two
    if here:
        read += fetch("dqm", mask_md5, mask_size, here)
        with_marks = set(marks("marked", folder, key).split())
        if with_marks:
            read += fetch("img", md5, size, [x for x in here if x[1] in with_marks])
    out = folder / f"{key}_marks.npz"
    marks("measure", folder, key, out)
    for p in folder.glob("*.fits"):
        p.unlink()
    return (*M.bundle_up(job, folder, [out]), read)


def worker(index, q, volume, extractor_src, retry_bytes=None):
    return M.worker(index, q, volume, extractor_src, retry_bytes, measured)


def main(jobs_file: str, folder: str, most_gb: str) -> int:
    import modal

    jobs = [j for j in validate(json.loads(Path(jobs_file).read_text())) if not (Path(folder) / f"{j[0]}_marks.npz").is_file()]
    if not jobs:
        print("nothing left to do")
        return 0
    k = M.workers_for(jobs)
    spare = int(float(most_gb) * 1e9) - sum(map(most_read, jobs))
    if spare < 0:
        raise SystemExit(f"the first tries could read {-spare / 1e9:.1f} GB more than the cap")
    image = modal.Image.debian_slim().pip_install(*PACKAGES).add_local_python_source(*CODE)
    return M.run(M.order(jobs), Path(folder), k, spare // k, worker, image=image, **RESOURCES)


if __name__ == "__main__":
    sys.exit(main(*sys.argv[1:]))
