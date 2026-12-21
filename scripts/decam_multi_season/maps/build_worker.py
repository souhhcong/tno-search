"""Build the nightly maps of every layer and tile in one long-lived process, for v17_fast.

The original runner starts a fresh v16_process.py (or v10_process.py above 32 exposures per filter) for every
layer: Python, astropy and scipy load, both native libraries compile and Metal compiles its kernels each time.
Here one child process keeps them, as v10_worker.py does for the V10 field runs. It also keeps the V10 driver's
caches of headers, WCS and each CCD's background, which v10_process.Preparation already keys by file path, size
and modification time, so a later tile over the same CCDs decodes only its window. Injected pixels never enter a
cache: with fakes every CCD takes the ordinary path. Each job's maps are the same bytes as from a fresh process.

The parent writes one JSON job per line: {"driver": "v16" | "v10", "entry", "args", "log"}; the child answers
{"ok": bool}. After any failure the child exits and the parent repeats that layer in a fresh process with the
original driver, marked as a Metal restart, so a second failure stops the run. The CPU is never used.
"""
from __future__ import annotations

import gc
import json
import os
import subprocess
import sys
import threading
import time
from pathlib import Path

sys.path.insert(0, str(next(p for p in Path(__file__).resolve().parents if p.name == "scripts")))
import codepaths; codepaths.add()  # noqa: E401,E402

REPO = Path(__file__).resolve().parents[3]
COMMON = REPO / "scripts" / "common"
DRIVERS = {"v16": COMMON / "v16_process.py", "v10": COMMON / "v10_process.py"}


def environment() -> dict[str, str]:
    """What prepare._run_process gives a build, minus V10_DECODE (keep_dq7 is never used by the night search).

    MallocLargeCache=0: by default macOS keeps every freed large block for reuse, so a process that has built one
    layer holds gigabytes it no longer uses. A fresh process per layer hid that; a long-lived one must not.
    """
    return dict({"V10_DEVICE": "metal", **os.environ}, S2_THREADS="8", S2_PREP_THREADS="6", MallocLargeCache="0")


class Builder:
    """Parent side: one child process, started on first use, closed with the batch of tiles."""

    def __init__(self, keep: bool = False):
        """keep: one process for every tile, reusing headers, WCS and CCD backgrounds; it frees its Metal buffer
        pool after each job. Otherwise release() ends it after each tile's maps."""
        self.child = None
        self.keep = keep
        self.lock = threading.Lock()
        self.fallbacks = 0

    def release(self):
        if not self.keep:
            self.close()

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        self.close()

    def build(self, driver: str, code_dir: Path, args: list[str], log_path: Path) -> float:
        start = time.perf_counter()
        entry = code_dir / "s2_process.py"
        with self.lock:
            if self.child is None:
                self.child = subprocess.Popen(
                    [sys.executable, "-B", __file__], stdin=subprocess.PIPE, stdout=subprocess.PIPE, text=True,
                    env=environment(), cwd=str(REPO),
                )
            job = dict(driver=driver, entry=str(entry), args=list(args), log=str(log_path))
            try:
                self.child.stdin.write(json.dumps(job) + "\n")
                self.child.stdin.flush()
                answer = self.child.stdout.readline()
            except BrokenPipeError:
                answer = ""
            ok = bool(answer) and json.loads(answer)["ok"]
            if not ok:
                self.close()
        if not ok:
            # The same rule as v10_field: repeat once in a fresh process, already counted as the Metal restart.
            self.fallbacks += 1
            log_path.replace(log_path.with_suffix(".failed.log"))
            env = dict(environment(), V10_METAL_RESTARTED="1")
            with log_path.open("w") as stream:
                subprocess.run([sys.executable, "-B", str(DRIVERS[driver]), str(entry), *args], env=env,
                               stdout=stream, stderr=subprocess.STDOUT, check=True, cwd=str(REPO))
        return time.perf_counter() - start

    def close(self):
        if self.child is not None:
            try:
                self.child.stdin.close()
            except BrokenPipeError:
                pass
            self.child.stdout.close()
            self.child.wait()
            self.child = None


def serve() -> None:
    """Child side."""
    if os.getenv("V10_PREP", os.getenv("V10_DEVICE", "metal")) != "metal" or os.getenv("V10_DECODE"):
        raise SystemExit("the build worker runs only the default Metal preparation and native decoding")
    import v10_process
    import v16_process
    from v10_worker import Stages
    from median_template import Template, stage_template

    reply = os.fdopen(os.dup(1), "w")
    stages, preps = Stages(), {}
    classes = {"v16": v16_process.Preparation, "v10": v10_process.Preparation}
    for line in sys.stdin:
        job = json.loads(line)
        with open(job["log"], "w") as log:
            sys.stdout.flush()
            sys.stderr.flush()
            os.dup2(log.fileno(), 1)
            os.dup2(log.fileno(), 2)
            try:
                start = time.perf_counter()
                entry = Path(job["entry"]).resolve()
                stages.enter(entry.parent)
                if job["driver"] not in preps:
                    if preps:
                        first = next(iter(preps.values()))
                        preps[job["driver"]] = classes[job["driver"]](first.backend, first.decoder)
                    else:
                        v10_process.Preparation = classes[job["driver"]]
                        preps[job["driver"]] = v10_process.setup()
                prep = preps[job["driver"]]
                if not (prep.backend and prep.decoder):
                    raise RuntimeError("Metal preparation and native decoding are required")
                if job["driver"] == "v16":
                    if not hasattr(prep, "template_images"):
                        prep.template_images = Template()
                    entry = stage_template(entry)
                prep.reset()
                sys.argv = [str(entry), *job["args"]]
                v10_process.build(entry, prep, start, time.perf_counter() - start)
                ok = True
            except BaseException:
                import traceback

                traceback.print_exc()
                ok = False
            sys.stdout.flush()
            sys.stderr.flush()
        gc.collect()
        if ok:  # keep the CPU caches (headers, WCS, CCD backgrounds), free the GPU buffer pool
            next(iter(preps.values())).backend.release()
        print(json.dumps({"ok": ok}), file=reply, flush=True)
        if not ok:
            raise SystemExit(1)


if __name__ == "__main__":
    serve()
