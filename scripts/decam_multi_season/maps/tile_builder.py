"""Build the nightly maps of every layer and tile in one long-lived process.

A fresh process per layer would load Python, astropy and scipy and compile both native libraries and the Metal
kernels each time. One child process keeps them, along with the headers, WCS and background of each CCD, keyed by
file path, size and modification time, so a later tile over the same CCDs decodes only its window. Injected pixels
never enter a cache: with fakes every CCD takes the ordinary path. The maps are the same bytes as from a fresh
process.

The parent writes one JSON job per line: {"driver": "v16" | "v10", "entry", "args", "log"}; the child answers
{"ok": bool}. A failed build stops the run. The CPU is never used.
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


def environment() -> dict[str, str]:
    """What prepare._run_process gives a build, minus V10_DECODE (keep_dq7 is never used by the night search).

    MallocLargeCache=0: by default macOS keeps every freed large block for reuse, so a process that has built one
    layer holds gigabytes it no longer uses. A fresh process per layer hid that; a long-lived one must not.
    """
    return dict({"V10_DEVICE": "metal", **os.environ}, S2_THREADS="8", S2_PREP_THREADS="6", MallocLargeCache="0")


class Builder:
    """Parent side: one child process, started on first use, closed with the batch of tiles."""

    program = __file__

    def __init__(self, keep: bool = False):
        """keep: one process for every tile, reusing headers, WCS and CCD backgrounds; it frees its Metal buffer
        pool after each job. Otherwise release() ends it after each tile's maps."""
        self.child = None
        self.keep = keep
        self.lock = threading.Lock()

    def release(self):
        if not self.keep:
            self.close()

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        self.close()

    def build(self, driver: str, code_dir: Path, args: list[str], log_path: Path) -> float:
        start = time.perf_counter()
        with self.lock:
            if self.child is None:
                self.child = subprocess.Popen(
                    [sys.executable, "-B", self.program], stdin=subprocess.PIPE, stdout=subprocess.PIPE, text=True,
                    env=environment(), cwd=str(REPO),
                )
            job = dict(driver=driver, entry=str(code_dir / "s2_process.py"), args=list(args), log=str(log_path))
            try:
                self.child.stdin.write(json.dumps(job) + "\n")
                self.child.stdin.flush()
                answer = self.child.stdout.readline()
            except BrokenPipeError:
                answer = ""
            if not answer or not json.loads(answer)["ok"]:
                self.close()
                detail = log_path.read_text()[-2000:] if log_path.exists() else "worker exited"
                raise RuntimeError(f"Metal map build failed: {detail}")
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


def use_streaming() -> None:
    """Replace the drivers' stages with streaming ones that give the same bytes: cached headers, the Metal median
    of v38_process for 17 to 256 exposures per filter, faster decoding and Metal placement."""
    import v10_process
    import v10_prep_gpu
    import v19_maps
    import v20_stream
    import v10_decode
    import v20_decode
    import v16_process
    import v38_process

    class Prep10(v20_stream.HeaderCache, v38_process.Preparation):
        pass

    class Prep16(v20_stream.HeaderCache, v16_process.Preparation):
        pass

    v10_process.Preparation = Prep10
    v16_process.Preparation = Prep16
    v10_decode.Decoder = v20_decode.Decoder

    # Use the lower-cost placement on Metal. Leave the faster coadd on
    # the original path, including its two double-precision convolutions.
    class Backend(v19_maps.Backend):
        def __init__(self):
            super().__init__()
            self.lib.combine_night = self.reference_combine

    build = v10_process.build

    def stream_build(entry, *args):
        return build(v20_stream.stage(entry), *args)

    v10_process.build = stream_build
    v10_prep_gpu.Backend = Backend


def serve() -> None:
    """Child side."""
    if os.environ.get("V10_DEVICE") != "metal":
        raise SystemExit("V10_DEVICE=metal required")
    if os.getenv("V10_PREP", os.getenv("V10_DEVICE", "metal")) != "metal" or os.getenv("V10_DECODE"):
        raise SystemExit("the build worker runs only the default Metal preparation and native decoding")
    use_streaming()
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
