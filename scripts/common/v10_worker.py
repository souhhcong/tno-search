"""Run staged V9 steps in one long-lived process, so imports and kernels load once.

Reads one JSON job per line on stdin: {"step", "entry", "args", "log"}. Answers with one
JSON line on the original stdout. Stage output goes to the job's log. After a failure the
worker exits, and the caller repeats the step in a fresh process.
"""

import gc
import json
import os
import runpy
import sys
import time
import traceback
from pathlib import Path
sys.path.insert(0, str(next(p for p in Path(__file__).resolve().parents if p.name == "scripts")))
import codepaths; codepaths.add()  # noqa: E401,E402

import v10_process
import v10_stack

# These stage modules never read fields.py, so an identical copy can stay loaded.
SHARED = ("fast_stack", "resample", "artifacts")


class Stages:
    """Swap the per-tile modules, which all have the same names."""

    def __init__(self):
        self.path = list(sys.path)
        self.sources = {}

    def enter(self, code):
        names = {p.stem for p in code.glob("*.py")}
        for name in names:
            source = (code / f"{name}.py").read_bytes()
            if name == "fast_stack":
                source += (code / "stack_kernel.c").read_bytes()
            if name not in SHARED or self.sources.get(name) != source:
                sys.modules.pop(name, None)
            self.sources[name] = source
        sys.path[:] = [str(code), *self.path]


def run(job, stages, prep):
    entry = Path(job["entry"]).resolve()
    stages.enter(entry.parent)
    step = job["step"]
    if step == "process":
        start = time.perf_counter()
        if not prep:
            prep.append(v10_process.setup())
        prep[0].reset()
        sys.argv = [str(entry), *job["args"]]
        v10_process.build(entry, prep[0], start, time.perf_counter() - start)
    elif step == "stack":
        sys.argv = ["v10_stack.py", str(entry), *job["args"]]
        v10_stack.main()
    else:
        sys.argv = [str(entry), *job["args"]]
        runpy.run_path(str(entry), run_name="__main__")


def main():
    reply = os.fdopen(os.dup(1), "w")
    stages, prep = Stages(), []
    for line in sys.stdin:
        job = json.loads(line)
        with open(job["log"], "w") as log:
            sys.stdout.flush()
            sys.stderr.flush()
            os.dup2(log.fileno(), 1)
            os.dup2(log.fileno(), 2)
            try:
                run(job, stages, prep)
                ok = True
            except BaseException:
                traceback.print_exc()
                ok = False
            sys.stdout.flush()
            sys.stderr.flush()
        gc.collect()
        print(json.dumps({"ok": ok}), file=reply, flush=True)
        if not ok:
            raise SystemExit(1)


if __name__ == "__main__":
    main()
