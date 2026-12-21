"""Search a complete cached field with the V10 drivers in two persistent workers.

One worker prepares the next tile while the other searches the current one. Offline: a
missing image stops the run before it starts. Finished tiles are kept, so a repeated
command resumes.

    .venv/bin/python -B scripts/common/v10_field.py e1 data/my_run [--limit N] [--tiles t+00+00 ...]
"""

import argparse
import json
import os
import subprocess
import sys
import threading
import time
from pathlib import Path
sys.path.insert(0, str(next(p for p in Path(__file__).resolve().parents if p.name == "scripts")))
import codepaths; codepaths.add()  # noqa: E401,E402

import logged
from field_search import SOURCES, Field
from v10_process import RESTARTED

HERE = Path(__file__).resolve().parent
DRIVERS = {"process": "v10_process.py", "stack": "v10_stack.py"}


class Worker:
    def __init__(self, env):
        self.env, self.child, self.lock = env, None, threading.Lock()

    def run(self, step, entry, args, log):
        with self.lock:
            if self.child is None:
                self.child = subprocess.Popen(
                    [sys.executable, "-B", str(HERE / "v10_worker.py")],
                    stdin=subprocess.PIPE,
                    stdout=subprocess.PIPE,
                    text=True,
                    env=self.env,
                )
            job = dict(step=step, entry=str(entry), args=args, log=str(log))
            try:
                self.child.stdin.write(json.dumps(job) + "\n")
                self.child.stdin.flush()
                answer = self.child.stdout.readline()
            except BrokenPipeError:
                answer = ""
            if answer and json.loads(answer)["ok"]:
                return True
            self.close()
            return False

    def close(self):
        if self.child is not None:
            self.child.stdin.close()
            self.child.stdout.close()
            self.child.wait()
            self.child = None


class FastField(Field):
    def __init__(self, name, root, limit=0, tiles=(), model=None):
        args = argparse.Namespace(
            v9=True,
            model=Path(model or "scripts/common/v9/model.json"),
            limit=limit,
            downloads=1,
            prep=1,
            region=12,
        )
        super().__init__(name, args)
        self.root = Path(root)
        self.root.mkdir(parents=True, exist_ok=True)
        if tiles:
            self.tiles = [t for t in self.tiles if t["name"] in tiles]
        env = dict(os.environ, S2_THREADS="8", S2_PREP_THREADS="6")
        self.env = env
        self.workers = {"process": Worker(env), "stack": Worker(env)}

    def retrieve(self, *_):
        raise RuntimeError("offline run")

    def sub(self, tile, step, params):
        folder = self.root / "tiles" / tile["name"]
        entry, log = folder / "code" / f"s2_{step}.py", folder / "seed_0" / f"{step}.log"
        start = time.time()
        ok = self.workers.get(step, self.workers["stack"]).run(step, entry, params, log)
        if ok:
            logged.relay(log)
        else:
            # Same rule as a single run: one retry in a fresh process, then stop.
            log.replace(log.with_suffix(".failed.log"))
            print(
                f"{logged.ALERT}{tile['name']} {step} failed, repeating it in a fresh process",
                file=sys.stderr,
                flush=True,
            )
            driver = [str(HERE / DRIVERS[step])] if step in DRIVERS else []
            logged.run(
                [sys.executable, "-B", *driver, str(entry), *params],
                log,
                env=dict(self.env, **{RESTARTED: "1"}),
            )
        self.log(stage=step, tile=tile["name"], start=round(start, 2), ok=True, retried=not ok)

    def run(self):
        missing = [t["name"] for t in self.tiles[: self.args.limit or None] if not self.ready(t)]
        if missing:
            raise SystemExit(f"images missing for {len(missing)} tiles: {missing[:5]}")
        (self.root / "layout.json").write_text(
            json.dumps([{k: v for k, v in t.items() if k != "want"} for t in self.tiles], indent=1)
        )
        try:
            super().run()
        finally:
            for w in self.workers.values():
                w.close()
        if self.failed:
            raise SystemExit("unfinished tiles, see summary.json")


def main():
    p = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    p.add_argument("field", choices=SOURCES)
    p.add_argument("root", type=Path, help="output folder")
    p.add_argument("--limit", type=int, default=0)
    p.add_argument("--tiles", nargs="*", default=())
    args = p.parse_args()
    FastField(args.field, args.root, args.limit, args.tiles).run()


if __name__ == "__main__":
    main()
