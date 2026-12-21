"""Live progress of every run, on a local web page. Read-only and light, so it is safe beside a search.

    cd scripts && python3 progress.py        # then open http://127.0.0.1:8765

A run appears once a progress.json describes it, in work/*/ or work/*/*/ of any worktree or in data/**/ up to three folders deep:

    {"name": "E1 at 130-180 AU", "process": "near-field/field.py", "log": "field.log", "reserve_gb": 22,
     "stages": [{"name": "Clean tiles", "files": "field/*_clean.json", "total": 135}]}

Paths are relative to that file. Progress is the number of result files, and speed comes from when they were written,
so a run only has to write this file when it starts. process is a piece of its command line.
"""
from __future__ import annotations

import argparse
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
import json
from pathlib import Path
import shutil
import subprocess
import time

import status

PAGE = Path(__file__).with_suffix(".html")
RECENT = 30  # results used for the current speed, enough to include the waits while strips are built
PAUSE = 6, 300  # a gap over 6 medians and 300 s is an interruption, not a slow result


def pace(times: list[float]) -> float | None:
    """Seconds per result over the latest results, leaving out interruptions."""
    recent = sorted(times)[-RECENT - 1:]
    gaps = [b - a for a, b in zip(recent, recent[1:])]
    if len(gaps) < 3:
        return None
    middle = sorted(gaps)[len(gaps) // 2]
    gaps = [g for g in gaps if g <= max(PAUSE[0] * middle, PAUSE[1])]
    return sum(gaps) / len(gaps)


def stage(folder: Path, spec: dict) -> dict:
    times = [p.stat().st_mtime for p in folder.glob(spec["files"])]
    done = min(len(times), spec["total"])
    return dict(name=spec["name"], done=done, total=spec["total"], seconds_each=pace(times), latest=max(times, default=None))


def state(stages: list[dict], alive: bool, now: float) -> str:
    if all(s["done"] >= s["total"] for s in stages):
        return "finishing" if alive else "finished"
    if not alive:
        return "stopped" if any(s["done"] for s in stages) else "not started"
    current = next(s for s in stages if s["done"] < s["total"])
    if current["latest"] and current["seconds_each"] and now - current["latest"] > max(300, 10 * current["seconds_each"]):
        return "quiet"
    return "running"


def tail(path: Path, lines: int = 8) -> list[str]:
    try:
        with path.open("rb") as f:
            f.seek(max(0, path.stat().st_size - 4000))
            return f.read().decode(errors="replace").splitlines()[-lines:]
    except OSError:
        return []


def describe(path: Path, commands: list[str], now: float) -> dict:
    spec, folder = json.loads(path.read_text()), path.parent
    stages = [stage(folder, s) for s in spec["stages"]]
    alive = any(spec["process"] in c for c in commands)
    return dict(name=spec["name"], folder=str(folder), stages=stages, state=state(stages, alive, now),
                latest=max((s["latest"] for s in stages if s["latest"]), default=None),
                reserve_gb=spec.get("reserve_gb"), log=tail(folder / spec["log"]) if "log" in spec else [])


def worktrees(root: Path) -> list[Path]:
    out = subprocess.run(["git", "worktree", "list", "--porcelain"], cwd=root, capture_output=True, text=True).stdout
    found = [Path(line[9:]) for line in out.splitlines() if line.startswith("worktree ")]
    return [p for p in found if p.is_dir()] or [root]


def specs(root: Path) -> list[Path]:
    trees = worktrees(root)
    found = {p.resolve() for tree in trees for depth in ("*", "*/*")
             for p in tree.glob(f"work/{depth}/progress.json")}
    for depth in ("*", "*/*", "*/*/*"):
        found |= {p.resolve() for p in (root / "data").glob(f"{depth}/progress.json")}
    return sorted(found)


def python_commands() -> list[str]:
    out = subprocess.run(["ps", "-axo", "command="], capture_output=True, text=True).stdout.splitlines()
    return [c for c in out if c and "python" in Path(c.split()[0]).name.lower()]


def snapshot(root: Path) -> dict:
    now, runs = time.time(), []
    commands = python_commands()
    for path in specs(root):
        try:
            runs.append(describe(path, commands, now))
        except (OSError, ValueError, KeyError) as error:
            runs.append(dict(name=str(path.parent.name), folder=str(path.parent), state="unreadable", stages=[], latest=None,
                             log=[f"progress.json: {error!r}"]))
    runs.sort(key=lambda r: (r["state"] not in ("running", "quiet", "finishing"), -(r["latest"] or 0)))
    return dict(now=now, free_gb=shutil.disk_usage(root).free / 1e9, runs=runs,
                jobs=[dict(age=age.strip(), command=command) for _, age, command in status.jobs()],
                searches=[dict(name=name, done=done, total=total) for name, done, total in status.searches(root)],
                tests=[dict(name=t["name"], time=t["time"], done=t["done"], passed=t.get("passed"), failed=t.get("failed", []),
                            tiles=t.get("tiles")) for t in status.tests(root)[:6]])


class Handler(BaseHTTPRequestHandler):
    def do_GET(self):
        # Refuse other host names, so that no web page can read this one through a rebound address.
        if self.headers.get("Host", "").rsplit(":", 1)[0] not in ("127.0.0.1", "localhost"):
            return self.send_error(403)
        if self.path == "/":
            body, kind = PAGE.read_bytes(), "text/html; charset=utf-8"
        elif self.path == "/runs":
            body, kind = json.dumps(snapshot(status.ROOT)).encode(), "application/json"
        else:
            return self.send_error(404)
        self.send_response(200)
        self.send_header("Content-Type", kind)
        self.send_header("Content-Length", str(len(body)))
        self.send_header("Cache-Control", "no-store")
        self.end_headers()
        self.wfile.write(body)

    def log_message(self, *args):
        pass


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--port", type=int, default=8765)
    port = parser.parse_args().port
    print(f"http://127.0.0.1:{port}", flush=True)
    ThreadingHTTPServer(("127.0.0.1", port), Handler).serve_forever()


if __name__ == "__main__":
    main()
