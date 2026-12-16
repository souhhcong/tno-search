"""Run a logged step and repeat its ALERT lines where the caller will see them."""

import subprocess
import sys

ALERT = "ALERT: "


def alert(message):
    print(ALERT + message, flush=True)


def relay(path):
    with open(path, errors="replace") as log:
        for line in log:
            if line.startswith(ALERT):
                print(line.rstrip(), f"[{path}]", file=sys.stderr, flush=True)


def run(cmd, path, **kw):
    with open(path, "w") as log:
        code = subprocess.run(
            cmd, stdout=log, stderr=subprocess.STDOUT, check=False, **kw
        ).returncode
    relay(path)
    if code:
        print(f"{ALERT}step failed ({code}), see {path}", file=sys.stderr, flush=True)
        raise subprocess.CalledProcessError(code, cmd)
