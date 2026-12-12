"""Run a staged discovery search with the M5 grid scan when accessible."""

import os
import runpy
import subprocess
import sys
from pathlib import Path


def main():
    entry = Path(sys.argv.pop(1)).resolve()
    sys.path.insert(0, str(entry.parent))
    import fast_stack

    cpu = fast_stack.search
    device = os.getenv("V10_DEVICE", "auto")

    def dispatch(*args, **kwargs):
        if device == "metal" or (
            device == "auto"
            and sys.platform == "darwin"
            and os.uname().machine == "arm64"
        ):
            from v10_gpu import grid_search

            try:
                return grid_search(*args, **kwargs)
            except (RuntimeError, OSError, subprocess.CalledProcessError) as exc:
                if device == "metal":
                    raise
                print("Falling back to CPU", exc, flush=True)
        return cpu(*args, **kwargs)

    fast_stack.search = dispatch
    runpy.run_path(str(entry), run_name="__main__")


if __name__ == "__main__":
    main()
