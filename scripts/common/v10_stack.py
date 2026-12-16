"""Run a staged discovery search with the M5 grid scan when accessible."""

import os
import runpy
import subprocess
import sys
from pathlib import Path
sys.path.insert(0, str(next(p for p in Path(__file__).resolve().parents if p.name == "scripts")))
import codepaths; codepaths.add()  # noqa: E401,E402

from logged import alert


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
            from v10_gpu import Unavailable, grid_search, scan_library

            # Seeds start at 5, so lower scores need not be resolved.
            kwargs["floor"] = 4.99
            try:
                return grid_search(*args, **kwargs)
            except (Unavailable, OSError, subprocess.CalledProcessError) as exc:
                if device == "metal":
                    raise
                alert(f"Searching on CPU because Metal is unavailable: {exc}")
            except RuntimeError as exc:
                # Each call sets up Metal again. A second failure propagates.
                alert(f"Metal failed during the grid search, retrying: {exc}")
                scan_library.cache_clear()
                return grid_search(*args, **kwargs)
        return cpu(*args, **kwargs)

    fast_stack.search = dispatch
    try:
        runpy.run_path(str(entry), run_name="__main__")
    finally:
        fast_stack.search = cpu


if __name__ == "__main__":
    main()
