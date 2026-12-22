"""Stop a script before it takes the Mac's memory. codepaths.add() starts this in every script.

A thread reads the memory footprint once a second: RAM, swap, compressed and GPU memory, which `ps` leaves out. A process
stops itself above PROCESS_GB. When all guarded processes together pass TOTAL_GB, the largest one stops. The total
is above the 16 GB of RAM on purpose: a field run briefly needs over 13 GB while two strips are built. Raise a limit for a job that needs it with MEMORY_PROCESS_GB or MEMORY_TOTAL_GB. macOS only.

On 21 December 2026 a GPU buffer leak reached 57 GB, and seven parallel tests took 46 GB and brought the desktop down.
"""
from __future__ import annotations

import ctypes
import os
from pathlib import Path
import sys
import tempfile
import threading
import time

PROCESS_GB, TOTAL_GB = 16., 24.
EXIT_CODE = 86
_FOOTPRINT = 9  # of the 64-bit words in rusage_info_v0
_started = threading.Lock()


def footprint_gb(pid: int) -> float | None:
    """Memory of one process as Activity Monitor counts it. None once it has ended."""
    words = (ctypes.c_uint64 * 16)()
    lib = ctypes.CDLL("/usr/lib/libproc.dylib")
    return words[_FOOTPRINT] / 1e9 if lib.proc_pid_rusage(pid, 0, words) == 0 else None


def guarded(folder: Path) -> dict[int, float]:
    """Footprint of every live guarded process. Markers of ended ones are removed."""
    found = {}
    for marker in folder.iterdir():
        size = footprint_gb(int(marker.name)) if marker.name.isdigit() else None
        if size is None:
            marker.unlink(missing_ok=True)
        else:
            found[int(marker.name)] = size
    return found


def verdict(pid: int, sizes: dict[int, float], process_gb: float, total_gb: float) -> str | None:
    """Why this process must stop, or None."""
    own, total = sizes[pid], sum(sizes.values())
    if own > process_gb:
        return f"this process uses {own:.1f} GB, over its limit of {process_gb:g} GB (MEMORY_PROCESS_GB)"
    if total > total_gb and pid == max(sizes, key=lambda p: (sizes[p], p)):
        return (f"{len(sizes)} project processes use {total:.1f} GB together, over {total_gb:g} GB (MEMORY_TOTAL_GB), "
                f"and this one is the largest with {own:.1f} GB")
    return None


def _watch(folder: Path, process_gb: float, total_gb: float, every: float) -> None:
    pid = os.getpid()
    marker = folder / str(pid)
    while True:
        marker.touch()
        reason = verdict(pid, {**guarded(folder), pid: footprint_gb(pid) or 0.}, process_gb, total_gb)
        if reason:
            print(f"\nMEMORY GUARD stopped {' '.join(sys.argv)[:200]}: {reason}", file=sys.stderr, flush=True)
            marker.unlink(missing_ok=True)
            os._exit(EXIT_CODE)
        time.sleep(every)


def start(folder: Path | None = None, every: float = 1.) -> None:
    """Watch this process from now on. Later calls do nothing."""
    if sys.platform != "darwin" or not _started.acquire(blocking=False):
        return
    folder = folder or Path(tempfile.gettempdir()) / "tno_search_memory_guard"
    folder.mkdir(exist_ok=True)
    limits = (float(os.environ.get("MEMORY_PROCESS_GB", PROCESS_GB)), float(os.environ.get("MEMORY_TOTAL_GB", TOTAL_GB)))
    threading.Thread(target=_watch, args=(folder, *limits, every), daemon=True, name="memory guard").start()
