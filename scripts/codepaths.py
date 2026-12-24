"""Put the code folders of scripts/ on sys.path, the same way in every script.

A script that imports other scripts starts with

    sys.path.insert(0, str(next(p for p in Path(__file__).resolve().parents if p.name == "scripts")))
    import codepaths; codepaths.add()  # noqa: E401,E402

Module names are unique across the folders in GROUPS, so their order does not matter. Older copies of some
modules (common/v9/code) share names with modules here; a script that needs one
puts that folder before these, as it always did. scripts/common/refactor.py checks that every import still loads
the same file after code moves.
"""

from __future__ import annotations

import sys
from pathlib import Path

SCRIPTS = Path(__file__).resolve().parent
ROOT = SCRIPTS.parent
GROUPS = ("common", "decam_multi_season/run", "decam_multi_season/maps", "decam_multi_season/detect",
          "decam_multi_season/verify", "decam_multi_season/evaluate", "rubin", "hsc", "planet_x2", "precovery", "kbmod_compare", "outreach")


def dirs() -> list[str]:
    return [str(SCRIPTS / g) for g in GROUPS]


def add(at: int = 0) -> None:
    """Insert every code folder at position at (0: first; len(sys.path): last), and start the memory guard."""
    sys.path[at:at] = dirs()
    import memory_guard

    memory_guard.start()
