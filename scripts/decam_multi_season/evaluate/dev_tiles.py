"""Shared loader and field-level matcher for scripts/decam_multi_season/evaluate/development.json."""

from __future__ import annotations

import json
from pathlib import Path

REGISTER = Path(__file__).with_name("development.json")


class Registry(dict):
    """Dict of retired tiles/fields where field-level keys (e.g. 'c2' or 'c2_*') match 'c2_t+00+00'."""

    def __contains__(self, key: object) -> bool:
        if super().__contains__(key):
            return True
        if isinstance(key, str) and "_" in key:
            field = key.split("_", 1)[0]
            return super().__contains__(field) or super().__contains__(f"{field}_*")
        return False


def load(path: Path = REGISTER) -> Registry:
    return Registry(json.loads(path.read_text()))


def is_retired(key: str, reg: dict | None = None) -> bool:
    if reg is None:
        reg = load()
    elif not isinstance(reg, Registry):
        reg = Registry(reg)
    return key in reg


def retire(keys: list[str], reason: str, path: Path = REGISTER) -> list[str]:
    data = json.loads(path.read_text())
    added: list[str] = []
    for key in keys:
        if key not in data:
            data[key] = reason
            added.append(key)
    if added:
        path.write_text(json.dumps(data, indent=2) + "\n")
    return added
