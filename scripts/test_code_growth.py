"""Fail when code grows by copying or patching instead of editing. No images, GPU or network.

Outside scripts/attic/, code_growth.json lists the versioned names (search_v3.py, v9/) and the run-time patches (code
that assigns to an attribute of an imported project module, or uses unittest.mock outside tests) that existed on
21 December 2026. The list may only shrink:

    .venv/bin/python -B scripts/test_code_growth.py --shrink   # drop entries that are gone; never adds any

A patch made through another name (ns = configure(); ns.search = ...) is not seen, so passing is not proof.
"""
from __future__ import annotations

import ast
from collections import Counter
import json
from pathlib import Path
import re
import subprocess
import sys
import unittest

ROOT = Path(__file__).resolve().parents[1]
KNOWN = Path(__file__).with_name("code_growth.json")
CODE = {".py", ".c", ".m", ".metal"}
VERSION = re.compile(r"(?:^|_)v\d+(?=$|_|[a-z]?$)", re.IGNORECASE)
ADVICE = ("Edit the live module in place and let Git keep the old version; make variants settings "
          "(such as detector.Detector) or function arguments. See 'Changing code' in AGENTS.md.")


def sources() -> list[str]:
    """Code under scripts/ outside the attic, new uncommitted files included."""
    out = subprocess.run(["git", "ls-files", "-co", "--exclude-standard", "scripts"], cwd=ROOT, capture_output=True,
                         text=True, check=True).stdout.splitlines()
    return sorted({p for p in out if Path(p).suffix in CODE and not p.startswith("scripts/attic/") and (ROOT / p).is_file()})


def versioned(path: str) -> bool:
    return any(VERSION.search(part) for part in Path(path).with_suffix("").parts)


def patches(source: str) -> int:
    """Assignments to attributes of imported non-standard modules, setattr on them, and uses of unittest.mock."""
    tree = ast.parse(source)
    imported, count = set(), 0
    for node in ast.walk(tree):
        if isinstance(node, (ast.Import, ast.ImportFrom)):
            module = getattr(node, "module", None)
            for a in node.names:
                if (module or a.name).startswith("unittest"):
                    count += "mock" in f"{module}.{a.name}"
                elif (module or a.name).split(".")[0] not in sys.stdlib_module_names:
                    imported.add(a.asname or a.name.split(".")[0])

    def root(node):
        while isinstance(node, ast.Attribute):
            node = node.value
        return node.id if isinstance(node, ast.Name) else None

    for node in ast.walk(tree):
        if isinstance(node, ast.Attribute) and isinstance(node.ctx, ast.Store):
            count += root(node) in imported
        elif isinstance(node, ast.Call) and isinstance(node.func, ast.Name) and node.func.id == "setattr" and node.args:
            count += root(node.args[0]) in imported
    return count


def current() -> tuple[set[str], Counter]:
    files = sources()
    found = {p: patches((ROOT / p).read_text()) for p in files if p.endswith(".py") and not Path(p).name.startswith("test_")}
    return {p for p in files if versioned(p)}, Counter({p: n for p, n in found.items() if n})


class CodeGrowth(unittest.TestCase):
    def test_rules(self):
        for name in ("a/search_v3.py", "a/v40_grid.metal", "a/v9/x.py", "a/tile_v2b.py"):
            self.assertTrue(versioned(name), name)
        for name in ("a/detector.py", "a/survey_3.py", "a/vet.py"):
            self.assertFalse(versioned(name), name)
        self.assertEqual(patches("import live\nlive.search = 1"), 1)
        self.assertEqual(patches("from pkg import live as x\nx.a.b, y = 1, 2\nsetattr(x, 'c', 3)"), 2)
        self.assertEqual(patches("from unittest.mock import patch"), 1)
        self.assertEqual(patches("import sys, live\nsys.stdout = 1\nz = live.search\nself.a = 2"), 0)

    def test_no_growth(self):
        known = json.loads(KNOWN.read_text())
        names, found = current()
        new = sorted(names - set(known["versioned"]))
        self.assertEqual(new, [], f"new versioned files. {ADVICE}")
        more = {p: f"{n} patches, {known['patches'].get(p, 0)} allowed" for p, n in found.items() if n > known["patches"].get(p, 0)}
        self.assertEqual(more, {}, f"new run-time patches. {ADVICE}")
        gone = sorted(set(known["versioned"]) - names) + sorted(p for p, n in known["patches"].items() if found[p] < n)
        self.assertEqual(gone, [], "Good, these shrank. Record it: .venv/bin/python -B scripts/test_code_growth.py --shrink")


def shrink() -> None:
    known = json.loads(KNOWN.read_text())
    names, found = current()
    left = {p: min(n, found[p]) for p, n in known["patches"].items() if found[p]}
    KNOWN.write_text(json.dumps(dict(versioned=sorted(names & set(known["versioned"])), patches=left), indent=1) + "\n")


if __name__ == "__main__":
    if sys.argv[1:] == ["--shrink"]:
        shrink()
    else:
        unittest.main()
