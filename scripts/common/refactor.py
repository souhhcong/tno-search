"""Move or rename code and data folders without breaking imports or paths.

    .venv/bin/python -B scripts/common/refactor.py fingerprint OUT.json      # how every import resolves now
    .venv/bin/python -B scripts/common/refactor.py move MAP.json             # dry run: what would change
    .venv/bin/python -B scripts/common/refactor.py move MAP.json --apply     # git mv + rewrite references
    .venv/bin/python -B scripts/common/refactor.py check BEFORE.json         # compare with a fingerprint taken before
    .venv/bin/python -B scripts/common/refactor.py rename OLD.py NEW.py [--apply]   # one file, same folder or not
    .venv/bin/python -B scripts/common/refactor.py fixpaths [--apply]        # repair sys.path lines of moved files
    .venv/bin/python -B scripts/common/refactor.py data MAP.json [--apply]   # move data/ folders, see "data" below
    .venv/bin/python -B scripts/common/refactor.py reseal [--apply]          # re-record hashes of path-only rewrites

MAP.json maps old paths to new ones, relative to scripts/: {"bench/orbits.py": "common/orbits.py", "v9": "common/v9"}.
A folder entry moves the whole folder.

Imports here depend on each file's own sys.path setup, and several modules share a name (refine.py, s2_common.py,
fast_stack.py and fields.py exist in more than one folder), so the order of sys.path decides which copy loads.
`fingerprint` records, for every live .py file, which file each of its imports loads, and the repository paths its
top-level variables hold (ROOT, DATA, ...). It runs only path assignments and sys.path calls, never other code.
`check` takes a new fingerprint, maps the old one through the move record and lists every import or path that
now points somewhere else. Fix those by hand, then check again.

`move --apply` keeps its record of moved files in .refactor/moved.json (not in git) for fixpaths, check and data.
Delete that folder when the move is finished. Freezes written before a move show the moved files as changed:
rerun those checks rather than carrying old hashes along.
"""

from __future__ import annotations

import argparse
import ast
import json
import os
import re
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
SCRIPTS = ROOT / "scripts"
MOVED = ROOT / ".refactor" / "moved.json"
SKIP_DIRS = {"__pycache__", "attic", ".ipynb_checkpoints"}
TEXT_SUFFIXES = {".py", ".sh", ".md", ".json", ".ipynb", ".txt", ".yml", ".yaml", ".toml", ".cfg", ".c", ".m"}
REWRITE_ROOTS = ("scripts", "docs", "site", "notebooks", "AGENTS.md", "README.md", "PROGRESS.md", ".gitignore")
SAFE_CALLS = {"next", "len", "Path", "PurePath", "str", "resolve", "absolute", "dirname", "abspath", "realpath", "join",
              "expanduser", "get", "getenv", "fspath", "with_name", "joinpath", "normpath", "getcwd", "cwd"}


# --- fingerprint -------------------------------------------------------------------------------------------------

def live_files() -> list[Path]:
    out = []
    for p in sorted(SCRIPTS.rglob("*.py")):
        if not SKIP_DIRS & set(p.relative_to(SCRIPTS).parts):
            out.append(p)
    return out


class _Sys:
    def __init__(self, path):
        self.path = path
        self.argv = ["probe"]
        self.executable = sys.executable
        self.version_info = sys.version_info
        self.platform = sys.platform


def _safe(node: ast.AST) -> bool:
    """True if every call in node is a path helper."""
    for n in ast.walk(node):
        if isinstance(n, ast.Call):
            f = n.func
            name = f.attr if isinstance(f, ast.Attribute) else getattr(f, "id", None)
            if name not in SAFE_CALLS:
                return False
        if isinstance(n, (ast.Lambda, ast.Await, ast.Yield, ast.YieldFrom, ast.NamedExpr)):
            return False
    return True


def _is_syspath(node: ast.AST) -> bool:
    s = ast.unparse(node)
    return "sys.path" in s or "codepaths.add(" in s


class _Codepaths:
    """codepaths.add() against the probe's fake sys.path."""
    def __init__(self, fake: "_Sys", scripts: Path):
        self.fake, self.scripts = fake, scripts

    def add(self, at: int = 0) -> None:
        self.fake.path[at:at] = [str(self.scripts / g) for g in _groups()]


def _env(file: Path, fake: "_Sys") -> dict:
    ns = {"__file__": str(file), "__name__": "__probe__", "sys": fake, "os": os, "Path": Path,
          "pathlib": __import__("pathlib")}
    ns["codepaths"] = _Codepaths(fake, SCRIPTS)
    return ns


def _probe_statements(body, out):
    for st in body:
        if isinstance(st, (ast.If, ast.Try, ast.With)):
            if isinstance(st, ast.If) and "__main__" in ast.unparse(st.test):
                _probe_statements(st.body, out)          # run-as-script setup lives here too
                continue
            for field in ("body", "orelse", "finalbody"):
                _probe_statements(getattr(st, field, []) or [], out)
            for h in getattr(st, "handlers", []) or []:
                _probe_statements(h.body, out)
            continue
        if isinstance(st, (ast.FunctionDef, ast.AsyncFunctionDef)):
            # sys.path calls inside functions: run them too, best effort, after the module body
            for n in ast.walk(st):
                if isinstance(n, ast.Expr) and _is_syspath(n) and _safe_syspath(n):
                    out.append(("late", n))
            continue
        if isinstance(st, (ast.Assign, ast.AnnAssign, ast.AugAssign)):
            target_src = ast.unparse(st)
            if "sys.path" in target_src or _safe(st.value if st.value is not None else st):
                out.append(("now", st))
        elif isinstance(st, ast.Expr) and _is_syspath(st) and _safe_syspath(st):
            out.append(("now", st))
        elif isinstance(st, ast.For) and _is_syspath(st):
            out.append(("now", st))


def _safe_syspath(st: ast.Expr) -> bool:
    call = st.value
    if not isinstance(call, ast.Call):
        return False
    f = call.func
    if isinstance(f, ast.Attribute) and ast.unparse(f) == "codepaths.add":
        return all(_safe(a) for a in call.args)
    if not (isinstance(f, ast.Attribute) and ast.unparse(f.value) == "sys.path"
            and f.attr in ("insert", "append", "extend", "remove")):
        return False
    return all(_safe(a) for a in call.args)


def probe(path: Path, initial: list[str]) -> tuple[list[str], dict[str, str], list[str]]:
    """sys.path after the file's own setup, its top-level path variables, and setup lines that failed."""
    tree = ast.parse(path.read_text(), filename=str(path))
    fake = _Sys(list(initial))
    ns = _env(path, fake)
    steps: list = []
    _probe_statements(tree.body, steps)
    failed = []
    for when in ("now", "late"):
        for kind, st in steps:
            if kind != when:
                continue
            mod = ast.Module(body=[st], type_ignores=[])
            try:
                exec(compile(mod, str(path), "exec"), ns)
            except Exception:
                if _is_syspath(st):
                    failed.append(f"{st.lineno}: {ast.unparse(st)[:120]}")
    paths = {}
    for k, v in ns.items():
        if k.startswith("__") or k in ("sys", "os", "Path", "pathlib", "codepaths"):
            continue
        if isinstance(v, (str, Path)) and str(v).startswith(str(ROOT)):
            paths[k] = os.path.relpath(Path(v).resolve() if Path(v).exists() else Path(v), ROOT)
    return [str(Path(p).resolve()) if p else p for p in fake.path], paths, failed


def imported_names(path: Path) -> set[tuple[str, int]]:
    tree = ast.parse(path.read_text(), filename=str(path))
    names = set()
    for n in ast.walk(tree):
        if isinstance(n, ast.Import):
            names |= {(a.name, 0) for a in n.names}
        elif isinstance(n, ast.ImportFrom):
            base = n.module or ""
            names.add((base, n.level))
            for a in n.names:
                if a.name != "*":
                    names.add(((base + "." if base else "") + a.name, n.level))
        elif isinstance(n, ast.Call) and getattr(n.func, "attr", getattr(n.func, "id", "")) == "import_module" \
                and n.args and isinstance(n.args[0], ast.Constant) and isinstance(n.args[0].value, str):
            names.add((n.args[0].value, 0))
    return {x for x in names if x[0]}


def _find(name: str, entries: list[str]) -> str | None:
    """File the import system would load for a dotted name, if it is in this repository."""
    parts = name.split(".")
    search = entries
    hit = None
    for i, part in enumerate(parts):
        found, spaces = None, []
        for e in search:
            d = Path(e)
            if (d / part / "__init__.py").is_file():
                found = d / part / "__init__.py"; break
            if (d / f"{part}.py").is_file():
                found = d / f"{part}.py"; break
            if (d / part).is_dir():
                spaces.append(str(d / part))
        if found is None and spaces:
            if i == len(parts) - 1:
                return os.path.relpath(spaces[0], ROOT) + "/"
            search = spaces
            continue
        if found is None:
            return hit if i else None
        hit = os.path.relpath(found, ROOT)
        if found.name != "__init__.py":
            return hit                       # a module: later parts are attributes
        search = [str(found.parent)]
    return hit


def fingerprint_file(path: Path, initial: list[str]) -> dict:
    entries, paths, failed = probe(path, initial)
    res = {}
    for name, level in sorted(imported_names(path)):
        if level:
            pkg = path.parent
            for _ in range(level - 1):
                pkg = pkg.parent
            r = _find(name, [str(pkg)]) if name else None
            key = "." * level + name
        else:
            r = _find(name, [e for e in entries if e and str(ROOT) in e])
            key = name
        if r is not None and not r.startswith(("data/", ".venv/")):
            res[key] = r
    return {"imports": res, "paths": paths, "unresolved_syspath": failed}


def initial_path(path: Path, test_dirs: list[str]) -> list[str]:
    if path.name.startswith("test_"):
        return list(test_dirs) + [str(ROOT)]        # check.py puts these first
    return [str(path.parent)]                        # python scripts/x.py puts the script's folder first


def check_test_dirs() -> list[str]:
    """The folders check.py puts on sys.path before importing tests: the group folders, then scripts/."""
    return [str(SCRIPTS / g) for g in _groups()] + [str(SCRIPTS)]


def fingerprint() -> dict:
    td = check_test_dirs()
    out = {}
    for p in live_files():
        try:
            out[os.path.relpath(p, ROOT)] = fingerprint_file(p, initial_path(p, td))
        except SyntaxError as e:
            out[os.path.relpath(p, ROOT)] = {"error": str(e)}
    return out


# --- moved.json ----------------------------------------------------------------------------------------------------

def load_moved() -> dict:
    return json.loads(MOVED.read_text()) if MOVED.exists() else {}


def new_path(rel: str, moved: dict | None = None) -> str:
    """Where a repository path from before a move is now (unchanged if it never moved)."""
    moved = load_moved() if moved is None else moved
    seen = set()
    while rel in moved and rel not in seen:
        seen.add(rel)
        rel = moved[rel]["to"]
    return rel


# --- move ----------------------------------------------------------------------------------------------------------

def expand(mapping: dict[str, str]) -> dict[str, str]:
    """File-level map, relative to the repository, from a map that may name folders."""
    files = {}
    for old, new in mapping.items():
        src = SCRIPTS / old
        if src.is_dir():
            for p in sorted(src.rglob("*")):
                if p.is_file() and "__pycache__" not in p.parts:
                    r = p.relative_to(src)
                    files[f"scripts/{old}/{r}"] = f"scripts/{new}/{r}"
        elif src.is_file():
            files[f"scripts/{old}"] = f"scripts/{new}"
        else:
            raise SystemExit(f"not found: scripts/{old}")
    return files


def module_of(rel: str) -> str | None:
    """Dotted name of a file under scripts/ as a package path from the repository root, without .py."""
    if not rel.endswith(".py"):
        return None
    return rel[:-3].replace("/", ".")


def rename_rules(files: dict[str, str]) -> list[tuple[re.Pattern, str]]:
    """Text rewrites: file paths, dotted module paths (scripts.x.y and bench.y)."""
    rules = []
    pairs = sorted(files.items(), key=lambda kv: -len(kv[0]))
    whole = whole_dirs(files)
    for old, new in pairs:
        rules.append((re.compile(r"(?<![\w/.-])" + re.escape(old) + r"(?![\w-])"), new))
        mo, mn = module_of(old), module_of(new)
        if mo and mn and mo != mn:
            rules.append((re.compile(r"(?<![\w.])" + re.escape(mo) + r"(?![\w])"), mn))
            if mo.startswith("scripts.bench."):
                short_o, short_n = mo[len("scripts."):], mn[len("scripts."):]
                rules.append((re.compile(r"(?<![\w.])" + re.escape(short_o) + r"(?![\w])"), short_n))
    for o, n in sorted(whole.items(), key=lambda kv: -len(kv[0])):
        rules.append((re.compile(r"(?<![\w/.-])" + re.escape(o) + r"(?=/|\b)(?![\w-])"), n))
        mo, mn = o.replace("/", "."), n.replace("/", ".")
        rules.append((re.compile(r"(?<![\w.])" + re.escape(mo) + r"(?=\.)"), mn))
    # the same paths written as pieces: ROOT / "scripts" / "v9" / "code", os.path.join("scripts", "v9")
    for o, n in [*sorted(whole.items(), key=lambda kv: -len(kv[0])), *pairs]:
        op, np_ = o.split("/"), n.split("/")
        for sep in (r"\s*/\s*", r"\s*,\s*"):
            pat = sep.join(r"(['\"])" + re.escape(x) + r"\1" if i == 0 else r"['\"]" + re.escape(x) + r"['\"]"
                           for i, x in enumerate(op))
            joiner = " / " if "/" in sep else ", "
            rules.append((re.compile(pat),
                          lambda m, np_=np_, joiner=joiner: joiner.join(m.group(1) + x + m.group(1) for x in np_)))
    return rules


def whole_dirs(files: dict[str, str]) -> dict[str, str]:
    """Folders every file of which moves to one new folder with the same layout: {old: new}."""
    out = {}
    cands = set()
    for old in files:
        d = Path(old).parent
        while str(d) not in ("scripts", "."):
            cands.add(str(d)); d = d.parent
    for d in sorted(cands, key=len):
        if any(d.startswith(o + "/") for o in out):
            continue
        under = _all_files_under(d)
        if not under or any(f not in files for f in under):
            continue
        targets = {files[f][: len(files[f]) - len(f) + len(d)] for f in under
                   if files[f].endswith(f[len(d):])}
        if len(targets) == 1 and all(files[f].endswith(f[len(d):]) for f in under):
            out[d] = targets.pop()
    return out


def _all_files_under(d: str) -> list[str]:
    base = ROOT / d
    if not base.is_dir():
        return []
    return [os.path.relpath(p, ROOT) for p in base.rglob("*") if p.is_file() and "__pycache__" not in p.parts]


def split_from_bench(src: str, files: dict[str, str]) -> str:
    """`from bench import a, b` where a and b now live in different folders becomes one line per folder."""
    def repl(m):
        indent, names = m.group(1), [x.strip() for x in m.group(2).strip("()").split(",") if x.strip()]
        groups: dict[str, list[str]] = {}
        for nm in names:
            base = nm.split(" as ")[0].strip()
            new = files.get(f"scripts/bench/{base}.py")
            pkg = str(Path(new).parent).replace("scripts/", "", 1).replace("/", ".") if new else "bench"
            groups.setdefault(pkg, []).append(nm)
        return "\n".join(f"{indent}from {pkg} import {', '.join(v)}" for pkg, v in groups.items())
    return re.sub(r"(?m)^([ \t]*)from bench import (\([^)]*\)|[^\n#]+)", repl, src)


def text_files() -> list[Path]:
    out = []
    for r in REWRITE_ROOTS:
        p = ROOT / r
        if p.is_file():
            out.append(p)
        elif p.is_dir():
            out += [q for q in p.rglob("*") if q.is_file() and q.suffix in TEXT_SUFFIXES
                    and not {"__pycache__", "attic", "archive"} & set(q.relative_to(ROOT).parts)]
    me = Path(__file__).resolve()
    return [q for q in out if q.resolve() != me and q.resolve() != MOVED.resolve() and q.name != "test_refactor.py"]


def move(mapping: dict[str, str], apply: bool) -> None:
    files = expand(mapping)
    clash = [n for n in files.values() if (ROOT / n).exists() and n not in files]
    if clash:
        raise SystemExit(f"targets exist: {clash[:5]}")
    rules = rename_rules(files)
    changes = {}
    for p in text_files():
        src = p.read_text(errors="surrogateescape")
        out = split_from_bench(src, files) if p.suffix == ".py" else src
        for pat, rep in rules:
            out = pat.sub(rep, out)
        if out != src:
            changes[p] = out
    print(f"{len(files)} files to move, {len(changes)} files with rewritten references")
    for p, out in sorted(changes.items()):
        n = sum(1 for a, b in zip(p.read_text(errors='surrogateescape').splitlines(), out.splitlines()) if a != b)
        print(f"  {os.path.relpath(p, ROOT)}: {n} lines")
    if not apply:
        return
    for p, out in changes.items():
        p.write_text(out, errors="surrogateescape")
    tracked = set(subprocess.run(["git", "ls-files", "-z", "scripts"], cwd=ROOT, capture_output=True,
                                 text=True).stdout.split("\0"))
    for old, new in files.items():
        (ROOT / new).parent.mkdir(parents=True, exist_ok=True)
        if old in tracked:
            subprocess.run(["git", "mv", old, new], cwd=ROOT, check=True)
        else:
            os.rename(ROOT / old, ROOT / new)
    for old in files:                                  # remove folders left empty
        d = (ROOT / old).parent
        while d != SCRIPTS and d.exists() and not [x for x in d.iterdir() if x.name != "__pycache__"]:
            for x in d.iterdir():
                for y in x.iterdir():
                    y.unlink()
                x.rmdir()
            d.rmdir()
            d = d.parent
    rec = load_moved()
    for old, new in files.items():
        rec[old] = {"to": new}
    MOVED.parent.mkdir(exist_ok=True)
    MOVED.write_text(json.dumps(rec, indent=1, sort_keys=True) + "\n")
    print(f"moved; recorded in {os.path.relpath(MOVED, ROOT)}. Now fix sys.path lines, then run check.")


# --- fixpaths ------------------------------------------------------------------------------------------------------

SNIPPET = ('sys.path.insert(0, str(next(p for p in Path(__file__).resolve().parents if p.name == "scripts")))\n'
           'import codepaths; codepaths.add()  # noqa: E401,E402')


def _effects(st: ast.stmt, file: Path, ns: dict, fake: _Sys) -> list[str] | None:
    """Folders a sys.path statement adds (or re-adds), run as if the file were at `file`."""
    before = list(fake.path)
    ns["__file__"] = str(file)
    try:
        exec(compile(ast.Module(body=[st], type_ignores=[]), str(file), "exec"), ns)
    except Exception:
        return None
    if fake.path == before:
        return []
    added = [x for x in fake.path if x not in before]
    if not added:                                   # re-inserted an entry already present
        added = [x for i, x in enumerate(fake.path) if i >= len(before) or before[i] != x][:1]
    return [str(Path(a).resolve()) if a and not a.startswith("/") else a for a in added]


def fixpaths(apply: bool) -> None:
    """Repair sys.path lines and repository-root variables in moved files; list what needs a hand fix."""
    moved = load_moved()
    back = {r["to"]: o for o, r in moved.items()}
    namespace = {str(ROOT / "scripts"), str(ROOT / "scripts" / "bench")}
    dir_map = {}
    for o, r in moved.items():                     # old folder -> new folder, for folders that moved whole
        od, nd = str(Path(o).parent), str(Path(r["to"]).parent)
        dir_map.setdefault(od, set()).add(nd)
    todo = []
    for new_rel, old_rel in sorted(back.items()):
        if not new_rel.endswith(".py"):
            continue
        path = ROOT / new_rel
        src = path.read_text()
        tree = ast.parse(src)
        steps: list = []
        _probe_statements(tree.body, steps)
        fo, fn = _Sys([str((ROOT / old_rel).parent)]), _Sys([str(path.parent)])
        nsO, nsN = _env(ROOT / old_rel, fo), _env(path, fn)
        edits = []
        delta = len(Path(new_rel).parts) - len(Path(old_rel).parts)
        uses_ns = False
        for kind, st in sorted(steps, key=lambda s: s[0] != "now"):
            seg = ast.get_source_segment(src, st)
            if not _is_syspath(st):
                # a path variable: must still point at the same place outside scripts/
                ok_o = _run(st, ROOT / old_rel, nsO); ok_n = _run(st, path, nsN)
                if not (ok_o and ok_n):
                    continue
                for var in _targets(st):
                    vo, vn = nsO.get(var), nsN.get(var)
                    if not isinstance(vo, (str, Path)) or str(vo) == str(vn):
                        continue
                    so = os.path.relpath(Path(vo).resolve(), ROOT)
                    if so.startswith("..") or (so.startswith("scripts") and not so.startswith("scripts/data")):
                        if so in ("scripts", "scripts/bench"):
                            todo.append(f"{new_rel}:{st.lineno}: {var} held {so}/, now split into groups: {seg[:100]}")
                        continue
                    fixed = _bump(seg, delta)
                    if fixed and fixed != seg:
                        edits.append((seg, fixed))
                        nsN[var] = nsO[var]
                    else:
                        todo.append(f"{new_rel}:{st.lineno}: {var} was {so}, now {os.path.relpath(Path(vn).resolve(), ROOT)}: {seg[:100]}")
                continue
            eo, en = _effects(st, ROOT / old_rel, nsO, fo), _effects(st, path, nsN, fn)
            if eo is None or en is None:
                todo.append(f"{new_rel}:{st.lineno}: sys.path line computed at run time: {seg[:100]}")
                continue
            mapped = []
            for d in eo:
                rel = os.path.relpath(d, ROOT) if d.startswith(str(ROOT)) else d
                if d in namespace:
                    mapped.append("NS")
                elif rel in dir_map and len(dir_map[rel]) == 1:
                    mapped.append(str(ROOT / next(iter(dir_map[rel]))))
                else:
                    mapped.append(d)
            if "NS" in mapped:
                uses_ns = True
                simple = len(eo) == 1 and isinstance(st, ast.Expr) or (
                    isinstance(st, ast.Assign) and seg.startswith("sys.path[:0]") and len(eo) == 1)
                pos = re.match(r"sys\.path\.insert\(\s*(\d+)\s*,", seg)
                if simple and pos:
                    edits.append((seg, "codepaths.add()" if pos.group(1) == "0" else f"codepaths.add({pos.group(1)})"))
                elif simple and seg.startswith("sys.path[:0]"):
                    edits.append((seg, "codepaths.add()"))
                elif simple and ".append(" in seg:
                    edits.append((seg, "codepaths.add(len(sys.path))"))
                else:
                    todo.append(f"{new_rel}:{st.lineno}: adds scripts/ (now the group folders) with others: {seg[:120]}")
            elif [m for m in mapped] != en:
                todo.append(f"{new_rel}:{st.lineno}: added {eo}, now adds {en}, should add {mapped}: {seg[:100]}")
        if not uses_ns and str((ROOT / old_rel).parent) in namespace and \
                any(isinstance(n, (ast.Import, ast.ImportFrom)) and _imports_project(n) for n in ast.walk(tree)):
            uses_ns = True                          # relied on running from scripts/ or scripts/bench/
        if not edits and not uses_ns:
            continue
        out = src
        for a, b in edits:
            out = out.replace(a, b, 1)
        if uses_ns and "import codepaths" not in out:
            out = _insert_snippet(out, add=not any("codepaths.add" in b for _, b in edits))
        if out != src:
            print(f"fix {new_rel}: {len(edits)} lines")
            if apply:
                path.write_text(out)
    for t in todo:
        print("HAND", t)
    print(f"{len(todo)} lines need a hand fix")


def _run(st, file, ns) -> bool:
    ns["__file__"] = str(file)
    try:
        exec(compile(ast.Module(body=[st], type_ignores=[]), str(file), "exec"), ns)
        return True
    except Exception:
        return False


def _targets(st) -> list[str]:
    ts = st.targets if isinstance(st, ast.Assign) else [st.target]
    out = []
    for t in ts:
        out += [n.id for n in ast.walk(t) if isinstance(n, ast.Name)]
    return out


def _bump(seg: str, delta: int) -> str | None:
    """Raise a parents[k] / .parent chain / dirname nesting by delta levels."""
    if delta <= 0:
        return None
    m = list(re.finditer(r"parents\[(\d+)\]", seg))
    if len(m) == 1:
        k = int(m[0].group(1))
        return seg[:m[0].start(1)] + str(k + delta) + seg[m[0].end(1):]
    m = list(re.finditer(r"__file__\)(\.resolve\(\))?((?:\.parent)+)", seg))
    if len(m) == 1:
        return seg[:m[0].end(2)] + ".parent" * delta + seg[m[0].end(2):]
    return None


def _insert_snippet(src: str, add: bool = True) -> str:
    """Add the codepaths lines after the module's last top-level import of sys / pathlib (adding those if needed)."""
    tree = ast.parse(src)
    lines = src.splitlines(keepends=True)
    has_sys = any(isinstance(n, ast.Import) and any(a.name == "sys" for a in n.names) for n in tree.body)
    has_path = any(isinstance(n, ast.ImportFrom) and n.module == "pathlib" and any(a.name == "Path" for a in n.names)
                   for n in tree.body)
    anchor = 0
    for n in tree.body:
        if isinstance(n, (ast.Import, ast.ImportFrom)) and not _imports_project(n):
            anchor = n.end_lineno
        elif isinstance(n, ast.Expr) and isinstance(getattr(n, "value", None), ast.Constant) and anchor == 0:
            anchor = n.end_lineno
        else:
            break
    head = ("" if has_sys else "import sys\n") + ("" if has_path else "from pathlib import Path\n")
    snippet = SNIPPET if add else SNIPPET.replace("import codepaths; codepaths.add()  # noqa: E401,E402",
                                                  "import codepaths  # noqa: E402")
    return "".join(lines[:anchor]) + head + snippet + "\n" + "".join(lines[anchor:])


def _imports_project(n) -> bool:
    names = [a.name for a in n.names] if isinstance(n, ast.Import) else [n.module or ""]
    return any((SCRIPTS / (x.split(".")[0] + ".py")).exists() or (SCRIPTS / x.split(".")[0]).is_dir()
               or any((SCRIPTS / g / (x.split(".")[0] + ".py")).exists() for g in _groups())
               for x in names)


def _groups() -> tuple[str, ...]:
    """The group folders named in scripts/codepaths.py (read, not imported, so a staging copy reads its own)."""
    src = (SCRIPTS / "codepaths.py").read_text() if (SCRIPTS / "codepaths.py").exists() else ""
    m = re.search(r"^GROUPS\s*=\s*\(([^)]*)\)", src, re.M)
    return tuple(x.strip().strip("\"'") for x in m.group(1).split(",") if x.strip()) if m else ()


# --- data ----------------------------------------------------------------------------------------------------------
#
# refactor.py data MAP.json [--apply] moves top-level entries of data/ ({"field_runs": "common/field_runs"}) and then
#   1. retargets every symlink under data/ (absolute and relative) to the new places,
#   2. rewrites data/... paths inside text files under data/, frozen code copies included (not logs, not vendor/
#      third-party code; past freezes and audits of those files are then out of date, rerun them if needed),
#   3. rewrites data/... paths in code and docs, and moved scripts/... paths in .sh and .py files under data/,
#   4. writes scripts/common/data_layout.json, which drive_bundles.py and image_cache.py use: Google Drive keeps
#      the old names.

DATA_TEXT = {".py", ".json", ".jsonl", ".csv", ".ecsv", ".tsv", ".txt", ".sh", ".md", ".yml", ".yaml", ".ipynb"}
FROZEN_PARTS = {"vendor", "__pycache__"}
LAYOUT = SCRIPTS / "common" / "data_layout.json"


def data_pattern(names: list[str], root: Path) -> re.Pattern:
    alts = b"|".join(re.escape(n.encode()) for n in sorted(names, key=len, reverse=True))
    return re.compile(rb"(^|[\s\"'=(\[,:`]|\./|" + re.escape(str(root).encode() + b"/") + rb")data/(" + alts
                      + rb")(?=[/\"'\s,)\]}:;`]|$)", re.M)


def _data_sub(pat: re.Pattern, mapping: dict[str, str], blob: bytes) -> bytes:
    return pat.sub(lambda m: m.group(1) + b"data/" + mapping[m.group(2).decode()].encode(), blob)


def _piece_sub(mapping: dict[str, str], src: str) -> str:
    """ROOT / "data" / "bench" and os.path.join("data", "bench") in Python."""
    for old, new in mapping.items():
        for sep, joiner in ((r"\s*/\s*", " / "), (r"\s*,\s*", ", ")):
            pat = re.compile(r"(['\"])data\1" + sep + r"(['\"])" + re.escape(old) + r"\2(?![\w.-])")
            src = pat.sub(lambda m, new=new, joiner=joiner: joiner.join(m.group(1) + x + m.group(1)
                                                                       for x in ["data", *new.split("/")]), src)
    return src


def _retarget(link: Path, new_rel_of_old, root: Path, old_link: Path) -> str | None:
    """New link text for a link now at `link` that was at `old_link`, or None if unchanged."""
    t = os.readlink(link)
    absolute = os.path.isabs(t)
    old_target = Path(t) if absolute else Path(os.path.normpath(old_link.parent / t))
    try:
        rel = old_target.relative_to(root).as_posix()
    except ValueError:
        return None
    new_rel = new_rel_of_old(rel)
    if new_rel == rel and (absolute or old_link.parent == link.parent):
        return None
    new_target = root / new_rel
    out = str(new_target) if absolute else os.path.relpath(new_target, link.parent)
    return None if out == t else out


def data_move(mapping: dict[str, str], apply: bool, root: Path = ROOT, code_roots: tuple = REWRITE_ROOTS) -> dict:
    data = root / "data"
    full = {f"data/{o}": f"data/{n}" for o, n in mapping.items()}
    rev = {v: k for k, v in full.items()}

    def to_new(rel: str) -> str:
        for o in sorted(full, key=len, reverse=True):
            if rel == o or rel.startswith(o + "/"):
                return full[o] + rel[len(o):]
        return rel

    def to_old(rel: str) -> str:
        for n in sorted(rev, key=len, reverse=True):
            if rel == n or rel.startswith(n + "/"):
                return rev[n] + rel[len(n):]
        return rel

    for o, n in mapping.items():
        if not (data / o).exists() and not (data / o).is_symlink():
            raise SystemExit(f"not found: data/{o}")
        if (data / n).exists():
            raise SystemExit(f"target exists: data/{n}")
    pat = data_pattern(list(mapping), root)
    stats = {"links": 0, "data_files": 0, "code_files": 0}
    if apply:
        layout = root / "scripts" / "common" / "data_layout.json"
        layout.parent.mkdir(parents=True, exist_ok=True)
        prev = json.loads(layout.read_text()) if layout.exists() else {}
        layout.write_text(json.dumps(prev | full, indent=1, sort_keys=True) + "\n")
        for o, n in mapping.items():
            (data / n).parent.mkdir(parents=True, exist_ok=True)
            os.rename(data / o, data / n)
    moves_file = root / ".refactor" / "moved.json"
    scripts_moves = json.loads(moves_file.read_text()) if moves_file.exists() else {}
    script_rules = [(re.compile(r"(?<![\w/.-])" + re.escape(o) + r"(?![\w-])"), r["to"])
                    for o, r in sorted(scripts_moves.items(), key=lambda kv: -len(kv[0]))]
    for dirpath, dirnames, filenames in os.walk(data):
        here = Path(dirpath)
        for name in dirnames + filenames:
            p = here / name
            if p.is_symlink():
                if apply:      # moved already: work out where the link was
                    new_t = _retarget(p, to_new, root, root / to_old(p.relative_to(root).as_posix()))
                else:
                    new_t = _retarget_dry(p, to_new, root)
                if new_t is not None:
                    stats["links"] += 1
                    if apply:
                        tmp = p.with_name(p.name + ".relink")
                        os.symlink(new_t, tmp)
                        os.replace(tmp, p)
        for name in filenames:
            p = here / name
            if p.is_symlink() or p.suffix not in DATA_TEXT or FROZEN_PARTS & set(p.relative_to(data).parts):
                continue
            blob = p.read_bytes()
            out = _data_sub(pat, mapping, blob)
            if p.suffix in (".sh", ".py"):
                s = out.decode(errors="surrogateescape")
                for rx, rep in script_rules:
                    s = rx.sub(rep, s)
                out = s.encode(errors="surrogateescape")
            if out != blob:
                stats["data_files"] += 1
                if apply:
                    tmp = p.with_name(p.name + ".rewrite")
                    tmp.write_bytes(out)
                    os.replace(tmp, p)
    for r in code_roots:
        base = root / r
        files = [base] if base.is_file() else [q for q in base.rglob("*") if q.is_file() and q.suffix in TEXT_SUFFIXES
                                               and not {"__pycache__", "attic", "archive"} & set(q.relative_to(root).parts)]
        for q in files:
            if q.resolve() == Path(__file__).resolve() or q.name in ("moved.json", "data_layout.json", "test_refactor.py"):
                continue
            src = q.read_bytes()
            out = _data_sub(pat, mapping, src)
            if q.suffix == ".py":
                out = _piece_sub(mapping, out.decode(errors="surrogateescape")).encode(errors="surrogateescape")
            if out != src:
                stats["code_files"] += 1
                if apply:
                    q.write_bytes(out)
    return stats


def _retarget_dry(link: Path, to_new, root: Path) -> str | None:
    """Dry run: would this link's target change? (link has not moved yet)"""
    t = os.readlink(link)
    target = Path(t) if os.path.isabs(t) else Path(os.path.normpath(link.parent / t))
    try:
        rel = target.relative_to(root).as_posix()
    except ValueError:
        return None
    own = link.relative_to(root).as_posix()
    if to_new(rel) == rel and (os.path.isabs(t) or to_new(own) == own):
        return None
    if not os.path.isabs(t):
        new_link = root / to_new(own)
        out = os.path.relpath(root / to_new(rel), new_link.parent)
        return None if out == t else out
    return str(root / to_new(rel))


def check_data_names(mapping: dict[str, str], root: Path = ROOT) -> int:
    """String literals equal to an old data/ folder name, which may be joined to a data folder variable."""
    names = set(mapping)
    bad = 0
    for p in live_files():
        try:
            tree = ast.parse(p.read_text())
        except SyntaxError:
            continue
        for n in ast.walk(tree):
            if isinstance(n, ast.Constant) and isinstance(n.value, str) and n.value in names:
                print(f"DATANAME {os.path.relpath(p, root)}:{n.lineno}: \"{n.value}\" (now {mapping[n.value]})")
                bad += 1
    return bad


# --- reseal --------------------------------------------------------------------------------------------------------
#
# refactor.py reseal [--apply] updates SHA-256 values stored in data/ files (audits, freezes, comparisons) for files
# that `data` rewrote. A stored hash is replaced only if undoing the path rewrite gives back exactly the bytes it was
# taken of, so a file changed in any other way keeps its old hash and still fails its check.

HEX64 = re.compile(rb"(?<![0-9a-f])[0-9a-f]{64}(?![0-9a-f])")


def _undo_rules(root: Path):
    layout = json.loads((root / "scripts/common/data_layout.json").read_text())
    back = {n.removeprefix("data/"): o.removeprefix("data/") for o, n in layout.items()}
    pat = data_pattern(list(back), root)
    moves_file = root / ".refactor" / "moved.json"
    moves = json.loads(moves_file.read_text()) if moves_file.exists() else {}
    script_rules = [(re.compile(r"(?<![\w/.-])" + re.escape(r["to"]) + r"(?![\w-])"), o)
                    for o, r in sorted(moves.items(), key=lambda kv: -len(kv[1]["to"]))]

    def undo(blob: bytes, suffix: str) -> bytes:
        out = _data_sub(pat, back, blob)
        if suffix in (".sh", ".py"):
            s = out.decode(errors="surrogateescape")
            for rx, old in script_rules:
                s = rx.sub(old, s)
            out = s.encode(errors="surrogateescape")
        return out
    return undo


def reseal(apply: bool, root: Path = ROOT) -> dict:
    import hashlib
    undo = _undo_rules(root)
    files = []
    for dirpath, dirnames, filenames in os.walk(root / "data"):
        dirnames[:] = [d for d in dirnames if d not in FROZEN_PARTS]
        files += [Path(dirpath) / n for n in filenames if Path(n).suffix in DATA_TEXT
                  and not os.path.islink(os.path.join(dirpath, n))]
    base: dict[bytes, bytes] = {}      # pre-move hash -> hash now, for rewritten files that record no hashes
    start: dict[Path, bytes] = {}      # files that record hashes, as they are before this step
    for f in files:
        blob = f.read_bytes()
        if f.suffix in (".json", ".jsonl", ".txt", ".csv", ".md") and HEX64.search(blob):
            start[f] = blob
            continue
        before = undo(blob, f.suffix)
        if before != blob:
            base[hashlib.sha256(before).hexdigest().encode()] = hashlib.sha256(blob).hexdigest().encode()
    # A file that records hashes may itself be recorded elsewhere, so repeat until nothing changes. Every pass
    # starts from the bytes before this step: the move left hashes alone, so undo(start) is the file before the
    # move and its hash is the one other files recorded.
    before_move = {f: hashlib.sha256(undo(b, f.suffix)).hexdigest().encode() for f, b in start.items()}
    changed: dict[Path, bytes] = {}
    while True:
        table = dict(base)
        for f, b in start.items():
            now = hashlib.sha256(changed.get(f, b)).hexdigest().encode()
            if now != before_move[f]:
                table[before_move[f]] = now
        out = {}
        for f, b in start.items():
            new = HEX64.sub(lambda m: table.get(m.group(0), m.group(0)), b)
            if new != b:
                out[f] = new
        if out == changed:
            break
        changed = out
    if apply:
        for f, out in changed.items():
            tmp = f.with_name(f.name + ".reseal")
            tmp.write_bytes(out)
            os.replace(tmp, f)
    return {"rewritten_files": len(base), "files_with_hashes_updated": len(changed)}


# --- check ---------------------------------------------------------------------------------------------------------

def check(before: dict) -> int:
    moved = load_moved()
    now = fingerprint()
    bad = 0
    for old_file, fp in sorted(before.items()):
        new_file = new_path(old_file, moved)
        cur = now.get(new_file)
        if cur is None:
            print(f"MISSING  {old_file} -> {new_file}"); bad += 1; continue
        for name, target in fp.get("imports", {}).items():
            want = new_path(target, moved) if not target.endswith("/") else target
            got = cur["imports"].get(name)
            if got is None:
                # a dotted bench.x import is now spelled differently; accept if the same file loads
                continue
            if got != want and not want.endswith("/"):
                print(f"IMPORT   {new_file}: {name} -> {got}, was {target} (now {want})"); bad += 1
        for name, target in fp.get("imports", {}).items():
            if name not in cur["imports"] and not target.endswith("/"):
                want = new_path(target, moved)
                if want not in cur["imports"].values():
                    print(f"LOST     {new_file}: {name} (was {target})"); bad += 1
        for var, val in fp.get("paths", {}).items():
            want = new_path(val, moved)
            got = cur["paths"].get(var)
            if got is not None and got != want and not _same_dir(got, want, moved):
                print(f"PATH     {new_file}: {var} = {got}, was {val} (now {want})"); bad += 1
        for line in cur.get("unresolved_syspath", []):
            print(f"SYSPATH  {new_file}: {line}")
    bad += check_names(moved)
    print(f"{bad} problems")
    return bad


def check_names(moved: dict) -> int:
    """String literals that name a moved file by its bare name, in code whose folder no longer holds that file.

    Catches SCRIPTS / "fast_stack.py", src("s2_common.py") and the like, which no import check can see.
    """
    names: dict[str, set[str]] = {}
    for old, r in moved.items():
        n = Path(r["to"]).name
        if Path(old).name == n and Path(old).parent != Path(r["to"]).parent:
            names.setdefault(n, set()).add(str(Path(r["to"]).parent))
    bad = 0
    for p in live_files():
        rel = os.path.relpath(p, ROOT)
        try:
            tree = ast.parse(p.read_text())
        except SyntaxError:
            continue
        doc = {id(n.body[0].value) for n in ast.walk(tree)
               if isinstance(n, (ast.Module, ast.FunctionDef, ast.ClassDef, ast.AsyncFunctionDef))
               and n.body and isinstance(n.body[0], ast.Expr) and isinstance(n.body[0].value, ast.Constant)}
        for n in ast.walk(tree):
            if isinstance(n, ast.Constant) and isinstance(n.value, str) and id(n) not in doc \
                    and n.value in names and str(Path(rel).parent) not in names[n.value]:
                print(f"NAME     {rel}:{n.lineno}: \"{n.value}\" is now in {', '.join(sorted(names[n.value]))}")
                bad += 1
    return bad


def _same_dir(got: str, want: str, moved: dict) -> bool:
    """A variable that held a folder whose files all moved to the folder it now holds."""
    return any(r["to"].startswith(got.rstrip("/") + "/") for o, r in moved.items()
               if o.startswith(want.rstrip("/") + "/"))


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    a = sub.add_parser("fingerprint"); a.add_argument("out", type=Path)
    a = sub.add_parser("move"); a.add_argument("map", type=Path); a.add_argument("--apply", action="store_true")
    a = sub.add_parser("check"); a.add_argument("before", type=Path)
    a = sub.add_parser("rename"); a.add_argument("old"); a.add_argument("new"); a.add_argument("--apply", action="store_true")
    a = sub.add_parser("fixpaths"); a.add_argument("--apply", action="store_true")
    a = sub.add_parser("data"); a.add_argument("map", type=Path); a.add_argument("--apply", action="store_true")
    a = sub.add_parser("datanames"); a.add_argument("map", type=Path)
    a = sub.add_parser("reseal"); a.add_argument("--apply", action="store_true")
    a = ap.parse_args()
    if a.cmd == "data":
        print(data_move(json.loads(a.map.read_text()), a.apply))
    if a.cmd == "reseal":
        print(reseal(a.apply))
    if a.cmd == "datanames":
        check_data_names(json.loads(a.map.read_text()))
    if a.cmd == "fixpaths":
        fixpaths(a.apply)
    if a.cmd == "fingerprint":
        fp = fingerprint()
        a.out.write_text(json.dumps(fp, indent=1, sort_keys=True))
        n = sum(len(v.get("imports", {})) for v in fp.values())
        print(f"{len(fp)} files, {n} resolved imports -> {a.out}")
    elif a.cmd == "move":
        move(json.loads(a.map.read_text()), a.apply)
    elif a.cmd == "rename":
        move({a.old: a.new}, a.apply)
    elif a.cmd == "check":
        sys.exit(1 if check(json.loads(a.before.read_text())) else 0)


if __name__ == "__main__":
    main()
