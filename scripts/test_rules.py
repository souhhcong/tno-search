"""Minimal repository safety rule tests (no images, GPU, or network)."""

from __future__ import annotations

import importlib.util
import json
import re
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
SCRIPTS = ROOT / "scripts"
if str(SCRIPTS) not in sys.path:
    sys.path.insert(0, str(SCRIPTS))

import codepaths  # noqa: E402

codepaths.add()
import drive_bundles  # noqa: E402

HAS_AGENT_HOOKS = (ROOT / ".agents").is_dir()
E2_PLAN_RE = re.compile(r"(?i)(?:^|[/_])e2(?:$|[/_])")


def _load_guard():
    guard_path = ROOT / ".agents/hooks/guard.py"
    spec = importlib.util.spec_from_file_location("tno_guard", guard_path)
    assert spec and spec.loader
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


class RuleTests(unittest.TestCase):
    def test_no_sealed_e2_in_tracked_plans(self):
        for plan_path in sorted(SCRIPTS.rglob("plans/*.json")):
            rel = plan_path.relative_to(ROOT).as_posix()
            data = json.loads(plan_path.read_text())

            def walk(obj):
                if isinstance(obj, dict):
                    for k, v in obj.items():
                        if k.lower() == "field" and isinstance(v, str) and v.strip().lower() == "e2":
                            self.fail(f"{rel}: sealed field E2")
                        walk(v)
                elif isinstance(obj, list):
                    for item in obj:
                        walk(item)
                elif isinstance(obj, str) and E2_PLAN_RE.search(obj):
                    self.fail(f"{rel}: sealed E2 reference {obj!r}")

            walk(data)

    def test_private_data_gitignored_and_untracked(self):
        gitignore = (ROOT / ".gitignore").read_text().splitlines()
        self.assertIn("/data/", gitignore)
        self.assertIn("/scripts/outreach/", gitignore)
        self.assertIn(".env", gitignore)
        self.assertIn(".env.*", gitignore)
        self.assertIn("data/decam_single_season/candidate_a", drive_bundles.PRIVATE)

        proc = subprocess.run(
            ["git", "ls-files"],
            cwd=ROOT,
            capture_output=True,
            text=True,
            check=True,
        )
        tracked = proc.stdout.splitlines()
        bad = [
            p
            for p in tracked
            if p.startswith(("data/", "scripts/outreach/"))
            or "candidate_a" in p.lower()
            or Path(p).name == ".env"
            or Path(p).name.startswith(".env.")
        ]
        self.assertEqual(bad, [])

    @unittest.skipUnless(HAS_AGENT_HOOKS, "no local agent hooks")
    def test_hooks_config_valid(self):
        hooks_path = ROOT / ".agents/hooks.json"
        self.assertTrue(hooks_path.is_file(), ".agents/hooks.json missing")
        cfg = json.loads(hooks_path.read_text())
        self.assertIn("tno-guard", cfg)
        pre = cfg["tno-guard"].get("PreToolUse")
        self.assertIsInstance(pre, list)
        self.assertTrue(pre)
        for group in pre:
            re.compile(group["matcher"])
            self.assertTrue(group["hooks"])
            for h in group["hooks"]:
                self.assertEqual(h["type"], "command")
                self.assertIn("guard.py", h["command"])
        self.assertTrue((ROOT / ".agents/hooks/guard.py").is_file())

    @unittest.skipUnless(HAS_AGENT_HOOKS, "no local agent hooks")
    def test_guard_hook_rules(self):
        guard = _load_guard()
        with tempfile.TemporaryDirectory() as tmp:
            tmp_root = Path(tmp)

            def call(name: str, args: dict) -> dict:
                return guard.evaluate({"toolCall": {"name": name, "args": args}}, repo_root=tmp_root)

            # Sealed E2 (deny)
            self.assertEqual(call("read_file", {"Path": "data/common/field_runs/e2/raw/a.fits"})["decision"], "deny")
            self.assertEqual(call("grep_search", {"SearchPath": "data/decam_multi_season/e2_t-01+01"})["decision"], "deny")
            self.assertEqual(call("run_command", {"CommandLine": "ls data/common/field_runs/e2/raw"})["decision"], "deny")
            self.assertEqual(call("run_command", {"CommandLine": "python3 x.py --tile e2_t-01+01"})["decision"], "deny")

            # Private data export / delete (deny)
            self.assertEqual(
                call("run_command", {"CommandLine": "rclone copy data/decam_single_season/candidate_a tnodrive:x"})["decision"],
                "deny",
            )
            self.assertEqual(
                call("run_command", {"CommandLine": "git add scripts/outreach/note.md"})["decision"],
                "deny",
            )
            self.assertEqual(
                call("run_command", {"CommandLine": "rm -rf data/decam_single_season/candidate_a"})["decision"],
                "deny",
            )
            self.assertEqual(
                call("run_command", {"CommandLine": "git add .env"})["decision"],
                "deny",
            )
            self.assertEqual(
                call("run_command", {"CommandLine": "rclone copy data/rubin/survey_link/out.json tnodrive:x"})["decision"],
                "deny",
            )
            self.assertEqual(
                call("run_command", {"CommandLine": "scp .env.local host:/tmp/"})["decision"],
                "deny",
            )

            # Push / upload confirmation (force_ask)
            self.assertEqual(call("run_command", {"CommandLine": "git push origin main"})["decision"], "force_ask")
            self.assertEqual(
                call("run_command", {"CommandLine": ".venv/bin/python -B scripts/common/drive_bundles.py upload"})["decision"],
                "force_ask",
            )
            self.assertEqual(call("run_command", {"CommandLine": "colab upload x.py"})["decision"], "force_ask")
            self.assertEqual(
                call("run_command", {"CommandLine": "rclone copy data/tile.tar tnodrive:tno-search/"})["decision"],
                "force_ask",
            )

            # Unconstrained agent freedom (allow)
            self.assertEqual(call("read_file", {"Path": "scripts/decam_multi_season/evaluate/test_bench_run.py"})["decision"], "allow")
            self.assertEqual(call("edit_file", {"Path": "scripts/common/v10_gpu.py"})["decision"], "allow")
            self.assertEqual(call("edit_file", {"Path": "scripts/rubin/survey_3.py"})["decision"], "allow")
            self.assertEqual(call("edit_file", {"Path": "scripts/rubin/plans/survey_3.json"})["decision"], "allow")
            self.assertEqual(call("run_command", {"CommandLine": "git commit -m 'msg'"})["decision"], "allow")
            self.assertEqual(call("run_command", {"CommandLine": "rm -f scripts/foo.py"})["decision"], "allow")
            self.assertEqual(
                call("run_command", {"CommandLine": ".venv/bin/python -B scripts/common/image_cache.py need data/tile/raw"})["decision"],
                "allow",
            )
            self.assertEqual(call("run_command", {"CommandLine": ".venv/bin/python -B scripts/planet_x2/ssp_fetch.py"})["decision"], "allow")
            self.assertEqual(call("run_command", {"CommandLine": ".venv/bin/python -B scripts/common/v10_bench.py"})["decision"], "allow")
            self.assertEqual(call("run_command", {"CommandLine": ".venv/bin/python -B -m scripts.rubin.fink_month"})["decision"], "allow")
            self.assertEqual(call("run_command", {"CommandLine": ".venv/bin/python -B -m scripts.rubin.survey_merge"})["decision"], "allow")
            self.assertEqual(call("run_command", {"CommandLine": "grep 'git push' docs/README.md"})["decision"], "allow")

        # Subprocess stdin -> stdout JSON smoke test
        proc = subprocess.run(
            [sys.executable, str(ROOT / ".agents/hooks/guard.py")],
            input=json.dumps({"toolCall": {"name": "run_command", "args": {"CommandLine": "git status"}}}),
            capture_output=True,
            text=True,
            check=True,
        )
        self.assertEqual(json.loads(proc.stdout), {"decision": "allow"})


if __name__ == "__main__":
    unittest.main()
