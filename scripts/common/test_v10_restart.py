"""Metal failures retry once on Metal, then stop. They never move to the CPU."""

import contextlib
import io
import os
import sys
import tempfile
import unittest
from pathlib import Path
from subprocess import CalledProcessError
from unittest.mock import patch
sys.path.insert(0, str(next(p for p in Path(__file__).resolve().parents if p.name == "scripts")))
import codepaths; codepaths.add()  # noqa: E401,E402

import logged
import v10_process as prep
import v10_stack
from v10_prep_gpu import MetalError


class RestartTests(unittest.TestCase):
    def build(self, **env):
        with (
            patch.object(sys, "argv", ["v10_process.py", "stage/s2_process.py", "--x"]),
            patch.object(sys, "path", list(sys.path)),
            patch.dict(os.environ, {"V10_PREP": "auto", "V10_DECODE": "astropy"} | env),
            patch.object(prep, "select_backend"),
            patch("runpy.run_path", side_effect=MetalError("lost device")),
            patch("os.execve", side_effect=SystemExit) as restart,
            contextlib.redirect_stdout(io.StringIO()) as out,
        ):
            try:
                prep.main()
            except (SystemExit, MetalError) as exc:
                return type(exc), restart, out.getvalue()

    def test_preparation(self):
        kind, restart, out = self.build()
        self.assertIs(kind, SystemExit)
        _, cmd, env = restart.call_args.args
        self.assertEqual(cmd[-1], "--x")
        self.assertEqual((env["V10_PREP"], env[prep.RESTARTED]), ("metal", "1"))
        self.assertTrue(out.startswith(logged.ALERT))
        kind, restart, out = self.build(**{prep.RESTARTED: "1"})
        self.assertIs(kind, MetalError)
        restart.assert_not_called()
        self.assertIn("stopping", out)

    def search(self, results, device="auto"):
        import fast_stack

        with (
            patch.object(sys, "argv", ["v10_stack.py", "stage/s2_stack.py"]),
            patch.object(sys, "path", list(sys.path)),
            patch.object(sys, "platform", "darwin"),
            patch("os.uname") as system,
            patch.dict(os.environ, V10_DEVICE=device),
            patch.object(fast_stack, "search", return_value="cpu"),
            patch("v10_gpu.grid_search", side_effect=results) as gpu,
            patch("runpy.run_path") as run,
            contextlib.redirect_stdout(io.StringIO()) as out,
        ):
            system.return_value.machine = "arm64"
            found = []
            run.side_effect = lambda *_, **__: found.append(fast_stack.search())
            v10_stack.main()
            return found, gpu.call_count, out.getvalue()

    def test_grid_search(self):
        from v10_gpu import Unavailable

        lost = RuntimeError("lost device")
        found, calls, out = self.search([lost, "metal"])
        self.assertEqual((found, calls), (["metal"], 2))
        self.assertTrue(out.startswith(logged.ALERT))
        with self.assertRaisesRegex(RuntimeError, "lost device"):
            self.search([lost, lost])
        found, calls, out = self.search([Unavailable("no device")])
        self.assertEqual((found, calls), (["cpu"], 1))
        self.assertTrue(out.startswith(logged.ALERT))
        with self.assertRaises(Unavailable):
            self.search([Unavailable("no device")], device="metal")

    def test_alerts_reach_the_caller(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "step.log"
            code = "print('quiet'); print('ALERT: retrying'); raise SystemExit(%d)"
            for status in (0, 3):
                cmd = [sys.executable, "-c", code % status]
                with contextlib.redirect_stderr(io.StringIO()) as err:
                    if status:
                        with self.assertRaises(CalledProcessError):
                            logged.run(cmd, path)
                    else:
                        logged.run(cmd, path)
                self.assertIn("ALERT: retrying", err.getvalue())
                self.assertNotIn("quiet", err.getvalue())
                self.assertEqual("step failed" in err.getvalue(), bool(status))


if __name__ == "__main__":
    unittest.main()
