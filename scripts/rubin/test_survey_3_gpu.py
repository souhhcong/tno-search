"""Exercise the survey_3 Metal worker with a disposable two-cell catalogue."""
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
import unittest
from unittest.mock import patch

from scripts.rubin.test_survey_3 import R, S, tiny_export


class MetalFixture(unittest.TestCase):
    def test_all_steps(self):
        with TemporaryDirectory() as tmp, patch.object(R, "ROOT", Path(tmp) / "attempt"), \
                patch.multiple(S, EXPORT=Path(tmp), RECALL=Path(tmp) / "known.csv"):
            tiny_export(Path(tmp))
            with patch.object(R, "current_month", return_value="2027-01"):
                R.bind("fixture")
            folder = R.ROOT / "validation"
            folder.mkdir()
            make, replay = S.make_fakes, R.P.opportunities
            with patch.object(S, "make_fakes", lambda split, n: make(split, 8)), \
                    patch.object(R.P, "opportunities", lambda split, n: replay(split, 8)):
                R.process_split("validation", SimpleNamespace(value=0))
            report = R.read(folder / "sealed/summary.json")
            self.assertEqual(set(report["diagnostics"]), set(R.M.EXTRA))
            self.assertEqual(report["known"]["eligible"], 15)
            self.assertEqual(len(report["shuffles"]), 20)
            self.assertNotIn("real_only_links", report)
            self.assertFalse(report["passed"])  # the fixture knowns do not move
