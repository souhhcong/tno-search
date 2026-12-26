"""near_search: which links are kept and which patches are left to search."""
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from scripts.rubin import near_search as N


class NearSearch(unittest.TestCase):
    def test_kept_needs_distance_and_steady_brightness(self):
        self.assertTrue(N.kept(dict(distance_au=41.0, brightness_p=0.5)))
        self.assertFalse(N.kept(dict(distance_au=130.0, brightness_p=0.5)))
        self.assertFalse(N.kept(dict(distance_au=24.9, brightness_p=0.5)))
        self.assertFalse(N.kept(dict(distance_au=41.0, brightness_p=0.0001)))

    def test_unsearched_leaves_out_patches_of_the_earlier_run(self):
        with tempfile.TemporaryDirectory() as folder, patch.object(N, "SEARCHED", Path(folder)):
            (Path(folder) / "patch00007_known.json").touch()
            self.assertEqual([p["index"] for p in N.unsearched([dict(index=7), dict(index=8)])], [8])


if __name__ == "__main__":
    unittest.main()
