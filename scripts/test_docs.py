"""Check active local documentation links without network or research data."""

import re
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


class Documentation(unittest.TestCase):
    def test_local_links(self):
        pages = [*ROOT.glob("*.md"), *(ROOT / "docs").glob("*.md"), ROOT / "scripts/README.md"]
        for page in pages:
            for link in re.findall(r"\]\(([^)#\s]+)", page.read_text()):
                if ":" in link:
                    continue
                with self.subTest(page=page.name, target=link):
                    self.assertTrue((page.parent / link).exists(), link)


if __name__ == "__main__":
    unittest.main()
