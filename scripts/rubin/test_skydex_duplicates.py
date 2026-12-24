"""Duplicate finding on made-up objects. No Skydex copy or downloads needed."""
import tempfile
import unittest
from pathlib import Path

import numpy as np

from scripts.rubin import skydex_duplicates as D
from scripts.rubin import test_known_catalogue as T

HEADER = "trkSub|provID|stn|obsTime|ra|dec|rmsRA|rmsDec\n"
FIRST = (61000.1, 61003.1, 61010.1, 61030.1, 61060.1)
LATER = (61380.1, 61384.1)


def seen(name, k, mjd, entry="one", seed=0):
    """Object k of the test catalogue as Rubin would list it, with 0.1 arcsec noise."""
    mjd = np.array(mjd)
    ra, dec = T.seen(T.orbits(), k, mjd) + np.random.default_rng(seed).normal(0, .1 / 3600, (2, len(mjd)))
    t, place = D.stations(mjd, ["X05"] * len(mjd), [None] * len(mjd))
    return D.Tracked(frozenset({entry}), frozenset({name}), mjd, t, ra, dec, np.full(len(mjd), .1), place)


class SkydexDuplicates(unittest.TestCase):
    def test_reads_tables_and_drops_repeats(self):
        row = "AAA1||X05|2026-01-0{}T03:00:00Z|150.0|2.0|0.05|0.05\n"
        with tempfile.TemporaryDirectory() as folder:
            for entry, text in dict(one=HEADER + row.format(1) * 2 + row.format(2), two=HEADER + row.format(2) + row.format(3)).items():
                path = Path(folder, "findings", "code", entry, "x.psv")
                path.parent.mkdir(parents=True)
                path.write_text(text)
            [only] = D.load(Path(folder))
        self.assertEqual((sorted(only.entries), len(only.mjd)), (["one", "two"], 3))
        self.assertEqual(only.sigma.tolist(), [D.SIGMA_FLOOR] * 3)

    def test_spacecraft_place_is_used_and_required(self):
        row = dict(pos1="1500000", pos2="0", pos3="0", sys="ICRF_KM", ctr="399")
        _, place = D.stations(np.array([61000., 61000.]), ["289", "X05"], [D.offset_km(row), None])
        self.assertAlmostEqual((place[0] - place[1])[0] * D.AU_KM, 1.5e6, delta=7000)
        self.assertIsNone(D.offset_km({}))

    def test_shared_detections_under_two_names(self):
        a, b, c = seen("A", 0, FIRST), seen("B", 0, FIRST[2:] + LATER, "two"), seen("C", 1, FIRST, "three")
        self.assertEqual(D.shared_pairs([a, b, c]), {(0, 1): 3})

    def test_same_orbit_another_season(self):
        a, same, other = seen("A", 0, FIRST), seen("B", 0, LATER, "two", 1), seen("C", 1, LATER, "three", 2)
        alone = D.fit_alone(a)
        self.assertEqual(D.predicted(alone, [same, other]), [0])
        self.assertLess(D.compare(a, alone, same)["excess"], 1)
        [moved] = D.slid([same], np.random.default_rng(0))
        got = D.compare(a, alone, moved)
        self.assertTrue(got is None or got["excess"] > 10)

    def test_orbit_without_positions(self):
        cat = T.orbits()
        a = seen("A", 0, FIRST + LATER + (61750.1, 61790.1))
        own = {0: D.shape_of(D.fit_alone(a))}
        rows = [dict(name=n, **{k: str(cat[k][j]) for k in ("a", "e", "incl", "node", "peri")}) for j, n in enumerate(("B", "C"))]
        orbits = [D.Published(frozenset({"two"}), frozenset({n}), o) for n, o in map(D.published_orbit, rows)]
        D_error, D.SHAPE_ERROR = D.SHAPE_ERROR, np.array([.004, .004, .02, .02, .02])  # the test orbits are heliocentric
        try:
            real, chance = D.shape_pairs([a], own, orbits, 2)
        finally:
            D.SHAPE_ERROR = D_error
        self.assertEqual([(x.label, y.label) for x, y, _ in real], [("A", "B")])
        self.assertEqual(chance, [0, 0])
        self.assertIsNone(D.published_orbit(dict(rows[0], a="2.7")))

    def test_follow_ups_count_as_part_of_the_entry(self):
        with tempfile.TemporaryDirectory() as folder:
            for path, text in {"one.md": "page", "followups/one/link.md": "AAA1 = BBB2"}.items():
                (Path(folder, "findings") / path).parent.mkdir(parents=True, exist_ok=True)
                Path(folder, "findings", path).write_text(text)
            self.assertEqual(D.entry_texts(Path(folder)), {"one": "PAGE\nAAA1 = BBB2"})

    def test_what_skydex_already_says(self):
        a, b, c = seen("AAA1", 0, FIRST), seen("BBB2", 0, LATER, "two"), seen("AAA1", 0, LATER, "three")
        self.assertEqual(D.status(a, b, {}), "NOT LINKED")
        self.assertEqual(D.status(a, b, {"two": D.plain("This is AA-A1 again.")}), "mentioned")
        self.assertEqual(D.status(a, b, {"two": D.plain("This is not AAA12.")}), "NOT LINKED")
        self.assertEqual(D.status(a, b, {"one": D.plain("See also [two].")}), "only entry mentioned")
        self.assertEqual(D.status(a, c, {}), "same name")

    def test_one_name_written_differently(self):
        self.assertEqual(D.unpacked("K25MZ1C"), D.unpacked("2025 MC351"))
        self.assertEqual(D.unpacked("K26F00A"), "2026FA")
        self.assertEqual(D.plain("MC-KBO01 is 2026 DW91, since 2026"), "MCKBO01 IS 2026DW91, SINCE 2026")


if __name__ == "__main__":
    unittest.main()
