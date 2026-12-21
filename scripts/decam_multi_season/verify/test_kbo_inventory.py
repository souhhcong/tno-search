import unittest

from scripts.decam_multi_season.verify.kbo_inventory import outside_seal, summarize


class InventoryTest(unittest.TestCase):
    def test_season_counts(self):
        rows = [dict(exp=i, season=year, night=night, snr=snr)
                for i, (year, night, snr) in enumerate([
                    (2015, 1, 5), (2015, 1, 8), (2016, 2, None), (2016, 3, -7), (2017, 4, 4.99)])]
        result = summarize(rows)
        self.assertEqual(result["seasons"], 3)
        self.assertEqual(result["repeat_seasons"], 2)
        self.assertEqual(result["repeat_night_seasons"], 1)
        self.assertEqual(result["strong_seasons"], 1)
        self.assertEqual(result["by_season"][2016]["usable"], 1)
        with self.assertRaises(ValueError):
            summarize(rows + rows[:1])

    def test_exclusion(self):
        self.assertFalse(outside_seal(9.5, -43.998))
        self.assertFalse(outside_seal(11, -44))
        self.assertTrue(outside_seal(40, 0))
