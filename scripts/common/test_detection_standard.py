import copy
import json
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

sys.path.insert(0, str(next(p for p in Path(__file__).resolve().parents if p.name == "scripts")))
import codepaths; codepaths.add()  # noqa: E401,E402

import detection_standard as ds


def position(time, snr=8.0, obscode="W84", data="survey", **changes):
    return {"time": time, "obscode": obscode, "data": data, "snr": snr, "images": [f"{obscode} {time}"],
            "elsewhere": {"snr": 0.5, "expected_snr": 8.0, "moved_arcsec": 40.0}} | changes


def night(date, **changes):
    return [position(f"{date}T03:00:00", **changes), position(f"{date}T04:00:00", **changes)]


def good_evidence():
    """Three nights in 2016 and two in 2019, with an orbit and a passing hidden-season test."""
    dates = ("2016-03-07", "2016-03-09", "2016-04-08", "2019-04-02", "2019-04-03")
    return {"object": "test", "positions": [p for d in dates for p in night(d)],
            "fit": {"chi2": 15.0, "degrees_of_freedom": 14},
            "hidden_seasons": [{"night": "2019-04-02", "rules_fixed_first": True, "random_places": 1000, "random_as_strong": 9,
                                "night_fluxes": [{"flux": 1.0, "error": 0.1}, {"flux": 1.1, "error": 0.1}]}]}


class GradeCase(unittest.TestCase):
    def setUp(self):
        self.evidence = good_evidence()

    def grade(self):
        return ds.grade(self.evidence)

    def failed(self):
        return [c.name for c in self.grade().checks if not c.passed]

    def assert_ready(self):
        self.assertEqual(self.failed(), [])
        self.assertEqual(self.grade().level, ds.READY)

    def assert_not_ready(self, *failed):
        self.assertEqual(self.failed(), list(failed))
        self.assertEqual(self.grade().level, ds.DETECTION)


class TestWithoutOrbit(GradeCase):
    def setUp(self):
        self.evidence = {"object": "test", "positions": night("2016-03-07")}

    def test_one_full_night_is_a_detection_and_never_more(self):
        self.assertEqual(self.grade().level, ds.DETECTION)
        self.evidence["positions"] = good_evidence()["positions"]
        self.assertEqual(self.grade().level, ds.DETECTION)
        self.assertIn("one orbit fits every position", self.failed())

    def test_single_positions_are_only_a_lead(self):
        self.evidence["positions"] = good_evidence()["positions"][::2]
        self.assertEqual(self.grade().level, ds.LEAD)

    def test_an_orbit_does_not_replace_the_detection_night(self):
        self.evidence = good_evidence() | {"positions": good_evidence()["positions"][::2]}
        self.assertEqual(self.grade().level, ds.LEAD)


class TestWithOrbit(GradeCase):
    def test_complete_evidence_is_ready(self):
        self.assert_ready()

    def test_order_does_not_matter_and_input_is_kept(self):
        before = copy.deepcopy(self.evidence)
        backwards = self.evidence | {"positions": self.evidence["positions"][::-1]}
        self.assertEqual(self.grade(), ds.grade(backwards))
        self.assertEqual(self.evidence, before)

    def test_poor_or_missing_fit_fails(self):
        self.evidence["fit"]["chi2"] = 40.0
        self.assertIn("one orbit fits every position", self.failed())
        del self.evidence["fit"]
        self.assertIn("one orbit fits every position", self.failed())

    def test_nights_the_orbit_predicts_need_one_strong_position_and_no_empty_place(self):
        self.evidence["positions"][2:] = [p | {"elsewhere": None} for p in self.evidence["positions"][2::2]]
        self.assert_ready()

    def test_weak_positions_do_not_count(self):
        self.evidence["positions"][8:] = night("2019-04-03", snr=3.4)
        self.assertIn("MPC: enough nights in each apparition", self.failed())

    def test_the_mark_depends_on_the_observatory_and_the_kind_of_image(self):
        for obscode, data, enough, too_little in (("W84", "survey", 3.5, 3.49), ("W84", "deep", 4.0, 3.99), ("T09", "survey", 4.5, 4.49), ("250", "infrared", 8.0, 7.99)):
            for snr, passes in ((enough, True), (too_little, False)):
                self.evidence["positions"][8:] = night("2019-04-03", snr=snr, obscode=obscode, data=data)
                self.assertEqual("MPC: enough nights in each apparition" not in self.failed(), passes, (obscode, data, snr))

    def test_a_hubble_optical_image_never_counts_on_an_orbit(self):
        self.assertFalse(ds.reaches_orbit_mark(position("2016-03-07T03:00:00", 88.0, "250", "optical")))

    def test_other_observatories_need_snr_five(self):
        self.assertTrue(ds.reaches_orbit_mark(position("2016-03-07T03:00:00", 5.0, "F51", None)))
        self.assertFalse(ds.reaches_orbit_mark(position("2016-03-07T03:00:00", 4.99, "F51", None)))

    def test_a_measured_position_must_name_its_kind_of_image(self):
        self.evidence["positions"][0]["data"] = None
        with self.assertRaisesRegex(ValueError, "must be one of short, survey, deep"):
            self.grade()

    def test_a_reported_position_without_snr_needs_no_kind(self):
        self.evidence["positions"].append(position("2016-03-07T05:00:00", None, data=None))
        self.assert_ready()

    def test_the_mpc_rule_on_nights_still_holds(self):
        del self.evidence["positions"][:2]
        self.assert_not_ready("MPC: enough nights in each apparition")

    def test_arc_limit_is_730_days(self):
        def with_second_season(*dates):
            self.evidence["positions"][6:] = [p for d in dates for p in night(d)]
            self.evidence["hidden_seasons"][0]["night"] = dates[0]
        with_second_season("2018-03-05", "2018-03-06")  # 729 days
        self.assert_not_ready("arc of two years")
        with_second_season("2018-03-06", "2018-03-07")
        self.assert_ready()

    def test_single_positions_at_the_start_are_not_reported(self):
        self.evidence["positions"] = [position("2016-03-05T03:00:00"), *self.evidence["positions"][:-1]]
        self.assert_ready()

    def test_weak_nights_cannot_bridge_three_nights_into_one_season(self):
        strong = [p for d in ("2016-01-01", "2017-01-01", "2018-01-05") for p in night(d)]
        weak = [p for d in ("2016-07-01", "2017-07-01") for p in night(d, snr=2.0)]
        self.evidence |= {"positions": strong + weak, "hidden_seasons": []}
        self.assert_not_ready("the orbit finds another season again", "MPC: 3 nights span at most 15 days", "MPC: enough nights in each apparition")


class TestFirstSeason(GradeCase):
    def test_it_is_the_season_that_was_never_hidden(self):
        """2019 has more nights, but it was predicted from 2016."""
        self.evidence["positions"] += night("2019-04-10") + night("2019-04-11")
        self.assert_ready()

    def test_a_season_that_failed_its_test_cannot_be_first(self):
        self.evidence["positions"] = self.evidence["positions"][6:]
        self.evidence["hidden_seasons"][0]["random_as_strong"] = 500
        self.assertIn("a season to start from", self.failed())

    def test_two_untested_seasons_do_not_both_count(self):
        self.evidence["hidden_seasons"] = []
        self.assertEqual(self.grade().left_out, {"Apr 2019": "failed: tested once, 0 tests given"})
        self.assertIn("the orbit finds another season again", self.failed())


class TestHiddenSeason(GradeCase):
    def assert_left_out(self, reason, **values):
        self.evidence["hidden_seasons"][0].update(values)
        self.assertEqual(self.grade().level, ds.DETECTION)
        self.assertTrue(self.grade().left_out["Apr 2019"].startswith(f"failed: {reason}"), self.grade().left_out)

    def test_random_share_must_be_below_one_percent(self):
        self.assert_left_out("random places rarely as strong", random_as_strong=10)

    def test_needs_a_thousand_random_places(self):
        self.assert_left_out("enough random places", random_places=999, random_as_strong=0)

    def test_rules_must_come_first(self):
        self.assert_left_out("rules fixed before", rules_fixed_first=False)

    def test_needs_two_nights(self):
        self.assert_left_out("two nights measured", night_fluxes=[{"flux": 1.0, "error": 0.1}])

    def test_bright_source_paired_with_noise_fails(self):
        self.assert_left_out("nights agree in brightness", night_fluxes=[{"flux": 2.2, "error": 0.06}, {"flux": 0.5, "error": 0.09}])

    def test_flux_far_from_expected_fails(self):
        self.assert_left_out("found again", night_fluxes=[{"flux": 3.0, "error": 0.1}, {"flux": 3.0, "error": 0.1}])

    def test_a_season_is_tested_once(self):
        self.evidence["hidden_seasons"] *= 2
        self.assert_left_out("tested once, 2")

    def test_a_failed_season_is_left_out_and_does_not_sink_the_others(self):
        self.evidence["positions"] += night("2021-04-02") + night("2021-04-03")
        self.evidence["hidden_seasons"].append(self.evidence["hidden_seasons"][0] | {"night": "2021-04-02", "random_as_strong": 300})
        self.assert_ready()
        self.assertEqual(list(self.grade().left_out), ["Apr 2021"])


class TestNight(unittest.TestCase):
    def is_detection(self, positions):
        nights = ds.split_nights(positions)
        self.assertEqual(len(nights), 1)
        return nights[0].is_detection

    def test_limit_is_snr_five_in_each_image_whatever_the_orbit_mark(self):
        self.assertFalse(self.is_detection(night("2016-03-07", snr=4.9)))
        self.assertTrue(self.is_detection(night("2016-03-07", snr=5.0)))
        self.assertFalse(self.is_detection([position("2016-03-07T03:00:00", 20.0), position("2016-03-07T04:00:00", 4.99)]))

    def test_unmeasured_or_nan_never_passes(self):
        self.assertFalse(self.is_detection(night("2016-03-07", snr=None)))
        self.assertFalse(self.is_detection(night("2016-03-07", snr=float("nan"))))
        self.assertFalse(self.is_detection(night("2016-03-07", elsewhere=None)))

    def test_place_must_be_empty_in_a_deep_enough_image_after_moving(self):
        empty = {"snr": 0.5, "expected_snr": 8.0, "moved_arcsec": 40.0}
        for change in ({"snr": 3.0}, {"snr": -3.0}, {"expected_snr": 4.9}, {"moved_arcsec": 2.9}):
            self.assertFalse(self.is_detection(night("2016-03-07", elsewhere=empty | change)), change)

    def test_two_observatories_do_not_add_up_to_one_night(self):
        self.assertFalse(self.is_detection([position("2016-03-07T03:00:00"), position("2016-03-07T10:00:00", obscode="T09")]))

    def test_night_may_cross_midnight(self):
        self.assertTrue(self.is_detection([position("2016-03-07T23:30:00"), position("2016-03-08T00:30:00")]))

    def test_seasons_split_after_237_days(self):
        nights = ds.split_nights(night("2016-01-01") + night("2016-08-25") + night("2017-04-20"))
        self.assertEqual([len(s.nights) for s in ds.split_seasons(nights)], [2, 1])


class TestIndependence(unittest.TestCase):
    def test_an_image_counts_once(self):
        pair = night("2016-03-07", images=["same"])
        with self.assertRaisesRegex(ValueError, "same"):
            ds.grade({"positions": pair})

    def test_one_position_per_time(self):
        pair = [position("2016-03-07T03:00:00", images=[i]) for i in ("a", "b")]
        with self.assertRaisesRegex(ValueError, "same time"):
            ds.grade({"positions": pair})


class TestCommand(unittest.TestCase):
    def test_exit_status_follows_the_grade(self):
        weak = good_evidence()
        weak["positions"] = weak["positions"][:1]
        for evidence, status in ((good_evidence(), 0), (weak, 1)):
            with tempfile.TemporaryDirectory() as folder:
                path = Path(folder) / "evidence.json"
                path.write_text(json.dumps(evidence))
                run = subprocess.run([sys.executable, "-B", ds.__file__, str(path)], capture_output=True, text=True)
            self.assertEqual(run.returncode, status, run.stderr)


if __name__ == "__main__":
    unittest.main()
