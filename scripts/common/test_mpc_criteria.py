"""One test per criterion in docs/mpc-criteria.md, each at its limit."""
import copy
import json
import subprocess
import sys
import tempfile
import unittest
from datetime import datetime, timedelta, timezone
from pathlib import Path

sys.path.insert(0, str(next(p for p in Path(__file__).resolve().parents if p.name == "scripts")))
import codepaths; codepaths.add()  # noqa: E401,E402

import mpc_criteria as mpc

START = datetime(2016, 3, 7, 3, tzinfo=timezone.utc)
GOOD_ORBIT = {"converged": True, "rms_arcsec": 0.5, "eccentricity": 0.49,
              "sigma": {"semimajor_axis": 0.049, "perihelion_distance": 0.049, "inclination": 0.49, "eccentricity": 0.049}}


def tracklet(day, positions=2, obscode="W84"):
    """Positions one hour apart, the first `day` days after START."""
    return mpc.Tracklet(obscode, tuple(START + timedelta(days=day, hours=h) for h in range(positions)))


def tracklets(*days):
    return [tracklet(d) for d in days]


class TrackletCase(unittest.TestCase):
    def assert_fails(self, found, *names):
        self.assertEqual([c.name for c in mpc.check_tracklets(found) if not c.passed], list(names))


class TestTracklets(TrackletCase):
    def test_three_nights_in_a_few_days_pass(self):
        self.assert_fails(tracklets(0, 1, 4))

    def test_two_nights_fail(self):
        self.assert_fails(tracklets(0, 4), "at least 3 nights")

    def test_arc_limit_is_three_days(self):
        self.assert_fails(tracklets(0, 1, 2.9), "arc of at least 3 days")  # ends 2.94 days after the start
        self.assert_fails(tracklets(0, 1, 3))

    def test_three_nights_may_not_span_more_than_fifteen_days(self):
        self.assert_fails(tracklets(0, 1, 14.9))
        self.assert_fails(tracklets(0, 1, 15), "3 nights span at most 15 days")
        self.assert_fails(tracklets(0, 1, 2, 60))

    def test_single_positions_at_both_ends_fail(self):
        middle = tracklets(1, 2)
        name = "the arc does not start and end with single positions"
        self.assert_fails([tracklet(0, 1), *middle, tracklet(4, 1)], name)
        self.assert_fails([tracklet(0, 2), *middle, tracklet(4, 1)])
        self.assert_fails([tracklet(0, 1), *middle, tracklet(4, 2)])


class TestApparitions(TrackletCase):
    enough = "enough nights in each apparition"

    def test_a_single_tracklet_is_not_an_apparition(self):
        self.assert_fails(tracklets(0, 1, 2, 3, 400), "neither of two apparitions is a single tracklet", self.enough)

    def test_two_tracklets_on_one_night_are_not_two_nights(self):
        self.assert_fails([*tracklets(0, 1, 2, 400), tracklet(400.1, obscode="T09")], self.enough)

    def test_nights_by_number_of_apparitions(self):
        for nights, passes in (([3], True), ([2, 3], True), ([3, 1], False), ([2, 2], False),
                               ([3, 1, 1], True), ([2, 2, 2], False), ([1, 1, 3, 1], True), ([2, 2, 2, 2], False),
                               ([3, 1, 1, 1, 1], True), ([2, 2, 1, 1, 1], True), ([2, 1, 1, 1, 1], False)):
            self.assertEqual(mpc.enough_nights_per_apparition(nights), passes, nights)

    def test_a_new_apparition_starts_after_a_gap_of_237_days(self):
        self.assertEqual(len(mpc.split_apparitions([tracklet(0, 1), tracklet(237, 1)])), 1)
        self.assertEqual(len(mpc.split_apparitions([tracklet(0, 1), tracklet(237.1, 1)])), 2)


class TestNights(unittest.TestCase):
    def test_nights_are_more_than_three_quarters_of_a_day_apart(self):
        self.assertEqual(mpc.count_nights([tracklet(0, 1), tracklet(0.75, 1)]), 1)
        self.assertEqual(mpc.count_nights([tracklet(0, 1), tracklet(0.76, 1)]), 2)

    def test_the_gap_is_between_positions_not_between_starts(self):
        """Hubble images of 30 and 31 January 2012: they start 0.72 days apart but span 0.87 days."""
        times = tuple(START + timedelta(days=d) for d in (0.717, 0.724, 0.849, 0.873))
        self.assertEqual(mpc.count_nights([tracklet(0), mpc.Tracklet("250", times)]), 2)


class TestOrbit(unittest.TestCase):
    def passes(self, days, **changes):
        return mpc.check_short_arc(tracklets(*days), GOOD_ORBIT | changes).passed

    def test_short_arc_needs_small_residuals_or_a_good_orbit(self):
        for days in ((0, 1, 4), (0, 1, 2, 4)):
            self.assertTrue(self.passes(days))
            self.assertTrue(self.passes(days, rms_arcsec=0.25, sigma=None))
            self.assertFalse(self.passes(days, rms_arcsec=0.26, sigma=None))
            self.assertFalse(mpc.check_short_arc(tracklets(*days), None).passed)

    def test_every_orbit_limit_counts(self):
        self.assertFalse(self.passes((0, 1, 4), eccentricity=0.5))
        for name, limit in mpc.MAX_SIGMA.items():
            for value in (limit, None):
                self.assertFalse(self.passes((0, 1, 4), sigma=GOOD_ORBIT["sigma"] | {name: value}), name)

    def test_short_means_15_days_for_three_nights_and_10_for_more(self):
        poor = {"sigma": None}
        self.assertFalse(self.passes((0, 1, 14.9), **poor))
        self.assertFalse(self.passes((0, 1, 2, 9.9), **poor))
        self.assertTrue(self.passes((0, 1, 2, 10), **poor))

    def test_fit_must_be_stated_to_converge(self):
        for fit in (None, {}, {"converged": False}):
            self.assertFalse(mpc.check_converged(fit).passed)
        self.assertTrue(mpc.check_converged({"converged": True}).passed)


class TestDesignations(unittest.TestCase):
    def extends(self, *days, **changes):
        known = {"oppositions": 1, "near_earth": False, "first": "2016-03-07T03:00:00", "last": "2016-05-07T03:00:00"}
        return mpc.check_extension(known | changes, tracklets(*days)).passed

    def test_one_night_cannot_add_a_second_apparition(self):
        self.assertFalse(self.extends(400))
        self.assertFalse(self.extends(400, 400.1))
        self.assertFalse(self.extends(30, 400))
        self.assertFalse(self.extends(-400))
        self.assertTrue(self.extends(400, 401))

    def test_exceptions(self):
        self.assertTrue(self.extends(400, near_earth=True))
        self.assertTrue(self.extends(1500, oppositions=2))
        self.assertTrue(self.extends(100))  # same apparition
        self.assertTrue(self.extends(400, 800))  # single nights in two more apparitions

    def test_missing_facts_fail(self):
        for name in ("oppositions", "near_earth", "first", "last"):
            self.assertFalse(self.extends(400, 401, **{name: None}), name)

    def test_two_distant_one_opposition_objects_cannot_be_joined(self):
        def passes(*facts):
            return mpc.check_distant_designations([dict(oppositions=o, perihelion_au=q) for o, q in facts]).passed
        self.assertFalse(passes((1, 40.0), (1, 38.0)))
        self.assertFalse(passes((1, 5.51), (1, 5.51)))
        self.assertTrue(passes((1, 5.5), (1, 40.0)))
        self.assertTrue(passes((2, 40.0), (1, 40.0)))
        self.assertFalse(passes((2, 40.0), (2, None)))


def submission():
    """A header and one link of each kind."""
    itf = [["abc1", "20160307", "W84"], ["abc2", "2016 03 08.12500000", "W84"], ["abc3", "2016-03-11T03:00:00Z", "W84"]]
    return {"header": {"name": "J. Doe", "email": "j.doe@example.com"},
            "links": {"itf": {"trksubs": itf}, "extend": {"designations": ["K15A53T"], "trksubs": itf[:2]},
                      "join": {"designations": ["K15A53T", "s2334"]}}}


def evidence():
    times = [[f"2016-03-{d}T03:00:00", f"2016-03-{d}T04:00:00"] for d in ("07", "08", "11")]
    one = {"oppositions": 1, "perihelion_au": 40.0, "near_earth": False, "first": "2015-01-10T03:00:00", "last": "2015-02-10T03:00:00"}
    return {"itf": {"tracklet_times": times, "fit": GOOD_ORBIT},
            "extend": {"tracklet_times": times[:2], "fit": GOOD_ORBIT, "designations": {"K15A53T": one}},
            "join": {"fit": GOOD_ORBIT, "designations": {"K15A53T": one, "s2334": one | {"oppositions": 9}}}}


class TestSubmission(unittest.TestCase):
    def setUp(self):
        self.submission, self.evidence = submission(), evidence()

    def failed(self):
        results = mpc.check_submission(self.submission, self.evidence)
        return {name: [c.name for c in checks if not c.passed] for name, checks in results.items() if not all(c.passed for c in checks)}

    def test_good_submission_passes_and_is_kept(self):
        before = copy.deepcopy((self.submission, self.evidence))
        self.assertEqual(self.failed(), {})
        self.assertEqual((self.submission, self.evidence), before)

    def test_header_and_links_are_required(self):
        self.submission = {}
        self.assertEqual(len(self.failed()["header"]), 2)

    def test_header_must_be_plain(self):
        for name in ("", "J. Doé", "J. Doe [ETH]"):
            self.submission["header"]["name"] = name
            self.assertIn("header", self.failed(), name)

    def test_bad_format_fails(self):
        for link in ({"designations": ["2015 TA53", "s2334"]}, {"designations": ["K15A53T"]}, {"trksubs": [["a", "7 March", "W84"]] * 3},
                     {"trksubs": [["a", "20160307"]] * 3}, {"designations": ["K15A53T", "s2334"], "orbit": {"epoch": 1.0}}):
            self.submission["links"]["join"] = link
            self.assertEqual(self.failed(), {"join": ["submission format"]}, link)

    def test_packed_designations(self):
        for good in ("03202", "s2334", "~000z", "J95X00A", "K25Dz9Z", "_QC0aEM", "PLS2040", "J95A010"):
            self.assertTrue(mpc.PACKED.fullmatch(good), good)
        for bad in ("3202", "2015 TA53", "K15I53T", "K15A53", "_QC0000 "):
            self.assertFalse(mpc.PACKED.fullmatch(bad), bad)

    def test_neocp_links_are_left_to_a_person(self):
        self.submission["links"]["itf"]["identification_type"] = "neocp"
        self.assertEqual(self.failed(), {"itf": ["criteria exist for this kind of link"]})

    def test_missing_evidence_fails_every_kind(self):
        for fact in self.evidence.values():
            del fact["fit"]
        self.assertEqual(set(self.failed()), {"itf", "extend", "join"})

    def test_times_must_match_the_submission(self):
        times = self.evidence["itf"]["tracklet_times"]
        for wrong in (times[:2], [times[1], times[0], times[2]], [times[0] + times[1], times[1], times[2]]):
            self.evidence["itf"]["tracklet_times"] = wrong
            with self.assertRaises(ValueError):
                mpc.check_submission(self.submission, self.evidence)

    def test_exit_status_follows_the_result(self):
        for change, status in ((None, 0), ("fit", 1)):
            if change:
                del self.evidence["join"][change]
            with tempfile.TemporaryDirectory() as folder:
                paths = [Path(folder) / "submission.json", Path(folder) / "evidence.json"]
                for path, content in zip(paths, (self.submission, self.evidence)):
                    path.write_text(json.dumps(content))
                run = subprocess.run([sys.executable, "-B", mpc.__file__, *map(str, paths)], capture_output=True, text=True)
            self.assertEqual(run.returncode, status, run.stderr)


if __name__ == "__main__":
    unittest.main()
