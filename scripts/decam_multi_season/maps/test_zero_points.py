"""Zero points measured from catalogue stars on synthetic CCDs. No network and no real images."""
from pathlib import Path
import tempfile
import unittest
from unittest import mock

from astropy.io import fits
from astropy.wcs import WCS
import numpy as np

import zero_points

CENTRE = zero_points.DES_FIELDS["e1"]
TRUE_ZERO = 30.73


def sky_grid(centre, shape):
    w = WCS(naxis=2)
    w.wcs.ctype = ["RA---TAN", "DEC--TAN"]
    w.wcs.crval, w.wcs.crpix = centre, [shape[1]/2, shape[0]/2]
    w.wcs.cdelt = [-.263/3600, .263/3600]
    return w


def star_field(rng, wcs, shape):
    """A regular pattern, so no two stars are close, with r, i and z magnitudes of their own."""
    y, x = np.mgrid[60:shape[0]-60:80, 60:shape[1]-60:80].astype(float)
    x, y = x.ravel() + rng.uniform(-8, 8, x.size), y.ravel() + rng.uniform(-8, 8, y.size)
    i = rng.uniform(17, 19.5, x.size)
    return x, y, np.column_stack((*wcs.all_pix2world(x, y, 0), i+.4, i, i-.2))


def write(path, header_zero, image, bad, wcs):
    primary = fits.PrimaryHDU()
    if header_zero is not None:
        primary.header["MAGZERO"] = header_zero
    header = wcs.to_header()
    header["FWHM"] = 4.2
    fits.HDUList([primary, fits.ImageHDU(image, header)]).writeto(path)
    fits.HDUList([fits.PrimaryHDU(), fits.ImageHDU(bad.astype(np.int16))]).writeto(path.with_name(path.name.replace("_img", "_dqm")))


class ZeroPoints(unittest.TestCase):
    def setUp(self):
        folder = tempfile.TemporaryDirectory()
        self.addCleanup(folder.cleanup)
        self.folder = Path(folder.name).resolve()
        rng = np.random.default_rng(5)
        shape = 700, 600
        self.wcs = sky_grid(CENTRE, shape)
        self.x, self.y, self.table = star_field(rng, self.wcs, shape)
        yy, xx = np.mgrid[:shape[0], :shape[1]]
        self.image = rng.normal(500, 20, shape).astype(np.float32)
        for x, y, mag in zip(self.x, self.y, self.table[:, 4]):
            blob = np.exp(-((xx-x)**2 + (yy-y)**2)/(2*1.8**2))
            self.image += (10**(.4*(TRUE_ZERO-mag))/(2*np.pi*1.8**2)*blob).astype(np.float32)
        self.bad = np.zeros(shape, bool)
        zero_points._stars.cache_clear()
        self.addCleanup(zero_points._stars.cache_clear)
        for target, value in (("STORE", self.folder/"store"), ("download_stars", mock.Mock(return_value=self.table))):
            patch = mock.patch.object(zero_points, target, value)
            patch.start()
            self.addCleanup(patch.stop)

    def exposure(self, name="a", header_zero=31.44, image=None, bad=None):
        path = self.folder/f"{name}_N1_img.fits"
        write(path, header_zero, self.image if image is None else image, self.bad if bad is None else bad, self.wcs)
        return {name: ("z", [path])}

    def test_finds_the_true_value_whatever_the_header_says(self):
        for name, header in (("wrong", 31.44), ("missing", None)):
            self.assertAlmostEqual(zero_points.measure(self.exposure(name, header))[name], TRUE_ZERO, delta=.01)

    def test_masked_stars_are_ignored(self):
        image, bad = self.image.copy(), self.bad.copy()
        for x, y in list(zip(self.x.astype(int), self.y.astype(int)))[:len(self.x)*2//3]:
            image[y-6:y+7, x-6:x+7] = 800
            bad[y, x] = True
        self.assertAlmostEqual(zero_points.measure(self.exposure(image=image, bad=bad))["a"], TRUE_ZERO, delta=.01)

    def test_star_centres_marked_low_weight_are_used(self):
        bad = np.zeros_like(self.bad, dtype=int)
        for x, y in zip(self.x.astype(int), self.y.astype(int)):
            bad[y-1:y+2, x-1:x+2] = zero_points.LOW_WEIGHT
        self.assertAlmostEqual(zero_points.measure(self.exposure(bad=bad))["a"], TRUE_ZERO, delta=.01)

    def test_too_few_stars_stop_the_run(self):
        exposures = self.exposure("good") | self.exposure("blank", image=np.full_like(self.image, 500))
        with self.assertRaisesRegex(ValueError, "1 of 2 exposures: blank"):
            zero_points.measure(exposures)

    def test_a_few_useless_exposures_can_be_left_out(self):
        exposures = self.exposure("good") | self.exposure("blank", image=np.full_like(self.image, 500))
        with mock.patch("builtins.print") as out:
            self.assertEqual(list(zero_points.calibrate("field", exposures, "e1", may_leave_out=.5)), ["good"])
        self.assertIn("leave them out", out.call_args_list[-2].args[0])
        with self.assertRaises(ValueError):
            zero_points.measure(exposures, "e1", may_leave_out=.4)

    def test_only_changed_images_are_measured_again(self):
        exposures = self.exposure()
        first = zero_points.measure(exposures)
        with mock.patch.object(zero_points, "measure_chip", side_effect=AssertionError("measured again")):
            self.assertEqual(zero_points.measure(exposures), first)
            with mock.patch.object(zero_points, "_RULE", "another rule"), self.assertRaisesRegex(AssertionError, "measured again"):
                zero_points.measure(exposures)
        path = exposures["a"][1][0]
        path.unlink()
        path.with_name("a_N1_dqm.fits").unlink()
        self.assertAlmostEqual(zero_points.measure(self.exposure(image=self.image*2))["a"], TRUE_ZERO+2.5*np.log10(2), delta=.01)
        self.assertEqual(zero_points.download_stars.call_count, 1)

    def test_a_wrong_header_is_reported(self):
        for name, header, warns in (("wrong", 31.44, True), ("right", 30.75, False), ("missing", None, False)):
            with mock.patch("builtins.print") as out:
                zero_points.calibrate("2016", self.exposure(name, header))
            text = " ".join(str(c.args[0]) for c in out.call_args_list)
            self.assertEqual("WARNING" in text, warns, text)
        self.assertIn("1 without a header value", text)

    def test_saturated_stars_and_a_missing_mask(self):
        image = self.image.copy()
        for x, y in list(zip(self.x.astype(int), self.y.astype(int)))[:len(self.x)*2//3]:
            image[y-3:y+4, x-3:x+4] = 40_000
        exposure = self.exposure(image=image)
        exposure["a"][1][0].with_name("a_N1_dqm.fits").unlink()
        self.assertAlmostEqual(zero_points.measure(exposure)["a"], TRUE_ZERO, delta=.01)

    def test_sky_without_a_star_list_is_refused(self):
        self.assertEqual(zero_points.field_of(54.9, -27.6), "c1")
        self.assertIsNone(zero_points.field_of(100., -60.))
        self.wcs.wcs.crval = 100., -60.
        with self.assertRaisesRegex(ValueError, "no star list covers"):
            zero_points.measure(self.exposure())

    def test_lead_cutouts_get_the_measured_value(self):
        import confirm

        header = {"MAGZERO": 31.44, "EXPTIME": 200.}
        path = self.exposure()["a"][1][0]
        kept = confirm._cutout_header(header, path, "z", "e1")
        self.assertAlmostEqual(kept["MAGZERO"], TRUE_ZERO, delta=.01)
        self.assertEqual((kept["ZEROFROM"], kept["EXPTIME"]), ("catalogue stars", 200.))
        for band, field in (("V", "e1"), ("z", "somewhere")):
            self.assertEqual(confirm._cutout_header(header, path, band, field), header)
        blank = self.exposure("blank", image=np.full_like(self.image, 500))["blank"][1][0]
        self.assertIsNone(confirm._cutout_header(header, blank, "z", "e1"))


class Staging(unittest.TestCase):
    def test_the_builder_gets_the_measured_values(self):
        import prepare

        with tempfile.TemporaryDirectory() as folder:
            cfg = prepare.FieldConfig("e1", *CENTRE, 57680., 57724., Path(folder))
            for zeros in ({"a": 30.7}, None):
                code = prepare._stage_code(Path(folder), cfg, Path(folder)/"truth.json", keep_dq7=False, zero_points=zeros)
                fields = {}
                exec((code/"fields.py").read_text(), fields)
                self.assertEqual(fields["ZERO_POINTS"], zeros)

    def test_a_planet_x2_field_is_measured_once_for_all_its_tiles(self):
        import search_x2

        with tempfile.TemporaryDirectory() as folder:
            here = Path(folder)/"here.fits"
            here.touch()
            row = dict(key="a", filter="VR DECam c0007", path=str(here))
            source = search_x2.X2Field.__new__(search_x2.X2Field)
            source.name, source.tried, source.measured = "f209-01", set(), {}
            source.by_layer = {"2016": [row], "15_17": [row | {"key": "b"}, row | {"key": "b", "path": folder + "/away.fits"}]}
            with mock.patch.object(zero_points, "calibrate", return_value={"a": 30.}) as calibrate:
                for wanted in ({"a": None}, {"b": None}):
                    self.assertEqual(source.zero_points("2016", wanted), {"a": 30.})
            calibrate.assert_called_once()
            self.assertEqual(calibrate.call_args.args[1:], ({"a": ("V", [here]), "b": ("V", [here])}, "f209-01"))


class StarLists(unittest.TestCase):
    def test_vr_follows_r_and_other_objects_stay_as_neighbours(self):
        star = [200., -10., 18.5, 18., 17.8, 17.7, 17.8]
        galaxy, red = [*star[:6], 17.4], [200., -10., 19.4, 18., 16.8, 16.2, 16.8]
        table = zero_points.decam_magnitudes(np.array([star, galaxy, red]))
        self.assertEqual(table.shape, (3, 2 + len(zero_points.BANDS)))
        self.assertEqual(table[0, 2 + zero_points.BANDS.index("V")], 18.)
        self.assertAlmostEqual(table[0, 2], 17.96, delta=.005)
        self.assertTrue(np.isnan(table[1:, 2:]).all())
        np.testing.assert_array_equal(table[:, :2], [[200., -10.]]*3)

    def test_a_box_is_asked_for_again_until_the_answer_is_complete(self):
        rows = ["200.1\t-10.1\t18.0"]*30
        answers = [mock.Mock(text="\n".join(lines)) for lines in (["# -- no connection", "", ""], rows, [*rows, "", ""])]
        with mock.patch("requests.get", side_effect=answers) as get, mock.patch.object(zero_points, "sleep") as sleep:
            self.assertEqual(len(zero_points.vizier(200., -10., 30, ("ra", "dec", "r"))), 30)
        self.assertEqual((get.call_count, sleep.call_count), (3, 2))
        with mock.patch("requests.get", return_value=answers[0]), mock.patch.object(zero_points, "sleep"), \
             self.assertRaisesRegex(ValueError, "0 rows"):
            zero_points.vizier(200., -10., 30, ("ra", "dec", "r"))

    def test_they_are_fetched_while_the_images_are(self):
        path = "data/{}/raw/s2014V_1/c4d_140328_054046_N4_img.fits".format
        with tempfile.TemporaryDirectory() as folder, mock.patch.object(zero_points, "STORE", Path(folder)), \
             mock.patch.object(zero_points, "fields", return_value=dict.fromkeys(("f209-01", "e1", "c1"))), \
             mock.patch.object(zero_points, "stars", side_effect=OSError("no network")) as stars, mock.patch("builtins.print") as out:
            (Path(folder)/"stars_c1.npy").touch()
            with zero_points.star_lists_for([path("planet_x2/fields/f209-01"), path("planet_x2/fields/des_c1"), path("common/s2")]):
                pass
            stars.assert_called_once_with("f209-01")
            self.assertIn("no network", out.call_args.args[0])


if __name__ == "__main__":
    unittest.main()
