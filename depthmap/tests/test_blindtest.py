import io, time

import numpy as np
import pytest

from app import blindtest as B
from solvers import link_catalogue, stack_images


def make(kind, seed=1, **k):
    return dict(dict(kind=kind, seed=f"{seed:032x}", ra=214., dec=-12.5, au=[30, 100], m95=24.), **k)


def test_same_seed_same_data():
    assert B.catalogue_csv(make("catalogue")) == B.catalogue_csv(make("catalogue")) != B.catalogue_csv(make("catalogue", 2))


def test_bodies_move_like_real_ones():
    """Propagated positions against astropy's Earth and an exact Kepler orbit."""
    from astropy.coordinates import get_body_barycentric
    from astropy.time import Time
    t = Time(60800.3, format="mjd", scale="tdb")
    want = (get_body_barycentric("earth", t) - get_body_barycentric("sun", t)).xyz.to("au").value
    assert np.allclose(B.earth(60800.3), want, atol=2e-6)
    # a circular orbit at 40 au must stay on its circle at the right angle after 30 days
    p, v = np.array([[40., 0, 0]]), np.array([[0, np.sqrt(B.GM / 40), 0]])
    ra, dec = B.sky(p, v, 60800., [60830.])
    e = B.earth(60830.)
    light = np.linalg.norm(p[0] - e) / B.LIGHT
    angle = np.sqrt(B.GM / 40**3) * (30 - light)
    d = 40 * np.array([np.cos(angle), np.sin(angle), 0]) - e
    assert abs(((ra[0, 0] - np.degrees(np.arctan2(d[1], d[0]))) + 180) % 360 - 180) * 3600 < .05
    _, times, ra, dec, _ = B.scene(make("images", au=[44, 46]))
    speed = np.hypot((ra[-1] - ra[0]) * np.cos(np.radians(dec[0])), dec[-1] - dec[0]) * 3600 / 5
    assert 2.5 < np.median(speed) < 3.3


def test_fits_opens_and_wcs_agrees():
    from astropy.io import fits
    from astropy.wcs import WCS
    t = make("images")
    h = fits.open(io.BytesIO(B.images_fits(t)))[0]
    h.verify("exception")
    cube, times, zero, (ra, dec, mag) = B.images(t)
    assert (h.data == cube).all() and h.header["ZEROPNT"] == pytest.approx(zero, abs=1e-3) and h.header["MJD0015"] == pytest.approx(times[-1], abs=1e-6)
    x, y = WCS(h.header).celestial.all_world2pix(ra[0], dec[0], 0)
    assert np.allclose((x, y), B.to_pixels(ra[0], dec[0], t["ra"], t["dec"]), atol=1e-3)


def test_visits_of_a_night_are_72_minutes_apart():
    for seed in range(20):
        _, times, *_ = B.scene(make("catalogue", seed))
        assert np.allclose(times[1::2] - times[::2], 1.2 / 24)


def test_catalogue_is_solvable():
    t = make("catalogue", 5)
    start = time.time()
    links = link_catalogue(B.catalogue_csv(t), 1 / np.linspace(1 / 29, 1 / 104, 26))
    g = B.grade(t, links)
    print(g, round(time.time() - start, 1), "s")
    assert g["passed"]


@pytest.mark.parametrize("seed", [6, 7])
def test_images_are_solvable_and_depth_matters(seed):
    t = make("images", seed)
    found = stack_images(B.images_fits(t))
    g = B.grade(t, found)
    print(g)
    assert g["passed"]
    # the same method on a report that claims 0.7 mag deeper than it reaches
    deep = dict(t, m95=t["m95"])
    shallow = stack_images(B.images_fits(deep), threshold=13)
    assert not B.grade(deep, shallow)["passed"]


@pytest.mark.parametrize("kind", ["catalogue", "images"])
def test_cheap_answers_fail(kind):
    t = make(kind, 9)
    assert not B.grade(t, [])["passed"]
    r = np.random.default_rng(0)
    if kind == "catalogue":
        rows, who, _ = B.catalogue(t)
        truth = [np.flatnonzero(who == k).tolist() for k in range(B.BODIES)]
        guess = r.integers(0, len(who), (2000, 6)).tolist()
        padded = [link + r.integers(0, len(who), 2 * len(link)).tolist() for link in truth]
        assert not B.grade(t, padded)["passed"]
    else:
        _, _, ra, dec, _ = B.scene(t)
        truth = np.column_stack((ra[0], dec[0], ra[-1], dec[-1])).tolist()
        guess = (np.array(truth) + r.normal(0, .004, (B.BODIES, 4))).tolist()
    full = B.grade(t, truth)
    assert full["passed"] and full["found_to_claimed_depth"] == full["bodies_to_claimed_depth"] and full["wrong"] == 0
    assert not B.grade(t, guess)["passed"]
    assert not B.grade(t, truth + guess)["passed"]          # flooding with guesses fails on wrong answers
