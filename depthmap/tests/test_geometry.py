import numpy as np
import pytest
from app import curves as C, healpix, raster, shapes


@pytest.mark.parametrize("nside", [1, 2, 16, 128, 512])
def test_pixel_numbers_match_astropy(nside):
    from astropy_healpix import HEALPix
    import astropy.units as u
    h, r = HEALPix(nside, "ring"), np.random.default_rng(0)
    ra, dec = r.uniform(0, 360, 50000), np.degrees(np.arcsin(r.uniform(-1, 1, 50000)))
    assert (healpix.ang2pix(nside, ra, dec) == h.lonlat_to_healpix(ra * u.deg, dec * u.deg)).all()
    p = r.integers(0, h.npix, 20000)
    lon, lat = h.healpix_to_lonlat(p)
    a, d = healpix.pix2ang(nside, p)
    assert np.allclose(shapes.unit(a, d), shapes.unit(lon.deg, lat.deg), atol=1e-9)


@pytest.mark.parametrize("ra,dec,radius", [(10, 0, 3), (359.9, 40, 1), (120, 88, 5), (200, -90, 2), (45, -60, 30)])
def test_near_misses_no_pixel(ra, dec, radius):
    everything = np.arange(12 * 64**2)
    inside = everything[shapes.unit(*healpix.pix2ang(64, everything)) @ shapes.unit(ra, dec) >= np.cos(np.radians(radius))]
    found = healpix.near(64, ra, dec, radius)
    assert np.isin(inside, found).all() and len(np.unique(found)) == len(found) and found.max() < len(everything) and found.min() >= 0


def area(shape):
    return len(shapes.pixels(shape, 512)) * 41252.96 / (12 * 512**2)


def test_areas():
    assert area(dict(type="circle", ra=1, dec=-30, radius=5)) == pytest.approx(78.5, rel=.01)
    assert area(dict(type="polygon", points=[[358, 58], [6, 58], [6, 62], [358, 62]])) == pytest.approx(8 * 57.2958 * (np.sin(np.radians(62)) - np.sin(np.radians(58))), rel=.01)
    assert area(dict(type="zone", dec=[-30, 30])) == pytest.approx(20626.5, rel=.005)
    assert area(dict(type="zone", gal_lat_min=30)) == pytest.approx(20626.5, rel=.005)
    assert area(dict(type="zone", ra=[350, 10], dec=[-90, 90])) == pytest.approx(41252.96 / 18, rel=.01)


@pytest.mark.parametrize("shape,why", [
    (dict(type="circle", ra=400, dec=0, radius=1), "ra must"), (dict(type="blob"), "shape.type"), (dict(type="polygon", points=[[1, 2], [3, 4]]), "3 to 500"),
    (dict(type="circle", ra=1, dec=0, radius=float("nan")), "radius"), (dict(type="zone", decs=[1, 2]), "unknown zone"), (dict(type="healpix", nside=3, pixels=[1]), "nside")])
def test_bad_shapes_say_why(shape, why):
    with pytest.raises(ValueError, match=why):
        shapes.check(shape)


def test_depth_of_a_known_curve():
    d95, peak = C.depth(C.logistic(C.MAGS, .8, 24., 23.5))
    d50, _ = C.depth(C.logistic(C.MAGS, .8, 24., 23.5), .5)
    assert d95 == pytest.approx(23.5, abs=.02) and d50 == pytest.approx(24, abs=.02) and peak == pytest.approx(.8, abs=.001)
    assert np.isnan(C.depth(np.zeros(len(C.MAGS)))[0])


def test_at_least_matches_binomial():
    from math import comb
    p, n = .7, 6
    for need in (1, 3, 6):
        want = sum(comb(n, k) * p**k * (1 - p)**(n - k) for k in range(need, n + 1))
        assert C.at_least(need, [np.array([p])] * n)[0] == pytest.approx(want)


def test_overlap_and_small_fields():
    curve = C.table(C.logistic(C.MAGS, .5, 24, 23.5)).tolist()
    circle = lambda ra, r: dict(shape=dict(type="circle", ra=ra, dec=10, radius=r), curve=0, fill=1.)
    s = dict(regions=[circle(50, 2), circle(51, 2)], curves=[curve])
    assert raster.at(s, 50.5, 10)[0, 0] == pytest.approx(.75, abs=.01)
    assert raster.at(s, 48.5, 10)[0, 0] == pytest.approx(.5, abs=.01)
    assert raster.at(s, 60, 10) is None and raster.at(s, 60, 10, raster.bounds(s)) is None
    p, cover, row, eff = raster.raster(s)
    peak = eff[row, 0, 0]
    assert {round(float(x), 2) for x in peak} == {.5, .75}
    p, cover, *_ = raster.raster(dict(regions=[circle(50, .01)], curves=[curve]))
    assert len(p) == 1 and cover[0] == 1 / 16


def test_limits_per_visitor_and_per_connection():
    from app.service import Limits, Problem
    limits = Limits()

    def passed(who, times):
        done = 0
        for _ in range(times):
            try:
                limits.use("x", who, 3, 60)
                done += 1
            except Problem:
                pass
        return done
    assert [passed((f"visitor {i}", "proxy"), 5) for i in range(11)] == [3] * 10 + [0]   # each visitor 3, the proxy 30
    assert passed(("home", "home"), 5) == 3 and passed("account", 5) == 3
