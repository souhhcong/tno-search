"""Objects are traced back to the date of each search."""
import sys
from pathlib import Path

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).parents[1] / "build"))
import motion
from app import depth, healpix, raster, shapes
from app.curves import AU, MAGS, drift
from test_api import FIELD, join, web  # noqa: F401

ERIS = 67.93485, .438237, 43.926, 36.0047, 150.7915, 212.1451, 23.72039, -6.66372       # a, e, i, node, perihelion, mean anomaly in 2027.0; RA, Dec in 2001.0


def test_table_matches_the_surveys():
    with np.load(motion.FILE) as f:
        assert str(f["surveys"]) == motion.fingerprint(), "run build/motion.py: the surveys have changed"
        assert f["found"].shape == (2, len(AU), len(depth.COARSE), raster.NPIX) and f["found"].max() <= 100


@pytest.mark.parametrize("i", range(len(AU)))
def test_orbits_start_in_their_pixel_and_drift_at_the_right_speed(i):
    rng = np.random.default_rng(3)
    pixels = rng.integers(0, raster.NPIX, 200)
    x, v = motion.orbits(AU[i], pixels, motion.sizes(AU[i], 5000, rng), rng)
    r = np.linalg.norm(x, axis=1)
    low, high = motion.RANGE[AU[i]]
    assert low < r.min() and r.max() < high
    assert (motion.pixel_of(x, r) == np.repeat(pixels, motion.ORBITS)).all()
    y, w = motion.move(x, v, -10)
    moved = np.degrees(np.arccos(np.clip((x * y).sum(1) / r / np.linalg.norm(y, axis=1), -1, 1)))
    assert np.median(moved) == pytest.approx(10 * drift(AU[i]), rel=.25)
    back, _ = motion.move(y, w, 10)
    assert np.abs(back - x).max() < 1e-6


def test_a_known_object_goes_back_to_where_it_was():
    """Eris, heliocentric ecliptic orbit from the Minor Planet Center (epoch 2027.0 mean anomaly), against JPL Horizons for 2001.0."""
    a, e, i, node, peri = ERIS[:5]
    i, node, peri, mean = np.radians([i, node, peri, ERIS[5]])
    E = mean
    for _ in range(50):
        E -= (E - e * np.sin(E) - mean) / (1 - e * np.cos(E))
    P = np.array([np.cos(node) * np.cos(peri) - np.sin(node) * np.sin(peri) * np.cos(i), np.sin(node) * np.cos(peri) + np.cos(node) * np.sin(peri) * np.cos(i), np.sin(peri) * np.sin(i)])
    Q = np.array([-np.cos(node) * np.sin(peri) - np.sin(node) * np.cos(peri) * np.cos(i), -np.sin(node) * np.sin(peri) + np.cos(node) * np.cos(peri) * np.cos(i), np.cos(peri) * np.sin(i)])
    b, n = np.sqrt(1 - e * e), 2 * np.pi / a**1.5
    x = a * ((np.cos(E) - e) * P + b * np.sin(E) * Q)
    v = a * n / (1 - e * np.cos(E)) * (-np.sin(E) * P + b * np.cos(E) * Q)
    y, _ = motion.move(x[None], v[None], 2001. - motion.TODAY)
    r = np.linalg.norm(y, axis=1)
    c, s = np.cos(motion.OBLIQUITY), np.sin(motion.OBLIQUITY)
    seen = np.array([y[0, 0], y[0, 1] * c - y[0, 2] * s, y[0, 1] * s + y[0, 2] * c]) / r
    assert np.degrees(np.arccos(seen @ shapes.unit(*ERIS[6:]).ravel())) < .05


class Survey:
    """A search of one circle, all of whose objects down to r 24 are found."""

    def __init__(self, ra, dec, radius, year, **more):
        curve = np.where(MAGS <= 24, 1., 0.) * np.ones((len(AU), 1))
        self.info = dict(id="x", trust="published", years=[int(year), int(year)])
        self.exact = dict(curves=[curve], regions=[dict(shape=dict(type="circle", ra=ra, dec=dec, radius=radius), curve=0, fill=1., year=year)]) | more


def found(survey, ra, dec, i=0, counted=True):
    motion.SEARCHES = [(counted, survey.exact.get("need", 1), survey.exact.get("linked", 1.), motion.looks(survey))]
    return motion.trace(i, healpix.ang2pix(raster.NSIDE, np.atleast_1d(ra), np.atleast_1d(dec)), 5) / 100


FAINT, BRIGHT = int(np.argmin(np.abs(depth.COARSE - 25))), int(np.argmin(np.abs(depth.COARSE - 22)))


def test_new_searches_count_here_and_old_ones_where_their_objects_went():
    # on the ecliptic at RA 180, Dec 0, objects at 45 au move about 1.2 deg a year towards larger RA
    new, old = Survey(180, 0, 3, motion.TODAY), Survey(180, 0, 3, 2015.)
    assert found(new, 180, 0)[0, BRIGHT, 0] == 1 and found(new, 180, 0)[0, FAINT, 0] == 0
    here, ahead = found(old, [180, 193], [0, -5.6])[0, BRIGHT]
    assert here < .1 and ahead > .3
    assert found(old, 180, 0, i=4)[0, BRIGHT, 0] > .95                   # at 600 au they are still there


def test_unverified_searches_fill_only_the_second_table():
    a, b = found(Survey(180, 0, 3, motion.TODAY), 180, 0, counted=False)[:, BRIGHT, 0]
    assert a == 0 and b == 1


def test_objects_that_must_be_seen_twice():
    half = [np.where(MAGS <= 24, .5, 0.) * np.ones((len(AU), 1))]
    one = Survey(180, 0, 3, motion.TODAY)
    twice = Survey(180, 0, 3, motion.TODAY, curves=half, regions=one.exact["regions"] * 3, need=2, linked=.8)
    assert found(twice, 180, 0)[0, BRIGHT, 0] == pytest.approx(.5 * .8, abs=.01)      # two or three of three looks at 50% each


def test_switch(web):  # noqa: F811
    far, near = (("ra=30&dec=-30&au=300&mag=22", "searched"), ("ra=239.5&dec=-12.3&au=45&mag=23.4&radius=2", "open"))
    assert web.get("/api/v1/check?" + far[0]).json()["verdict"] == far[1]
    on, off = (web.get(f"/api/v1/check?{near[0]}{q}").json() for q in ("", "&motion=false"))
    assert on["motion"] and not off["motion"] and on["verdict"] == near[1] and off["already_found"] > .5      # searched by OSSOS in 2013
    a, b = (web.get(f"/api/v1/depth?ra=239.5&dec=-12.3{q}").json() for q in ("", "&motion=false"))
    assert a["searches"] == b["searches"] and a["r95"] == b["r95"] and a["found"] != b["found"]
    maps = [web.get(f"/api/v1/map?layer={layer}&mag=23.4{q}").content for layer in ("found", "depth95") for q in ("", "&motion=false")]
    assert maps[0] != maps[1] and maps[2] == maps[3]
    gaps = [web.get(f"/api/v1/gaps?mag=23.4&limit=100{q}").json()["total_open_deg2"] for q in ("", "&motion=false")]
    assert gaps[0] != gaps[1]


def test_reports_count_on_top(web):  # noqa: F811
    r = web.post("/api/v1/reports", json=FIELD, headers=join(web)).json()
    share = {(m, u): dict(web.get(f"/api/v1/depth?ra=278&dec=-5&motion={m}&unverified={u}").json()["found"])[23.] for m in ("true", "false") for u in ("true", "false")}
    assert min(share["true", "true"], share["false", "true"]) > .85 and max(share["true", "false"], share["false", "false"]) < .5
    key = web.get("/api/v1/map?layer=found&mag=23&unverified=true").content[int(healpix.ang2pix(raster.NSIDE, 278, -5))]
    assert key > 85 and r["id"]
