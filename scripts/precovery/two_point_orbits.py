"""Orbits through two old positions, such as the 1983 IRAS and 2006 AKARI sources of Phan et al. (2025).

A body hundreds of AU away moves in a straight line for our purposes. Its position on the tangent plane is
    x = (a + va*t - g*Ox) / (1 + gd*t - g*Oz)
(Bernstein & Khushalani 2000), with t in years from T_REF, g = 1/distance and O the observer's barycentric
position in the tangent frame. Angles are in arcsec, velocities in arcsec per year.
"""

from dataclasses import dataclass

import astropy.units as u
import numpy as np
from astropy.coordinates import get_body_barycentric
from astropy.time import Time

ARCSEC = np.pi / 180 / 3600
YEAR = 365.25
T_REF = 57388.0  # 2016-01-01
CENTRE = (35.15, -49.70)
KMS_IN_AU_PER_YEAR = 1 / 4.740470


@dataclass(frozen=True)
class Sighting:
    """One old position. The body was there at some unknown moment between start and end (MJD)."""

    ra: float
    dec: float
    start: float
    end: float
    major: float  # one-sigma errors in arcsec
    minor: float
    angle: float  # of the major axis, degrees east of north

    def inverse_covariance(self):
        s, c = np.sin(np.radians(self.angle)), np.cos(np.radians(self.angle))
        axes = np.array([[s, c], [c, -s]])
        return axes.T @ np.diag([self.major**-2, self.minor**-2]) @ axes


IRAS = Sighting(35.74075, -48.5125, 45511.0, 45578.0, 18.0, 7.0, 79.0)
AKARI = Sighting(35.18379, -49.2135, 54095.70, 54095.70, 15.0, 15.0, 0.0)


def basis():
    a, d = np.radians(CENTRE)
    los = np.array([np.cos(d) * np.cos(a), np.cos(d) * np.sin(a), np.sin(d)])
    east = np.array([-np.sin(a), np.cos(a), 0.0])
    return np.vstack([east, np.cross(los, east), los])


def to_plane(ra, dec):
    a, d = np.radians(ra), np.radians(dec)
    v = np.stack([np.cos(d) * np.cos(a), np.cos(d) * np.sin(a), np.sin(d)], -1) @ basis().T
    return v[..., 0] / v[..., 2] / ARCSEC, v[..., 1] / v[..., 2] / ARCSEC


def to_sky(x, y):
    x, y = np.broadcast_arrays(np.asarray(x, float), np.asarray(y, float))
    v = np.stack([x * ARCSEC, y * ARCSEC, np.ones_like(x)], -1) @ basis()
    return np.degrees(np.arctan2(v[..., 1], v[..., 0])) % 360, np.degrees(np.arctan2(v[..., 2], np.hypot(v[..., 0], v[..., 1])))


def observer(mjd):
    """Earth's barycentric position in the tangent frame, AU."""
    earth = get_body_barycentric("earth", Time(np.atleast_1d(mjd), format="mjd"), ephemeris="builtin")
    return earth.xyz.to_value(u.au).T @ basis().T


def predict(orbit, mjd, obs=None):
    """Tangent-plane arcsec. orbit is (a, b, g, va, vb, gd), each a number or an array matching mjd."""
    a, b, g, va, vb, gd = orbit
    t = (np.asarray(mjd) - T_REF) / YEAR
    o = observer(mjd) if obs is None else obs
    scale = 1 + gd * t - g * o[..., 2]
    return (a + va * t - g * o[..., 0] / ARCSEC) / scale, (b + vb * t - g * o[..., 1] / ARCSEC) / scale


def straight(x, y, mjd, g, gd):
    """The point's a + va*t and b + vb*t, for a body at this distance."""
    t, o = (mjd - T_REF) / YEAR, observer(mjd)
    scale = 1 + gd * t - g * o[:, 2]
    return x * scale + g * o[:, 0] / ARCSEC, y * scale + g * o[:, 1] / ARCSEC


def through(g, gd, first, second):
    """Orbits through first = (x, y, mjd) and second."""
    x1, y1 = straight(*first, g, gd)
    x2, y2 = straight(*second, g, gd)
    t1, t2 = (first[2] - T_REF) / YEAR, (second[2] - T_REF) / YEAR
    va, vb = (x2 - x1) / (t2 - t1), (y2 - y1) / (t2 - t1)
    return np.array([x2 - va * t2, y2 - vb * t2, g, va, vb, gd])


def draw(n, rng, near=300.0, far=900.0, radial_kms=2.5, first=IRAS, second=AKARI):
    """n random orbits (6 x n) through both positions within their errors, uniform in distance and radial speed."""
    dist = rng.uniform(near, far, n)
    g = 1 / dist
    gd = rng.uniform(-radial_kms, radial_kms, n) * KMS_IN_AU_PER_YEAR * g
    ends = []
    for s in (first, second):
        x, y = to_plane(s.ra, s.dec)
        dx, dy = rng.multivariate_normal([0, 0], np.linalg.inv(s.inverse_covariance()), n).T
        ends.append((x + dx, y + dy, rng.uniform(s.start, s.end, n)))
    return through(g, gd, *ends)
