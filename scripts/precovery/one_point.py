"""Bodies seen once: the two AKARI sources of Chen et al. (2025, arXiv:2506.12854) that vanished within months.

One position leaves the motion free, so the orbit family is every bound orbit through it between NEAR and FAR.
"""

from dataclasses import dataclass

import numpy as np

import two_point_orbits as orbits
from two_point_orbits import ARCSEC, KMS_IN_AU_PER_YEAR

NEAR, FAR = 400.0, 900.0
GM = 4 * np.pi**2      # AU^3 / yr^2
POSITION_SIGMA = 6.0   # arcsec. The catalogue quotes 3.5 x 2.3 for sources confirmed by more scans
REACH = 3.3            # sigma


@dataclass(frozen=True)
class Target:
    name: str
    ra: float
    dec: float
    mjd: float

    def use(self):
        """Make this position the tangent point of every orbit and map in this process."""
        orbits.CENTRE = (self.ra, self.dec)
        return self


TARGETS = {t.name: t for t in (Target("j0250", 42.676, -15.021, 54309.5), Target("j0301", 45.297, -16.711, 53946.5))}


def escape(dist):
    """Escape speed, AU per year."""
    return np.sqrt(2 * GM / dist)


def draw(target, n, rng, near=NEAR, far=FAR):
    """n bound orbits (6 x n), uniform in distance and in velocity inside the escape speed."""
    dist = rng.uniform(near, far, n)
    v = rng.normal(size=(3, n))
    v *= escape(dist) * rng.uniform(0, 1, n)**(1 / 3) / np.linalg.norm(v, axis=0)
    g = 1 / dist
    va, vb, gd = v[0] * g / ARCSEC, v[1] * g / ARCSEC, v[2] * g
    x, y = rng.normal(0, POSITION_SIGMA, (2, n))
    t = (target.mjd - orbits.T_REF) / orbits.YEAR
    ax, ay = orbits.straight(x, y, np.full(n, target.mjd), g, gd)
    return np.array([ax - va * t, ay - vb * t, g, va, vb, gd])
