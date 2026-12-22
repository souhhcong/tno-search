"""Bound orbits that a peak of one season allows, for matching it with another season."""
import numpy as np

from common import orbits as O

PIX = .5            # arcsec
PSF_VAR = 2 * (1.6 / 2.3548 / PIX)**2  # px², of a point source in the matched-filter maps
SUN_AND_PLANETS = O.MU * sum(O.PULLS.values())
AU_RANGE = 125., 190.
STEPS = np.array([1e-5, 1e-5, .05, 1e-7, 1e-7, 1e-6])  # AU and AU/day, for the numerical derivatives


def positions(r0, v0, ref, mjd, seen, frame):
    """Tangent-plane pixels [orbit, night, axis]. r0, v0 [orbit, 3]: barycentric AU and AU/day at ref. seen: observer."""
    pull = -SUN_AND_PLANETS * r0 / np.linalg.norm(r0, axis=1)[:, None]**3
    out = np.empty((len(r0), len(mjd), 2))
    for k, t in enumerate(mjd):
        dt = np.full(len(r0), t - ref)
        for _ in range(3):  # light travel time
            p = r0 + v0*dt[:, None] + .5*pull*dt[:, None]**2 - seen[k]
            dt = t - ref - np.linalg.norm(p, axis=1)/O.CL
        q = p @ frame.T
        out[:, k] = q[:, :2]/q[:, 2:]*O.ARC/PIX
    return out


def jacobian(r0, v0, ref, mjd, seen):
    """Shift in pixels [night, axis, parameter] per unit of (east, north, distance, and the three speeds)."""
    ray = r0/np.linalg.norm(r0)
    frame = O.basis(np.degrees(np.arctan2(ray[1], ray[0])), np.degrees(np.arcsin(ray[2])))
    r = np.repeat(r0[None], 12, 0)
    v = np.repeat(v0[None], 12, 0)
    for i in range(3):
        for sign, row in ((1, 2*i), (-1, 2*i+1)):
            r[row] += sign*STEPS[i]*frame[i]
            v[row+6] += sign*STEPS[i+3]*frame[i]
    xy = positions(r, v, ref, mjd, seen, frame)
    return ((xy[::2] - xy[1::2])/(2*STEPS[:, None, None])).transpose(1, 2, 0)


def precision(J, weight, score):
    """Inverse covariance of the orbit of a peak with this score, from nights of relative weight `weight`."""
    share = weight/weight.sum()
    return score**2/PSF_VAR*np.einsum("k,kai,kaj->ij", share, J, J)


def radial_limits(r0, v0):
    """Bound range of the line-of-sight speed, in AU/day, as steps from the present one."""
    ray = r0/np.linalg.norm(r0)
    now = v0 @ ray
    side2 = v0 @ v0 - now**2
    most = np.sqrt(max(2*SUN_AND_PLANETS/np.linalg.norm(r0) - side2, 0.))
    return -most-now, most-now


def spread(J, weight, score, widen=2.):
    """Matrix from unit normal numbers to orbit steps allowed by one season, `widen` times its errors."""
    prior = np.diag(1/np.array([1., 1., 25., 1e-3, 1e-3, 1e-3])**2)  # loose, except where one season says little
    values, axes = np.linalg.eigh(_scaled(precision(J, weight, score)/widen**2 + prior))
    return SCALE[:, None]*axes/np.sqrt(values)


SCALE = np.array([1e-4, 1e-4, 1., 1e-6, 1e-6, 1e-4])


def _scaled(matrix):
    return matrix*SCALE*SCALE[:, None]


def cloud(transform, box, normals):
    """The orbits allowed by the season among `normals` [n, 6], in the unit coordinates of `transform`.

    box: lowest and highest step in distance, then in line-of-sight speed."""
    step = normals @ transform[[2, 5]].T
    inside = ((step >= box[:, 0]) & (step <= box[:, 1])).all(1)
    if inside.sum() < len(normals)/50:
        raise ValueError("almost no bound orbit is allowed")
    return normals[inside]
