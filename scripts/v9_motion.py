"""Estimate motion after detection with a jointly constrained local track fit."""

import numpy as np
from astropy import units as u
from scipy.optimize import LinearConstraint, minimize
from v5.measure import Motion, frame, interpolate

ARC = u.rad.to(u.arcsec)
ESCAPE = np.sqrt(2.0) * 0.01720209895 * ARC
LOW, HIGH = 1 / 2000, 1 / 250


def basis(point):
    a, d = np.radians(point)
    return np.array(
        [
            [-np.sin(a), np.cos(a), 0],
            [-np.cos(a) * np.sin(d), -np.sin(a) * np.sin(d), np.cos(d)],
            [np.cos(a) * np.cos(d), np.sin(a) * np.cos(d), np.sin(d)],
        ]
    )


class Projection:
    """Project each source's local east/north drift into the map tangent plane."""

    def __init__(self, t, ref, point):
        self.center = basis(point)
        self.w = frame(point)
        m = Motion(t, ref, point)
        self.delta = np.column_stack((m.parallax, m.radial * ARC))
        self.dt = m.dt

    def rotation(self, q):
        return basis(self.w.pixel_to_world_values(*q[:2])) @ self.center.T

    def track(self, q):
        rot = self.rotation(q)
        pos = rot[2] * ARC + self.delta * q[4] + self.dt * (q[2:4] @ rot[:2])
        return ARC * pos[:, :2] / pos[:, 2:]

    def local(self, q):
        # Hold only the tangent rotation fixed for a sub-arcsecond correction.
        rot = self.rotation(q)
        unit = rot[2, 2]

        def model(v):
            h = self.delta * v[4] + self.dt * (v[2:4] @ rot[:2])
            den = unit + h[:, 2:] / ARC
            path = (unit * v[:2] + h[:, :2]) / den
            deriv = np.empty((len(h), 2, 5))
            deriv[:, :, :2] = np.eye(2)[None, :, :] * unit / den[:, :, None]
            dv = self.dt[:, None, :] * rot[None, :2, :]
            dh = np.concatenate([dv, self.delta[:, None, :]], axis=1)
            deriv[:, :, 2:] = (
                (dh[:, :, :2] - path[:, None, :] * dh[:, :, 2:] / ARC) / den[:, None, :]
            ).transpose(0, 2, 1)
            return path, deriv

        return model


def start(c, w):
    a = c.get("astrometry", c)
    e, n = w.world_to_pixel_values(a["ra"], a["dec"])
    return np.array([float(e), float(n), a["v_e"], a["v_n"], 1 / c["dist_au"]])


def fit(m, psi, phi, pix, q):
    model = m.local(q)
    old, jac = model(q)
    origin = np.array(psi.shape[:0:-1]) / 2 - 0.5
    scale = np.array([-1.0, 1.0]) / pix
    at = np.rint(origin + old * scale).astype(int)
    if (at < 6).any() or (at >= np.array(psi.shape[:0:-1]) - 6).any():
        return q, "edge"
    k = np.arange(len(psi))
    dy, dx = np.mgrid[-3:4, -3:4]
    patch = phi[k[:, None, None], at[:, 1, None, None] + dy, at[:, 0, None, None] + dx]
    valid = patch.min((1, 2)) > 0.85 * patch.max((1, 2))
    use = k[valid]
    if len(use) < 5:
        return q, "coverage"
    basis5, r = np.linalg.qr(jac.reshape(-1, 5))
    if np.linalg.cond(r) > 1e9:
        return q, "geometry"
    trans = np.linalg.inv(r)
    norm = np.sqrt(patch[valid, 3, 3].sum())

    def objective(x):
        track, j = model(q + trans @ x)
        # An intermediate SLSQP step can leave the one-arcsecond feasible
        # region by many pixels. Push it back before indexing a stamp.
        if not np.isfinite(track).all() or np.max(abs(track - old)) > 2:
            return 1.e6 + x @ x, 2 * x
        val, g = interpolate(psi, use, origin + scale * track[use])
        return -val.sum() / norm, -np.einsum(
            "ij,ijk->k", g * scale, j[use] @ trans
        ) / norm

    def energy(x):
        v = q + trans @ x
        return ESCAPE**2 * v[4] ** 3 - v[2:4] @ v[2:4]

    def grad(x):
        v = q + trans @ x
        return 3 * ESCAPE**2 * v[4] ** 2 * trans[4] - 2 * v[2:4] @ trans[2:4]

    bounds = [
        LinearConstraint(trans[4], LOW - q[4], HIGH - q[4]),
        LinearConstraint(basis5, -1, 1),
        {"type": "ineq", "fun": energy, "jac": grad},
    ]
    zero = np.zeros(5)
    res = minimize(
        objective,
        zero,
        method="SLSQP",
        jac=True,
        constraints=bounds,
        options={"ftol": 1e-7, "maxiter": 40},
    )
    if not res.success or not np.isfinite(res.fun) or res.fun > objective(zero)[0]:
        return q, "fallback"
    v = q + trans @ res.x
    v[4] = np.clip(v[4], LOW, HIGH)
    v[2:4] *= min(1.0, ESCAPE * v[4] ** 1.5 / max(1e-30, np.linalg.norm(v[2:4])))
    if (
        np.max(abs(m.track(v) - old)) > 1.02
        or objective(r @ (v - q))[0] > objective(zero)[0]
    ):
        return q, "fallback"
    return v, "fit"


def refine_candidates(z, point, candidates):
    m = Projection(z["mjd"], float(z["ref"]), point)
    p, f, pix = z["psi"], z["phi"], float(z["pix"])
    for c in candidates:
        q, status = fit(m, p, f, pix, start(c, m.w))
        a, d = m.w.pixel_to_world_values(*q[:2])
        yield {
            "status": status,
            "ra": float(a),
            "dec": float(d),
            "v_e": q[2],
            "v_n": q[3],
            "dist_au": 1 / q[4],
        }
