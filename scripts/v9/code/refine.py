"""Coarse physical grid and local full-resolution trajectory fits."""
import numpy as np

from fast_stack import CAP
from s2_common import D_MAX, D_MIN, V_ORB_MAX, escape_speed, offsets


def grid_tracks(mjd, ref, pixel, spacing, parallax=None):
    """Deduplicate integer paths, retaining the first physical model for each."""
    dt = mjd - ref
    dv = spacing / np.max(np.abs(dt))
    dinv = spacing / np.abs(offsets(mjd, ref, 1.0)).max()
    invs = np.arange(1/D_MAX, 1/D_MIN + 1e-12, dinv)
    paths, params, models = [], [], []
    for inv in invs:
        # Bound orbits only, symmetric about zero, plus one step so the rim is sampled.
        vmax = float(escape_speed(inv))
        m = int(np.ceil(vmax/dv))
        vs = np.arange(-m, m+1)*dv
        base = offsets(mjd, ref, inv) if parallax is None else parallax(inv)
        east, north = (base.T[:, None, :] + vs[None, :, None]*dt)
        # Discard repeated per-axis paths before the Cartesian product.
        def unique_axis(a):
            q = np.rint(a/pixel).astype(np.int32)
            ids = np.sort(np.unique(q, axis=0, return_index=True)[1])
            return q[ids], ids

        dx, i = unique_axis(-east)
        dy, j = unique_axis(north)
        u, v = np.indices((len(i), len(j))).reshape(2, -1)
        bound = np.hypot(vs[i[u]], vs[j[v]]) <= vmax + dv/2
        u, v = u[bound], v[bound]
        # Project rim samples before quantization. The fitted velocity and
        # integer trajectory must describe the same physical hypothesis.
        vxy = np.column_stack((vs[i[u]], vs[j[v]]))
        vxy *= np.minimum(1., vmax/np.maximum(np.linalg.norm(vxy,axis=1),1e-30))[:,None]
        model = (base.T + vxy[:,:,None]*dt)*np.array([[-1.],[1.]])
        paths.append(np.rint(model/pixel).astype(np.int32))
        params.append(np.column_stack((np.full(len(u), inv), vxy)))
        models.append(model)
    paths = np.concatenate(paths)
    records = paths.reshape(len(paths), -1).view(np.dtype((np.void, paths[0].nbytes)))
    keep = np.sort(np.unique(records, return_index=True)[1])
    return paths[keep], np.concatenate(params)[keep], np.concatenate(models)[keep]


def within(v, vmax):
    """Shrink velocities [row, trial, 2] onto the disc of radius vmax[row]."""
    speed = np.hypot(v[..., 0], v[..., 1])
    return v*np.minimum(1, np.reshape(vmax, (-1, 1))/np.maximum(speed, 1e-30))[..., None]


def refine(psi, phi, dt, pix, reference, path, velocity, sign, vmax):
    """Fit position and velocity around each seed using native-pixel nightly maps.

    Coordinates are x (west), y (north) in pixels. Path is in arcseconds.
    Two alternating passes avoid the full position × velocity product.
    """
    m = len(reference)
    k = np.arange(len(dt))
    shifts = np.indices((5, 5)).reshape(2, -1).T - 2
    # Prefer no change on ties, including plateaus from clipping bright sources.
    shifts = shifts[np.argsort((shifts**2).sum(1), kind="stable")]
    delta = np.zeros((m, 2))
    drift = np.zeros_like(delta)
    rows = np.arange(m)

    def evaluate(d, v):
        xy = np.rint(reference[:, None, :, None] + d[..., None] +
                     (path[:, None] + v[..., None]*dt)/pix).astype(int)
        x, y = xy.transpose(2, 0, 1, 3)
        if x.min() < 0 or x.max() >= psi.shape[2] or y.min() < 0 or y.max() >= psi.shape[1]:
            raise ValueError("refinement extends outside map")
        p, f = sign*psi[k, y, x], phi[k, y, x]
        valid = (f > 0) & np.isfinite(f) & np.isfinite(p)
        f = np.where(valid, f, 0)
        limit = CAP*np.sqrt(f)
        capped = np.clip(np.where(valid, p, 0), -limit, limit)
        s = capped.sum(-1)/np.sqrt(np.maximum(f.sum(-1), 1e-30))
        return np.where(valid.sum(-1) >= 5, s, -np.inf), p, f

    for _ in range(2):
        trial = delta[:, None] + shifts
        score, _, _ = evaluate(trial, drift[:, None])
        delta = trial[rows, score.argmax(1)]
        trial = drift[:, None] + shifts*(pix/np.abs(dt).max())
        trial = within(velocity[:, None]+trial, vmax) - velocity[:, None]
        score, _, _ = evaluate(delta[:, None], trial)
        drift = trial[rows, score.argmax(1)]
    score, p, f = evaluate(delta[:, None], drift[:, None])
    xy = np.rint((reference+delta)[..., None] + (path+drift[..., None]*dt)/pix).astype(int)
    return score[:, 0], reference+delta, velocity+drift, p[:, 0], f[:, 0], xy


def extended(psi, phi, xy, pix, sign, fwhm, max_fraction=1/3):
    """Reject broad residuals whose ring two FWHM away exceeds the specified core fraction.

    Use the same weighted stack in core and wings, on nights with adequate ring
    coverage. An isolated Gaussian PSF has ~0.4% response at this radius after
    matching. Allow a wide margin for grid error and imperfect PSFs.
    """
    angle = np.arange(16)*np.pi/8
    dx, dy = np.rint(2*fwhm/pix*np.array([np.cos(angle), np.sin(angle)])).astype(int)
    x, y = xy.transpose(1, 0, 2)
    k = np.arange(psi.shape[0])
    rx, ry = x[..., None]+dx, y[..., None]+dy
    inside = (rx >= 0) & (rx < psi.shape[2]) & (ry >= 0) & (ry < psi.shape[1])
    loc = k[:, None], ry.clip(0, psi.shape[1]-1), rx.clip(0, psi.shape[2]-1)
    p, f = psi[loc], phi[loc]
    valid = inside & (f > 0) & np.isfinite(p) & np.isfinite(f)
    count = valid.sum(-1)
    core_p, core_f = psi[k, y, x], phi[k, y, x]
    use = (count >= 12) & (core_f > 0) & np.isfinite(core_p) & np.isfinite(core_f)
    ring_p = np.where(valid, p, 0).sum(-1)
    ring_f = np.where(valid, f, 0).sum(-1)
    ring_flux = ring_p / np.maximum(ring_f, 1e-30)
    core = sign*np.where(use, core_p, 0).sum(-1)
    wings = sign*np.where(use, ring_flux*core_f, 0).sum(-1)
    return (use.sum(-1) >= 5) & (wings > core*max_fraction)


def subpixel(psi, phi, dt, pix, position, path, velocity, sign, *, cap=CAP, vmax=V_ORB_MAX):
    """Fit the continuous track with local quadratic interpolation of matched filters.

    Path already includes the current velocity. Keep nonnegative information
    weights by using bilinear interpolation for phi near coverage boundaries.
    """
    timescale = np.abs(dt).max()
    tau = dt / timescale
    k = np.arange(len(dt))
    base = position[..., None] + path/pix
    rows = np.arange(len(base))
    shifts = np.indices((3, 3)).reshape(2, -1).T-1
    shifts = shifts[np.argsort((shifts**2).sum(1))]
    delta = np.zeros_like(position, dtype=float)
    slope = np.zeros_like(delta)

    def evaluate(d, v):
        xy = base[:, None] + d[..., None] + v[..., None]*tau
        ij = np.rint(xy).astype(int)
        x, y = ij.transpose(2, 0, 1, 3)
        if x.min()<1 or x.max()>=psi.shape[2]-1 or y.min()<1 or y.max()>=psi.shape[1]-1:
            raise ValueError("subpixel fit extends outside map")
        u, w = (xy-ij).transpose(2, 0, 1, 3)
        p = np.zeros_like(u)
        f = np.zeros_like(u)
        for j in (-1, 0, 1):
            for i in (-1, 0, 1):
                loc = k, y+j, x+i
                a = u*(u+i)*0.5 if i else 1-u*u
                b = w*(w+j)*0.5 if j else 1-w*w
                p += psi[loc]*a*b
                f += phi[loc]*np.maximum(1-abs(u-i), 0)*np.maximum(1-abs(w-j), 0)
        p *= sign
        valid = (f > 0) & np.isfinite(f) & np.isfinite(p)
        f = np.where(valid, f, 0)
        evidence = np.where(valid, p, 0)
        if cap is not None:
            limit = cap*np.sqrt(f)
            evidence = np.clip(evidence, -limit, limit)
        score = evidence.sum(-1)/np.sqrt(np.maximum(f.sum(-1), 1e-30))
        return np.where(valid.sum(-1)>=5, score, -np.inf), p, f, ij

    for step in (1., .5, .25):
        trial = delta[:, None] + shifts*step
        s = evaluate(trial, slope[:, None])[0]
        delta = trial[rows, s.argmax(1)]
        trial = slope[:, None] + shifts*step
        v = velocity[:, None]
        trial = (within(v+trial*pix/timescale, vmax)-v)*timescale/pix
        s = evaluate(delta[:, None], trial)[0]
        slope = trial[rows, s.argmax(1)]
    s, p, f, ij = evaluate(delta[:, None], slope[:, None])
    return s[:, 0], position+delta, velocity+slope*pix/timescale, p[:, 0], f[:, 0], ij[:, 0]
