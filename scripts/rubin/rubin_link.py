"""Local astrometric linker for short arcs followed by independent later nights.

Coordinates in arcseconds on a gnomonic plane. Input nights must be ordered.
No archive access. Call with device='cpu' explicitly for this catalogue solver.
"""
from dataclasses import dataclass
from itertools import combinations, product

import numpy as np
from astropy.coordinates import get_body_barycentric
from astropy.time import Time
from scipy.spatial import cKDTree

AS = 180 * 3600 / np.pi
MU = 0.0002959122082855911  # solar GM in AU^3/day^2


def basis(ra, dec):
    a, b = np.radians([ra, dec])
    return np.array([[-np.sin(a), np.cos(a), 0],
                     [-np.cos(a)*np.sin(b), -np.sin(a)*np.sin(b), np.cos(b)],
                     [np.cos(a)*np.cos(b), np.sin(a)*np.cos(b), np.sin(b)]])


def observer(mjd, frame):
    t = Time(mjd, format="mjd", scale="tai")
    return (get_body_barycentric("earth", t) - get_body_barycentric("sun", t)).xyz.value.T @ frame.T


def project(xyz):
    return AS * xyz[..., :2] / xyz[..., 2:]


@dataclass
class Night:
    xy: np.ndarray
    t: np.ndarray  # days from common reference
    earth: np.ndarray
    ids: np.ndarray

    def __post_init__(self):
        self.tree = cKDTree(self.xy)


@dataclass
class Fit:
    ids: tuple
    state: np.ndarray
    cov: np.ndarray
    chi: float

    @property
    def distance(self):
        return 1 / self.state[4]

    def predict(self, t, earth):
        x, y, u, v, g = self.state
        return (np.array([x + t*u, y + t*v]) - AS*g*earth[:2]) / (1 - g*earth[2])

    def position(self, t, earth, radial=0.):
        """Short historical forecast with solar acceleration. radial in AU/day."""
        x, y, u, v, g = self.state
        p = np.array([x/AS, y/AS, 1.]) / g
        w = np.array([u/AS, v/AS, radial*g]) / g
        return project(p + w*t - .5*MU*t*t*p/np.linalg.norm(p)**3 - earth)


def fit(points, sigma=.14, *, near=False):
    # Multiply gnomonic observations by (1 - inverse_distance * Earth_z).
    xy, t, e, ids = zip(*points)
    xy, t, e = map(np.asarray, (xy, t, e))
    par = xy*e[:, 2:] - AS*e[:, :2]
    a = np.column_stack((np.kron(np.c_[np.ones(len(t)), t], np.eye(2)), par.ravel()))
    # Weak transverse-velocity prior scales as distance^-1.5. Estimate scale
    # from reflex speed before the fit, independent of the test distances.
    g0 = np.clip(np.linalg.norm(xy[-1]-xy[0])/max(1., np.linalg.norm(par[-1]-par[0])),
                 1/2200, 1/20 if near else 1/150)
    prior = AS*np.sqrt(MU)*g0**1.5
    mat = np.vstack((a/sigma, np.eye(5)[2:4]/prior))
    b = np.r_[xy.ravel()/sigma, 0., 0.]
    state = np.linalg.lstsq(mat, b, rcond=None)[0]
    chi = np.sum((mat@state-b)**2)
    if chi > 4*(len(b)-5) or state[4] <= 0:
        return None
    cov = np.linalg.inv(mat.T@mat)
    # Keep boundary fits whose uncertainty overlaps the requested range.
    pad = 2.5*np.sqrt(cov[4, 4])
    low, high = (25, 180) if near else (180, 2000)
    if not 1/high-pad <= state[4] <= 1/low+pad:
        return None
    if np.linalg.norm(state[2:4]) > AS*np.sqrt(2*MU)*state[4]**1.5 + 3*np.sqrt(np.trace(cov[2:4, 2:4])):
        return None
    return Fit(tuple(map(int, ids)), state, cov, float(chi))


def point(n, j):
    return n.xy[j], n.t[j], n.earth[j], n.ids[j]


def seeds(nights, *, near=False):
    """Bracket three or four nights with a pair. Predict intermediate points by parallax."""
    a, *between, d = nights
    # Use an angular cap before forming pairs. The nearer control band needs
    # a larger envelope including orbital motion and observer projection.
    span = d.t.max() - a.t.min()
    radius = (250 if near else 34)*span + 3
    pairs = a.tree.sparse_distance_matrix(d.tree,radius,output_type="ndarray")
    i, j = pairs["i"], pairs["j"]
    delta = d.xy[j] - a.xy[i]
    de = d.earth[j] - a.earth[i]
    par = -AS*de[:, :2] + a.xy[i]*de[:, 2:]
    g = np.sum(delta*par, axis=1)/np.maximum(1., np.sum(par*par, axis=1))
    dt = d.t[j]-a.t[i]
    tol = 1.2 + dt*AS*np.sqrt(2*MU)*np.maximum(g, 1/1800)**1.5*1.6
    gmin, gmax = (1/320,1/15) if near else (1/2600,1/135)
    ok = ((g > gmin) & (g < gmax) &
          (np.linalg.norm(delta-par*g[:, None], axis=1) < tol))
    i, j, g, dt, delta, par = (x[ok] for x in (i, j, g, dt, delta, par))
    if not len(i):
        return
    def middle(n):
        f = (np.median(n.t)-a.t[i])/dt
        de = np.median(n.earth, axis=0)-a.earth[i]
        pred = a.xy[i] + f[:, None]*delta + g[:, None]*(
            -AS*de[:, :2] + a.xy[i]*de[:, 2:] - f[:, None]*par)
        return n.tree.query_ball_point(pred, 2. + (.06 if near else .02)*np.linalg.norm(delta, axis=1))
    for l, r, *choices in zip(i, j, *(middle(n) for n in between)):
        for indices in product(*choices):
            yield [point(n,k) for n,k in zip(nights,(l,*indices,r))]


def link(early, late, *, device, min_nights=4, near=False):
    """Yield (seed, refit). Specify min_nights=3 to allow sparse arcs.
    near=True selects 25–180 AU solely for known-object comparison.
    """
    if device != 'cpu':
        raise ValueError("Catalogue solver requires device='cpu'")
    if min_nights not in (3,4):
        raise ValueError("min_nights must be 3 or 4")
    nights = [*early, *late]
    if any(not len(n.t) for n in nights) or any(
            a.t.max() >= b.t.min() for a,b in zip(nights,nights[1:])):
        raise ValueError("Provide nonempty nights in time order")
    seeds_by_id = {}
    for subset in combinations(early, min_nights):
        for pts in seeds(subset, near=near):
            f = fit(pts, near=near)
            if f is None:
                continue
            for n in early:
                if any(n is s for s in subset):
                    continue
                options = []
                centre = f.predict(np.median(n.t), np.median(n.earth,axis=0))
                for j in n.tree.query_ball_point(centre, 1.+(250 if near else 34)*np.ptp(n.t)):
                    if np.linalg.norm(n.xy[j]-f.predict(n.t[j], n.earth[j])) < 1.:
                        more = sorted(pts+[point(n,j)], key=lambda p:p[1])
                        alt = fit(more, near=near)
                        if alt:
                            options.append((alt,more))
                if options:
                    f,pts = min(options, key=lambda x:x[0].chi)
            seeds_by_id[f.ids] = f,pts
    used = set()
    for f, pts in sorted(seeds_by_id.values(), key=lambda p:(-len(p[1]),p[0].chi)):
        if used.intersection(f.ids):
            continue
        used.update(f.ids)
        # Independent prediction gates, then require a joint fit to all matches.
        choices = []
        for n in late:
            options = [None]
            for j, (xy,t,e) in enumerate(zip(n.xy,n.t,n.earth)):
                pred = f.predict(t,e)
                jac = np.column_stack((np.eye(2), t*np.eye(2), pred*e[2]-AS*e[:2]))
                cov = jac@f.cov@jac.T + .2**2*np.eye(2)
                dx = xy-pred
                if dx@np.linalg.solve(cov,dx) <= 16:
                    options.append(point(n,j))
            choices.append(options)
        best = f
        for match in product(*choices):
            extra = [p for p in match if p is not None]
            if not extra:
                continue
            alt = fit(pts+extra, near=near)
            if alt and (-len(alt.ids),alt.chi) < (-len(best.ids),best.chi):
                best = alt
        yield f, best
