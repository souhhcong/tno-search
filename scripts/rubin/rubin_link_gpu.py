"""rubin_link.link with the pair search on the Metal GPU. Same links as the CPU linker (test_rubin_link_gpu.py).

Changes against rubin_link, none of which changes a result:
- seeds(): candidate pairs of the outer nights come from a Metal kernel (rubin_link_metal.metal) in float32 with
  generous margins; every candidate is then tested exactly as rubin_link.seeds tests it, in float64. Pairs are
  cached per pair of nights, since overlapping windows ask for the same ones. The middle-night search
  (query_ball_point in rubin_link) also runs on the GPU, with the same float64 cut applied afterwards. Seeds whose
  least-squares chi-square (closed form, seed_chi) is over 1.01 times fit()'s cut are left out, as fit() would
  reject them; with four nights, middle-night choices are first thinned the same way on three-night subsets. The
  others go to rubin_link.fit unchanged.
- link(): a later night is searched only near the prediction. Detections of one visit share time and observer
  position, so prediction and covariance are worked out once per visit time; detections inside the disc that holds
  the whole Mahalanobis-16 ellipse are then tested exactly as rubin_link.link tests every detection, in index order.

Searches with fewer than SMALL queries use rubin_link's own KD-tree calls, which are faster than a GPU call at
that size; both return the same detections. device must be 'metal'. No Metal GPU, or a shader that does not compile, is an error; there is no CPU fallback.
"""
from __future__ import annotations

import ctypes as ct
import subprocess
import tempfile
from functools import lru_cache
from itertools import chain, combinations, product
from pathlib import Path

import numpy as np

from scripts.rubin.rubin_link import AS, MU, point
from scripts.rubin.rubin_link import fit as _exact_fit

HERE = Path(__file__).resolve().parent
SMALL = 1000  # searches with fewer queries than this use the KD-tree; both give the same detections


class _Params(ct.Structure):
    _fields_ = [("radius2", ct.c_float), ("gmin", ct.c_float), ("gmax", ct.c_float), ("x0", ct.c_float),
                ("y0", ct.c_float), ("cell", ct.c_float), ("nx", ct.c_uint32), ("ny", ct.c_uint32),
                ("reach", ct.c_int32), ("as_", ct.c_float), ("ktol", ct.c_float), ("gfloor", ct.c_float),
                ("tolpad", ct.c_float), ("na", ct.c_uint32), ("cap", ct.c_uint32)]


class _BallParams(ct.Structure):
    _fields_ = [("x0", ct.c_float), ("y0", ct.c_float), ("cell", ct.c_float), ("nx", ct.c_uint32),
                ("ny", ct.c_uint32), ("nq", ct.c_uint32), ("cap", ct.c_uint32)]


@lru_cache(None)
def _load():
    with tempfile.TemporaryDirectory() as tmp:
        made = subprocess.run(["cc", "-O3", "-fobjc-arc", "-dynamiclib", "-framework", "Metal", "-framework", "Foundation",
                               str(HERE / "rubin_link_metal.m"), "-o", f"{tmp}/rl.dylib"], capture_output=True, text=True)
        if made.returncode:
            raise RuntimeError(f"rubin_link_metal.m does not compile:\n{made.stderr}")
        lib = ct.CDLL(f"{tmp}/rl.dylib")
    lib.rl_params_size.restype = ct.c_uint32
    lib.rl_ball_params_size.restype = ct.c_uint32
    if lib.rl_params_size() != ct.sizeof(_Params) or lib.rl_ball_params_size() != ct.sizeof(_BallParams):
        raise RuntimeError("rubin_link_gpu.py and rubin_link_metal.m disagree on a parameter struct")
    lib.rl_setup.argtypes = [ct.c_char_p]
    status = lib.rl_setup((HERE / "rubin_link_metal.metal").read_text().encode())
    if status == 1:
        raise RuntimeError("no Metal GPU")
    if status:
        raise RuntimeError("rubin_link_metal.metal does not compile")
    f32 = np.ctypeslib.ndpointer(dtype=np.float32, flags="C_CONTIGUOUS")
    u32 = np.ctypeslib.ndpointer(dtype=np.uint32, flags="C_CONTIGUOUS")
    lib.rl_pairs.argtypes = [ct.POINTER(_Params), f32, f32, ct.c_uint32, u32, ct.c_uint32, u32]
    lib.rl_pairs.restype = ct.c_int64
    lib.rl_balls.argtypes = [ct.POINTER(_BallParams), f32, f32, ct.c_uint32, u32, ct.c_uint32, u32]
    lib.rl_balls.restype = ct.c_int64
    return lib


_FITS: dict = {}


def fit(points, *, near=False):
    """rubin_link.fit, remembered. The key is the exact input (ids in order and the bytes of every coordinate,
    time and observer position), so a remembered result is the one fit would compute. Seeds of one object come up
    again in other night subsets and overlapping windows, and fit is the costliest step there."""
    key = (near, tuple(int(p[3]) for p in points),
           b"".join(np.asarray(p[0]).tobytes() + np.float64(p[1]).tobytes() + np.asarray(p[2]).tobytes() for p in points))
    got = _FITS.get(key, _FITS)
    if got is _FITS:
        if len(_FITS) > 2_000_000:
            _FITS.clear()
        got = _FITS[key] = _exact_fit(points, near=near)
    return got


def _pack(n) -> np.ndarray:
    return np.ascontiguousarray(np.c_[n.xy, n.t, n.earth], dtype=np.float32)


def gpu_pairs(a, d, radius: float, gmin: float, gmax: float) -> np.ndarray:
    """Superset of the (i, j) pairs that rubin_link.seeds keeps, from the GPU. Sorted."""
    lib = _load()
    cell = max(radius / 2, 1.0)
    reach = 2 if radius / 2 >= 1.0 else int(np.ceil(radius / cell))
    lo = d.xy.min(axis=0) - 1.0
    shape = np.maximum(1, np.ceil((d.xy.max(axis=0) + 1.0 - lo) / cell).astype(int))
    cx = np.clip(((d.xy[:, 0] - lo[0]) // cell).astype(int), 0, shape[0] - 1)
    cy = np.clip(((d.xy[:, 1] - lo[1]) // cell).astype(int), 0, shape[1] - 1)
    cid = cy * shape[0] + cx
    order = np.argsort(cid, kind="stable")
    start = np.searchsorted(cid[order], np.arange(shape[0] * shape[1] + 1)).astype(np.uint32)
    pa, pd = _pack(a), _pack(d)[order]
    p = _Params(radius2=(radius * 1.001 + 0.01) ** 2, gmin=gmin * 0.999 - 1e-7, gmax=gmax * 1.001 + 1e-7,
                x0=float(lo[0]), y0=float(lo[1]), cell=float(cell), nx=int(shape[0]), ny=int(shape[1]), reach=reach,
                as_=AS, ktol=AS * np.sqrt(2 * MU) * 1.6, gfloor=1 / 1800, tolpad=0.05, na=len(pa), cap=1 << 20)
    while True:
        out = np.empty(2 * p.cap, np.uint32)
        n = lib.rl_pairs(ct.byref(p), pa.ravel(), pd.ravel(), len(pd), start, len(start) - 1, out)
        if n < 0:
            raise RuntimeError("the Metal pair search failed")
        if n <= p.cap:
            break
        p.cap = int(n * 1.1) + 1
    ij = out[:2 * n].reshape(-1, 2).astype(np.int64)
    ij[:, 1] = order[ij[:, 1]]
    return ij[np.lexsort((ij[:, 1], ij[:, 0]))]


def _grid(n, cell: float):
    """Night n's detections sorted into square cells, positions relative to the grid corner. Cached per cell size.
    Cells are made larger if needed to keep the grid under about four cells per detection."""
    cache = n.__dict__.setdefault("_gpu_grid", {})
    if cell not in cache:
        size = cell
        while np.prod(np.ceil((np.ptp(n.xy, axis=0) + 2.0) / size)) > max(4 * len(n.xy), 1024):
            size *= 2
        lo = n.xy.min(axis=0) - 1.0
        shape = np.maximum(1, np.ceil((n.xy.max(axis=0) + 1.0 - lo) / size).astype(int))
        cx = np.clip(((n.xy[:, 0] - lo[0]) // size).astype(int), 0, shape[0] - 1)
        cy = np.clip(((n.xy[:, 1] - lo[1]) // size).astype(int), 0, shape[1] - 1)
        cid = cy * shape[0] + cx
        order = np.argsort(cid, kind="stable")
        start = np.r_[0, np.cumsum(np.bincount(cid, minlength=shape[0] * shape[1]))].astype(np.uint32)
        pts = np.ascontiguousarray(n.xy[order] - lo, dtype=np.float32)
        cache[cell] = lo, shape, order, start, pts, size
    return cache[cell]


def gpu_balls(n, centres: np.ndarray, radii: np.ndarray):
    """n.tree.query_ball_point(centres, radii) as (count per query, indices), each query's indices ascending.
    Candidates come from the GPU in float32 with padded radii; the cut |x - c|^2 <= r^2 is then applied in float64."""
    m = len(centres)
    if not m:
        return np.zeros(0, np.int64), np.zeros(0, np.int64)
    if m < SMALL:  # a GPU call costs about 0.5 ms; below this the KD-tree query of rubin_link itself is faster
        found = n.tree.query_ball_point(centres, radii)
        lens = np.fromiter(map(len, found), np.int64, m)
        return lens, np.fromiter(chain.from_iterable(found), np.int64, int(lens.sum()))
    lib = _load()
    cell = float(2.0 ** np.ceil(np.log2(max(float(np.median(radii)), 1.0))))
    lo, shape, order, start, pts, cell = _grid(n, cell)
    q = np.zeros((m, 4), np.float32)
    q[:, :2] = centres - lo
    q[:, 2] = radii * 1.001 + 0.05
    p = _BallParams(x0=0., y0=0., cell=cell, nx=int(shape[0]), ny=int(shape[1]), nq=m, cap=max(1 << 16, 8 * m))
    while True:
        out = np.empty(2 * p.cap, np.uint32)
        got = lib.rl_balls(ct.byref(p), q.ravel(), pts.ravel(), len(pts), start, len(start) - 1, out)
        if got < 0:
            raise RuntimeError("the Metal radius search failed")
        if got <= p.cap:
            break
        p.cap = int(got * 1.1) + 1
    qj = out[:2 * got].reshape(-1, 2).astype(np.int64)
    qi, j = qj[:, 0], order[qj[:, 1]]
    d = n.xy[j] - centres[qi]
    keep = np.einsum("ij,ij->i", d, d) <= radii[qi] ** 2
    key = np.sort(qi[keep] * len(n.xy) + j[keep])
    return np.bincount(key // len(n.xy), minlength=m), key % len(n.xy)


def _centre(n):
    """Median time and observer position of a night, and its time span. Cached."""
    got = n.__dict__.get("_gpu_centre")
    if got is None:
        got = n.__dict__["_gpu_centre"] = (np.median(n.t), np.median(n.earth, axis=0), np.ptp(n.t))
    return got


def _pairs(a, d, near: bool):
    """rubin_link.seeds' pair selection, exactly, on GPU candidates. Cached on the night objects."""
    cache = a.__dict__.setdefault("_gpu_pairs", {})
    key = (id(d), near)
    if key in cache:
        return cache[key]
    span = d.t.max() - a.t.min()
    radius = (250 if near else 34) * span + 3
    gmin, gmax = (1 / 320, 1 / 15) if near else (1 / 2600, 1 / 135)
    if len(a.t) < SMALL:  # small first night: rubin_link's own cKDTree pair search is faster than a GPU call
        pr = a.tree.sparse_distance_matrix(d.tree, radius, output_type="ndarray")
        ij = np.c_[pr["i"], pr["j"]].astype(np.int64)
    else:
        ij = gpu_pairs(a, d, radius, gmin, gmax)
    i, j = ij[:, 0], ij[:, 1]
    # Exactly the float64 tests of rubin_link.seeds, with cKDTree's distance cut written out.
    within = np.linalg.norm(d.xy[j] - a.xy[i], axis=1) <= radius
    i, j = i[within], j[within]
    delta = d.xy[j] - a.xy[i]
    de = d.earth[j] - a.earth[i]
    par = -AS*de[:, :2] + a.xy[i]*de[:, 2:]
    g = np.sum(delta*par, axis=1)/np.maximum(1., np.sum(par*par, axis=1))
    dt = d.t[j]-a.t[i]
    tol = 1.2 + dt*AS*np.sqrt(2*MU)*np.maximum(g, 1/1800)**1.5*1.6
    ok = ((g > gmin) & (g < gmax) &
          (np.linalg.norm(delta-par*g[:, None], axis=1) < tol))
    res = tuple(x[ok] for x in (i, j, g, dt, delta, par))
    cache[key] = res
    return res


def _expand(pair, mids, lens, flat):
    """Append one middle night's choices (count per pair, indices) to the combinations, in product order."""
    offs = np.r_[0, np.cumsum(lens)]
    rep = lens[pair]
    rows = np.repeat(np.arange(len(pair)), rep)
    within = np.arange(int(rep.sum())) - np.repeat(np.cumsum(rep) - rep, rep)
    return pair[rows], [m[rows] for m in mids] + [flat[offs[pair[rows]] + within]]


def seed_chi(nights, cols, near, sigma=.14):
    """Minimum chi-square of rubin_link.fit's least-squares problem for each combination, in closed form.

    fit solves xy_k = (x, y) + t_k (u, v) + g par_k with weight 1/sigma^2 and a prior row (u, v)/prior. For fixed
    g, position and velocity separate by axis, and with times centred the minimum over them is the quadratic form
    Q(r, r) = w sum (r - mean r)^2 - w^2 (sum tc r)^2 / D on r = xy - g par, D = w sum tc^2 + 1/prior^2. Then
    chi(g) = A - 2 B g + C g^2 with A = Q(xy, xy), B = Q(xy, par), C = Q(par, par), whose minimum is A - B^2/C.
    Returns (chi, sound); sound is False where C is too small to trust the division."""
    xy = np.stack([n.xy[c] for n, c in zip(nights, cols)], axis=1)
    t = np.stack([n.t[c] for n, c in zip(nights, cols)], axis=1)
    e = np.stack([n.earth[c] for n, c in zip(nights, cols)], axis=1)
    return points_chi(xy, t, e, near, sigma)


def points_chi(xy, t, e, near, sigma=.14):
    """seed_chi on arrays: xy (m, k, 2), t (m, k), earth (m, k, 3), points in fit's order."""
    par = xy*e[:, :, 2:] - AS*e[:, :, :2]
    g0 = np.clip(np.linalg.norm(xy[:, -1]-xy[:, 0], axis=1)/np.maximum(1., np.linalg.norm(par[:, -1]-par[:, 0], axis=1)),
                 1/2200, 1/20 if near else 1/150)
    prior = AS*np.sqrt(MU)*g0**1.5
    w = 1/sigma**2
    tc = (t - t.mean(axis=1, keepdims=True))[:, :, None]
    zc = xy - xy.mean(axis=1, keepdims=True)
    pc = par - par.mean(axis=1, keepdims=True)
    d = w*np.sum(tc[:, :, 0]**2, axis=1) + 1/prior**2
    tz, tp = np.sum(tc*zc, axis=1), np.sum(tc*pc, axis=1)
    a = w*np.sum(zc*zc, axis=(1, 2)) - w*w*np.sum(tz*tz, axis=1)/d
    b = w*np.sum(zc*pc, axis=(1, 2)) - w*w*np.sum(tz*tp, axis=1)/d
    c = w*np.sum(pc*pc, axis=(1, 2)) - w*w*np.sum(tp*tp, axis=1)/d
    sound = c > 1e-9*w*np.sum(pc*pc, axis=(1, 2))
    with np.errstate(divide="ignore", invalid="ignore"):
        chi = a - b*b/c
    return chi, sound


def _hopeless(nights, cols, near, limit, chunk=1_000_000):
    """True where the least-squares chi-square of rubin_link.fit's problem on these points is certainly over limit
    (by more than 1%). With limit = fit's cut for the points, fit returns None wherever this is True. Fitting a
    subset of a seed's points with the same first and last point (so the same prior) gives a chi-square no larger
    than the whole seed's, so a subset over the whole seed's cut rules the seed out as well."""
    out = np.zeros(len(cols[0]), bool)
    for s in range(0, len(out), chunk):
        chi, sound = seed_chi(nights, [c[s:s + chunk] for c in cols], near)
        out[s:s + len(chi)] = sound & np.isfinite(chi) & (chi > limit*1.01 + 1e-6)
    return out


def seeds(nights, *, near=False):
    """rubin_link.seeds with the pair search and the middle-night search on the GPU. Leaves out only seeds whose fit
    certainly fails its chi-square cut (rubin_link.fit returns None for them, so link() skips them either way); the
    rest come in the same order."""
    a, *between, d = nights
    i, j, g, dt, delta, par = _pairs(a, d, near)
    if not len(i):
        return
    limit = 4*(2*len(nights) + 2 - 5)
    choices = []
    for n in between:
        mt, me, _ = _centre(n)
        f = (mt-a.t[i])/dt
        de = me-a.earth[i]
        pred = a.xy[i] + f[:, None]*delta + g[:, None]*(
            -AS*de[:, :2] + a.xy[i]*de[:, 2:] - f[:, None]*par)
        lens, flat = gpu_balls(n, pred, 2. + (.06 if near else .02)*np.linalg.norm(delta, axis=1))
        if len(between) > 1 and len(flat):
            owner = np.repeat(np.arange(len(i)), lens)
            keep = ~_hopeless((a, n, d), [i[owner], flat, j[owner]], near, limit)
            lens, flat = np.bincount(owner[keep], minlength=len(i)), flat[keep]
        choices.append((lens, flat))
    pair, mids = np.arange(len(i)), []
    for lens, flat in choices:
        pair, mids = _expand(pair, mids, lens, flat)
    cols = [i[pair], *mids, j[pair]]
    keep = ~_hopeless(nights, cols, near, limit)
    for row in zip(*(c[keep] for c in cols)):
        yield [point(n, k) for n, k in zip(nights, row)]


def _visits(n):
    """Distinct times of a night: times, observer positions, each detection's visit, and whether every detection of
    a visit has that visit's observer position. Cached."""
    got = n.__dict__.get("_gpu_visits")
    if got is None:
        u, first, inv = np.unique(n.t, return_index=True, return_inverse=True)
        e = n.earth[first]
        same = np.ones(len(u), bool)
        np.logical_and.at(same, inv, np.all(n.earth == e[inv], axis=1))
        got = n.__dict__["_gpu_visits"] = (u, e, inv, same)
    return got


def _late_options(f, n):
    """rubin_link.link's gate on one later night: the same test, only on detections that can pass it."""
    u, e, inv, same = _visits(n)
    x, y, vx, vy, g = f.state
    pred = (np.c_[x + u*vx, y + u*vy] - AS*g*e[:, :2]) / (1 - g*e[:, 2:])
    jac = np.zeros((len(u), 2, 5))
    jac[:, 0, 0] = jac[:, 1, 1] = 1
    jac[:, 0, 2] = jac[:, 1, 3] = u
    jac[:, :, 4] = pred*e[:, 2:] - AS*e[:, :2]
    cov = jac @ f.cov @ jac.transpose(0, 2, 1)
    p, q, r = cov[:, 0, 0] + .04, cov[:, 0, 1], cov[:, 1, 1] + .04
    top = (p + r)/2 + np.sqrt(((p - r)/2)**2 + q*q)
    # dx' cov^-1 dx <= 16 implies |dx| <= 4 sqrt(largest eigenvalue); padded for rounding.
    rad = 4*np.sqrt(top)*(1 + 1e-6) + 1e-6
    hits = []
    for k, near in enumerate(n.tree.query_ball_point(pred, rad)):
        if same[k]:
            hits.extend(jj for jj in near if inv[jj] == k)
    hits.extend(np.flatnonzero(~same[inv]).tolist())  # visits without one observer position: test all
    options = [None]
    for j in sorted(set(hits)):
        xy, t, ej = n.xy[j], n.t[j], n.earth[j]
        pr = f.predict(t, ej)
        jc = np.column_stack((np.eye(2), t*np.eye(2), pr*ej[2]-AS*ej[:2]))
        cv = jc@f.cov@jc.T + .2**2*np.eye(2)
        dx = xy-pr
        if dx@np.linalg.solve(cv,dx) <= 16:
            options.append(point(n,j))
    return options


def _best_late(f, pts, choices, near, most=4_000_000):
    """The refit rubin_link.link keeps from the late-night choices: of all combinations with at least one late
    point that fit accepts, the one with most points, then lowest chi (first in product order on a tie), if it
    beats the seed; else the seed. Same answer as fitting every combination, from far fewer fits: combinations
    are ranked by closed-form chi-square (points_chi, accurate to about 1e-7) and fitted exactly in that order,
    largest first, until no remaining one can win."""
    sizes = [len(c) for c in choices]
    total = int(np.prod(sizes))
    if total <= 1:
        return f
    if total > most:  # too many to rank at once: the plain loop, as in rubin_link
        best = f
        for match in product(*choices):
            extra = [p for p in match if p is not None]
            if extra:
                alt = fit(pts+extra, near=near)
                if alt and (-len(alt.ids), alt.chi) < (-len(best.ids), best.chi):
                    best = alt
        return best
    grid = np.indices(sizes).reshape(len(sizes), -1).T  # product order: last night varies fastest
    chosen = grid > 0
    count = chosen.sum(axis=1)
    k0 = len(pts)
    base_xy = np.array([p[0] for p in pts]); base_t = np.array([p[1] for p in pts]); base_e = np.array([p[2] for p in pts])
    width = max(sizes)
    oxy = np.zeros((len(sizes), width, 2)); ot = np.zeros((len(sizes), width)); oe = np.zeros((len(sizes), width, 3))
    for k, c in enumerate(choices):
        for q, pt in enumerate(c[1:], 1):
            oxy[k, q], ot[k, q], oe[k, q] = pt[0], pt[1], pt[2]
    for c in range(len(sizes), 0, -1):
        rows = np.flatnonzero(count == c)
        if not len(rows):
            continue
        night = np.nonzero(chosen[rows])[1].reshape(len(rows), c)
        opt = grid[rows[:, None], night]
        xy = np.concatenate([np.broadcast_to(base_xy, (len(rows), k0, 2)), oxy[night, opt]], axis=1)
        t = np.concatenate([np.broadcast_to(base_t, (len(rows), k0)), ot[night, opt]], axis=1)
        e = np.concatenate([np.broadcast_to(base_e, (len(rows), k0, 3)), oe[night, opt]], axis=1)
        chi, sound = points_chi(xy, t, e, near)
        limit = 4*(2*(k0 + c) + 2 - 5)
        rank = np.where(sound & np.isfinite(chi), chi, -np.inf)
        live = np.flatnonzero(rank <= limit*1.01 + 1e-6)
        live = live[np.lexsort((rows[live], rank[live]))]
        found = None
        for q in live:
            if found is not None and rank[q] > found[0].chi*(1 + 1e-5) + 1e-5:
                break
            match = [choices[k][grid[rows[q], k]] for k in range(len(sizes))]
            alt = fit(pts + [p for p in match if p is not None], near=near)
            if alt and (found is None or (alt.chi, rows[q]) < (found[0].chi, found[1])):
                found = (alt, rows[q])
        if found is not None:
            alt = found[0]
            return alt if (-len(alt.ids), alt.chi) < (-len(f.ids), f.chi) else f
    return f


def link(early, late, *, device, min_nights=4, near=False):
    """rubin_link.link on the Metal GPU. Yield (seed, refit)."""
    if device != 'metal':
        raise ValueError("rubin_link_gpu needs device='metal'")
    _load()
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
                mt, me, span = _centre(n)
                centre = f.predict(mt, me)
                for j in n.tree.query_ball_point(centre, 1.+(250 if near else 34)*span):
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
        yield f, _best_late(f, pts, [_late_options(f, n) for n in late], near)
