"""rubin_link_gpu.link with a separate astrometric sigma for each detection (exploratory, docs/rubin.md).

rubin_link.fit weights every position by one fixed sigma, 0.14". Here detection i has sigma_i, looked up by its id
in SIGMA, which the caller fills (set_sigma) before linking. The survey runner uses
sigma_i = max(0.14", visit sigma x S/N / S/N_i), so bright detections keep the frozen weight and faint ones get
their own, larger error.

Only the weights change: the fit (fit_w), its chi-square cut 4 (2k - 3), the closed-form chi-square that thins
seeds and ranks late-night combinations (points_chi_w), and the order of fits. Pair search, middle-night balls,
the 1" extension gate and the late-night Mahalanobis gate (f.cov + 0.2"^2) are rubin_link_gpu's, unchanged. The
chi-square that thins seed combinations runs on the GPU (rubin_chi_gpu, same decisions), and seeds whose fit surely
fails are not fitted (rubin_chi_gpu.surely_unfit), unless GPU_CHI is False. With
every sigma 0.14 the links equal rubin_link_gpu.link's (test_rubin_link_snr.py). rubin_link.py and
rubin_link_gpu.py are imported, not changed. device must be 'metal'.

link(anchored=True) tries only the night subsets that start with the first early night. A caller that slides the
early window one night at a time (survey_merge, --window all) then tries every subset once instead of once per
window that holds it; with anchored=False (the default) subsets are rubin_link_gpu's.
"""
from __future__ import annotations

from itertools import combinations, product

import numpy as np

from scripts.rubin import rubin_chi_gpu
from scripts.rubin import rubin_link_gpu as G
from scripts.rubin.rubin_link import AS, MU, Fit, point

FLOOR = 0.14
SIGMA: dict[int, float] = {}
_FITS: dict = {}


def set_sigma(ids, sigma) -> None:
    """Sigma (arcsec) of each detection id. Clears remembered fits, which depend on it."""
    SIGMA.clear()
    SIGMA.update(zip((int(i) for i in ids), (float(s) for s in sigma)))
    _FITS.clear()


def _sig(n) -> np.ndarray:
    got = n.__dict__.get("_snr_sig")
    if got is None:
        got = n.__dict__["_snr_sig"] = np.array([SIGMA[int(i)] for i in n.ids])
    return got


def _exact_fit_w(points, *, near=False):
    """rubin_link.fit with sigma per point."""
    xy, t, e, ids = zip(*points)
    xy, t, e = map(np.asarray, (xy, t, e))
    s2 = np.repeat([SIGMA[int(i)] for i in ids], 2)
    par = xy*e[:, 2:] - AS*e[:, :2]
    a = np.column_stack((np.kron(np.c_[np.ones(len(t)), t], np.eye(2)), par.ravel()))
    g0 = np.clip(np.linalg.norm(xy[-1]-xy[0])/max(1., np.linalg.norm(par[-1]-par[0])),
                 1/2200, 1/20 if near else 1/150)
    prior = AS*np.sqrt(MU)*g0**1.5
    mat = np.vstack((a/s2[:, None], np.eye(5)[2:4]/prior))
    b = np.r_[xy.ravel()/s2, 0., 0.]
    state = np.linalg.lstsq(mat, b, rcond=None)[0]
    chi = np.sum((mat@state-b)**2)
    if chi > 4*(len(b)-5) or state[4] <= 0:
        return None
    cov = np.linalg.inv(mat.T@mat)
    pad = 2.5*np.sqrt(cov[4, 4])
    low, high = (25, 180) if near else (180, 2000)
    if not 1/high-pad <= state[4] <= 1/low+pad:
        return None
    if np.linalg.norm(state[2:4]) > AS*np.sqrt(2*MU)*state[4]**1.5 + 3*np.sqrt(np.trace(cov[2:4, 2:4])):
        return None
    return Fit(tuple(map(int, ids)), state, cov, float(chi))


def fit_w(points, *, near=False):
    """_exact_fit_w, remembered by exact input (as rubin_link_gpu.fit); sigma is fixed per id until set_sigma."""
    key = (near, tuple(int(p[3]) for p in points),
           b"".join(np.asarray(p[0]).tobytes() + np.float64(p[1]).tobytes() + np.asarray(p[2]).tobytes() for p in points))
    got = _FITS.get(key, _FITS)
    if got is _FITS:
        if len(_FITS) > 2_000_000:
            _FITS.clear()
        got = _FITS[key] = _exact_fit_w(points, near=near)
    return got


def points_chi_w(xy, t, e, near, w):
    """rubin_link_gpu.points_chi with weight w = 1/sigma^2 per point, shape (m, k): weighted centring, then the same
    closed form. Equals points_chi when every w is 1/0.14^2."""
    par = xy*e[:, :, 2:] - AS*e[:, :, :2]
    g0 = np.clip(np.linalg.norm(xy[:, -1]-xy[:, 0], axis=1)/np.maximum(1., np.linalg.norm(par[:, -1]-par[:, 0], axis=1)),
                 1/2200, 1/20 if near else 1/150)
    prior = AS*np.sqrt(MU)*g0**1.5
    sw = w.sum(axis=1, keepdims=True)
    w3 = w[:, :, None]
    tc = t - (w*t).sum(axis=1, keepdims=True)/sw
    zc = xy - (w3*xy).sum(axis=1, keepdims=True)/sw[:, :, None]
    pc = par - (w3*par).sum(axis=1, keepdims=True)/sw[:, :, None]
    d = np.sum(w*tc*tc, axis=1) + 1/prior**2
    tz, tp = np.sum(w3*tc[:, :, None]*zc, axis=1), np.sum(w3*tc[:, :, None]*pc, axis=1)
    a = np.sum(w3*zc*zc, axis=(1, 2)) - np.sum(tz*tz, axis=1)/d
    b = np.sum(w3*zc*pc, axis=(1, 2)) - np.sum(tz*tp, axis=1)/d
    pp = np.sum(w3*pc*pc, axis=(1, 2))
    c = pp - np.sum(tp*tp, axis=1)/d
    sound = c > 1e-9*pp
    with np.errstate(divide="ignore", invalid="ignore"):
        chi = a - b*b/c
    return chi, sound


GPU_CHI = True  # thin seed combinations and skip sure fit failures with rubin_chi_gpu (same links; False: NumPy only)
GPU_MIN = 20_000  # rows below which a batch stays in NumPy: a GPU call has a fixed cost (same decisions either way)


def _hopeless_w(nights, cols, near, limit):
    """rubin_link_gpu._hopeless with weights; with GPU_CHI the clear rows are decided on the GPU."""
    if GPU_CHI and len(cols[0]) >= GPU_MIN:
        return rubin_chi_gpu.hopeless(nights, cols, near, limit, _hopeless_w_cpu, [_sig(n) for n in nights])
    return _hopeless_w_cpu(nights, cols, near, limit)


def _hopeless_w_cpu(nights, cols, near, limit, chunk=1_000_000):
    """rubin_link_gpu._hopeless with weights, in NumPy."""
    out = np.zeros(len(cols[0]), bool)
    for s in range(0, len(out), chunk):
        cc = [c[s:s + chunk] for c in cols]
        xy = np.stack([n.xy[c] for n, c in zip(nights, cc)], axis=1)
        t = np.stack([n.t[c] for n, c in zip(nights, cc)], axis=1)
        e = np.stack([n.earth[c] for n, c in zip(nights, cc)], axis=1)
        w = 1/np.stack([_sig(n)[c] for n, c in zip(nights, cc)], axis=1)**2
        chi, sound = points_chi_w(xy, t, e, near, w)
        out[s:s + len(chi)] = sound & np.isfinite(chi) & (chi > limit*1.01 + 1e-6)
    return out


def seeds_w(nights, *, near=False, cache=None):
    """rubin_link_gpu.seeds with the weighted chi-square thinning. cache (a dict, used by link when GPU_CHI): the
    outer-night pairs and each middle night's thinned matches, kept for the next subset with the same outer nights."""
    a, *between, d = nights
    key = ("pairs", id(a), id(d))
    got = None if cache is None else cache.get(key)
    if got is None:
        got = G._pairs(a, d, near)
        if cache is not None:
            cache[key] = got
    i, j, g, dt, delta, par = got
    if not len(i):
        return
    limit = 4*(2*len(nights) + 2 - 5)
    choices = []
    for n in between:
        mkey = ("mid", id(a), id(n), id(d), limit, len(between) > 1)
        if cache is not None and mkey in cache:
            choices.append(cache[mkey])
            continue
        mt, me, _ = G._centre(n)
        f = (mt-a.t[i])/dt
        de = me-a.earth[i]
        pred = a.xy[i] + f[:, None]*delta + g[:, None]*(
            -AS*de[:, :2] + a.xy[i]*de[:, 2:] - f[:, None]*par)
        radii = 2. + (.06 if near else .02)*np.linalg.norm(delta, axis=1)
        if GPU_CHI:
            lens, flat = rubin_chi_gpu.gpu_balls(n, pred, radii)
        else:
            lens, flat = G.gpu_balls(n, pred, radii)
        if len(between) > 1 and len(flat):
            owner = np.repeat(np.arange(len(i)), lens)
            keep = ~_hopeless_w((a, n, d), [i[owner], flat, j[owner]], near, limit)
            lens, flat = np.bincount(owner[keep], minlength=len(i)), flat[keep]
        choices.append((lens, flat))
        if cache is not None:
            cache[mkey] = (lens, flat)
    pair, mids = np.arange(len(i)), []
    for lens, flat in choices:
        pair, mids = G._expand(pair, mids, lens, flat)
    cols = [i[pair], *mids, j[pair]]
    keep = ~_hopeless_w(nights, cols, near, limit)
    if GPU_CHI and keep.any():
        live = np.flatnonzero(keep)
        skip = rubin_chi_gpu.surely_unfit(nights, [c[live] for c in cols], [_sig(n) for n in nights], near,
                                          cpu=len(live) < GPU_MIN // 10)
        keep[live[skip]] = False
        rubin_chi_gpu.STATS["seeds"] += len(live)
        rubin_chi_gpu.STATS["skipped"] += int(skip.sum())
    for row in zip(*(c[keep] for c in cols)):
        yield [point(n, k) for n, k in zip(nights, row)]


def _best_late_w(f, pts, choices, near, most=4_000_000):
    """rubin_link_gpu._best_late with weighted chi-square ranking and fit_w."""
    sizes = [len(c) for c in choices]
    total = int(np.prod(sizes))
    if total <= 1:
        return f
    if total > most:
        best = f
        for match in product(*choices):
            extra = [p for p in match if p is not None]
            if extra:
                alt = fit_w(pts+extra, near=near)
                if alt and (-len(alt.ids), alt.chi) < (-len(best.ids), best.chi):
                    best = alt
        return best
    grid = np.indices(sizes).reshape(len(sizes), -1).T
    chosen = grid > 0
    count = chosen.sum(axis=1)
    k0 = len(pts)
    base_xy = np.array([p[0] for p in pts]); base_t = np.array([p[1] for p in pts]); base_e = np.array([p[2] for p in pts])
    base_w = np.array([1/SIGMA[int(p[3])]**2 for p in pts])
    width = max(sizes)
    oxy = np.zeros((len(sizes), width, 2)); ot = np.zeros((len(sizes), width)); oe = np.zeros((len(sizes), width, 3))
    ow = np.ones((len(sizes), width))
    for k, c in enumerate(choices):
        for q, pt in enumerate(c[1:], 1):
            oxy[k, q], ot[k, q], oe[k, q], ow[k, q] = pt[0], pt[1], pt[2], 1/SIGMA[int(pt[3])]**2
    for c in range(len(sizes), 0, -1):
        rows = np.flatnonzero(count == c)
        if not len(rows):
            continue
        night = np.nonzero(chosen[rows])[1].reshape(len(rows), c)
        opt = grid[rows[:, None], night]
        xy = np.concatenate([np.broadcast_to(base_xy, (len(rows), k0, 2)), oxy[night, opt]], axis=1)
        t = np.concatenate([np.broadcast_to(base_t, (len(rows), k0)), ot[night, opt]], axis=1)
        e = np.concatenate([np.broadcast_to(base_e, (len(rows), k0, 3)), oe[night, opt]], axis=1)
        w = np.concatenate([np.broadcast_to(base_w, (len(rows), k0)), ow[night, opt]], axis=1)
        chi, sound = points_chi_w(xy, t, e, near, w)
        limit = 4*(2*(k0 + c) + 2 - 5)
        rank = np.where(sound & np.isfinite(chi), chi, -np.inf)
        live = np.flatnonzero(rank <= limit*1.01 + 1e-6)
        live = live[np.lexsort((rows[live], rank[live]))]
        found = None
        for q in live:
            if found is not None and rank[q] > found[0].chi*(1 + 1e-5) + 1e-5:
                break
            match = [choices[k][grid[rows[q], k]] for k in range(len(sizes))]
            alt = fit_w(pts + [p for p in match if p is not None], near=near)
            if alt and (found is None or (alt.chi, rows[q]) < (found[0].chi, found[1])):
                found = (alt, rows[q])
        if found is not None:
            alt = found[0]
            return alt if (-len(alt.ids), alt.chi) < (-len(f.ids), f.chi) else f
    return f


def link(early, late, *, device, min_nights=4, near=False, anchored=False):
    """rubin_link_gpu.link with sigma per detection. Yield (seed, refit). anchored: only subsets holding early[0]."""
    if device != 'metal':
        raise ValueError("rubin_link_snr needs device='metal'")
    G._load()
    if min_nights not in (3, 4):
        raise ValueError("min_nights must be 3 or 4")
    nights = [*early, *late]
    if any(not len(n.t) for n in nights) or any(
            a.t.max() >= b.t.min() for a, b in zip(nights, nights[1:])):
        raise ValueError("Provide nonempty nights in time order")
    seeds_by_id = {}
    subsets = list(((early[0], *rest) for rest in combinations(early[1:], min_nights - 1)) if anchored
                   else combinations(early, min_nights))
    # With GPU_CHI, subsets are worked through grouped by their outer nights so seeds_w can reuse pairs and middle-night
    # matches (cache), and the seeds are then entered in the original subset order: the same links as without.
    pos = {id(n): k for k, n in enumerate(early)}
    order = sorted(range(len(subsets)), key=lambda k: (pos[id(subsets[k][0])], pos[id(subsets[k][-1])], k)) \
        if GPU_CHI else range(len(subsets))
    found: list = [None] * len(subsets)
    cache, group = {}, None
    for k in order:
        subset = subsets[k]
        if GPU_CHI and (id(subset[0]), id(subset[-1])) != group:
            cache.clear()
            group = (id(subset[0]), id(subset[-1]))
        found[k] = _extend_seeds(subset, early, near, cache if GPU_CHI else None)
    for got in found:
        for f, pts in got:
            seeds_by_id[f.ids] = f, pts
    used = set()
    for f, pts in sorted(seeds_by_id.values(), key=lambda p: (-len(p[1]), p[0].chi)):
        if used.intersection(f.ids):
            continue
        used.update(f.ids)
        yield f, _best_late_w(f, pts, [G._late_options(f, n) for n in late], near)


def _extend_seeds(subset, early, near, cache):
    """The fitted seeds of one night subset, each extended to the other early nights: [(fit, points)]."""
    out = []
    for pts in seeds_w(subset, near=near, cache=cache):
        f = fit_w(pts, near=near)
        if f is None:
            continue
        for n in early:
            if any(n is s for s in subset):
                continue
            options = []
            mt, me, span = G._centre(n)
            centre = f.predict(mt, me)
            for j in n.tree.query_ball_point(centre, 1.+(250 if near else 34)*span):
                if np.linalg.norm(n.xy[j]-f.predict(n.t[j], n.earth[j])) < 1.:
                    more = sorted(pts+[point(n, j)], key=lambda p: p[1])
                    alt = fit_w(more, near=near)
                    if alt:
                        options.append((alt, more))
            if options:
                f, pts = min(options, key=lambda x: x[0].chi)
        out.append((f, pts))
    return out
