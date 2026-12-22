"""How often noise peaks of 2016 find a partner in real 2017 pixels. See docs/season-match-plan.md.

    season_match_pixels.py OUTPUT.json [--seed N] [--peaks N] [--fakes N]

The 2016 side is Gaussian, with the scores of real shuffled peaks. The 2017 side uses the nightly maps built around
earlier E1 peaks, moved away from those peaks, in order and with the nights shuffled. A second run puts Gaussian
noise on the same maps, with the same gaps and depths.
"""
import argparse
from concurrent.futures import ThreadPoolExecutor
import ctypes as ct
import json
from pathlib import Path
import time

import numpy as np
from scipy import ndimage
from scipy.stats import chi2

import season_match_sim as sim
import season_match as M
from controls import make_derangements
from linker import CAP

MAPS = Path("work/near-field/check")
TILES = {"t+02-05": "wide/maps", "t+05-01": "wide/maps", "t-03+05": "wide/maps", "t+03-04": "."}
SPREAD = 130        # pixels kept free around the reference orbit
CLEAR = 150         # pixels away from the peak that each map set was built for
LEAST_NIGHTS = 8    # with data on the reference orbit in 2017
FLUX_SPREAD = .25   # as in the single-season search
CUTS = 7., 7.5, 8., 8.24, 8.5


class Season:
    """The 2017 maps of one tile, for the nights of the plan."""

    def __init__(self, tile):
        found = {}
        for path in (MAPS/TILES[tile]).glob(f"{tile}_year_5[78]*.npz"):
            with np.load(path) as z:
                if "psi" in z.files:
                    k = int(np.argmin(abs(sim.NIGHTS_2017[:, 0]-float(z["mjd"]))))
                    if abs(sim.NIGHTS_2017[k, 0]-float(z["mjd"])) < .5:
                        found[k] = z["psi"].astype(np.float32), z["phi"].astype(np.float32)
        self.tile, self.slots = tile, sorted(found)
        self.phi = np.stack([np.where(np.isfinite(found[k][1]), found[k][1], 0) for k in self.slots])
        self.psi = np.stack([np.where(found[k][1] > 0, found[k][0], 0) for k in self.slots])
        self.side = self.phi.shape[1]
        self.mjd = sim.NIGHTS_2017[self.slots, 0]
        self.no_data = np.zeros((self.side, self.side, 2), np.float32)

    def pairs(self, rng=None):
        """(psi, phi) side by side. rng: replace the pixels by Gaussian noise of the same depth."""
        psi = self.psi
        if rng is not None:
            white = rng.standard_normal(psi.shape, np.float32)
            smooth = np.stack([ndimage.gaussian_filter(w, np.sqrt(M.PSF_VAR/2), mode="wrap") for w in white])
            psi = smooth/smooth.std()*np.sqrt(self.phi)
        return np.ascontiguousarray(np.stack((psi, self.phi), -1), np.float32)

    def place(self, rng):
        """Window pixel where the reference orbit lies on every night. The same on all nights, as on the real sky."""
        half = self.side/2
        for _ in range(10_000):
            step = rng.uniform(-(half-SPREAD), half-SPREAD, 2)
            x, y = (half+step).astype(int)
            if np.hypot(*step) > CLEAR and (self.phi[:, y, x] > 0).sum() >= LEAST_NIGHTS:
                return half+step
        raise ValueError(f"no covered place in {self.tile}")


def put_real(patch, season, maps, order, place):
    """Give the 2017 nights of a simulated patch real maps. order[i]: which map night i uses."""
    pointers = (ct.c_void_p*32)()
    for k in range(16):
        pointers[16+k] = season.no_data.ctypes.data
    for i, slot in enumerate(season.slots):
        pointers[16+slot] = maps[order[i]].ctypes.data
    patch.arrays["offset"][16:] = place
    patch.keep = pointers, maps  # alive while C reads them
    patch.real = ct.cast(pointers, ct.c_void_p), season.side, CAP


def steady(psi, phi):
    """The single-season search's checks of a peak: enough nights, not one night only, and an even brightness."""
    ok = phi > 0
    n = int(ok.sum())
    if n < 5:
        return False
    psi, phi = psi[ok].astype(float), phi[ok].astype(float)
    sn = psi/np.sqrt(phi)
    top = np.argmax(sn)
    rest = (psi.sum()-psi[top])/np.sqrt(phi.sum()-phi[top])
    flux = psi.sum()/phi.sum()
    chisq = np.sum((sn-flux*np.sqrt(phi))**2/(1+(FLUX_SPREAD*flux)**2*phi))
    return rest >= 2.5 and chisq <= chi2.isf(.001, n-1)


def pair_scores(pair):
    """Joint score, and whether it also passes the checks. 0 below the floor of the other season."""
    if pair["other"] < sim.OTHER_FLOOR:
        return 0., False
    psi, phi = pair["nights"]
    return pair["total"], bool(steady(psi[16:], phi[16:]))


def noise_peak(noise, orbit, phi, score, normals, season, maps, shuffled, rng):
    order = make_derangements(season.mjd, 1, seed=int(rng.integers(2**31)))[0] if shuffled else np.arange(len(season.slots))
    patch = sim.Patch(noise, orbit, phi, rng)
    put_real(patch, season, maps, order, season.place(rng))
    level, start, _ = sim.season_peak(patch, orbit, 0)
    patch.arrays["amplitude"][:16] = (score-level)*np.sqrt(phi[:16]/phi[:16].sum())
    patch.arrays["source"][:16] = (orbit.J @ start)[:16]
    return pair_scores(sim.follow(patch, orbit, 0, start, score, normals, 40))


def fake_peak(noise, orbit, phi, fake, normals, season, maps, rng):
    """(2016 score if listed, joint score, checks passed) of one object."""
    patch = sim.Patch(noise, orbit, phi, rng)
    put_real(patch, season, maps, np.arange(len(season.slots)), season.place(rng))
    flux = 10**(-.4*(fake["mag_r"]-25+.5*fake["rot_amp"]*np.sin(rng.uniform(0, 2*np.pi, 32))))
    patch.arrays["amplitude"][:] = np.r_[flux[:16]*np.sqrt(phi[:16]), flux[16:]]
    score, start, blind = sim.season_peak(patch, orbit, 0)
    if not blind:
        return 0., 0., False
    pair = sim.follow(patch, orbit, 0, start, score, normals, 40)
    total, checks = pair_scores(pair)
    near = np.sqrt(np.mean(np.sum(pair["path"]**2, 1))) < sim.SAME_ORBIT
    return score, total if near else 0., checks and near


def rates(scores, density, groups, rng):
    """False pairs per square degree above each cutoff, with 95% limits that resample tiles and then peaks."""
    out = {}
    for cut in CUTS:
        hit = scores >= cut
        share = np.array([[hit[groups == g].sum(), (groups == g).sum()] for g in np.unique(groups)])
        picks = share[rng.integers(len(share), size=(4000, len(share)))]
        spread = rng.gamma(picks[..., 0].sum(1)+.5)/picks[..., 1].sum(1)
        out[str(cut)] = dict(count=int(hit.sum()), rate=float(hit.mean()*density),
                             limits=(np.percentile(spread, [2.5, 97.5])*density).tolist())
    return out


def run(seed, n_peaks, n_fakes, trials=5000, workers=8):
    started = time.monotonic()
    phi = np.r_[sim.NIGHTS_2016[:, 1], sim.NIGHTS_2017[:, 1]]
    streams = np.random.SeedSequence(seed).spawn(6)
    rng = np.random.default_rng(streams[0])
    noise = sim.noise_map(rng)
    normals = rng.standard_normal((trials, 6))
    real, area = sim.e1_shuffles()
    known = sim.orbits(500, seed+1)
    injected = sim.orbits(n_fakes, seed+2)
    seasons = [Season(t) for t in TILES]
    result = dict(seed=seed, peaks=n_peaks, fakes=n_fakes, density=len(real)/area,
                  nights={s.tile: len(s.slots) for s in seasons})
    group = np.arange(n_peaks) % len(seasons)
    shuffled = np.arange(n_peaks)//len(seasons) % 2 == 1
    drawn, chosen = rng.choice(real, n_peaks), rng.integers(len(known), size=n_peaks)
    for kind, stream, fake_stream in (("pixels", *streams[1:3]), ("gaussian", *streams[3:5])):
        maps = [s.pairs(np.random.default_rng(streams[5].spawn(1)[0]) if kind == "gaussian" else None) for s in seasons]
        with ThreadPoolExecutor(workers) as pool:
            found = list(pool.map(lambda q: noise_peak(noise, known[chosen[q[0]]][1], phi, float(drawn[q[0]]), normals,
                                                       seasons[group[q[0]]], maps[group[q[0]]], bool(shuffled[q[0]]),
                                                       np.random.default_rng(q[1])), enumerate(stream.spawn(n_peaks))))
            objects = list(pool.map(lambda q: fake_peak(noise, injected[q[0]][1], phi, injected[q[0]][0], normals,
                                                        seasons[q[0] % len(seasons)], maps[q[0] % len(seasons)],
                                                        np.random.default_rng(q[1])), enumerate(fake_stream.spawn(n_fakes))))
        total, checked = np.array([f[0] for f in found]), np.array([f[0]*f[1] for f in found])
        fakes = np.array([(a, b, b*c) for a, b, c in objects])
        parts = dict(all=slice(None), in_order=~shuffled, shuffled=shuffled)
        result[kind] = dict(
            checked={k: rates(checked[p], result["density"], group[p], rng) for k, p in parts.items()},
            unchecked=rates(total, result["density"], group, rng),
            by_tile={s.tile: {str(c): int((checked[group == i] >= c).sum()) for c in CUTS} for i, s in enumerate(seasons)},
            found_alone=int((fakes[:, 0] >= 6.768).sum()),
            found={str(c): int((fakes[:, 2] >= c).sum()) for c in CUTS},
            found_unchecked={str(c): int((fakes[:, 1] >= c).sum()) for c in CUTS})
    result["seconds"] = time.monotonic()-started
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("output", type=Path)
    parser.add_argument("--seed", type=int, default=1)
    parser.add_argument("--peaks", type=int, default=4000)
    parser.add_argument("--fakes", type=int, default=400)
    args = parser.parse_args()
    result = run(args.seed, args.peaks, args.fakes)
    with args.output.open("x") as out:
        json.dump(result, out, indent=1)
    for kind in ("gaussian", "pixels"):
        print(kind, json.dumps(result[kind]["checked"]["all"]), "found", result[kind]["found"], "2016 alone", result[kind]["found_alone"])


if __name__ == "__main__":
    main()
