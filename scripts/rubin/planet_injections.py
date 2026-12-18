"""Replay survey_2's development draws, applying each spectrum before detection.

The original RNG consumed three normal draws only on TNO detections. Replay those
draws even when a planet would be missed, and use a separate stream on newly
visible visits. Check the replay against cached TNO rows before writing anything.
"""
import json
import math

import numpy as np

from scripts.rubin import survey_link as S
from scripts.rubin import survey_merge as M
from scripts.rubin.survey_link import (COLOUR, COLOUR_SPREAD, DISTANCES, KEEP, MAG_RANGE,
                                       SEED, SNR_MIN, cell_centre, cell_of, separation)


def opportunities(split, count):
    """Mirror the frozen make_fakes up to the visit cut, preserving its RNG order."""
    from scripts.common.orbits import MU, PULLS, integrate_gravity

    t = M._sky(split)
    visits = {int(k): v for k, v in json.loads((S.OUT / "visit_stats.json").read_text()).items()}
    vk = np.array(sorted(visits))
    vmjd = np.array([visits[k]["mjd"] for k in vk])
    vday = np.floor(vmjd - 0.5).astype(np.int64)
    vcells = [set(visits[k]["cells"]) for k in vk]
    vra, vdec = np.empty(len(vk)), np.empty(len(vk))
    for i, k in enumerate(vk):
        r, d = cell_centre(np.array(visits[k]["cells"]))
        a, b = np.radians(r), np.radians(d)
        m = np.array([np.cos(b) * np.cos(a), np.cos(b) * np.sin(a), np.sin(b)]).mean(axis=1)
        vra[i], vdec[i] = np.degrees(np.arctan2(m[1], m[0])) % 360, np.degrees(np.arcsin(m[2] / np.linalg.norm(m)))
    cells = np.unique(t["cell"].to_numpy())
    own = set(cells.tolist())  # the split's cells: injected detections elsewhere are dropped, like real ones
    cra, cdec = cell_centre(cells)
    weight = np.cos(np.radians(cdec))
    weight /= weight.sum()
    gm = MU * sum(PULLS.values())
    for di, dist in enumerate(DISTANCES):
        rng = np.random.default_rng(np.random.SeedSequence([SEED, split, int(dist)]))
        for j in range(count):
            obj = di * 100000 + j
            c = rng.choice(len(cells), p=weight)
            ra0 = cra[c] - 0.5 + rng.random()
            dec0 = math.degrees(math.asin(math.sin(math.radians(cdec[c] - 0.5)) + rng.random() *
                                          (math.sin(math.radians(cdec[c] + 0.5)) - math.sin(math.radians(cdec[c] - 0.5)))))
            seen = [i for i in range(len(vk)) if cells[c] in vcells[i]]
            ref = vk[seen[rng.integers(len(seen))]]
            u0 = np.array([math.cos(math.radians(dec0)) * math.cos(math.radians(ra0)),
                           math.cos(math.radians(dec0)) * math.sin(math.radians(ra0)), math.sin(math.radians(dec0))])
            r0 = np.array(visits[ref]["xyz"]) + dist * u0
            vesc = math.sqrt(2 * gm / np.linalg.norm(r0))
            vdir = rng.normal(size=3)
            v0 = vdir / np.linalg.norm(vdir) * vesc * rng.uniform(0, 0.95) ** (1 / 3)  # uniform in the bound velocity ball
            mag_r = rng.uniform(*MAG_RANGE)
            colour = {b: COLOUR[b] + rng.normal(0, COLOUR_SPREAD) for b in COLOUR}
            # Visits within 160 days whose footprint centre is within 5 deg (a visit spans about 3.5 deg).
            near = np.flatnonzero((np.abs(vmjd - visits[ref]["mjd"]) <= 160) & (separation(vra, vdec, ra0, dec0) < 5))
            if not len(near):
                continue
            ra, dec = integrate_gravity(r0, v0, visits[ref]["tdb"], np.array([visits[vk[i]]["tdb"] for i in near]),
                                        np.array([visits[vk[i]]["xyz"] for i in near]))
            cell = cell_of(ra, dec)
            samples = []
            for i, r, d, cc in zip(near, ra, dec, cell):
                vis = visits[vk[i]]
                if cc not in vcells[i] or rng.random() >= KEEP or vis["band"] not in COLOUR or cc not in own:
                    continue
                flux = 10 ** (-0.4 * (mag_r + colour[vis["band"]] - 31.4))
                snr = flux / vis["flux_err"]
                noise = rng.normal(size=3) if snr >= SNR_MIN else None
                samples.append((vis, r, d, int(vday[i]), noise))
            yield obj, mag_r, colour, samples


def detection(vis, mag, offset):
    flux = 10 ** (-0.4 * (mag + offset - 31.4))
    snr = flux / vis["flux_err"]
    return (flux, snr) if snr >= SNR_MIN else None


def generate():
    base = json.loads((M.OUTDIR / "fakes600.json").read_text())
    truth = {o["obj"]: o for o in base["truth"]}
    streams = {name: np.random.default_rng([SEED, M.FAKE_SEED_SPLIT, 78, i])
               for i, name in enumerate(sorted(M.PLANET_COLOURS))}
    extra = np.random.default_rng([SEED, M.FAKE_SEED_SPLIT, 79])
    sets = {name: {k: [] for k in base["rows"]} for name in streams}
    colours = {name: {} for name in streams}
    # Match the harder TNO experiment's additional noise for shared visits.
    hard = np.random.default_rng([SEED, M.FAKE_SEED_SPLIT, 77])
    hard_draws = hard.normal(size=(2, len(base["rows"]["fake"]))).T
    paired = {name: [] for name in streams}
    restored = dict.fromkeys(streams, 0)
    replay = []
    seen = set()
    for obj, mag, tno, samples in opportunities(M.FAKE_SEED_SPLIT, 600):
        if truth[obj]["mag_r"] != mag:
            raise ValueError(f"orbit replay diverged at {obj}")
        seen.add(obj)
        for name, rng in streams.items():
            colours[name][obj] = {b: c + rng.normal(0, 0.05) for b, c in M.PLANET_COLOURS[name].items()}
        for j, (vis, ra, dec, day, noise) in enumerate(samples):
            band = vis["band"]
            new = noise is None
            if new:
                noise = extra.normal(size=3)
                perturb = extra.normal(size=2)
            else:
                perturb = hard_draws[len(replay)]
                _, snr = detection(vis, mag, tno[band])
                sig = vis["sigma_snr"] / snr / 3600
                replay.append((obj, vis["mjd"], ra + noise[0] * sig / math.cos(math.radians(dec)),
                               dec + noise[1] * sig, snr))
            for name, rows in sets.items():
                hit = detection(vis, mag, colours[name][obj][band])
                if hit is None:
                    continue
                restored[name] += int(new)
                paired[name].append(perturb)
                flux, snr = hit
                sig = vis["sigma_snr"] / snr / 3600
                row = dict(diaSourceId=-(obj * 10000 + j + 1), fake=obj, band=band,
                           midpointMjdTai=vis["mjd"], day=day, reliability=np.nan,
                           ra=ra + noise[0] * sig / math.cos(math.radians(dec)), dec=dec + noise[1] * sig,
                           psfFlux=flux + noise[2] * vis["flux_err"], psfFluxErr=vis["flux_err"], snr=snr)
                for key in rows:
                    rows[key].append(row[key])
    ref = np.column_stack([base["rows"][k] for k in ("fake", "midpointMjdTai", "ra", "dec", "snr")])
    if seen != truth.keys() or not np.array_equal(replay, ref):
        raise ValueError("TNO replay differs from development inputs")
    print(f"Matched {len(seen)} objects and {len(ref)} TNO detections", flush=True)
    for name, rows in sets.items():
        src = M.OUTDIR / f"fakes600_v2_{name}.json"
        dst = M.OUTDIR / f"fakes600_hard_v2_{name}.json"
        days = {i: set() for i in truth}
        for i, day in zip(rows["fake"], rows["day"]):
            days[i].add(day)
        tr = [dict(o, colours=colours[name][i], nights=sorted(days[i]),
                   best_window_tno=o["best_window"], best_window=S.best_window(sorted(days[i])))
              for i, o in truth.items()]
        src.write_text(json.dumps(dict(rows=rows, truth=tr, restored=restored[name])))
        print(f"{name}: {restored[name]} above threshold on previously missed visits", flush=True)
        M.harden(src, dst, draws=np.asarray(paired[name]).T)


if __name__ == "__main__":
    generate()
