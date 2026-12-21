"""Quick check: does adding unused 2016-window nights help the 2016 starting-point stage on the tuning tile?

    V10_DEVICE=metal python -B scripts/decam_multi_season/more16_check.py

Builds only the 2016 maps, for the clean round and two near-fake rounds (180-250 AU, the seeds of v18_bench, same orbits), once with
the 30 searched exposures (8 nights) and once with 14 more (data/decam_multi_season/bench/more16/raw). Same fake orbits in both. Reports each
fake's 2016 score on its true path, whether the 2016 shift-and-stack keeps a starting point at it, and the noise
starting points on the clean maps. It does not measure the final gain at a fixed false-alarm rate; v18_bench does that.
"""
import json, sys, time
from dataclasses import replace
from pathlib import Path

import numpy as np
sys.path.insert(0, str(next(p for p in Path(__file__).resolve().parents if p.name == "scripts")))
import codepaths  # noqa: E402

codepaths.add()
from decam_multi_season import harness as hn# noqa: E402
from decam_multi_season import prepare as bp# noqa: E402
from decam_multi_season import tile5 as t5# noqa: E402
from common.orbits import draw_population  # noqa: E402
from decam_multi_season.v13_multiseason import _en_to_xy  # noqa: E402
from decam_multi_season.v17_bench import PRESETS  # noqa: E402
from decam_multi_season.v17_clean import mask_static_residuals  # noqa: E402
from decam_multi_season.v17_search import _extract_anchor_and_map  # noqa: E402
from scipy.ndimage import map_coordinates  # noqa: E402

BASE = replace(t5.TILES["e1_kbo"], folder="tune_e1_t-04+02_more16_base", near_seeds=(20280901, 20280902, 20280903, 20280904), new="v18")
MORE = replace(BASE, raw_2016="decam_multi_season/bench/more16/raw", folder="tune_e1_t-04+02_more16")
SEEDS = (0, 20280901, 20280902)
B17 = PRESETS["v17_tier1_v2_d12"]
OUT = t5.BENCH / "tune_e1_t-04+02_more16" / "check.json"


def tangent(ra, dec):
    """Tangent-plane offsets (arcsec) about the tile centre."""
    from astropy.wcs import WCS

    w = WCS(naxis=2)
    w.wcs.ctype = ["RA---TAN", "DEC--TAN"]
    w.wcs.crval, w.wcs.crpix, w.wcs.cdelt = [t5.RA, t5.DEC], [1, 1], [1 / 3600, 1 / 3600]
    return w.all_world2pix(np.asarray(ra), np.asarray(dec), 0)


def layer2016(key, tile, seed):
    hn.use(key, tile)
    plans = [p for layer in t5.LAYERS for p in json.loads((hn.raw_for(layer) / "plan.json").read_text())]
    common = dict(field_ra=t5.RA, field_dec=t5.DEC, mjd_ref=t5.REF, exp_keys=[p[0] for p in plans],
                  mjds=np.array([p[1]["mjd_obs"] for p in plans], dtype=float), bands=[p[1]["ifilter"][0] for p in plans],
                  mag_range=t5.MAG_RANGE, color_mode="kbo", orbit_mode="gravity")
    truth = draw_population(n=t5.N_FAKES if seed else 0, seed=seed, dist_range=(180.0, 250.0) if seed else (180.0, 2000.0), **common)
    folder = t5.ROOT / f"round_{seed}" / "2016"
    out = folder / f"seed_{seed}" / ("nightly.npz" if seed == 0 else f"nightly_fakes{t5.N_FAKES}.npz")
    if not out.is_file():
        code = t5.stage(folder, "2016", truth, d_min=250.0, extent=t5.layer_extent("2016", tile.d_min))
        args = ["--seed", str(seed)] + (["--fakes-file", str(folder / "fakes_input.json")] if seed else ["--fakes", "0"])
        sec = bp._run_process(code, args, folder / "process.log", keep_dq7=False, process=hn.SCRIPTS / "common" / "v16_process.py")
        print(f"  built {key} round {seed} 2016: {sec:.1f} s", flush=True)
    L = hn.load_layers({"2016": out})
    L = mask_static_residuals(L, z_thr=B17.static_z_thr, dilate_px=B17.static_dilate_px, var_slack=B17.static_var_slack)[0][0]
    return L, truth


def seeds(L):
    s, info = _extract_anchor_and_map(L, B17.seed_thr, B17.max_seeds, False, t5.REF, t5.RA, t5.DEC, (-300.0, 300.0), (-300.0, 300.0), 180.0, 2000.0)
    return s, info


def true_path(L, fake):
    """2016 score on the fake's own positions, night by night as the maps are."""
    keys = list(fake["exposures"])
    radec = np.array([fake["exposures"][k][:2] for k in keys])
    e, n = tangent(radec[:, 0], radec[:, 1])
    mjd_of = {}
    plan = json.loads((hn.raw_for("2016") / "plan.json").read_text())
    for p in plan:
        mjd_of[p[0]] = p[1]["mjd_obs"]
    pts = {}
    for k, a, b in zip(keys, e, n):
        if k in mjd_of:
            pts.setdefault(int(mjd_of[k] - .625), []).append((a, b))
    s = f = 0.0
    for i, t in enumerate(L.mjd):
        q = pts.get(int(t - .625))
        if not q:
            continue
        a, b = np.mean(q, axis=0)
        x, y = _en_to_xy(L, a, b)
        psi, phi = (float(map_coordinates(m[i], [[y], [x]], order=1, cval=0.0)[0]) for m in (L.psi, L.phi))
        if phi > 0:
            s, f = s + psi, f + phi
    return s / np.sqrt(f) if f > 0 else None


def main():
    start = time.time()
    res = {}
    for key, tile in (("e1_gravity", BASE), ("e1_more16", MORE)):
        r = res[key] = {}
        for seed in SEEDS:
            L, truth = layer2016(key, tile, seed)
            s, info = seeds(L)
            sc = np.array([x["score"] for x in s])
            row = dict(nights=len(L.mjd), n_seeds=len(s), seed_cut=round(float(sc.min()), 3) if len(sc) else None,
                       top_seed_scores=[round(float(x), 2) for x in sorted(sc, reverse=True)[:10]])
            if seed:
                se = np.array([[x["e"], x["n"]] for x in s]) if len(s) else np.zeros((0, 2))
                fk = []
                for fake in truth["fakes"]:
                    d = np.hypot(se[:, 0] - fake["e0"], se[:, 1] - fake["n0"]) if len(se) else np.array([np.inf])
                    fk.append(dict(id=fake["id"], mag=fake["mag_r"], dist=fake["dist_au"], true2016=true_path(L, fake), seeded=bool(d.min() <= 3.0),
                                   seed_score=float(sc[d.argmin()]) if len(se) and d.min() <= 3.0 else None))
                row["fakes"] = fk
            r[str(seed)] = row
            print(key, seed, {k: v for k, v in row.items() if k != "fakes"}, flush=True)
    OUT.parent.mkdir(parents=True, exist_ok=True)
    OUT.write_text(json.dumps(res, indent=1))
    a = [f for s in SEEDS[1:] for f in res["e1_gravity"][str(s)]["fakes"]]
    b = [f for s in SEEDS[1:] for f in res["e1_more16"][str(s)]["fakes"]]
    assert [x["id"] for x in a] == [x["id"] for x in b] and all(abs(x["mag"] - y["mag"]) < 1e-9 for x, y in zip(a, b)), "fakes differ"
    t8 = np.array([np.nan if x["true2016"] is None else x["true2016"] for x in a])
    t14 = np.array([np.nan if x["true2016"] is None else x["true2016"] for x in b])
    ok = np.isfinite(t8) & np.isfinite(t14)
    print(f"\n{len(a)} near fakes. 2016 true-path score: median {np.nanmedian(t8):.2f} -> {np.nanmedian(t14):.2f}, median ratio {np.median(t14[ok] / np.maximum(t8[ok], 1e-9)):.3f}")
    for cut in (4.2, 4.5):
        print(f"  true-path score >= {cut}: {(t8 >= cut).sum()} -> {(t14 >= cut).sum()}")
    s8 = np.array([x["seeded"] for x in a]); s14 = np.array([x["seeded"] for x in b])
    print(f"  kept as a starting point: {s8.sum()} -> {s14.sum()} (gained {(~s8 & s14).sum()}, lost {(s8 & ~s14).sum()})")
    print(f"noise (clean): starting points {res['e1_gravity']['0']['n_seeds']} -> {res['e1_more16']['0']['n_seeds']}, "
          f"top {res['e1_gravity']['0']['top_seed_scores'][:3]} -> {res['e1_more16']['0']['top_seed_scores'][:3]}; {time.time() - start:.0f} s")


if __name__ == "__main__":
    main()
