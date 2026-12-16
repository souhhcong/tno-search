"""Tune v18 on the tuning tile, E1 t-04+02, with fakes that move as real objects do.

    V10_DEVICE=metal python -B scripts/decam_multi_season/v18_bench.py run      # about 25 min with 3 variants; maps are built, searched and deleted
    python -B scripts/decam_multi_season/v18_bench.py report

v10_baseline, v17 and every v18 setting in VARIANTS search the same maps, fakes and night shuffles. The four
main rounds repeat the seeds of tile5's e1_kbo, so the orbits and magnitudes are the same and only the motion
differs. Four more rounds hold fakes at 180-250 AU.
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from dataclasses import asdict, replace
from pathlib import Path

import numpy as np
sys.path.insert(0, str(next(p for p in Path(__file__).resolve().parents if p.name == "scripts")))
import codepaths  # noqa: E402

codepaths.add()

from decam_multi_season import harness as hn
from decam_multi_season import tile5 as t5
from decam_multi_season.controls import make_derangements, run_detector_shuffles_batch
from common.orbits import draw_population
from decam_multi_season.v13_multiseason import SeasonLayer
from decam_multi_season.v17_bench import PRESETS
from decam_multi_season.v17_clean import mask_static_residuals
from decam_multi_season.v17_search import V17Config, search_v17
from decam_multi_season.v18_search import V18Config, search_v18

TILE = replace(t5.TILES["e1_kbo"], folder="tune_e1_t-04+02_gravity", near_seeds=(20280901, 20280902, 20280903, 20280904), new="v18")
BASE17 = PRESETS["v17_tier1_v2_d12"]
PLAIN = V17Config(**(asdict(BASE17) | {"static_mask": False}))  # the maps are masked once, for both searches
VARIANTS = {
    "v18": V18Config(v17=PLAIN),
    "v18_7speeds": V18Config(v17=PLAIN, speeds=(0.0, -0.25, 0.25, -0.5, 0.5, -0.75, 0.75)),
    "v18_no_speed": V18Config(v17=PLAIN, speeds=(0.0,), reach=0),  # exact path, distance fixed
}
V17 = "v17_tier1_v2"


def masked(layers: list) -> list:
    return mask_static_residuals(layers, z_thr=BASE17.static_z_thr, dilate_px=BASE17.static_dilate_px, var_slack=BASE17.static_var_slack)[0]


def search_all(part: str, layers: list, anti: bool = False) -> None:
    kw = dict(anti_parallax=anti, tile_ra=t5.RA, tile_dec=t5.DEC, ref_mjd=t5.REF, box_e=(-300.0, 300.0), box_n=(-300.0, 300.0), d_min=180.0)
    for name, cfg in ((V17, None), *VARIANTS.items()):
        if have(name, part):
            continue
        start = time.perf_counter()
        found = search_v17(layers, cfg=PLAIN, device="gpu", **kw) if cfg is None else search_v18(layers, cfg, **kw)
        t5.save(name, part, found, time.perf_counter() - start)


def have(name: str, part: str) -> bool:
    """Saved results are used again. After changing a version, give it a new name or move its folder in runs/ away."""
    return (t5.ROOT / "runs" / name / f"{part}.json").is_file()


def done(part: str) -> bool:
    return all(have(n, part) for n in (hn.BASE, V17, *VARIANTS))


def run() -> None:
    plans = [p for layer in t5.LAYERS for p in json.loads((hn.raw_for(layer) / "plan.json").read_text())]
    common = dict(field_ra=t5.RA, field_dec=t5.DEC, mjd_ref=t5.REF, exp_keys=[p[0] for p in plans],
                  mjds=np.array([p[1]["mjd_obs"] for p in plans], dtype=float), bands=[p[1]["ifilter"][0] for p in plans],
                  mag_range=t5.MAG_RANGE, color_mode="kbo", orbit_mode="gravity")
    last = f"shuffle_{t5.SHUFFLES - 1}"
    if not done(last):
        paths, _ = hn.build_round(TILE, 0, draw_population(n=0, seed=0, dist_range=(180.0, 2000.0), **common))
        if not have(hn.BASE, last):
            hn.run_baseline(TILE, "clean", paths["2016"])
            hn.run_baseline(TILE, "anti", paths["2016"], anti=True)
            with np.load(paths["2016"]) as z:
                perms = make_derangements(z["mjd"].copy(), t5.SHUFFLES, seed=t5.SHUFFLE_SEED)
            batch = run_detector_shuffles_batch("v10", t5.ROOT / "round_0" / "2016" / "code", paths["2016"],
                                                t5.ROOT / "runs" / hn.BASE / "work" / "shuffles_batch", perms)
            for i, (found, sec) in enumerate(batch):
                hn.save_baseline(TILE, f"shuffle_{i}", found, paths["2016"], sec)
        clean = hn.load_layers(paths)
        order = t5.layer_perms(clean)
        clean = masked(clean)
        search_all("clean", clean)
        search_all("anti", clean, anti=True)
        for i, perms in enumerate(order):
            search_all(f"shuffle_{i}", [
                SeasonLayer(name=L.name, mjd=L.mjd, psi=L.psi[p], phi=L.phi[p], origin_e=L.origin_e, origin_n=L.origin_n,
                            pix=L.pix, season_ids=L.season_ids) for L, p in zip(clean, perms, strict=True)])
        del clean
        hn.drop_maps(paths)
    for seed in (*TILE.seeds, *TILE.near_seeds):
        if done(f"fakes_{seed}"):
            continue
        dist = (180.0, 250.0) if seed in TILE.near_seeds else (180.0, 2000.0)
        paths, _ = hn.build_round(TILE, seed, draw_population(n=t5.N_FAKES, seed=seed, dist_range=dist, **common))
        if not have(hn.BASE, f"fakes_{seed}"):
            hn.run_baseline(TILE, f"fakes_{seed}", paths["2016"])
        search_all(f"fakes_{seed}", masked(hn.load_layers(paths)))
        hn.drop_maps(paths)


def report() -> dict:
    """Every version against v17 at matched false-alarm rates. far_5 rests on about four noise peaks, so read all three."""
    out = {}
    data = {}
    for name in (hn.BASE, V17, *VARIANTS):
        rows, rep = t5.score(name, light_time=True)
        data[name] = rows, json.loads((t5.ROOT / "runs" / name / "fakes_near.json").read_text()), rep
    print(f"{'version':14s} {'alarms/deg2':>11s} {'cutoff':>7s} {'clean':>5s} | 180-2000 AU: found  m50  vs v17 | 180-250 AU: found  m50  vs v17")
    for op, far in t5.OPS[1:]:
        hits = {n: [np.array([f["best_score"] is not None and f["best_score"] > rep["operating_points"][op]["threshold"] for f in fs])
                    for fs in (rows, near)] for n, (rows, near, rep) in data.items()}
        for name, (rows, near, rep) in data.items():
            r = out.setdefault(name, dict(seconds=rep["seconds_per_tile"]))[op] = dict(
                cutoff=rep["operating_points"][op]["threshold"], clean_above=rep["operating_points"][op]["clean_above"])
            cells = []
            for i, label in enumerate(("main_180_2000", "near_180_250")):
                mag = np.array([f["mag_r"] for f in (rows, near)[i]], dtype=float)
                v = hn.paired(hits[V17][i], hits[name][i], mag)
                r[label] = dict(found=int(hits[name][i].sum()), vs_v17=v, vs_v10=hn.paired(hits[hn.BASE][i], hits[name][i], mag))
                cells.append(f"{v['new']:4d}/600  {v['m50_new']}  +{v['gained']} -{v['lost']} p={v['p']:.1e}")
            print(f"{name:14s} {far:11.0f} {r['cutoff']:7.3f} {r['clean_above']:5d} | " + " | ".join(cells))
    (t5.ROOT / "report_v18.json").write_text(json.dumps(out, indent=1))
    return out


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("what", choices=("run", "report"))
    args = ap.parse_args()
    hn.use("e1_gravity", TILE)
    if args.what == "run":
        run()
    report()
