"""Search real sky with v18 (v17 plus motion toward or away from us), 180-2000 AU, on the five-season tiles.

    V10_DEVICE=metal .venv/bin/python -B scripts/decam_multi_season/multiseason_search_v18.py run       # the tiles still to do
    V10_DEVICE=metal .venv/bin/python -B scripts/decam_multi_season/multiseason_search_v18.py run t-04+02
    .venv/bin/python -B scripts/decam_multi_season/multiseason_search_v18.py report

Only tiles with five seasons, because with three the new motion changes almost nothing. Maps, merging, cutouts and
the report come from multiseason_search_v17.py. Nothing this finds is confirmed without images the search has not
used. Results stay in data/decam_multi_season/multiseason_v18 on this Mac and positions are sent nowhere.
"""

from __future__ import annotations

import gc
import json
import os
import shutil
import sys
import time

import numpy as np
from pathlib import Path
sys.path.insert(0, str(next(p for p in Path(__file__).resolve().parents if p.name == "scripts")))
import codepaths; codepaths.add()  # noqa: E401,E402

os.environ["V10_DEVICE"] = "metal"

import multiseason_search_v17 as night
from decam_multi_season import tile5 as t5
from decam_multi_season.harness import mask_settings, unmasked
from decam_multi_season.metrics import BOX_AREA_DEG2, far_threshold
from common.orbits import draw_population
from decam_multi_season.v17_clean import mask_static_residuals
from decam_multi_season.v18_search import V18Config, path, search_v18
from image_cache import Cache, images

CFG = V18Config()
TILES = night.HOME / "tiles.json"
HOME = night.DATA / "decam_multi_season" / "multiseason_v18"


def track(c: dict, mjd: np.ndarray) -> np.ndarray:
    return path(c, mjd, t5.REF, t5.RA, t5.DEC)


def search(row: dict) -> dict:
    """Maps, 31 noise runs for the cutoff, then the real search. A finished tile is read back."""
    night.use(row)
    out = t5.ROOT / "result.json"
    if out.is_file():
        return json.loads(out.read_text())
    Cache().make_room(6_000_000_000)
    start = time.time()
    with images(str(night.home(row["field"]) / row["tile"] / "raw"), *{str(night.DATA / o[2]) for o in t5.T.others}):
        plans = [p for L in t5.LAYERS for p in json.loads((night._raw_for(L, t5.T.others) / "plan.json").read_text())]
        nobody = draw_population(n=0, seed=0, field_ra=t5.RA, field_dec=t5.DEC, mjd_ref=t5.REF, exp_keys=[p[0] for p in plans],
                                 mjds=np.array([p[1]["mjd_obs"] for p in plans], dtype=float), bands=[p[1]["ifilter"][0] for p in plans],
                                 mag_range=t5.MAG_RANGE, dist_range=(250.0, 2000.0), color_mode="kbo")
        paths = night._build_round(0, nobody, t5.T.others)
    clean = night._load_layers_from_paths(paths)
    masked, mask_stats = mask_static_residuals(clean, **mask_settings(CFG))
    cfg = unmasked(CFG)
    where = dict(tile_ra=t5.RA, tile_dec=t5.DEC, ref_mjd=t5.REF, box_e=(-300.0, 300.0), box_n=(-300.0, 300.0), d_min=night.D_MIN)
    noise = [[float(c["score"]) for c in search_v18(masked, cfg, anti_parallax=True, **where)]]
    for order in t5.layer_perms(masked):
        noise.append([float(c["score"]) for c in search_v18(masked, cfg, order=order, **where)])
    covered = night._covered_fraction(row, masked[0])
    area = len(noise) * covered * BOX_AREA_DEG2
    cutoff, _, above = far_threshold([s for run in noise for s in run], area, night.OP_FAR)
    cands = search_v18(masked, cfg, **where)
    del masked
    mjd = np.concatenate([L.mjd for L in clean])
    found = [night.look(c, clean, HOME / "cutouts" / f"{row['field']}_{row['tile']}_{i}.png")
             for i, c in enumerate(night.merge([c for c in cands if c["score"] > cutoff], mjd))]
    res = dict(row, cutoff=round(float(cutoff), 3), mask_stats=mask_stats, covered=round(covered, 6), control_area_deg2=round(area, 3),
               controls_above=int(above), controls=[[round(x, 3) for x in sorted(s, reverse=True)[:12]] for s in noise],
               nights={L.name: len(L.mjd) for L in clean}, best=round(max((c["score"] for c in cands), default=0.0), 3),
               top=[{k: round(float(c[k]), 5) for k in ("score", "e0", "n0", "dist_au", "ve", "vn", "w")} for c in sorted(cands, key=lambda c: -c["score"])[:10]],
               found=found, seconds=round(time.time() - start, 1))
    part = out.with_suffix(".part")
    part.write_text(json.dumps(res, indent=1) + "\n")
    part.replace(out)
    night._unlink_npz(paths)
    shutil.rmtree(t5.ROOT / "raw", ignore_errors=True)
    del clean
    gc.collect()
    return res


def main() -> None:
    action, only = sys.argv[1] if len(sys.argv) > 1 else "", sys.argv[2:]
    night.HOME, night.track, night.search = HOME, track, search  # the shared code looks these up by name
    HOME.mkdir(parents=True, exist_ok=True)
    rows = [r for r in json.loads(TILES.read_text()) if r["seasons"] == 5]
    (HOME / "tiles.json").write_text(json.dumps(rows, indent=1) + "\n")
    if action == "report":
        night.report()
    elif action == "run" and not only:
        night.run()
    elif action == "run":
        for row in (r for r in rows if r["tile"] in only):
            r = search(row)
            print(f"{r['tile']}: cutoff {r['cutoff']}, best {r['best']}, {len(r['found'])} above, {r['seconds']} s, {json.dumps(r['top'][:2])}")
    else:
        raise SystemExit(__doc__)


if __name__ == "__main__":
    main()
