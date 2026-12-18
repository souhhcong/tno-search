"""Rebuild the E1 full-tile maps with field.py and require them identical to a saved full_tile.py fixture.

    .venv/bin/python -B scripts/x2_shortstack/field_build_parity.py data/x2_shortstack/full_r5w2aa3u

Reads the retired E1 t-04+02 images through the image cache (all 240 files must be local).
Checks the fakes from field.population against the fixture's truth, then the clipped
psi and phi maps of the clean and four planted rounds, NaNs included. Saves nothing but a report.
"""
import argparse
import json
from pathlib import Path
import tempfile

import numpy as np
from astropy.time import Time

import field
from e1_trial import SEEDS, geometry
from full_tile import CENTER, RADIUS, X, Y
from e1_inputs import RAW, images
from search import OUT


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("fixture", type=Path)
    a = ap.parse_args()
    meta = json.loads((a.fixture/"fixture.json").read_text())
    plan = json.loads((RAW/"plan.json").read_text())
    files = [RAW/f"{key}_{c}_{kind}.fits" for key, _, _, want in plan
             for _, c in want for kind in ("img", "dqm")]
    if len(set(files)) != 240 or not all(f.is_file() and f.stat().st_size for f in files):
        raise SystemExit("Missing E1 inputs, refusing any transfer")
    rows = [dict(key=key, band=im["ifilter"][0], ccds=[c for _, c in want],
                 mjd=float(Time(im["dateobs_center"].rstrip("Z")).mjd))
            for key, im, _, want in plan[:19] if im["ifilter"][0] in "iz"]
    for r in rows:
        r["files"] = {c: (RAW/f"{r['key']}_{c}_img.fits", RAW/f"{r['key']}_{c}_dqm.fits") for c in r["ccds"]}
    t, mid, u, axes, _ = geometry(rows)
    tile = field.Tile(*CENTER, RADIUS, X-RADIUS, Y-RADIUS)
    truth = {s: field.population(s, t, mid, u, axes, RADIUS) for s in SEEDS}
    for s, objects in truth.items():
        saved = meta["truth"][str(s)]
        for o, q in zip(objects, saved, strict=True):
            if not (np.array_equal(o["track"], q["track"]) and o["mag"] == q["mag"] and o["d"] == q["d"]):
                raise SystemExit(f"seed {s}: population differs from the fixture")
    print("populations identical", flush=True)
    rngs = {s: np.random.default_rng(s+1000) for s in SEEDS}
    tan = tile.wcs()
    worlds = {}
    for s, objects in truth.items():
        xy = np.array([o["track"] for o in objects])
        worlds[s] = tan.all_pix2world(xy[:, :, 0], xy[:, :, 1], 0)
    with images(RAW):
        frames = field.project(rows, tile, truth, worlds, rngs)
    for r, q in zip(rows, meta["rows"], strict=True):
        if r["stars"] != q["stars"] or r["fwhm"] != q["fwhm"]:
            raise SystemExit(f"{r['key']}: star counts or FWHM differ")
    for s, frame in frames.items():
        p, f = field.clip(*field.filter_frames(rows, frame), 5)
        for name, arr in (("p", p), ("f", f)):
            ref = np.load(a.fixture/f"{s}_{name}.npy")
            if ref.shape != arr.shape or not np.array_equal(ref, arr, equal_nan=True):
                raise SystemExit(f"seed {s} {name}: differs from {a.fixture.name}")
        print(s, "maps identical", flush=True)
    run = Path(tempfile.mkdtemp(dir=OUT, prefix="fieldbuild_"))
    (run/"parity.json").write_text(json.dumps(dict(fixture=a.fixture.name, seeds=[0, *SEEDS], identical=True)))
    print("All E1 maps identical.", run)


if __name__ == "__main__":
    main()
