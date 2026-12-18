"""Exploratory: why fakes of a finished field_validate.py run were lost. Retire the tiles it is run on.

    .venv/bin/python -B scripts/x2_shortstack/field_diagnose.py PLAN [--seed-k 1]

Rebuilds one fake set per tile (seed 26121800 + 10*tile_index + k, as the run) and checks that the fakes match
the saved truth. For each fake it measures, in its distance band's window: valid samples and nights on its true
track, and its score sum(p)/sqrt(sum(f)) on that track (the best any trial could do). Joins this with recovery
from report.json, and prints per-night seeing and map-weight depth (map units: compare fields, not absolute).
Writes data/x2_shortstack/<plan name>/diagnosis_k<k>.json. Needs the run's images; reads them through the cache.
"""
import argparse
import json
from pathlib import Path
import sys

import numpy as np
from scipy import ndimage as nd

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import field_validate as V  # noqa: E402
import field  # noqa: E402
from image_cache import images  # noqa: E402
import next_fields as nf  # noqa: E402
from search import basis  # noqa: E402


def band_of(d):
    return "200-300 AU" if d < 300 else "300-400 AU" if d < 400 else "400-500 AU" if d < 500 else "500-800 AU"


def tile_diagnosis(plan, layout, folder, out, ti, tname, k, ex):
    geom = plan["tile_geometry"]
    e = next(t for t in layout["tiles"] if t["name"] == tname)
    tile, rows = V.tile_rows(layout, e, geom, folder)
    wins = {w["band"]: w for w in V.windows(rows, plan["windows"], (tile.ra, tile.dec))}
    t = np.array([r["mjd"] for r in rows])
    u, axes = basis(tile.ra, tile.dec)
    s = 26121800 + 10*ti + k
    truth = {s: field.population(s, t, (t[0]+t[-1])/2, u, axes, tile.radius, tile.pix,
                                 dist=tuple(plan["fakes"]["distance_au"]), mags=tuple(plan["fakes"]["r_mag"]),
                                 n=plan["fakes"]["per_seed"])}
    saved = json.loads((out/tname/"truth.json").read_text())["truth"][str(s)]
    if not np.allclose([o["mag"] for o in truth[s]], [o["mag"] for o in saved]):
        raise SystemExit("rebuilt fakes differ from the run")
    xy = np.array([o["track"] for o in truth[s]])
    worlds = {s: tile.wcs().all_pix2world(xy[:, :, 0], xy[:, :, 1], 0)}
    with images(*sorted({str(f.parent) for r in rows for pr in r["files"].values() for f in pr})):
        frames = field.project(rows, tile, truth, worlds, {s: np.random.default_rng(s+1000)}, log=lambda *a, **kw: None)
    p, f = field.clip(*field.filter_frames(rows, frames[s], *V.TEMPLATES[V.template_of(plan)]), plan["maps"]["clip"])
    nights = np.array([r["night"] for r in rows])
    centre = np.array([(p.shape[2]-1)/2, (p.shape[1]-1)/2])
    fakes = []
    for o in truth[s]:
        idx = wins[band_of(o["d"])]["idx"]
        vals, wts, ok = [], [], []
        for j, (x, y) in zip(idx, np.array(o["track"])[idx]/tile.pix + centre):
            yi, xi = int(round(y)), int(round(x))
            if 0 <= yi < p.shape[1] and 0 <= xi < p.shape[2] and np.isfinite(p[j, yi, xi]):
                v = nd.map_coordinates(p[j], [[y], [x]], order=1)[0]
                vals.append(v if np.isfinite(v) else p[j, yi, xi])     # bilinear touches a masked pixel
                wts.append(f[j, yi, xi])
                ok.append(j)
        fakes.append(dict(tile=tname, seed=s, d=o["d"], mag=o["mag"], band=band_of(o["d"]), samples=len(ok),
                          of=len(idx), nights=len(set(nights[ok])), nights_of=len(set(nights[idx])),
                          true_score=float(np.sum(vals)/np.sqrt(np.sum(wts))) if ok else None))
    per_frame = [dict(tile=tname, key=r["key"], night=r["night"], fwhm=r["fwhm"], exptime=float(ex.loc[r["key"], "exposure"]),
                      m5V=float(ex.loc[r["key"], "m5V"]), depth=float(25 - 2.5*np.log10(5/np.sqrt(np.nanmax(f[j])))))
                 for j, r in enumerate(rows)]
    return fakes, per_frame


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("plan")
    ap.add_argument("--seed-k", type=int, default=1)
    a = ap.parse_args()
    plan, layout, folder, out = V.load(a.plan)
    rep = json.loads((out/"report.json").read_text())
    cut = {b: v["cutoff"] for b, v in rep["cutoffs"].items()}
    tiles = plan["tiles"]["chosen"]
    found = {(f["tile"], f["seed"], round(f["d"], 6), round(f["mag"], 6)): bool(f["found"]) for f in rep["per_fake"]}
    ex = nf.load("grizYV").set_index("key")
    fakes, frames = [], []
    for ti, tname in enumerate(tiles):
        fk, fr = tile_diagnosis(plan, layout, folder, out, ti, tname, a.seed_k, ex)
        fakes += fk
        frames += fr
    for x in fakes:
        x["found"] = found[(tiles.index(x["tile"]), x["seed"], round(x["d"], 6), round(x["mag"], 6))]
        x["cutoff"] = cut[x["band"]]
    (out/f"diagnosis_k{a.seed_k}.json").write_text(json.dumps(dict(fakes=fakes, frames=frames), indent=1))

    def frac(sel):
        return f"{sum(x['found'] for x in sel)}/{len(sel)}"
    cov = [x for x in fakes if x["samples"] >= 7 and x["nights"] >= 3]
    unc = [x for x in fakes if x not in cov]
    score = lambda x: -np.inf if x["true_score"] is None else x["true_score"]  # noqa: E731
    print(f"{plan['name']}: {len(cov)}/{len(fakes)} fakes have >=7 samples on >=3 nights on their true track")
    print(f"  recovered: covered with true score > cutoff+1 {frac([x for x in cov if score(x) > x['cutoff']+1])}; "
          f"cutoff..cutoff+1 {frac([x for x in cov if x['cutoff'] < score(x) <= x['cutoff']+1])}; "
          f"<= cutoff {frac([x for x in cov if score(x) <= x['cutoff']])}; not covered {frac(unc)}")
    for lab, sel in (("all fakes", fakes), ("covered", cov)):
        print(f"  {lab:10s}", " ".join(f"{m:.1f}:{frac([x for x in sel if m <= x['mag'] < m+.5])}"
                                          for m in np.arange(22.5, 26.0, .5)))
    for tname in tiles:
        for n in sorted({r["night"] for r in frames if r["tile"] == tname}):
            v = [r for r in frames if r["tile"] == tname and r["night"] == n]
            print(f"  {tname} {n}: {len(v):2d} exp {np.median([r['exptime'] for r in v]):.0f} s, fwhm "
                  f"{np.median([r['fwhm'] for r in v]):.1f} px, map depth {np.median([r['depth'] for r in v]):.2f}, "
                  f"record m5V {np.median([r['m5V'] for r in v]):.2f}")


if __name__ == "__main__":
    main()
