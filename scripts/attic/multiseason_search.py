"""Search real sky with the multi-season detector v13_d180, 180-2000 AU. Offline.

    python -B scripts/decam_multi_season/multiseason_search.py plan              # list tiles by season coverage, best first
    python -B scripts/decam_multi_season/multiseason_search.py test              # fakes on the tuning tile through every step
    python -B scripts/decam_multi_season/multiseason_search.py run [--after PID] # every listed tile; finished tiles are skipped
    python -B scripts/decam_multi_season/multiseason_search.py report

The detector and the cutoff are the ones frozen for validation: each tile gets its own cutoff at
5 false alarms per square degree, from 30 night shuffles and the anti-parallax run. Nothing this
finds is confirmed. Results stay in data/decam_multi_season/multiseason on this Mac and positions are sent nowhere.
"""

from __future__ import annotations

import argparse
import json
import os
import shutil
import sys
import time
import traceback
from collections import defaultdict
from pathlib import Path

import numpy as np
sys.path.insert(0, str(next(p for p in Path(__file__).resolve().parents if p.name == "scripts")))
import codepaths  # noqa: E402

codepaths.add()

from decam_multi_season import evaluate as ev
from decam_multi_season import tile5 as t5
from decam_multi_season.controls import run_detector
from decam_multi_season.metrics import BOX_AREA_DEG2, far_threshold
from image_cache import Cache, images

DATA = t5.REPO_ROOT / "data"
HOME = DATA / "decam_multi_season" / "multiseason"
NAME, OP_FAR = ev.NEW, 5.0
X2 = t5.TILES["x2_d180"].others
OTHERS = dict(x1=ev.X1, x2=X2, x3=ev.X3, c3=ev.C3)
MIN_COVER = 0.35  # part of the tile that every season used must cover on at least 3 nights
MERGE_ARCSEC = 3.0


def home(field: str) -> Path:
    return DATA / ("common/field_runs/e1/tiles" if field == "e1" else f"decam_single_season/overnight/{field}/field/tiles")


def plan() -> None:
    """Coverage from image headers alone. Tiles with a missing 2016 image are left out."""
    from astropy.io import fits

    g = np.linspace(-295, 295, 30)
    x, y = np.meshgrid(g, g)
    rows = []
    for field in ("e1", "x1", "x2", "x3", "c3"):
        seasons = defaultdict(list)
        source = DATA / (OTHERS[field][0][2] if field != "e1" else "decam_single_season/cross_season/raw")
        for p in source.glob("c4d_*_img.fits"):
            if p.exists() and p.with_name(p.name.replace("_img", "_dqm")).exists():
                h = fits.getheader(p, 1)
                day = p.name.split("_")[1]
                seasons[2000 + int(day[:2]) - (int(day[2:4]) < 6)].append((day, h["CENRA1"], h["CENDEC1"]))
        for tile in sorted(home(field).iterdir()):
            code = tile / "code/fields.py"
            links = list((tile / "raw").glob("*.fits"))
            if not code.is_file() or not links or not all(p.exists() for p in links):
                continue
            ns: dict = {}
            exec(code.read_text(), ns)
            good = {}
            for year, ccds in seasons.items():
                nights = defaultdict(lambda: np.zeros_like(x, bool))
                for day, ra, dec in ccds:
                    e, n = (ra - ns["RA"]) * np.cos(np.radians(ns["DEC"])) * 3600, (dec - ns["DEC"]) * 3600
                    nights[day] |= (abs(x - e) < 530) & (abs(y - n) < 262)
                good[year] = sum(nights.values()) >= 3
            both = good[2015] & good[2017]
            if both.mean() < MIN_COVER:
                continue
            five = field == "e1" and (both & good[2014] & good[2018]).mean() >= MIN_COVER
            rows.append(dict(field=field, tile=tile.name, ra=ns["RA"], dec=ns["DEC"], seasons=5 if five else 3,
                             coverage=round(float(both.mean()), 2)))
    rows.sort(key=lambda r: (-(r["coverage"] >= 0.6), -r["seasons"], -r["coverage"], r["field"], r["tile"]))
    HOME.mkdir(parents=True, exist_ok=True)
    (HOME / "tiles.json").write_text(json.dumps(rows, indent=1))
    for field in ("e1", "x1", "x2", "x3", "c3"):
        mine = [r for r in rows if r["field"] == field]
        print(f"{field}: {len(mine)} tiles, {sum(r['coverage'] >= 0.6 for r in mine)} covered 60% or more, "
              f"{sum(r['seasons'] == 5 for r in mine)} with five seasons, {sum(r['coverage'] for r in mine) / 36:.2f} deg2")


def use(row: dict, seeds: tuple[int, ...] = (), folder: str = "") -> None:
    """Point tile5 at one real tile, with its output under data/multiseason."""
    field, name = row["field"], row["tile"]
    if field == "e2":
        raise SystemExit("field E2 is sealed")
    others = OTHERS.get(field) or ((ev.E1_15_17, ev.E1_14_18) if row["seasons"] == 5 else (ev.E1_15_17,))
    t5.BENCH = HOME
    t5.TILES["search"] = t5.Tile(field, name, row["ra"], row["dec"], str((home(field) / name / "raw").relative_to(DATA)),
                                 others, seeds, folder or f"{field}_{name}", new=NAME, d_min=180.0)
    t5.use("search")


def track(c: dict, mjd: np.ndarray) -> np.ndarray:
    """Sky offsets (east, north, arcsec) of one detection on each night."""
    from decam_multi_season.v13_multiseason import _offsets_custom

    move = _offsets_custom(mjd, t5.REF, 1.0 / c["dist_au"], (c["ve"], c["vn"]), False, tile_ra=t5.RA, tile_dec=t5.DEC, ref_mjd=t5.REF)
    return move + [c["e0"], c["n0"]]


def merge(cands: list[dict], mjd: np.ndarray) -> list[dict]:
    """Keep the best of detections within 3 arcsec of each other on at least 3 nights, and list the others under it."""
    kept: list[tuple[dict, np.ndarray]] = []
    for c in sorted(cands, key=lambda c: -c["score"]):
        xy = track(c, mjd)
        twin = next((k for k, other in kept if (np.hypot(*(xy - other).T) < MERGE_ARCSEC).sum() >= 3), None)
        if twin:
            twin["copies"].append({k: round(c[k], 5) for k in ("score", "e0", "n0", "dist_au", "ve", "vn")})
        else:
            kept.append(({**c, "copies": []}, xy))
    return [k for k, _ in kept]


def look(c: dict, layers: list, png: Path | None = None) -> dict:
    """Signal on every night along the path, plus cutouts. Describes a detection, never changes the search."""
    from decam_multi_season.v13_multiseason import _en_to_xy
    from scipy.ndimage import map_coordinates

    rows = []
    for L in layers:
        px, py = _en_to_xy(L, *track(c, L.mjd).T)
        for k, t in enumerate(L.mjd):
            psi, phi = (map_coordinates(m[k], [[py[k]], [px[k]]], order=1, cval=0.0)[0] for m in (L.psi, L.phi))
            rows.append(dict(mjd=float(t), season=2014 + int(L.season_ids[k]), psi=float(psi), phi=float(phi), L=L, k=k, x=px[k], y=py[k]))
    rows.sort(key=lambda r: r["mjd"])
    seen = [r for r in rows if r["phi"] > 0]
    total = lambda rs: sum(r["psi"] for r in rs) / np.sqrt(sum(r["phi"] for r in rs)) if rs else 0.0  # noqa: E731
    best = max(seen, key=lambda r: r["psi"] / np.sqrt(r["phi"]), default=None)
    by = {s: [r for r in seen if r["season"] == s] for s in sorted({r["season"] for r in seen})}
    out = dict(c, nights_seen=len(seen), path_score=round(total(seen), 2), without_best_night=round(total([r for r in seen if r is not best]), 2),
               season_scores={s: round(total(r), 2) for s, r in by.items()}, season_nights={s: len(r) for s, r in by.items()},
               nightly=[[round(r["mjd"], 3), round(r["psi"] / np.sqrt(r["phi"]), 2) if r["phi"] > 0 else None] for r in rows],
               flux=sum(r["psi"] for r in seen) / max(sum(r["phi"] for r in seen), 1e-30))
    # real light is spread over the nights and present in every well-covered season
    out["steady"] = bool(out["without_best_night"] >= 0.8 * out["path_score"] and
                         all(out["season_scores"][s] >= 1.5 for s in by if len(by[s]) >= 3))
    if png:
        from PIL import Image, ImageDraw

        w = 150
        canvas = Image.new("RGB", (7 * w, (w + 16) * ((len(rows) + 6) // 7)), "#102139")
        draw = ImageDraw.Draw(canvas)
        dy, dx = np.mgrid[-24:25, -24:25]
        for i, r in enumerate(rows):
            at = [r["y"] - dy, r["x"] + dx]
            a, b = (map_coordinates(m[r["k"]], at, order=1, cval=0.0) for m in (r["L"].psi, r["L"].phi))
            rgb = np.repeat(np.clip(110 + 30 * a / np.sqrt(np.maximum(b, 1e-30)), 0, 255).astype("uint8")[:, :, None], 3, axis=2)
            rgb[b <= 0] = [29, 62, 97]
            left, top = i % 7 * w, i // 7 * (w + 16)
            canvas.paste(Image.fromarray(rgb).resize((w - 6, w - 6)), (left + 3, top + 2))
            draw.ellipse((left + w / 2 - 13, top + w / 2 - 14, left + w / 2 + 11, top + w / 2 + 10), outline="#ffb450")
            draw.text((left + 6, top + w), f"{r['season']}  {'masked' if r['phi'] <= 0 else format(r['psi'] / np.sqrt(r['phi']), '+.1f')}", fill="white")
        png.parent.mkdir(parents=True, exist_ok=True)
        canvas.save(png)
    return out


def cutoff(layers: list) -> tuple[float, dict]:
    """This tile's cutoff, set exactly as in the validation."""
    from decam_multi_season.v13_multiseason import SeasonLayer

    work = t5.ROOT / "covered"
    path, _ = run_detector("v10", t5.ROOT / "round_0/2016/code", t5.maps_path(0, "2016"), work)
    covered = float(json.loads(path.read_text())["boxes"][0]["covered"])
    shutil.rmtree(work)
    ctrl = [c["score"] for c in t5.run_v13(layers, anti=True, d_min=t5.T.d_min)]
    runs = [ctrl[:]]
    for perms in t5.layer_perms(layers):
        mixed = [SeasonLayer(name=L.name, mjd=L.mjd, psi=L.psi[p], phi=L.phi[p], origin_e=0.0, origin_n=0.0, pix=L.pix,
                             season_ids=L.season_ids) for L, p in zip(layers, perms)]
        s = [c["score"] for c in t5.run_v13(mixed, d_min=t5.T.d_min)]
        ctrl += s
        runs.append(s)
    area = (1 + t5.SHUFFLES) * covered * BOX_AREA_DEG2
    thr, far, n = far_threshold(ctrl, area, OP_FAR)
    return thr, dict(covered=covered, control_area_deg2=round(area, 3), controls_above=n, controls=[[round(x, 3) for x in sorted(s, reverse=True)[:12]] for s in runs],  # anti-parallax first
                     nights={L.name: len(L.mjd) for L in layers})


def drop_maps() -> None:
    for p in t5.ROOT.glob("round_*/*/seed_*/nightly*.npz"):
        p.unlink()


def search(row: dict) -> dict:
    use(row)
    out = t5.ROOT / "result.json"
    if out.is_file():
        return json.loads(out.read_text())
    Cache().make_room(6_000_000_000)  # one tile needs about 2 GB of maps
    start = time.time()
    with images(str(home(row["field"]) / row["tile"] / "raw"), *{str(DATA / o[2]) for o in t5.T.others}):
        t5.build()
    layers = t5.load_layers(0)
    thr, info = cutoff(layers)
    cands = t5.run_v13(layers, d_min=t5.T.d_min)
    mjd = np.concatenate([L.mjd for L in layers])
    found = [look(c, layers, HOME / "cutouts" / f"{row['field']}_{row['tile']}_{i}.png")
             for i, c in enumerate(merge([c for c in cands if c["score"] > thr], mjd))]
    res = dict(row, cutoff=round(thr, 3), **info, best=round(max((c["score"] for c in cands), default=0.0), 3), found=found,
               seconds=round(time.time() - start, 1))
    part = out.with_suffix(".part")
    part.write_text(json.dumps(res, indent=1))
    part.replace(out)
    drop_maps()
    shutil.rmtree(t5.ROOT / "raw", ignore_errors=True)  # links only
    return res


def running(pid: int) -> bool:
    try:
        os.kill(pid, 0)
        return True
    except ProcessLookupError:
        return False


def run(after: int | None) -> None:
    ev.check_validated()
    if after:
        print(f"{time.strftime('%H:%M:%S')} waiting for program {after} to finish", flush=True)
        while running(after):
            time.sleep(5)
    rows = json.loads((HOME / "tiles.json").read_text())
    failed = 0
    for i, row in enumerate(rows, 1):
        name = f"{row['field']} {row['tile']}"
        try:
            r = search(row)
        except Exception as ex:  # one bad tile must not end the night; a broken GPU or full disk must
            failed += 1
            print(f"FAILED {name}: {ex!r}", flush=True)
            traceback.print_exc()
            if failed >= 3:
                raise SystemExit("three tiles in a row failed, stopping") from ex
            continue
        failed = 0
        print(f"{time.strftime('%H:%M:%S')} {i}/{len(rows)} {name}: cutoff {r['cutoff']:.2f}, best {r['best']:.2f}, "
              f"{len(r['found'])} above, {r['seconds']:.0f} s", flush=True)
    report()


def report() -> None:
    rows = json.loads((HOME / "tiles.json").read_text())
    done = [json.loads(p.read_text()) for r in rows if (p := HOME / f"{r['field']}_{r['tile']}" / "result.json").is_file()]
    found = sorted(((c, r) for r in done for c in r["found"]), key=lambda x: -(x[0]["score"] - x[1]["cutoff"]))
    area = sum(r["covered"] for r in done) * BOX_AREA_DEG2
    print(f"{len(done)} of {len(rows)} tiles, {area:.2f} deg2, about {OP_FAR * area:.0f} false alarms expected, {len(found)} detections")
    for c, r in found:
        print(f"{r['field']} {r['tile']:7s} score {c['score']:.2f} (cutoff {r['cutoff']:.2f})  {c['dist_au']:.0f} AU  "
              f"seasons {c['season_scores']}  without best night {c['without_best_night']:.2f}  steady {c['steady']}  copies {len(c['copies'])}")
    (HOME / "report.json").write_text(json.dumps([dict(c, field=r["field"], tile=r["tile"], cutoff=r["cutoff"]) for c, r in found], indent=1))


def test() -> None:
    """One round of fakes in the raw images of the tuning tile, through cutoff, merge and cutouts."""
    ev.check_validated()
    e = t5.TILES["e1"]
    row = dict(field="e1", tile=e.name, ra=e.ra, dec=e.dec, seasons=5)
    seed = 20299950
    use(row, (seed,), "test")
    t5.build()
    thr, info = cutoff(t5.load_layers(0))
    layers = t5.load_layers(seed)
    cands = [c for c in t5.run_v13(layers, d_min=180.0) if c["score"] > thr]
    mjd = np.concatenate([L.mjd for L in layers])
    fakes = t5.fake_rows()
    near = lambda c, r: [f for f in fakes if np.hypot(c["e0"] - f["e0"], c["n0"] - f["n0"]) < r]  # noqa: E731
    one = merge(cands, mjd)
    seen = [look(c, layers, HOME / "test/cutouts" / f"{i}.png" if i in (0, len(one) - 1) else None) for i, c in enumerate(one)]
    real = [(c, near(c, 2.0)[0]) for c in seen if near(c, 2.0)]
    print(f"cutoff {thr:.2f} {info['controls_above']} controls above, covered {info['covered']:.2f}")
    print(f"above cutoff {len(cands)}, fakes hit {len({f['id'] for c in cands for f in near(c, 2.0)})}; "
          f"after merging {len(one)}, fakes hit {len({f['id'] for _, f in real})}, other {len(one) - len(real)}")
    print("others:", [(round(c["score"], 1), [(round(float(np.hypot(c["e0"] - f["e0"], c["n0"] - f["n0"])), 1), round(f["mag_r"], 1)) for f in near(c, 30)]) for c in seen if not near(c, 2.0)])
    print(f"steady: {sum(c['steady'] for c, _ in real)} of {len(real)} fakes")
    zero = np.array([f["mag_r"] + 2.5 * np.log10(c["flux"]) for c, f in real if c["flux"] > 0])
    print(f"r magnitude = {np.median(zero):.2f} - 2.5 log flux, scatter {zero.std():.2f}")


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("action", choices=("plan", "test", "run", "report"))
    ap.add_argument("--after", type=int, help="wait until this program has finished")
    a = ap.parse_args()
    run(a.after) if a.action == "run" else dict(plan=plan, test=test, report=report)[a.action]()
