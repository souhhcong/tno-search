"""Search real sky with the validated v17_tier1_v2 detector, 180-2000 AU. Offline.

    V10_DEVICE=metal python -B scripts/decam_multi_season/run/search_tile.py plan
    V10_DEVICE=metal python -B scripts/decam_multi_season/run/search_tile.py test
    V10_DEVICE=metal python -B scripts/decam_multi_season/run/search_tile.py run
    V10_DEVICE=metal python -B scripts/decam_multi_season/run/search_tile.py v17_fast [e1_t-04+02 ...]
    python -B scripts/decam_multi_season/run/search_tile.py report

Nothing this finds is confirmed without fresh-image follow-up. Results stay in
data/decam_multi_season/multiseason_v17 on this Mac and positions are sent nowhere.
"""

from __future__ import annotations

import argparse
from collections import Counter, defaultdict
from dataclasses import asdict
import gc
import json
import math
import os
from pathlib import Path
import shutil
import sys
import time
import traceback

import numpy as np
sys.path.insert(0, str(next(p for p in Path(__file__).resolve().parents if p.name == "scripts")))
import codepaths  # noqa: E402

os.environ["V10_DEVICE"] = "metal"

codepaths.add()

import prepare as bp  # noqa: E402
import fake_tiles as t5  # noqa: E402
from field_registry import check_disk_reserve  # noqa: E402
from metrics import BOX_AREA_DEG2, far_threshold  # noqa: E402
from common.orbits import draw_population  # noqa: E402
from prepare import _run_process  # noqa: E402
from season_layers import SeasonLayer  # noqa: E402
from presets import PRESETS  # noqa: E402
from star_mask import mask_static_residuals  # noqa: E402
from linker import ControlBatch, DEFAULT_D_MAX, V17Config, search_v17  # noqa: E402
import map_files  # noqa: E402
from tile_builder import Builder  # noqa: E402
from image_cache import Cache, images  # noqa: E402

DATA = t5.REPO_ROOT / "data"
HOME = DATA / "decam_multi_season" / "multiseason_v17"
CFG = PRESETS["v17_tier1_v2_d12"]
OP_FAR = 5.0
D_MIN = 180.0
MERGE_ARCSEC = 3.0
MIN_COVER = 0.35


def _wide_layer(field: str, plan: str) -> tuple[tuple[str, str, str], ...]:
    return (("15_17", f"decam_single_season/overnight/seasons/{plan}", f"decam_single_season/overnight/seasons/{field}/raw"),)


X2_ADJ = t5.TILES["x2_d180"].others
E1_15_17 = ("15_17", "decam_single_season/cross_season/t-04+02_0_adjacent.json", "decam_single_season/cross_season/raw")
E1_14_18 = ("14_18", "decam_single_season/cross_season/t-04+02_0_reserve.json", "decam_single_season/cross_season/raw")
# c2: a fresh field, 2015/2017 CCDs for the whole field from fresh_field.py
C2 = (("15_17", "decam_single_season/overnight/seasons/wide_c2_field/adjacent.json", "decam_single_season/overnight/seasons/c2/raw"),)
C1 = (("15_17", "decam_single_season/overnight/seasons/wide_c1_field/adjacent.json", "decam_single_season/overnight/seasons/c1/raw"),)
X1 = _wide_layer("x1", "wide_x1_t+02+01_0/t+02+01_0_adjacent.json")
X3 = _wide_layer("x3", "wide_x3_t+05-01_0/t+05-01_0_adjacent.json")
C3 = _wide_layer("c3", "wide_c3_t+03-04_1/t+03-04_1_adjacent.json")
OTHERS = dict(x1=X1, x2=X2_ADJ, x3=X3, c3=C3, c2=C2, c1=C1)
FIELDS = ("e1", "x1", "x2", "x3", "c3")  # the first night search; c2 is added with plan --fields c2


def home(field: str) -> Path:
    if field == "e2":
        raise SystemExit("field E2 is sealed")
    return DATA / ("common/field_runs/e1/tiles" if field == "e1" else f"decam_single_season/overnight/{field}/field/tiles")


def _extents_for(others: tuple) -> dict[str, tuple[int, int]]:
    ext = {"2016": (700, 560)}
    for o in others:
        ext[o[0]] = t5.layer_extent(o[0], D_MIN)
    return ext


def _raw_for(layer: str, others: tuple) -> Path:
    exts = _extents_for(others)
    return t5.raw_dir(layer, None if layer == "2016" else exts[layer])


def _max_exps_per_band(plan_path: Path) -> int:
    plan = json.loads(plan_path.read_text())
    if not plan:
        return 0
    return max(Counter(p[1]["ifilter"][0] for p in plan).values())


def plan(fields: tuple[str, ...] = FIELDS) -> None:
    """Coverage from image headers alone. Tiles with missing local 2016 images are left out.

    Only the named fields are planned; the rows of other fields already in tiles.json are kept."""
    from astropy.io import fits

    g = np.linspace(-295, 295, 30)
    x, y = np.meshgrid(g, g)
    rows = []
    for field in fields:
        if field == "e2":
            raise SystemExit("field E2 is sealed")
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
            rows.append(
                dict(
                    field=field,
                    tile=tile.name,
                    ra=ns["RA"],
                    dec=ns["DEC"],
                    seasons=5 if five else 3,
                    coverage=round(float(both.mean()), 2),
                )
            )
    old = HOME / "tiles.json"
    if old.is_file():
        rows += [r for r in json.loads(old.read_text()) if r["field"] not in fields]
    rows.sort(key=lambda r: (-(r["coverage"] >= 0.6), -r["seasons"], -r["coverage"], r["field"], r["tile"]))
    HOME.mkdir(parents=True, exist_ok=True)
    (HOME / "tiles.json").write_text(json.dumps(rows, indent=1) + "\n")
    for field in fields:
        mine = [r for r in rows if r["field"] == field]
        print(
            f"{field}: {len(mine)} tiles, {sum(r['coverage'] >= 0.6 for r in mine)} covered 60% or more, "
            f"{sum(r['seasons'] == 5 for r in mine)} with five seasons, {sum(r['coverage'] for r in mine) / 36:.2f} deg2"
        )


def use(row: dict, seeds: tuple[int, ...] = (), folder: str = "", source=None) -> None:
    """Point fake_tiles at one real tile, with its output under data/multiseason_v17. source: see search()."""
    field, name = row["field"], row["tile"]
    if field == "e2":
        raise SystemExit("field E2 is sealed")
    if source is not None:
        tiles, others = source.home, source.others
    elif field == "e1":
        tiles, others = home(field), (E1_15_17, E1_14_18) if row["seasons"] == 5 else (E1_15_17,)
    elif field in OTHERS:
        tiles, others = home(field), OTHERS[field]
    else:
        raise ValueError(f"{field} is not a DES field; pass its source")
    t5.BENCH = HOME
    t5.TILES["search"] = t5.Tile(
        field,
        name,
        row["ra"],
        row["dec"],
        str((tiles / name / "raw").relative_to(DATA)),
        others,
        seeds,
        folder or f"{field}_{name}",
        new="v17_tier1_v2",
        d_min=D_MIN,
        color_mode="kbo",
        source=source or t5.DES,
    )
    t5.use("search")


def _build_round(seed: int, truth: dict, others: tuple, builder=None) -> dict[str, Path]:
    """Maps of every layer. builder (tile_builder.Builder) keeps one build process for all layers and tiles."""
    check_disk_reserve(20_000_000_000)
    exts = _extents_for(others)
    out_paths: dict[str, Path] = {}
    for layer in t5.LAYERS:
        folder = t5.ROOT / f"round_{seed}" / layer
        n_fakes = len(truth.get("fakes", []))
        out = folder / f"seed_{seed}" / ("nightly.npz" if seed == 0 else f"nightly_fakes{n_fakes}.npz")
        if not out.is_file():
            stage_dmin = 250.0 if layer == "2016" else D_MIN
            code = t5.stage(folder, layer, truth, d_min=stage_dmin, extent=exts[layer])
            max_band = _max_exps_per_band(_raw_for(layer, others) / "plan.json")
            args = ["--seed", str(seed)]
            args += ["--fakes-file", str(folder / "fakes_input.json")] if seed else ["--fakes", "0"]
            if builder is not None:
                builder.build("v16" if max_band <= 32 else "v10", code, args, folder / "process.log")
            else:
                orig_proc = bp.V10_PROCESS
                try:
                    bp.V10_PROCESS = (
                        bp.REPO_ROOT / "scripts" / "common" / "v16_process.py"
                        if max_band <= 32
                        else bp.REPO_ROOT / "scripts" / "common" / "v10_process.py"
                    )
                    _run_process(code, args, folder / "process.log", keep_dq7=False)
                finally:
                    bp.V10_PROCESS = orig_proc
            if not out.is_file():
                raise RuntimeError(f"no maps written for {seed}/{layer}")
        out_paths[layer] = out
    return out_paths


def _covered_fraction(row: dict, L16: SeasonLayer) -> float:
    """Share of the current tile seen on enough anchor nights."""
    done_p = (DATA / t5.T.raw_2016).with_name("done.json")
    if done_p.is_file():
        d = json.loads(done_p.read_text())
        if "covered" in d:
            return float(d["covered"])
    h, w = L16.psi.shape[1], L16.psi.shape[2]
    cx, cy = 0.5 * w - 0.5, 0.5 * h - 0.5
    e = (np.arange(w, dtype=np.float64) - cx) * L16.pix
    n = (np.arange(h, dtype=np.float64) - cy) * L16.pix
    rows, columns = (slice(i[0], i[-1] + 1) for i in (np.flatnonzero(np.abs(n) <= 300.0), np.flatnonzero(np.abs(e) <= 300.0)))
    box = L16.phi[:, rows, columns]
    valid_n = np.sum((box > 0.0) & np.isfinite(box), axis=0)
    return float(np.mean(valid_n >= t5.T.source.nights_needed(len(L16.mjd))))


def track(c: dict, mjd: np.ndarray) -> np.ndarray:
    """Sky offsets (east, north, arcsec) of one detection on each night."""
    from season_layers import _offsets_custom

    move = _offsets_custom(
        mjd, t5.REF, 1.0 / c["dist_au"], (c["ve"], c["vn"]), False,
        tile_ra=t5.RA, tile_dec=t5.DEC, ref_mjd=t5.REF,
    )
    return move + [c["e0"], c["n0"]]


def merge(cands: list[dict], mjd: np.ndarray) -> list[dict]:
    """Keep the best of detections within 3 arcsec of each other on at least 3 nights."""
    kept: list[tuple[dict, np.ndarray]] = []
    for c in sorted(cands, key=lambda c: -c["score"]):
        xy = track(c, mjd)
        twin = next((k for k, other in kept if (np.hypot(*(xy - other).T) < MERGE_ARCSEC).sum() >= 3), None)
        if twin:
            twin["copies"].append({k: round(c[k], 5) for k in ("score", "e0", "n0", "dist_au", "ve", "vn")})
        else:
            kept.append(({**c, "copies": []}, xy))
    return [k for k, _ in kept]


def stamp_physics(
    stamps_psi: list[np.ndarray],
    stamps_phi: list[np.ndarray],
    night_snrs: list[float | None],
) -> dict[str, float]:
    """Compute edge/mask proximity, dipole/negative-lobe, and PSF-fit metrics on 49x49 per-night stamps."""
    dy, dx = np.mgrid[-24:25, -24:25]
    r = np.hypot(dy, dx)
    inner = r <= 15.0
    bg_mask_all = (r >= 8.0) & (r <= 14.0)

    seen_mask_fracs: list[float] = []
    pos_weights: list[float] = []
    pos_fracs: list[float] = []
    strong_fracs: list[float] = []

    night_bg: list[tuple[int, float]] = []
    sum_psi = np.zeros_like(r, dtype=np.float64)
    sum_phi = np.zeros_like(r, dtype=np.float64)

    for idx, (a, b, snr) in enumerate(zip(stamps_psi, stamps_phi, night_snrs)):
        sum_psi += np.where(b > 0, a, 0.0)
        sum_phi += np.where(b > 0, b, 0.0)
        if snr is None:
            continue
        mf = float(np.mean(b[inner] <= 0))
        seen_mask_fracs.append(mf)
        if snr > 0.0:
            pos_weights.append(snr * snr)
            pos_fracs.append(mf)
        if snr >= 2.0:
            strong_fracs.append(mf)
        bg_ok = bg_mask_all & (b > 0)
        if np.any(bg_ok):
            bg_i = float(np.median(np.abs(a[bg_ok] / np.sqrt(b[bg_ok]))))
        else:
            bg_i = 0.0
        night_bg.append((idx, bg_i))

    if pos_weights:
        edge_mask_frac = float(np.average(pos_fracs, weights=pos_weights))
    elif seen_mask_fracs:
        edge_mask_frac = float(np.mean(seen_mask_fracs))
    else:
        edge_mask_frac = 0.0
    edge_mask_max = float(max(strong_fracs)) if strong_fracs else 0.0

    # Drop a single outlier bright-star-crossing night (e.g., 2012_VV113) only if the remaining
    # clean nights still show a >= 5-sigma central peak, so 1-night halo artifacts stay rejected.
    if len(night_bg) >= 4:
        worst_idx, worst_bg = max(night_bg, key=lambda pair: pair[1])
        other_bgs = [bg_i for i, bg_i in night_bg if i != worst_idx]
        other_med = float(np.median(other_bgs))
        if worst_bg > 3.0 and worst_bg > 3.0 * other_med:
            wa, wb = stamps_psi[worst_idx], stamps_phi[worst_idx]
            drop_psi = sum_psi - np.where(wb > 0, wa, 0.0)
            drop_phi = sum_phi - np.where(wb > 0, wb, 0.0)
            drop_valid = drop_phi > 0
            drop_peak_mask = (r <= 2.0) & drop_valid
            if np.any(drop_peak_mask):
                drop_z = np.where(drop_valid, drop_psi / np.sqrt(np.maximum(drop_phi, 1e-30)), 0.0)
                if float(np.max(drop_z[drop_peak_mask])) >= 5.0:
                    sum_psi, sum_phi = drop_psi, drop_phi

    valid = sum_phi > 0
    z = np.where(valid, sum_psi / np.sqrt(np.maximum(sum_phi, 1e-30)), 0.0)

    peak_mask = (r <= 2.0) & valid
    z_peak = float(np.max(z[peak_mask])) if np.any(peak_mask) else 0.0
    ring_dip = (r >= 2.5) & (r <= 8.0) & valid
    stamp_min_z = float(np.min(z[ring_dip])) if np.any(ring_dip) else 0.0
    dipole_ratio = float(max(0.0, -stamp_min_z / max(z_peak, 1e-6)))

    fit_mask = (r <= 8.0) & valid
    if np.any(fit_mask):
        zf = z[fit_mask]
        rf = r[fit_mask]
        best_rchi2 = float("inf")
        best_sigma = 0.0
        for sigma in (0.9, 1.6, 2.2, 2.8, 3.6, 6.0):
            g = np.exp(-0.5 * (rf / sigma) ** 2)
            denom = float(np.dot(g, g))
            amp = max(0.0, float(np.dot(zf, g)) / denom) if denom > 0 else 0.0
            var = 1.0 + (0.12 * amp * g) ** 2
            rchi2 = float(np.mean(((zf - amp * g) ** 2) / var))
            if rchi2 < best_rchi2:
                best_rchi2 = rchi2
                best_sigma = sigma
    else:
        best_rchi2 = 0.0
        best_sigma = 0.0

    bg_mask = (r >= 8.0) & (r <= 14.0) & valid
    psf_bg_med = float(np.median(z[bg_mask])) if np.any(bg_mask) else 0.0

    return {
        "edge_mask_frac": round(edge_mask_frac, 4),
        "edge_mask_max": round(edge_mask_max, 4),
        "dipole_ratio": round(dipole_ratio, 4),
        "stamp_min_z": round(stamp_min_z, 3),
        "psf_rchi2": round(best_rchi2, 4),
        "psf_sigma": round(best_sigma, 2),
        "psf_bg_med": round(psf_bg_med, 3),
    }


def look(c: dict, layers: list[SeasonLayer], png: Path | None = None) -> dict:
    """Signal on every night along the path, stamp physics, plus cutouts. Describes a detection, never changes the search."""
    from season_layers import _en_to_xy
    from scipy.ndimage import map_coordinates

    rows = []
    for L in layers:
        px, py = _en_to_xy(L, *track(c, L.mjd).T)
        for k, t in enumerate(L.mjd):
            psi, phi = (map_coordinates(m[k], [[py[k]], [px[k]]], order=1, cval=0.0)[0] for m in (L.psi, L.phi))
            rows.append(
                dict(mjd=float(t), season=2014 + int(L.season_ids[k]), psi=float(psi), phi=float(phi), L=L, k=k, x=px[k], y=py[k])
            )
    rows.sort(key=lambda r: r["mjd"])
    seen = [r for r in rows if r["phi"] > 0]
    total = lambda rs: sum(r["psi"] for r in rs) / np.sqrt(sum(r["phi"] for r in rs)) if rs else 0.0  # noqa: E731
    best = max(seen, key=lambda r: r["psi"] / np.sqrt(r["phi"]), default=None)
    by = {s: [r for r in seen if r["season"] == s] for s in sorted({r["season"] for r in seen})}

    dy, dx = np.mgrid[-24:25, -24:25]
    stamps_psi: list[np.ndarray] = []
    stamps_phi: list[np.ndarray] = []
    night_snrs: list[float | None] = []
    for r in rows:
        at = [r["y"] - dy, r["x"] + dx]
        a, b = (map_coordinates(m[r["k"]], at, order=1, cval=0.0) for m in (r["L"].psi, r["L"].phi))
        stamps_psi.append(a)
        stamps_phi.append(b)
        night_snrs.append(float(r["psi"] / np.sqrt(r["phi"])) if r["phi"] > 0 else None)

    out = dict(
        c,
        nights_seen=len(seen),
        path_score=round(total(seen), 2),
        without_best_night=round(total([r for r in seen if r is not best]), 2),
        season_scores={s: round(total(r), 2) for s, r in by.items()},
        season_nights={s: len(r) for s, r in by.items()},
        nightly=[[round(r["mjd"], 3), round(r["psi"] / np.sqrt(r["phi"]), 2) if r["phi"] > 0 else None] for r in rows],
        flux=sum(r["psi"] for r in seen) / max(sum(r["phi"] for r in seen), 1e-30),
        **stamp_physics(stamps_psi, stamps_phi, night_snrs),
    )
    out["steady"] = bool(
        out["without_best_night"] >= 0.8 * out["path_score"]
        and all(out["season_scores"][s] >= 1.5 for s in by if len(by[s]) >= 3)
    )
    if png:
        from PIL import Image, ImageDraw

        w = 150
        canvas = Image.new("RGB", (7 * w, (w + 16) * ((len(rows) + 6) // 7)), "#102139")
        draw = ImageDraw.Draw(canvas)
        for i, (r, a, b) in enumerate(zip(rows, stamps_psi, stamps_phi)):
            rgb = np.repeat(np.clip(110 + 30 * a / np.sqrt(np.maximum(b, 1e-30)), 0, 255).astype("uint8")[:, :, None], 3, axis=2)
            rgb[b <= 0] = [29, 62, 97]
            left, top = i % 7 * w, i // 7 * (w + 16)
            canvas.paste(Image.fromarray(rgb).resize((w - 6, w - 6)), (left + 3, top + 2))
            draw.ellipse((left + w / 2 - 13, top + w / 2 - 14, left + w / 2 + 11, top + w / 2 + 10), outline="#ffb450")
            draw.text((left + 6, top + w), f"{r['season']}  {'masked' if r['phi'] <= 0 else format(r['psi'] / np.sqrt(r['phi']), '+.1f')}", fill="white")
        png.parent.mkdir(parents=True, exist_ok=True)
        canvas.save(png)
    return out


def _run_v17(layers: list[SeasonLayer], cfg: V17Config, anti: bool = False, *, order=None, batch=None) -> list[dict]:
    detector = batch.detector if batch is not None else None
    lower, upper = getattr(detector, "distance_range", (D_MIN, DEFAULT_D_MAX))
    return search_v17(
        layers,
        cfg=cfg,
        anti_parallax=anti,
        order=order,
        batch=batch,
        tile_ra=t5.RA,
        tile_dec=t5.DEC,
        ref_mjd=t5.REF,
        box_e=(-300.0, 300.0),
        box_n=(-300.0, 300.0),
        d_min=lower,
        d_max=upper,
        device="gpu",
    )


def cutoff(row: dict, masked_layers: list[SeasonLayer], perms_all: list[list[np.ndarray]]) -> tuple[float, dict]:
    """Per-tile far_5 cutoff from anti-parallax + 30 night shuffles."""
    run_cfg = V17Config(**(asdict(CFG) | {"static_mask": False}))
    covered = _covered_fraction(row, masked_layers[0])
    ctrl: list[float] = [float(c["score"]) for c in _run_v17(masked_layers, run_cfg, anti=True)]
    runs = [ctrl[:]]
    for perms in perms_all:
        mixed = [
            SeasonLayer(
                name=L.name, mjd=L.mjd, psi=L.psi[p], phi=L.phi[p],
                origin_e=L.origin_e, origin_n=L.origin_n, pix=L.pix, season_ids=L.season_ids,
            )
            for L, p in zip(masked_layers, perms)
        ]
        s = [float(c["score"]) for c in _run_v17(mixed, run_cfg, anti=False)]
        ctrl += s
        runs.append(s)
    area = (1 + t5.SHUFFLES) * covered * BOX_AREA_DEG2
    thr, _far, n_ctrl = far_threshold(ctrl, area, OP_FAR, floor=6.0)
    return float(thr), dict(
        covered=round(covered, 6),
        control_area_deg2=round(area, 3),
        controls_above=int(n_ctrl),
        controls=[[round(x, 3) for x in sorted(s, reverse=True)[:12]] for s in runs],
        nights={L.name: len(L.mjd) for L in masked_layers},
    )


def build_maps(row: dict, *, local_only: bool = True, fixture_seed: int = 0, builder=None) -> dict[str, Path]:
    sources = [str(DATA / t5.T.raw_2016), *{str(DATA / o[2]) for o in t5.T.others}]
    cache = Cache()
    if not local_only:
        cache.make_room(6_000_000_000)
    elif any(not (cache.root / f).is_file() for f in cache.files(sources, known=True)):
        raise FileNotFoundError("Preflight and restore missing inputs before the local search")
    with images(*sources):
        if local_only:
            check_disk_reserve(26_000_000_000 if len(t5.LAYERS) == 3 else 24_000_000_000)
        plans = [p for L in t5.LAYERS for p in json.loads((_raw_for(L, t5.T.others) / "plan.json").read_text())]
        truth = draw_population(
            n=150 if fixture_seed else 0, seed=fixture_seed, orbit_mode="gravity" if fixture_seed else "sun",
            field_ra=t5.RA, field_dec=t5.DEC, mjd_ref=t5.REF,
            exp_keys=[p[0] for p in plans],
            mjds=np.array([p[1]["mjd_obs"] for p in plans], dtype=float),
            bands=[p[1]["ifilter"][0] for p in plans],
            mag_range=t5.MAG_RANGE, dist_range=(250.0, 2000.0), color_mode="kbo",
        )
        paths = _build_round(fixture_seed, truth, t5.T.others, builder)
        if builder is not None:
            builder.release()
        return paths


def load_fast(paths: dict[str, Path], mmap: bool = False) -> list[SeasonLayer]:
    """The clean layers of the current tile. mmap maps the files read-only instead of reading them."""
    return map_files.load_layers(paths, list(t5.LAYERS), t5.T.source.season_ids, mmap=mmap)


def can_stop(best: float, scores: list[float], area: float) -> float | None:
    """Lower bound on the final cutoff, only when it already excludes every real peak."""
    # The full control area is fixed. Once rank k+1 exists, adding more
    # finite scores can only raise that score (including in the case of ties).
    k = int(np.floor(OP_FAR * area + 1e-12))
    if sum(math.isfinite(x) and x >= best - 1e-6 for x in scores) <= k:
        return None
    bound = far_threshold(scores, area, OP_FAR, floor=6.0)[0]
    return bound if best <= bound else None


def fast_search(row: dict, masked_layers: list[SeasonLayer], perms_all: list, detector=None, *,
                early_stop: bool = True) -> tuple[list[dict], float | None, dict]:
    """Return unfiltered candidates and either the full cutoff or proof of no detections. detector: see ControlBatch.
    early_stop=False always runs every control, for work that needs the full cutoff."""
    with ControlBatch(masked_layers, detector) as batch:
        return _fast_search(row, masked_layers, perms_all, batch, early_stop)


def _fast_search(row, masked_layers, perms_all, batch, early_stop):
    if len(perms_all) != t5.SHUFFLES:
        raise ValueError("incomplete shuffle schedule")
    cfg = V17Config(**(asdict(CFG) | {"static_mask": False}))
    cands = _run_v17(masked_layers, cfg, batch=batch)
    best = max((float(c["score"]) for c in cands), default=0.0)
    covered = _covered_fraction(row, masked_layers[0])
    area = (1 + len(perms_all)) * covered * BOX_AREA_DEG2
    scores, runs = [], []
    control_seconds = []
    bound = None
    # A shuffled control reuses the real motion bank. Delay building the mirrored bank until needed.
    shuffles_first = getattr(batch.detector, "shuffles_first", False)
    for order in ([*perms_all, None] if shuffles_first else [None, *perms_all]):
        started = time.monotonic()
        noise = _run_v17(masked_layers, cfg, anti=order is None, order=order, batch=batch)
        control_seconds.append(time.monotonic() - started)
        run = [float(c["score"]) for c in noise]
        scores.extend(run)
        top = sorted(run, reverse=True)
        runs.append(top if shuffles_first else [round(x, 3) for x in top[:12]])
        if early_stop and len(runs) < 1 + len(perms_all):
            bound = can_stop(best, scores, area)
            if bound is not None:
                break
    info = dict(
        covered=round(covered, 6),
        controls=runs,
        controls_run=len(runs),
        nights={L.name: len(L.mjd) for L in masked_layers},
        early_stopped=bound is not None,
        cutoff_lower_bound=bound,
        control_area_deg2=round(len(runs) * covered * BOX_AREA_DEG2, 3),
    )
    if shuffles_first:
        info["control_seconds"] = control_seconds
        info["anti_control_index"] = len(perms_all) if bound is None else None
    if bound is not None:
        return cands, None, dict(info, controls_above=None)
    thr, _, above = far_threshold(scores, area, OP_FAR, floor=6.0)
    return cands, thr, dict(info, controls_above=int(above))


def search(row: dict, *, fast=False, builder=None, output: Path | None = None, detector=None, source=None) -> dict:
    """output overrides the result folder. detector (fast only): see ControlBatch.
    source: the fake_tiles.Field of a field outside DES, with its tile folder (home) and other layers (others)."""
    if detector is not None and not fast:
        raise ValueError("a detector needs the fast search")
    output = output or (HOME.with_name("multiseason_v17_fast") if fast else HOME)
    use(row, folder=str(output / f"{row['field']}_{row['tile']}"), source=source)
    out = t5.ROOT / "result.json"
    if out.is_file():
        return json.loads(out.read_text())
    start = time.time()
    paths0 = build_maps(row, local_only=fast, builder=builder if fast else None)
    how = dict(z_thr=CFG.static_z_thr, dilate_px=CFG.static_dilate_px, var_slack=CFG.static_var_slack)
    if fast:
        # Mask the loaded maps themselves. The clean maps are read again only for cutouts, after the search.
        masked_ls, mask_stats = mask_static_residuals(load_fast(paths0), **how, in_place=True)
        clean_ls = masked_ls  # the nights and their dates, which masking leaves as they were
    else:
        clean_ls = load_fast(paths0)
        masked_ls, mask_stats = mask_static_residuals(clean_ls, **how)
    perms_all = t5.layer_perms(clean_ls)
    if fast:
        cands, thr, info = fast_search(row, masked_ls, perms_all, detector)
    else:
        thr, info = cutoff(row, masked_ls, perms_all)
        run_cfg = V17Config(**(asdict(CFG) | {"static_mask": False}))
        cands = _run_v17(masked_ls, run_cfg, anti=False)
    mjd = np.concatenate([L.mjd for L in clean_ls])
    passed = merge([c for c in cands if thr is not None and c["score"] > thr], mjd)
    if fast:
        masked_ls = clean_ls = None  # free the masked maps before reading the clean ones for cutouts
        clean_ls = load_fast(paths0) if passed else []
    found = [
        look(c, clean_ls, output / "cutouts" / f"{row['field']}_{row['tile']}_{i}.png")
        for i, c in enumerate(passed)
    ]
    res = dict(
        row,
        cutoff=None if thr is None else round(thr, 3),
        mask_stats=mask_stats,
        **info,
        best=round(max((c["score"] for c in cands), default=0.0), 3),
        found=found,
        seconds=round(time.time() - start, 1),
    )
    part = out.with_suffix(".part")
    part.write_text(json.dumps(res, indent=1) + "\n")
    part.replace(out)
    map_files.unlink_maps(paths0)
    shutil.rmtree(t5.ROOT / "raw", ignore_errors=True)
    del clean_ls, masked_ls
    gc.collect()
    return res


def run() -> None:
    rows = json.loads((HOME / "tiles.json").read_text())
    failed = 0
    for i, row in enumerate(rows, 1):
        name = f"{row['field']} {row['tile']}"
        try:
            r = search(row)
        except Exception as ex:
            failed += 1
            print(f"FAILED {name}: {ex!r}", flush=True)
            traceback.print_exc()
            if failed >= 3:
                raise SystemExit("three tiles in a row failed, stopping") from ex
            continue
        failed = 0
        print(
            f"{time.strftime('%H:%M:%S')} {i}/{len(rows)} {name}: cutoff {r['cutoff']:.2f}, "
            f"best {r['best']:.2f}, {len(r['found'])} above, {r['seconds']:.0f} s",
            flush=True,
        )
    report()


def report() -> None:
    rows = json.loads((HOME / "tiles.json").read_text())
    done = [json.loads(p.read_text()) for r in rows if (p := HOME / f"{r['field']}_{r['tile']}" / "result.json").is_file()]
    found = sorted(((c, r) for r in done for c in r["found"]), key=lambda x: -(x[0]["score"] - x[1]["cutoff"]))
    area = sum(r["covered"] for r in done) * BOX_AREA_DEG2
    by_branch = Counter(c.get("branch", "?") for c, _ in found)
    n_steady = sum(1 for c, _ in found if c.get("steady"))
    tot_sec = sum(r.get("seconds", 0.0) for r in done)
    print(
        f"{len(done)} of {len(rows)} tiles, {area:.2f} deg2, about {OP_FAR * area:.0f} false alarms expected, "
        f"{len(found)} detections (branches={dict(by_branch)}, steady={n_steady}), {tot_sec/60:.1f} min"
    )
    for c, r in found:
        print(
            f"{r['field']} {r['tile']:7s} [{c.get('branch','?'):3s}] score {c['score']:.2f} (cutoff {r['cutoff']:.2f}) "
            f"{c['dist_au']:.0f} AU  seasons {c['season_scores']}  without_best {c['without_best_night']:.2f}  "
            f"steady {c['steady']}  copies {len(c['copies'])}"
        )
    (HOME / "report.json").write_text(
        json.dumps([dict(c, field=r["field"], tile=r["tile"], cutoff=r["cutoff"]) for c, r in found], indent=1) + "\n"
    )


def test() -> None:
    """One round of KBO fakes in the raw images of e1 t-04+02, through cutoff, merge and cutouts."""
    e = t5.TILES["e1"]
    row = dict(field="e1", tile=e.name, ra=e.ra, dec=e.dec, seasons=5)
    seed = 20299950
    use(row, (seed,), "test")
    plans = [p for L in t5.LAYERS for p in json.loads((_raw_for(L, t5.T.others) / "plan.json").read_text())]
    common = dict(
        field_ra=t5.RA,
        field_dec=t5.DEC,
        mjd_ref=t5.REF,
        exp_keys=[p[0] for p in plans],
        mjds=np.array([p[1]["mjd_obs"] for p in plans], dtype=float),
        bands=[p[1]["ifilter"][0] for p in plans],
        mag_range=t5.MAG_RANGE,
        color_mode="kbo",
    )
    truth0 = draw_population(n=0, seed=0, dist_range=(250.0, 2000.0), **common)
    paths0 = _build_round(0, truth0, t5.T.others)
    clean_ls = load_fast(paths0)
    masked0, _ = mask_static_residuals(
        clean_ls, z_thr=CFG.static_z_thr, dilate_px=CFG.static_dilate_px, var_slack=CFG.static_var_slack,
    )
    thr, info = cutoff(row, masked0, t5.layer_perms(clean_ls))
    map_files.unlink_maps(paths0)

    truth_s = draw_population(n=150, seed=seed, dist_range=(250.0, 2000.0), **common)
    paths_s = _build_round(seed, truth_s, t5.T.others)
    ls_s = load_fast(paths_s)
    cands = [c for c in _run_v17(ls_s, CFG, anti=False) if c["score"] > thr]
    mjd = np.concatenate([L.mjd for L in ls_s])
    fakes = truth_s["fakes"]
    near = lambda c, r: [f for f in fakes if np.hypot(c["e0"] - f["e0"], c["n0"] - f["n0"]) < r]  # noqa: E731
    one = merge(cands, mjd)
    seen = [look(c, ls_s, HOME / "test/cutouts" / f"{i}.png" if i in (0, len(one) - 1) else None) for i, c in enumerate(one)]
    real = [(c, near(c, 2.0)[0]) for c in seen if near(c, 2.0)]
    map_files.unlink_maps(paths_s)
    print(f"cutoff {thr:.2f} {info['controls_above']} controls above, covered {info['covered']:.2f}")
    print(
        f"above cutoff {len(cands)}, fakes hit {len({f['id'] for c in cands for f in near(c, 2.0)})}; "
        f"after merging {len(one)}, fakes hit {len({f['id'] for _, f in real})}, other {len(one) - len(real)}"
    )
    print(f"steady: {sum(c['steady'] for c, _ in real)} of {len(real)} fakes")


def run_fast(only: list[str], output: Path | None = None, detector=None, source=None) -> None:
    rows = source.tiles if source else json.loads((HOME / "tiles.json").read_text())
    selected = {f"{r['field']}_{r['tile']}": r for r in rows}
    if set(only) - selected.keys():
        raise SystemExit("unknown tile")
    if detector is not None:
        detector.library()  # fail before building maps, not after
    with Builder(keep=True) as builder:  # CCD caches kept across tiles, GPU pool freed after each build
        for name in only or selected:
            r = search(selected[name], fast=True, builder=builder, output=output, detector=detector, source=source)
            print(name, r["controls_run"], "controls,", len(r["found"]), "detections,", r["seconds"], "s", flush=True)


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("action", choices=("plan", "test", "run", "report", "v17_fast"))
    ap.add_argument("tiles", nargs="*")
    ap.add_argument("--fields", nargs="+", default=FIELDS, help="plan only these fields, keeping the other rows")
    a = ap.parse_args()
    if a.action == "plan":
        plan(tuple(a.fields))
        sys.exit(0)
    if a.action == "v17_fast":
        run_fast(a.tiles)
        sys.exit(0)
    if a.tiles:
        ap.error("tile selection requires v17_fast")
    dict(plan=plan, test=test, run=run, report=report)[a.action]()
