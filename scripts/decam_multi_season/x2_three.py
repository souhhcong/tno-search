"""Exploratory port of the v27 "three" night search to the Planet X2 fields (burst cadence). Not validated.

    V10_DEVICE=metal .venv/bin/python -B scripts/decam_multi_season/x2_three.py layout f209-01
    V10_DEVICE=metal .venv/bin/python -B scripts/decam_multi_season/x2_three.py check f209-01 [TILE]
    V10_DEVICE=metal .venv/bin/python -B scripts/decam_multi_season/x2_three.py run f209-01 [--mode tile|strip] [--skip-preflight] [TILE ...]

The DES fields three was built for have about 7 nights per season spread over months, with the 2016 season as the
anchor layer (tile5.LO/HI, REF) and seasons split in late May (v13_multiseason._season_id_from_mjd). These fields have
3-5 night bursts each April. The port, applied only inside ported():
  - anchor layer: the season whose densest 15-day window holds most nights, that window only;
  - other layers by distance in years from the anchor season: 1 -> "15_17", 2 -> "14_18" (their map extents);
  - tile5.LO/HI/REF set to the anchor window; seasons split on 1 November instead of 23 May;
  - night-shuffle controls cycle through the available derangements of short bursts (burst_perms);
  - search area counts pixels seen on min(5, max(3, anchor nights - 1)) anchor nights instead of 5 (covered_fraction);
  - CCD centres from each file's WCS (CENRA1/CENDEC1 are missing from about a third of these files).
Everything else (maps, motion bank, linker, controls, cutoff) is the v27_three code path of multiseason_search_v27.py.
Images: data/planet_x2/fields/<field>/raw/s<year>V_*; layout and results under data/planet_x2/three/<field>.
Nothing found here is more than a lead.
"""
from __future__ import annotations

from collections import Counter, defaultdict
from concurrent.futures import ThreadPoolExecutor
from contextlib import contextmanager
import csv
import json
import os
from pathlib import Path
import re
import subprocess
import sys

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
REPO = HERE.parents[1]
DATA = REPO / "data"
FIELDS_CSV = DATA / "planet_x2" / "band_coverage" / "next_fields.csv"
OUT = DATA / "planet_x2" / "three"
SEASON_YEARS = (2014, 2015, 2016)        # 2021 and 2024 left out (user, 20 Dec 2026)
EPOCH = 56597.0                          # 2013-11-01: season boundaries fall in the November gap
WINDOW = 15.0                            # days, anchor window
TILE = 600.0                             # arcsec, as the DES tiles
RADIUS = 0.98 * 3600                     # a 3 deg^2 field
HALF_CCD = (537.0, 269.0)
MIN_COVER = 0.35


def season(mjd):
    return 2014 + np.floor((np.asarray(mjd, float) - EPOCH) / 365.25).astype(int)


def field_centre(name: str) -> tuple[float, float]:
    for r in csv.DictReader(FIELDS_CSV.open()):
        if r["name"] == name:
            return float(r["ra"]), float(r["dec"])
    raise KeyError(name)


def raw_root(name: str) -> Path:
    if "e2" in name.lower():
        raise SystemExit("field E2 is sealed")
    return DATA / "planet_x2" / "fields" / name / "raw"


def _season_files(root: Path, y: int) -> list[Path]:
    """Prefer VR-only s{y}V_* folders (f208/f209/f222/f219), else fall back to all-band s{y}_* folders (f217-01)."""
    vr = sorted(root.glob(f"s{y}V_*/c4d_*_img.fits"))
    if vr:
        return vr
    return sorted(root.glob(f"s{y}_*/c4d_*_img.fits"))


def inventory(name: str) -> list[dict]:
    """One row per CCD file pair: key, ccd, path, centre from the WCS, exposure midpoint and filter."""
    path = OUT / name / "inventory.json"
    if path.is_file():
        return json.loads(path.read_text())
    from astropy.io import fits
    from astropy.wcs import WCS

    root = raw_root(name)
    files = sorted(p for y in SEASON_YEARS for p in _season_files(root, y))
    heads: dict[str, dict] = {}

    def one(p: Path):
        key, ccd = re.match(r"(c4d_\d{6}_\d{6})_([NS]\d+)_img", p.name).groups()
        if not p.with_name(p.name.replace("_img", "_dqm")).is_file():
            return None
        with fits.open(p) as h:
            ph, ih = h[0].header, h[1].header
            ra, dec = WCS(ih).all_pix2world([[ih["NAXIS1"] / 2 - .5, ih["NAXIS2"] / 2 - .5]], 0)[0]
            return dict(key=key, ccd=ccd, path=str(p.relative_to(REPO)), ra=float(ra), dec=float(dec),
                        mjd=float(ph["MJD-OBS"]) + float(ph["EXPTIME"]) / 172800.0, filter=ph["FILTER"],
                        exptime=float(ph["EXPTIME"]))

    with ThreadPoolExecutor(8) as pool:
        rows = [r for r in pool.map(one, files) if r]
    for r in rows:
        heads.setdefault(r["key"], r)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(rows))
    return rows


def night(mjd):
    return int(np.floor(mjd - 0.625))


def anchor(rows: list[dict]) -> tuple[int, float, float]:
    """(season, lo, hi): the season whose densest WINDOW-day span has most nights, then most exposures."""
    best = None
    for y in SEASON_YEARS:
        exps = {r["key"]: r["mjd"] for r in rows if season(r["mjd"]) == y}
        nights = sorted({night(t) for t in exps.values()})
        for n0 in nights:
            inside = [n for n in nights if n0 <= n <= n0 + WINDOW]
            count = sum(1 for t in exps.values() if n0 <= night(t) <= n0 + WINDOW)
            score = (len(inside), count, -abs(y - 2015))
            if best is None or score > best[0]:
                ts = [t for t in exps.values() if n0 <= night(t) <= n0 + WINDOW]
                best = (score, y, min(ts) - 0.1, max(ts) + 0.1)
    return best[1], best[2], best[3]


def tangent(ra, dec, ra0, dec0):
    return (np.asarray(ra) - ra0) * np.cos(np.radians(dec0)) * 3600, (np.asarray(dec) - dec0) * 3600


def tile_name(i: int, j: int) -> str:
    return f"t{i:+03d}{j:+03d}"


def layout(name: str) -> dict:
    """Anchor window, layers, tiles and their coverage; written to OUT/name/layout.json and tiles.json."""
    rows = inventory(name)
    ra0, dec0 = field_centre(name)
    y0, lo, hi = anchor(rows)
    layers = {"2016": [r for r in rows if lo <= r["mjd"] <= hi]}
    for r in rows:
        y = int(season(r["mjd"]))
        if y == y0:
            continue
        layers.setdefault({1: "15_17", 2: "14_18"}[abs(y - y0)], []).append(r)
    g = np.linspace(-295, 295, 30)
    gx, gy = np.meshgrid(g, g)
    n = int(RADIUS // TILE) + 1
    tiles = []
    per_season = defaultdict(list)  # the anchor season counts only inside its window
    for r in rows:
        y = int(season(r["mjd"]))
        if y != y0 or lo <= r["mjd"] <= hi:
            per_season[y].append(r)
    for i in range(-n, n + 1):
        for j in range(-n, n + 1):
            if np.hypot(i * TILE, j * TILE) > RADIUS - TILE / 2:
                continue
            tra = ra0 + i * TILE / 3600 / np.cos(np.radians(dec0))
            tdec = dec0 + j * TILE / 3600
            good = []
            for y, rs in per_season.items():
                nights = defaultdict(lambda: np.zeros_like(gx, bool))
                for r in rs:
                    e, nn = tangent(r["ra"], r["dec"], tra, tdec)
                    nights[night(r["mjd"])] |= (abs(gx - e) < 530) & (abs(gy - nn) < 262)
                good.append(sum(nights.values()) >= 3)
            cover = float(np.mean(np.logical_and.reduce(good))) if len(good) == 3 else 0.0
            if cover >= MIN_COVER:
                tiles.append(dict(field=name, tile=tile_name(i, j), ra=float(tra), dec=float(tdec),
                                  seasons=3, coverage=round(cover, 2)))
    tiles.sort(key=lambda r: (-r["coverage"], r["tile"]))
    info = dict(field=name, ra=ra0, dec=dec0, anchor_season=y0, lo=lo, hi=hi, ref=0.5 * (lo + hi),
                epoch=EPOCH, layers={k: dict(exposures=len({r["key"] for r in v}), nights=len({night(r["mjd"]) for r in v}),
                                             seasons=sorted({int(season(r["mjd"])) for r in v})) for k, v in layers.items()},
                tiles=len(tiles))
    (OUT / name).mkdir(parents=True, exist_ok=True)
    (OUT / name / "layout.json").write_text(json.dumps(info, indent=1) + "\n")
    (OUT / name / "tiles.json").write_text(json.dumps(tiles, indent=1) + "\n")
    print(json.dumps(info, indent=1))
    return info


def _link_folder(folder: Path, rows: list[dict], ra: float, dec: float, ext: tuple[float, float]) -> Path:
    """plan.json and links to every CCD of these rows that reaches a map of half-size ext around (ra, dec)."""
    if (folder / "plan.json").is_file():
        return folder
    folder.mkdir(parents=True, exist_ok=True)
    plan: dict[str, list] = {}
    for r in sorted(rows, key=lambda r: (r["mjd"], r["ccd"])):
        e, n = tangent(r["ra"], r["dec"], ra, dec)
        if abs(e) > ext[0] + HALF_CCD[0] or abs(n) > ext[1] + HALF_CCD[1]:
            continue
        src = REPO / r["path"]
        for s in (src, src.with_name(src.name.replace("_img", "_dqm"))):
            link = folder / s.name
            if not link.is_symlink():
                link.symlink_to(s.resolve())
        im = dict(mjd_obs=r["mjd"], ifilter=r["filter"], exposure=r["exptime"])
        plan.setdefault(r["key"], [r["key"], im, {}, []])[3].append([0, r["ccd"]])
    (folder / "plan.json").write_text(json.dumps(list(plan.values())))
    return folder


@contextmanager
def ported(name: str):
    """Point the v17/v27 night search at one Planet X2 field, and restore everything afterwards."""
    import multiseason_search_v17 as ns
    from decam_multi_season import tile5 as t5, v13_multiseason as v13, v17_maps

    info = json.loads((OUT / name / "layout.json").read_text())
    rows = inventory(name)
    lo, hi = info["lo"], info["hi"]
    by_layer: dict[str, list] = {"2016": [r for r in rows if lo <= r["mjd"] <= hi]}
    for r in rows:
        y = int(season(r["mjd"]))
        if y != info["anchor_season"]:
            by_layer.setdefault({1: "15_17", 2: "14_18"}[abs(y - info["anchor_season"])], []).append(r)
    home = OUT / name / "tiles"
    tiles = {r["tile"]: r for r in json.loads((OUT / name / "tiles.json").read_text())}
    others = tuple((L, "", str((OUT / name / "layers" / L).relative_to(DATA))) for L in ("15_17", "14_18") if L in by_layer)
    for L, _, rel in others:  # one folder of links per layer, so the image cache pins exactly these files
        _link_folder(DATA / rel, by_layer[L], info["ra"], info["dec"], (RADIUS + 2000, RADIUS + 2000))

    def raw_dir(layer, extent=None):
        row = tiles[t5.TILE]
        if layer == "2016":
            return _link_folder(home / t5.TILE / "raw", by_layer["2016"], row["ra"], row["dec"], t5.layer_extent("2016", ns.D_MIN))
        ext = extent or t5.layer_extent(layer, ns.D_MIN)
        return _link_folder(home / t5.TILE / f"{layer}_{ext[0]}x{ext[1]}", by_layer[layer], row["ra"], row["dec"], ext)

    def season_id(mjd):
        return np.floor((np.asarray(mjd) - EPOCH) / 365.25).astype(int)

    for row in tiles.values():
        t5.TILE = row["tile"]
        raw_dir("2016")
    saved = dict(home=ns.home, HOME=ns.HOME, raw=t5.raw_dir, LO=t5.LO, HI=t5.HI, REF=t5.REF, perms=t5.layer_perms, cover=ns._covered_fraction,
                 sid=v13._season_id_from_mjd, sid_maps=v17_maps._season_id_from_mjd, others=dict(ns.OTHERS))
    old_home = ns.home
    ns.home = lambda f: home if f == name else old_home(f)
    ns.HOME = OUT / name
    ns.OTHERS[name] = others
    t5.raw_dir = raw_dir
    t5.layer_perms = burst_perms
    ns._covered_fraction = covered_fraction
    t5.LO, t5.HI, t5.REF = lo, hi, 0.5 * (lo + hi)
    v13._season_id_from_mjd = v17_maps._season_id_from_mjd = season_id
    try:
        yield ns
    finally:
        ns.home, ns.HOME, t5.raw_dir, t5.layer_perms = saved["home"], saved["HOME"], saved["raw"], saved["perms"]
        ns._covered_fraction = saved["cover"]
        t5.LO, t5.HI, t5.REF = saved["LO"], saved["HI"], saved["REF"]
        v13._season_id_from_mjd, v17_maps._season_id_from_mjd = saved["sid"], saved["sid_maps"]
        ns.OTHERS.clear()
        ns.OTHERS.update(saved["others"])


def derangement_count(n: int) -> int:
    d = [1, 0]
    for k in range(2, n + 1):
        d.append((k - 1) * (d[-1] + d[-2]))
    return d[n]


def burst_perms(layers: list) -> list[list[list[int]]]:
    """Night shuffles for burst cadence (rework of tile5.layer_perms, 20 Dec 2026).

    tile5.layer_perms needs SHUFFLES distinct derangements in every layer; a 4-night burst has only 9. Here each layer
    has min(SHUFFLES, all) distinct derangements from the same generator and seeds, and the SHUFFLES controls are
    distinct combinations across layers, chosen so each layer's derangements are used as evenly as possible.
    With SHUFFLES derangements in every layer this is exactly tile5.layer_perms.
    """
    from decam_multi_season import tile5 as t5
    from decam_multi_season.controls import make_derangements
    import itertools

    k = t5.SHUFFLES
    lists = [make_derangements(L.mjd, min(k, derangement_count(len(L.mjd))), seed=t5.SHUFFLE_SEED + 97 * i)
             for i, L in enumerate(layers)]
    sizes = [len(x) for x in lists]
    if all(m == k for m in sizes):
        return [list(p) for p in zip(*lists)]
    if int(np.prod(sizes)) < k:
        raise RuntimeError(f"only {int(np.prod(sizes))} distinct shuffle combinations for nights {[len(L.mjd) for L in layers]}")
    chosen, seen = [], set()
    for c in itertools.count():
        if len(chosen) == k:
            break
        idx = tuple((c + (c // m) * (i + 1)) % m for i, m in enumerate(sizes))
        if idx not in seen:
            seen.add(idx)
            chosen.append(idx)
        if c > 100 * k:
            rest = [t for t in itertools.product(*map(range, sizes)) if t not in seen]
            rng = np.random.default_rng(t5.SHUFFLE_SEED)
            chosen += [rest[j] for j in rng.permutation(len(rest))[: k - len(chosen)]]
    return [[lists[i][j] for i, j in enumerate(t)] for t in chosen]


def covered_fraction(row: dict, L16) -> float:
    """multiseason_search_v17._covered_fraction with the night count scaled to the anchor layer:
    covered = at least min(5, max(3, nights - 1)) valid anchor nights (5 as before once there are six or more)."""
    need = min(5, max(3, len(L16.mjd) - 1))
    h, w = L16.psi.shape[1], L16.psi.shape[2]
    e = (np.arange(w, dtype=np.float64) - (0.5 * w - 0.5)) * L16.pix
    n = (np.arange(h, dtype=np.float64) - (0.5 * h - 0.5)) * L16.pix
    in_box = (np.abs(n)[:, None] <= 300.0) & (np.abs(e)[None, :] <= 300.0)
    valid_n = np.sum((L16.phi > 0.0) & np.isfinite(L16.phi), axis=0)
    return float(np.mean(valid_n[in_box] >= need))


def three():
    """The v27_three settings, exactly as multiseason_search_v27.main installs them."""
    if os.environ.get("V10_DEVICE") != "metal":
        raise SystemExit("V10_DEVICE=metal required")
    import v26_bench
    import v27_bands

    dev = v26_bench.configure()
    setting = v27_bands.ARMS["three"]

    @contextmanager
    def on():
        with dev.knobs(setting) as cfg, v27_bands.enabled(setting):
            yield cfg
    return on


def select_preflight_tiles(tiles: list[dict], n: int = 2) -> list[str]:
    """Pick up to n representative tiles: highest-coverage tile plus a median-coverage tile."""
    if not tiles or n <= 0:
        return []
    ordered = sorted(tiles, key=lambda r: (-r["coverage"], r["tile"]))
    picked = [ordered[0]["tile"]]
    if n >= 2 and len(ordered) >= 2:
        lo, hi = len(ordered) // 3, (2 * len(ordered)) // 3
        mid_names = [r["tile"] for r in ordered[lo:hi + 1] if r["tile"] not in picked]
        if "t+00+00" in mid_names:
            picked.append("t+00+00")
        else:
            mid = ordered[len(ordered) // 2]["tile"]
            picked.append(mid if mid not in picked else ordered[1]["tile"])
    return picked[:n]


def preflight(name: str, tiles: list[str] | None = None, tag: str = "preflight") -> dict:
    """Run x2_three_check on representative tiles (each in a fresh subprocess) and combine verdicts."""
    import x2_three_check

    tiles_path = OUT / name / "tiles.json"
    if not tiles_path.is_file():
        layout(name)
    picked = list(tiles) if tiles else select_preflight_tiles(json.loads(tiles_path.read_text()))
    for t in picked:
        subprocess.run(
            [sys.executable, "-B", str(HERE / "x2_three.py"), "check", name, t, "--tag", tag],
            check=True,
        )
    return x2_three_check.combine(name, picked, tag)


def parse_run_args(argv: list[str]) -> tuple[list[str], bool, str]:
    """Parse CLI args for `x2_three.py run`: returns (tiles, skip_preflight, mode)."""
    skip_pf = False
    mode = "tile"
    tiles: list[str] = []
    i = 0
    while i < len(argv):
        a = argv[i]
        if a == "--skip-preflight":
            skip_pf = True
            i += 1
        elif a == "--mode":
            if i + 1 >= len(argv):
                raise SystemExit("--mode requires 'tile' or 'strip'")
            mode = argv[i + 1]
            i += 2
        else:
            tiles.append(a)
            i += 1
    if mode not in ("tile", "strip"):
        raise ValueError(f"unknown mode {mode!r}; expected 'tile' or 'strip'")
    return tiles, skip_pf, mode


def run(name: str, tiles: list[str], *, skip_preflight: bool = False, mode: str = "tile") -> None:
    if mode not in ("tile", "strip"):
        raise ValueError(f"unknown mode {mode!r}; expected 'tile' or 'strip'")
    if not skip_preflight and (not tiles or len(tiles) >= 10):
        pf_path = OUT / name / "preflight" / "result.json"
        if not pf_path.is_file():
            preflight(name)
        pf = json.loads(pf_path.read_text())
        if not pf.get("passed", False):
            raise SystemExit(
                f"preflight failed for {name}: verdict={pf.get('verdict')}; "
                f"inspect {pf_path} or pass --skip-preflight"
            )
    if mode == "strip":
        import x2_strip

        x2_strip.run_field(name, tiles or None, output=OUT / name / "search")
    else:
        from v20_builder import Builder

        on = three()
        with ported(name) as ns, on():
            ns.run_fast(tiles, output=OUT / name / "search", builder_class=Builder)
    search_dir = OUT / name / "search"
    if search_dir.is_dir():
        import verify_leads
        res_tiles, _ = verify_leads.load_detections(search_dir)
        if res_tiles:
            h = verify_leads.summarize_field_health(res_tiles)
            print(
                f"field health ({h['tiles_checked']} tiles): "
                f"covered={h['covered']} anchor_mask={h['anchor_masked_frac']} "
                f"patch_mask={h['patch_masked_frac']} night_hi={h['max_night_hi_frac']} "
                f"flagged={h['flagged_count']}",
                flush=True,
            )


if __name__ == "__main__":
    if len(sys.argv) < 3:
        raise SystemExit(__doc__)
    action, name = sys.argv[1], sys.argv[2]
    if action == "layout":
        layout(name)
    elif action == "run":
        tile_args, skip_pf, mode = parse_run_args(sys.argv[3:])
        run(name, tile_args, skip_preflight=skip_pf, mode=mode)
    elif action == "preflight":
        preflight(name, sys.argv[3:] or None)
    elif action == "check":
        import x2_three_check
        rest = sys.argv[3:]
        tag = "check"
        if "--tag" in rest:
            idx = rest.index("--tag")
            tag = rest[idx + 1]
            rest = rest[:idx] + rest[idx + 2:]
        x2_three_check.main(name, rest[0] if rest else None, tag=tag)
    else:
        raise SystemExit(__doc__)
