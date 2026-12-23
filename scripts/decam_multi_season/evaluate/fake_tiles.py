"""Multi-season benchmark for one tile: fakes go into the raw images of every season.

    python -B scripts/decam_multi_season/evaluate/fake_tiles.py build     # clean maps + 4 x 150 fakes, 3 layers each
    python -B scripts/decam_multi_season/evaluate/fake_tiles.py run       # single-season v10 and five-season v13
    python -B scripts/decam_multi_season/evaluate/fake_tiles.py run --local   # both again after local_noise.py
    python -B scripts/decam_multi_season/evaluate/fake_tiles.py report

Both searches cover the same 10' tile, the same fakes and the same 2016 night
shuffles, and are compared at matched false-alarm rates. The 2016 layer is
prepared exactly as in the ordinary single-season benchmark. The other layers
use a wider map because objects drift for up to two years.

--tile picks the tile; the default is the tuning tile. A validation tile runs
only after `freeze`, and refuses to run if the code has changed since.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import sys
import time
from dataclasses import dataclass
from pathlib import Path

import numpy as np
sys.path.insert(0, str(next(p for p in Path(__file__).resolve().parents if p.name == "scripts")))
import codepaths  # noqa: E402

codepaths.add()

from scipy.stats import binomtest

from controls import make_derangements, run_detector
from field_registry import FieldConfig, check_disk_reserve
from metrics import BOX_AREA_DEG2, _summarize_pooled_op, far_threshold
from common.orbits import draw_population
from prepare import REPO_ROOT, _run_process, _stage_code
import zero_points

BENCH = REPO_ROOT / "data" / "decam_multi_season" / "bench"
SEASON_RAW = REPO_ROOT / "data"


class Field:
    """Where a field's images are and how its nights are used. These are the DES rules; a survey with another cadence
    replaces what differs (search_x2.X2Field). use() makes the chosen tile's field current."""

    lo, hi = 57680.0, 57724.0  # MJD window of the anchor layer, "2016"

    @property
    def ref(self) -> float:
        return 0.5 * (self.lo + self.hi)

    def season_ids(self, mjd) -> np.ndarray:
        from season_layers import _season_id_from_mjd

        return _season_id_from_mjd(mjd)

    def nights_needed(self, nights: int) -> int:
        """Valid anchor nights that make a pixel count as searched."""
        return 5

    def zero_points(self, name: str, exposures: dict) -> dict[str, float] | None:
        """Zero point of every exposure, {key: (band, CCD paths)}. None: use the image headers."""
        return zero_points.calibrate(name, exposures)

    def raw_dir(self, layer: str, extent: tuple[int, int] | None = None) -> Path:
        if layer == "2016":
            return SEASON_RAW / T.raw_2016
        ext = EXTENT if extent is None else extent
        sub = layer if ext == EXTENT else f"{layer}_{ext[0]}x{ext[1]}"
        folder = ROOT / "raw" / sub
        if (folder / "plan.json").is_file():
            return folder
        _, plan_file, source = next(o for o in T.others if o[0] == layer)
        plan = json.loads((SEASON_RAW / plan_file).read_text())["plan"]
        folder.mkdir(parents=True, exist_ok=True)
        out = []
        for key, im, mk, _ in plan:
            want = []
            for path in sorted((SEASON_RAW / source).glob(f"{key}_*_img.fits")):
                ra, dec = ccd_centre(path)
                e = (ra - RA) * np.cos(np.radians(DEC)) * 3600
                n = (dec - DEC) * 3600
                # half a CCD is 537" east-west and 269" north-south
                if abs(e) > ext[0] + 537 or abs(n) > ext[1] + 269:
                    continue
                ext_name = path.name.split("_")[3]
                mask = path.with_name(f"{key}_{ext_name}_dqm.fits")
                if not mask.is_file():
                    raise FileNotFoundError(mask)
                for src in (path, mask):
                    link = folder / src.name
                    if not link.is_symlink():
                        link.symlink_to(src.resolve())
                want.append([0, ext_name])
            if want:
                out.append([key, im, mk, want])
        (folder / "plan.json").write_text(json.dumps(out))
        return folder

    def shuffles(self, layers: list) -> list[list[list[int]]]:
        """Night shuffles per control run; the 2016 ones are those the single-season run uses."""
        per_layer = [
            make_derangements(L.mjd, SHUFFLES, seed=SHUFFLE_SEED + 97 * i) for i, L in enumerate(layers)
        ]
        return [list(p) for p in zip(*per_layer)]


DES = Field()


@dataclass(frozen=True)
class Tile:
    field: str
    name: str
    ra: float
    dec: float
    raw_2016: str  # folder with plan.json
    others: tuple[tuple[str, str, str], ...]  # (layer, plan file, raw folder)
    seeds: tuple[int, ...]
    folder: str
    frozen: bool = False
    near_seeds: tuple[int, ...] = ()  # extra 180–250 AU rounds, judged when the plan specifies a near criterion
    new: str = "v13_local"  # the version being validated
    d_min: float = 250.0  # nearest distance that version searches
    color_mode: str = "realistic"  # "kbo": colours and brightness matched to real KBOs; the old mode is too red
    source: Field = DES


TILES = {
    "e1": Tile(
        "e1", "t-04+02", 6.96761164415641, -42.67626666666666,
        "common/field_runs/e1/tiles/t-04+02/raw",
        (("15_17", "decam_single_season/cross_season/t-04+02_0_adjacent.json", "decam_single_season/cross_season/raw"),
         ("14_18", "decam_single_season/cross_season/t-04+02_0_reserve.json", "decam_single_season/cross_season/raw")),
        (20280101, 20280102, 20280103, 20280104), "tune_e1_t-04+02",
    ),
    "e1_kbo": Tile(  # the tuning tile with the same orbits and r magnitudes, but real KBO colours
        "e1", "t-04+02", 6.96761164415641, -42.67626666666666,
        "common/field_runs/e1/tiles/t-04+02/raw",
        (("15_17", "decam_single_season/cross_season/t-04+02_0_adjacent.json", "decam_single_season/cross_season/raw"),
         ("14_18", "decam_single_season/cross_season/t-04+02_0_reserve.json", "decam_single_season/cross_season/raw")),
        (20280101, 20280102, 20280103, 20280104), "tune_e1_t-04+02_kbo", new="v13_d180", d_min=180.0, color_mode="kbo",
    ),
    "x2": Tile(
        "x2", "t-03+02", 35.16167273120349, -6.078766666666667,
        "decam_single_season/overnight/x2/field/tiles/t-03+02/raw",
        (("15_17", "decam_single_season/overnight/seasons/wide_x2_t-03+02_1/t-03+02_1_adjacent.json", "decam_single_season/overnight/seasons/x2/raw"),),
        (20280201, 20280202, 20280203, 20280204), "validate_x2_t-03+02", frozen=True,
    ),
    "x2_d180": Tile(
        "x2", "t-03+02", 35.16167273120349, -6.078766666666667,
        "decam_single_season/overnight/x2/field/tiles/t-03+02/raw",
        (("15_17", "decam_single_season/overnight/seasons/wide_x2_t-03+02_1/t-03+02_1_adjacent.json", "decam_single_season/overnight/seasons/x2/raw"),),
        (20280301, 20280302, 20280303, 20280304), "validate_x2_t-03+02_d180", frozen=True,
        near_seeds=(20280305, 20280306), new="v13_d180", d_min=180.0,
    ),
    "x2_d180_kbo": Tile(  # validation 2 measured again with real KBO colours; same orbits, r magnitudes and shuffles
        "x2", "t-03+02", 35.16167273120349, -6.078766666666667,
        "decam_single_season/overnight/x2/field/tiles/t-03+02/raw",
        (("15_17", "decam_single_season/overnight/seasons/wide_x2_t-03+02_1/t-03+02_1_adjacent.json", "decam_single_season/overnight/seasons/x2/raw"),),
        (20280301, 20280302, 20280303, 20280304), "validate_x2_t-03+02_d180_kbo", frozen=True,
        near_seeds=(20280305, 20280306), new="v13_d180", d_min=180.0, color_mode="kbo",
    ),
}


def use(key: str) -> None:
    """Point the module at one tile."""
    global T, TILE, RA, DEC, ROOT, LAYERS, SEEDS, LO, HI, REF
    T = TILES[key]
    TILE, RA, DEC, SEEDS = T.name, T.ra, T.dec, T.seeds
    ROOT = BENCH / T.folder
    LAYERS = ("2016", *(o[0] for o in T.others))
    LO, HI, REF = T.source.lo, T.source.hi, T.source.ref


use("e1")
EXTENT = (900, 760)  # half-size of the other-season maps, arcsec
N_FAKES = 150
MAG_RANGE = (23.0, 26.0)
SHUFFLES = 30
SHUFFLE_SEED = 20270301
MATCH_ARCSEC = 2.0
SEEDS_PER_ARCMIN2 = 260  # v13 used 6500 seeds in 25 arcmin^2
OPS = (("zero_ctrl", 0.0), ("far_5", 5.0), ("far_10", 10.0), ("far_30", 30.0))


def layer_extent(layer: str, d_min: float) -> tuple[int, int]:
    """Half-size (east, north) in arcsec for a map layer at minimum distance d_min."""
    if layer == "2016":
        return (700, 560) if d_min < 250.0 else (660, 460)
    if d_min >= 250.0:
        return EXTENT
    if layer == "15_17":
        return (1250, 950)
    return (1550, 1150)


_CENTRES: dict[tuple, tuple[float, float]] = {}


def ccd_centre(path: Path) -> tuple[float, float]:
    """CENRA1 and CENDEC1 of a raw CCD's image header, as fits.getheader(path, 1) gives them.

    Reads only the header blocks and parses the two cards with astropy's own Card. Kept per file version
    for the process, so a night run reads each header once instead of once per tile.
    """
    from astropy.io import fits

    st = path.stat()
    key = (str(path.resolve()), st.st_size, st.st_mtime_ns)
    if key in _CENTRES:
        return _CENTRES[key]
    found: dict[str, float] = {}
    with path.open("rb") as f:
        hdu, simple_ok = 0, False
        while hdu < 2:
            block = f.read(2880)
            if len(block) < 2880:
                break
            for i in range(0, 2880, 80):
                card = block[i : i + 80]
                if hdu == 0 and card.startswith(b"NAXIS   ="):
                    simple_ok = fits.Card.fromstring(card.decode("ascii")).value == 0
                elif hdu == 1 and card.startswith((b"CENRA1  =", b"CENDEC1 =")):
                    c = fits.Card.fromstring(card.decode("ascii"))
                    found[c.keyword] = c.value
                elif card.startswith(b"END" + b" " * 77):
                    hdu += 1
                    break
            if hdu == 1 and not simple_ok:
                break  # a primary array follows; let astropy find the extension
    if len(found) != 2 or not simple_ok:
        h = fits.getheader(path, 1)
        found = {"CENRA1": h["CENRA1"], "CENDEC1": h["CENDEC1"]}
    _CENTRES[key] = (found["CENRA1"], found["CENDEC1"])
    return _CENTRES[key]


def raw_dir(layer: str, extent: tuple[int, int] | None = None) -> Path:
    """Folder with plan.json and links to every raw CCD of one layer of the current tile that reaches the map."""
    return T.source.raw_dir(layer, extent)


def stage(folder: Path, layer: str, truth: dict, d_min: float = 250.0, extent: tuple[int, int] | None = None) -> Path:
    """Copy the V9 code with this layer's map settings and the fake-injection hook."""
    folder.mkdir(parents=True, exist_ok=True)
    ext = extent if extent is not None else (layer_extent(layer, d_min) if d_min < 250.0 else EXTENT)
    rdir = raw_dir(layer, ext if layer != "2016" else None)
    plan = json.loads((rdir / "plan.json").read_text())
    keys = {p[0] for p in plan}
    sub = dict(meta=truth["meta"], fakes=[
        {**f, "exposures": {k: v for k, v in f["exposures"].items() if k in keys}} for f in truth["fakes"]
    ])
    (folder / "truth.json").write_text(json.dumps(sub))
    compat = [
        {k: f[k] for k in ("e0", "n0", "ra0", "dec0", "inv_d", "ve", "vn", "mag")} | {"ra": f["ra0"], "dec": f["dec0"]}
        for f in truth["fakes"]
    ]
    (folder / "fakes_input.json").write_text(json.dumps(compat))
    cfg = FieldConfig(T.field, RA, DEC, LO, HI, rdir)
    zeros = T.source.zero_points(layer, zero_points.in_folder(plan, rdir))
    code = _stage_code(folder, cfg, folder / "truth.json", keep_dq7=False,
                       d_min=d_min if d_min != 250.0 else None, zero_points=zeros)
    if layer != "2016":
        with (code / "fields.py").open("a") as f:
            f.write(f"MAP_ORIGIN = (0, 0)\nMAP_EXTENT = {ext!r}\n")
    elif d_min < 250.0:
        with (code / "fields.py").open("a") as f:
            f.write(f"MAP_ORIGIN = (0, 0)\nMAP_EXTENT = {ext!r}\n")
    return code


def maps_path(seed: int, layer: str) -> Path:
    name = "nightly.npz" if seed == 0 else f"nightly_fakes{N_FAKES}.npz"
    return ROOT / f"round_{seed}" / layer / f"seed_{seed}" / name


def check_map_metadata(folder: Path, truth: dict) -> None:
    """Reuse only maps built with the requested population and simulation mode."""
    saved = json.loads((folder / "truth.json").read_text())["meta"]
    expected = json.loads(json.dumps(truth["meta"]))
    # The legacy simulator predates the explicit orbit label.
    saved.setdefault("orbit_mode", "sun")
    if saved != expected:
        raise SystemExit(f"{folder}: cached simulation differs, use a separate output folder")


def build(d_min: float = 250.0) -> None:
    plans = [p for layer in LAYERS for p in json.loads((raw_dir(layer) / "plan.json").read_text())]
    common = dict(
        field_ra=RA, field_dec=DEC, mjd_ref=REF,
        exp_keys=[p[0] for p in plans],
        mjds=np.array([p[1]["mjd_obs"] for p in plans], dtype=float),
        bands=[p[1]["ifilter"][0] for p in plans],
        mag_range=MAG_RANGE,
        color_mode=T.color_mode,
    )
    for seed in (0, *SEEDS, *T.near_seeds):
        dist = (180.0, 250.0) if seed in T.near_seeds else (float(d_min), 2000.0)
        truth = draw_population(n=N_FAKES if seed else 0, seed=seed, dist_range=dist, **common)
        for layer in LAYERS:
            out = maps_path(seed, layer)
            if out.is_file():
                check_map_metadata(ROOT / f"round_{seed}" / layer, truth)
                continue
            check_disk_reserve(24_000_000_000)
            folder = ROOT / f"round_{seed}" / layer
            code = stage(folder, layer, truth, d_min=d_min)
            args = ["--seed", str(seed)]
            args += ["--fakes-file", str(folder / "fakes_input.json")] if seed else ["--fakes", "0"]
            sec = _run_process(code, args, folder / "process.log", keep_dq7=False)
            if not out.is_file():
                raise RuntimeError(f"no maps written; see {folder / 'process.log'}")
            print(f"round {seed} {layer}: {sec:.0f} s", flush=True)


def load_layers(seed: int) -> list:
    from season_layers import SeasonLayer

    layers = []
    for name in LAYERS:
        with np.load(maps_path(seed, name)) as z:
            mjd = z["mjd"].copy()
            layers.append(SeasonLayer(
                name=name, mjd=mjd, psi=z["psi"], phi=z["phi"], origin_e=0.0, origin_n=0.0,
                pix=float(z["pix"]), season_ids=T.source.season_ids(mjd),
            ))
    return layers


def layer_perms(layers: list) -> list[list[list[int]]]:
    """Night shuffles of the current tile's layers, one list per control run."""
    return T.source.shuffles(layers)


def three_layers(layers: list) -> list:
    """The linker takes exactly three layers. With one other-season map, split it by season."""
    from season_layers import SeasonLayer

    if len(layers) == 3:
        return layers
    first, other = layers
    parts = [first]
    for s in np.unique(other.season_ids):
        m = other.season_ids == s
        parts.append(SeasonLayer(name=f"{other.name}_{s}", mjd=other.mjd[m], psi=other.psi[m], phi=other.phi[m],
                                 origin_e=0.0, origin_n=0.0, pix=other.pix, season_ids=other.season_ids[m]))
    if len(parts) != 3:
        raise ValueError(f"need three layers, got {len(parts)}")
    return parts


def run_v13(layers: list, anti: bool = False, d_min: float = 250.0) -> list[dict]:
    from season_layers import search_5season_v13

    return search_5season_v13(
        three_layers(layers), anti_parallax=anti, tile_ra=RA, tile_dec=DEC, ref_mjd=REF,
        box_e=(-300.0, 300.0), box_n=(-300.0, 300.0), max_seeds=SEEDS_PER_ARCMIN2 * 100,
        d_min=d_min, device="gpu",
    )


def save(name: str, part: str, cands: list[dict], sec: float) -> None:
    path = ROOT / "runs" / name / f"{part}.json"
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(dict(seconds=round(sec, 2), candidates=cands)))
    print(f"{name} {part}: {len(cands)} peaks, best {max((c['score'] for c in cands), default=0):.2f}, {sec:.1f} s",
          flush=True)


def run_single(name: str = "v10_baseline", detector: str = "v10", transform=None) -> None:
    """Ordinary single-season detector on the 2016 layer only.

    transform maps (psi, phi) to new (psi, phi) night by night, before any shuffle.
    """
    from metrics import _en_from_radec, _make_wcs

    work = ROOT / "runs" / name / "work"
    work.mkdir(parents=True, exist_ok=True)
    code = ROOT / "round_0" / "2016" / "code"

    def prepared(seed: int) -> Path:
        if transform is None:
            return maps_path(seed, "2016")
        with np.load(maps_path(seed, "2016")) as z:
            m = {k: z[k] for k in z.files}
        m["psi"], m["phi"] = transform(m["psi"], m["phi"])
        np.savez(work / f"maps_{seed}.npz", **m)
        return work / f"maps_{seed}.npz"

    clean = prepared(0)
    with np.load(clean) as z:
        d = {k: z[k] for k in z.files}
    nx, ny, pix = int(d["nx"]), int(d["ny"]), float(d["pix"])
    w = _make_wcs(RA, DEC, nx, ny, pix)

    def go(part: str, maps: Path, anti: bool = False) -> None:
        path, sec = run_detector(detector, code, maps, work / part, anti_parallax=anti, ref_mjd=REF if anti else None)
        data = json.loads(path.read_text())
        metric = data.get("metric", "score")
        c = data.get("candidates", [])
        en = _en_from_radec(w, nx, ny, pix, np.array([x["ra"] for x in c]), np.array([x["dec"] for x in c])) if c else []
        rows = [dict(score=float(x[metric]), e0=float(e), n0=float(n), dist_au=x["dist_au"], ve=x["v_e"], vn=x["v_n"])
                for x, (e, n) in zip(c, en)]
        if part == "clean":
            (ROOT / "runs" / name / "covered.json").write_text(json.dumps(float(data["boxes"][0]["covered"])))
        save(name, part, rows, sec)

    (ROOT / "runs" / name).mkdir(parents=True, exist_ok=True)
    go("clean", clean)
    go("anti", clean, anti=True)
    for seed in (*SEEDS, *T.near_seeds):
        maps = prepared(seed)
        go(f"fakes_{seed}", maps)
        if transform is not None:
            maps.unlink()
    for i, perm in enumerate(make_derangements(d["mjd"], SHUFFLES, seed=SHUFFLE_SEED)):
        tmp = work / "shuffle.npz"
        np.savez(tmp, **{**d, "psi": d["psi"][perm], "phi": d["phi"][perm]})
        go(f"shuffle_{i}", tmp)
        tmp.unlink()
    if transform is not None:
        clean.unlink()


def run_multi(name: str = "v13_multiseason", transform=None, d_min: float = 250.0) -> None:
    from season_layers import SeasonLayer

    def prepared(seed: int) -> list:
        layers = load_layers(seed)
        for L in layers:
            if transform is not None:
                L.psi, L.phi = transform(L.psi, L.phi)
        return layers

    def go(part: str, layers: list, anti: bool = False) -> None:
        t0 = time.perf_counter()
        cands = run_v13(layers, anti, d_min=d_min)
        save(name, part, cands, time.perf_counter() - t0)

    for seed in (*SEEDS, *T.near_seeds):
        go(f"fakes_{seed}", prepared(seed))
    clean = prepared(0)
    go("clean", clean)
    go("anti", clean, anti=True)
    for i, perms in enumerate(layer_perms(clean)):
        go(f"shuffle_{i}", [
            SeasonLayer(name=L.name, mjd=L.mjd, psi=L.psi[p], phi=L.phi[p], origin_e=0.0, origin_n=0.0,
                        pix=L.pix, season_ids=L.season_ids)
            for L, p in zip(clean, perms)
        ])


def fake_rows(seeds: tuple[int, ...] | None = None, light_time: bool = False) -> list[dict]:
    """Truth for all rounds, with the nights and seasons that really saw each fake.

    truth.json says where a fake is on the reference date. Images show it where it was when its light left, up
    to 2 arcsec away at 180 AU, as far as MATCH_ARCSEC. light_time=True gives the place that images show. Use it
    for every new test; the default only reproduces old reports, which miss some near fakes that were found.
    """
    rows = []
    for seed in SEEDS if seeds is None else seeds:
        base = ROOT / f"round_{seed}"
        seen: dict[int, set[int]] = {}
        for layer in LAYERS:
            for r in json.loads((base / layer / "dq_audit.json").read_text()):
                if int(r["dq"]) == 0:
                    seen.setdefault(int(r["fake_id"]), set()).add(int(np.floor(r["mjd"] - 0.625)))
        for f in json.loads((base / "2016" / "truth.json").read_text())["fakes"]:
            nights = np.array(sorted(seen.get(int(f["id"]), ())))
            in16 = int(((nights >= LO - 1) & (nights <= HI)).sum()) if len(nights) else 0
            seasons = len(set(np.floor((nights - 56800.0) / 365.25).astype(int))) if len(nights) else 0
            late = f["dist_au"] / 173.1446 if light_time else 0.0  # days
            rows.append(dict(seed=seed, id=int(f["id"]), e0=f["e0"] - late * f["ve"], n0=f["n0"] - late * f["vn"], mag_r=f["mag_r"],
                             dist_au=f["dist_au"], color_ri=f["color_ri"], rot_amp=f["rot_amp"],
                             nights_on_ccd=in16, nights_all=len(nights), seasons=seasons))
    return rows


def score(name: str, light_time: bool = False, *, near_out: list | None = None) -> tuple[list[dict], dict]:
    folder = ROOT / "runs" / name

    def cands(part: str) -> list[dict]:
        return json.loads((folder / f"{part}.json").read_text())["candidates"]

    rows, near = fake_rows(light_time=light_time), fake_rows(T.near_seeds, light_time)
    found = {seed: cands(f"fakes_{seed}") for seed in (*SEEDS, *T.near_seeds)}
    for f in (*rows, *near):
        best = max((c["score"] for c in found[f["seed"]]
                    if np.hypot(c["e0"] - f["e0"], c["n0"] - f["n0"]) < MATCH_ARCSEC), default=None)
        f["best_score"] = f["best_track_score"] = best
    ctrl = [c["score"] for p in ["anti"] + [f"shuffle_{i}" for i in range(SHUFFLES)] for c in cands(p)]
    covered = json.loads((ROOT / "runs" / "v10_baseline" / "covered.json").read_text())
    area = (1 + SHUFFLES) * covered * BOX_AREA_DEG2
    clean = [c["score"] for c in cands("clean")]
    ops, near_ops = {}, {}
    for op, target in OPS:
        thr, far, n = far_threshold(ctrl, area, target)
        above = sum(s > thr for s in clean)
        ops[op] = _summarize_pooled_op(rows, thr, far, n, above)
        if near:
            near_ops[op] = _summarize_pooled_op(near, thr, far, n, above)
    seconds = json.loads((folder / "clean.json").read_text())["seconds"]
    rep = dict(ctrl_area_deg2=round(area, 3), seconds_per_tile=seconds, operating_points=ops)
    if near:
        rep["near_180_250"] = near_ops
        if near_out is None:
            (folder / "fakes_near.json").write_text(json.dumps(near))
        else:
            near_out.extend(near)
    return rows, rep


NAMES = ("v10_baseline", "v13_multiseason", "v10_local", "v13_local")
CRITERIA = {
    "deeper_than_single": "v13_local finds more fakes than v10_baseline at far_5, one-sided paired p < 0.05",
    "useful_depth": "v13_local is at least 0.10 mag deeper (m50) than v10_baseline at far_5",
    "noise_step_helps_or_is_harmless": "v13_local finds at most 3 fewer fakes than v13_multiseason at far_5 and at zero_ctrl "
                                      "(repeat GPU runs differ by about 1 fake in 150)",
    "clean_sky": "v13_local has at most one clean-sky peak above its far_5 cutoff",
}


CRITERIA_D180 = {
    "deeper_than_single": "v13_d180 finds more fakes than v10_baseline at far_5, one-sided paired p < 0.05",
    "useful_depth": "v13_d180 is at least 0.10 mag deeper (m50) than v10_baseline at far_5",
    "clean_sky": "v13_d180 has at most one clean-sky peak above its far_5 cutoff",
    "note": "Judged on the 250-2000 AU fakes, the range both searches cover. "
            "The 180-250 AU rounds are reported and do not affect the verdict.",
}


def searches() -> tuple[str, ...]:
    """Versions that must have run before a verdict is given."""
    return NAMES if T.new == "v13_local" else ("v10_baseline", T.new)


def protocol() -> dict:
    files = [*sorted((REPO_ROOT / "scripts" / "decam_multi_season").glob("*/*")),
             *(REPO_ROOT / "scripts" / "common" / n for n in ("orbits.py", "psf_stamps.py", "kbo_colors.json")),
             *sorted((REPO_ROOT / "scripts" / "common" / "v9" / "code").glob("*")),
             *sorted((REPO_ROOT / "scripts" / "common").glob("v10_*")), *sorted((REPO_ROOT / "scripts" / "common").glob("fast_stack.py"))]
    return dict(
        tile=f"{T.field}/{TILE}", seeds=list(SEEDS), fakes_per_seed=N_FAKES, mag_range=list(MAG_RANGE), shuffles=SHUFFLES,
        shuffle_seed=SHUFFLE_SEED, match_arcsec=MATCH_ARCSEC, searches=list(searches()),
        criteria=CRITERIA if T.new == "v13_local" else CRITERIA_D180,
        **(dict(near_seeds=list(T.near_seeds), d_min=T.d_min) if T.near_seeds else {}),
        sha256={str(f.relative_to(REPO_ROOT)): hashlib.sha256(f.read_bytes()).hexdigest()
                for f in files if f.suffix in (".py", ".c", ".m", ".metal")},
    )


def freeze() -> None:
    path = ROOT / "freeze.json"
    if path.exists() or not T.frozen:
        raise SystemExit("already frozen, or not a validation tile")
    ROOT.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(protocol(), indent=1))
    print(f"froze {path}")


def check_frozen() -> None:
    if T.frozen and json.loads((ROOT / "freeze.json").read_text()) != json.loads(json.dumps(protocol())):
        raise SystemExit("code or protocol changed since the freeze")


def verdict(out: dict) -> dict:
    d = {n: r["operating_points"] for n, r in out["detectors"].items()}
    new, base = d[T.new], d["v10_baseline"]
    hits = lambda x, op: x[op]["overall"]["hits"]  # noqa: E731
    checks = dict(
        deeper_than_single=hits(new, "far_5") > hits(base, "far_5") and new["far_5"]["p"] < 0.05,
        useful_depth=new["far_5"]["m50"] - base["far_5"]["m50"] >= 0.10,
        clean_sky=new["far_5"]["clean_above"] <= 1,
    )
    if T.new == "v13_local":
        plain = d["v13_multiseason"]
        checks["noise_step_helps_or_is_harmless"] = all(hits(new, op) >= hits(plain, op) - 3 for op in ("far_5", "zero_ctrl"))
    return dict(checks=checks, passed=all(checks.values()))


def report(names: tuple[str, ...] = ("v10_baseline", "v13_multiseason")) -> dict:
    scored = {n: score(n) for n in names}
    base_rows, base = scored[names[0]]
    out = dict(tile=f"{T.field}/{TILE}", fakes=len(base_rows), detectors={})
    for n, (rows, rep) in scored.items():
        for op, _ in OPS:
            a = [f["best_score"] is not None and f["best_score"] > base["operating_points"][op]["threshold"] for f in base_rows]
            b = [f["best_score"] is not None and f["best_score"] > rep["operating_points"][op]["threshold"] for f in rows]
            gained, lost = sum(y and not x for x, y in zip(a, b)), sum(x and not y for x, y in zip(a, b))
            p = binomtest(gained, gained + lost, 0.5, alternative="greater").pvalue if gained + lost else 1.0
            rep["operating_points"][op] |= dict(gained=gained, lost=lost, p=float(p))
        out["detectors"][n] = rep
        (ROOT / "runs" / n / "fakes.json").write_text(json.dumps(rows))
    if set(searches()) <= set(names):
        out["verdict"] = verdict(out)
    (ROOT / "report.json").write_text(json.dumps(out, indent=1))
    print(f"{out['tile']}: {out['fakes']} fakes, controls {base['ctrl_area_deg2']} deg2")
    for op, _ in OPS:
        for n, rep in out["detectors"].items():
            o = rep["operating_points"][op]
            print(f"{op:10s}{n:18s} thr {o['threshold']:6.3f}  ctrl {o['ctrl_fp']:2d}  clean {o['clean_above']:2d}  "
                  f"hits {o['overall']['hits']:3d}  m50 {o['m50']}  +{o['gained']} -{o['lost']} p={o['p']:.2g}")
    for n, rep in out["detectors"].items():
        for op, o in rep.get("near_180_250", {}).items():
            print(f"180-250 AU {op:10s}{n:18s} hits {o['overall']['hits']:3d}/{o['overall']['total']}  m50 {o['m50']}")
    if "verdict" in out:
        print(json.dumps(out["verdict"], indent=1))
    return out


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("action", choices=("freeze", "build", "run", "report"))
    ap.add_argument("--tile", choices=sorted(TILES), default="e1")
    ap.add_argument("--local", action="store_true", help="apply local_noise.py to the maps first")
    ap.add_argument("--dmin", type=float, default=250.0, help="minimum distance searched in AU (default 250)")
    args = ap.parse_args()
    action = args.action
    use(args.tile)
    if action == "build" and args.dmin != 250.0:
        ROOT = BENCH / f"{T.folder}_d{int(round(args.dmin))}"
    if action != "freeze":
        check_frozen()
    if action == "freeze":
        freeze()
    elif action == "build":
        build(d_min=args.dmin)
    elif action == "run" and T.new != "v13_local":
        if T.frozen and (ROOT / "runs").exists():
            raise SystemExit("this validation has already been run; it runs once")
        run_single()
        run_multi(T.new, d_min=T.d_min)
    elif action == "run" and args.dmin != 250.0:
        tag = f"v13_d{int(round(args.dmin))}" + ("_local" if args.local else "")
        if args.local:
            from local_noise import normalize_local

            run_multi(tag, transform=normalize_local, d_min=args.dmin)
        else:
            run_multi(tag, d_min=args.dmin)
    elif action == "run" and args.local:
        from local_noise import normalize_local

        run_single("v10_local", transform=normalize_local)
        run_multi("v13_local", transform=normalize_local)
    elif action == "run":
        run_single()
        run_multi()
    else:
        runs_dir = ROOT / "runs"
        found = [n for n in NAMES if (runs_dir / n / f"shuffle_{SHUFFLES - 1}.json").is_file()]
        if runs_dir.is_dir():
            for p in sorted(runs_dir.iterdir()):
                if p.is_dir() and p.name not in NAMES and (p / f"shuffle_{SHUFFLES - 1}.json").is_file():
                    found.append(p.name)
        report(tuple(found))
