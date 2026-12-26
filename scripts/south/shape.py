"""Backfills NSC DR2 morphology columns (`class_star`, `asemi`, `bsemi`, `kron_radius`) as sidecar files.

    .venv/bin/python -B -m scripts.south.shape probe
    .venv/bin/python -B -m scripts.south.shape fetch develop_a east west milky_way_both
    .venv/bin/python -B -m scripts.south.shape join develop_a east west milky_way_both

Queries go to Astro Data Lab as plain sky boxes (never lead coordinates). Downloaded per-tile parquet files live under
`data/south_dwarf/shape_tiles/<area_name>/`, calibration stars in `<stars_patch>/stars_shape.parquet`, and row-aligned
sidecars in `data/south_dwarf/<area_name>/shape.parquet` matching `clean.parquet` without modifying existing files.
"""
from __future__ import annotations

import argparse
import json
import math
import shutil
import threading
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np
import pandas as pd
import pyarrow.parquet as pq

from scripts.south import area as A
from scripts.south import catalogue as C
from scripts.south import coverage as V
from scripts.south import detections as D
from scripts.south import plane as P

SHAPE_COLS = ("class_star", "asemi", "bsemi", "kron_radius")
QUERY_COLS = "m.exposure,m.ra,m.dec,m.class_star,m.asemi,m.bsemi,m.kron_radius"
TILES_ROOT = C.OUT / "shape_tiles"
STREAMS = 10
ROW_BYTES = 65              # estimated CSV bytes per row
MOST_BYTES = 1.0e9          # cumulative CSV byte cap across a fetch run
LEAST_FREE = 20e9           # bytes, project minimum free disk
MAX_RA = 1.8                # deg, split boxes wider than this
MAX_DEC = 1.5               # deg, split boxes taller than this
TARGET_RA = 1.2             # deg
TARGET_DEC = 1.0            # deg
NOISY_RADIUS = 1.8          # deg from tile centre to include noisy exposure in NOT IN (...)

Box = tuple[float, float, float, float]


def area_of(name: str) -> A.Area:
    if name == "develop_a":
        return A.plane_area("develop_a")
    if name == "east":
        return A.east_area()
    if name == "west":
        return A.west_area()
    if name == "milky_way_both":
        return A.plane_area("both")
    if name == "milky_way":
        return A.plane_area("search")
    raise ValueError(f"unknown area: {name}")


def bright_sql(name: str) -> str:
    return P.BRIGHT if name in ("develop_a", "milky_way", "milky_way_both") else C.BRIGHT


def tile_dir(name: str) -> Path:
    if name == "milky_way":
        return TILES_ROOT / "milky_way_both"
    return TILES_ROOT / area_of(name).name


def split_box(box: Box, max_ra: float = MAX_RA, max_dec: float = MAX_DEC,
              target_ra: float = TARGET_RA, target_dec: float = TARGET_DEC) -> list[Box]:
    """Splits a sky box into an even sub-grid when wider than max_ra or taller than max_dec."""
    r0, r1, d0, d1 = box
    n_ra = max(1, math.ceil((r1 - r0) / target_ra)) if (r1 - r0) > max_ra else 1
    n_dec = max(1, math.ceil((d1 - d0) / target_dec)) if (d1 - d0) > max_dec else 1
    dr, dd = (r1 - r0) / n_ra, (d1 - d0) / n_dec
    return [
        (r0 + i * dr, r0 + (i + 1) * dr if i + 1 < n_ra else r1,
         d0 + j * dd, d0 + (j + 1) * dd if j + 1 < n_dec else d1)
        for i in range(n_ra)
        for j in range(n_dec)
    ]


def area_boxes(area: A.Area) -> list[Box]:
    """Unique sub-boxes covering every box in `area.boxes`."""
    seen: set[tuple[int, int, int, int]] = set()
    out: list[Box] = []
    for box in area.boxes:
        for sub in split_box(box):
            key = tuple(round(x * 1_000_000) for x in sub)
            if key not in seen:
                seen.add(key)
                out.append(sub)
    return out


def tile_path(folder: Path, box: Box) -> Path:
    r0, r1, d0, d1 = box
    return folder / f"s_{r0:.4f}_{r1:.4f}_{d0:.4f}_{d1:.4f}.parquet"


def noisy_near(box: Box, bad_df: pd.DataFrame, radius: float = NOISY_RADIUS, most: int = 80) -> list[str]:
    if not len(bad_df):
        return []
    rc, dc = (box[0] + box[1]) / 2, (box[2] + box[3]) / 2
    half_diag = math.hypot((box[1] - box[0]) * math.cos(math.radians(dc)), box[3] - box[2]) / 2
    sep = V.apart(bad_df["ra"].to_numpy(), bad_df["dec"].to_numpy(), rc, dc)
    mask = sep < radius + half_diag
    if not mask.any():
        return []
    sub = bad_df.loc[mask]
    if len(sub) > most:
        if "nmeas" in sub.columns:
            sub = sub.assign(_n=sub["nmeas"].fillna(0)).sort_values("_n", ascending=False).head(most)
        else:
            sub = sub.assign(_s=sep[mask]).sort_values("_s", ascending=True).head(most)
    return sorted(sub["exposure"].tolist())


def build_sql(box: Box, bright: str, bad_exposures: list[str] = (), *, three_way: bool = True) -> str:
    """Builds the plain-sky-box SQL query for shape columns."""
    not_in = ""
    if bad_exposures:
        quoted = ",".join(f"'{e}'" for e in bad_exposures)
        not_in = f" and m.exposure not in ({quoted})"
    if three_way:
        return (
            f"select {QUERY_COLS} from nsc_dr2.object o "
            f"join nsc_dr2.meas m on m.objectid=o.id "
            f"join nsc_dr2.exposure e on e.exposure=m.exposure "
            f"where {C.inside(box, 'o')} and {C.ONE_NIGHT} and {bright} "
            f"and {C.GOOD.replace('exptime', 'e.exptime').replace('instrument', 'e.instrument').replace('filter', 'e.filter')} "
            f"and m.flags<4 and m.fwhm>=0.59*e.fwhm and m.fwhm<=2.01*e.fwhm{not_in}"
        )
    return (
        f"select {QUERY_COLS} from nsc_dr2.object o "
        f"join nsc_dr2.meas m on m.objectid=o.id "
        f"where {C.inside(box, 'o')} and {C.ONE_NIGHT} and {bright} "
        f"and m.flags<4 and m.fwhm>=0.4 and m.fwhm<=4.5{not_in}"
    )


def noisy_table(area: A.Area) -> pd.DataFrame:
    bad = D.noisy(area)
    if not bad:
        return pd.DataFrame(columns=["exposure", "ra", "dec", "nmeas"])
    e = V.all_exposures(area)[["exposure", "ra", "dec", "nmeas"]].drop_duplicates("exposure")
    return e[e["exposure"].isin(bad)].reset_index(drop=True)


def probe() -> None:
    """Times one tile of east and one of milky_way_both to verify the 3-way SQL join."""
    for name in ("east", "milky_way_both"):
        area = area_of(name)
        box = area_boxes(area)[0]
        bad = noisy_near(box, noisy_table(area))
        for three_way in (True, False):
            sql = build_sql(box, bright_sql(name), bad, three_way=three_way)
            t0 = time.monotonic()
            try:
                df = C.query(sql, tries=1)
                dt = time.monotonic() - t0
                nulls = {c: int(df[c].isna().sum()) for c in SHAPE_COLS}
                print(
                    f"probe {name} three_way={three_way}: {len(df):,d} rows, {dt:.1f} s, "
                    f"bad_excl={len(bad)}, nulls={nulls}",
                    flush=True,
                )
                if three_way and dt < 45.0:
                    break
            except Exception as exc:
                dt = time.monotonic() - t0
                print(f"probe {name} three_way={three_way} FAILED in {dt:.1f} s: {str(exc)[:200]}", flush=True)


def fetch_stars(area: A.Area, seen_stars: set[str]) -> float:
    """Downloads stars_shape.parquet for area.stars_from if not already done."""
    src = area.stars_from
    if src.name in seen_stars:
        return 0.0
    seen_stars.add(src.name)
    out = C.OUT / src.name / "stars_shape.parquet"
    if out.is_file():
        print(f"stars {src.name}: kept {out.stat().st_size / 1e6:.2f} MB", flush=True)
        return 0.0
    side = A.PLANE_STARS if src.name == "develop_a" else C.STAR_BOX
    d = side / 2
    wide = d / math.cos(math.radians(src.dec))
    box = (src.ra - wide, src.ra + wide, src.dec - d, src.dec + d)
    sql = (
        f"select {C.MEASURED},o.ra as ora,o.dec as odec,o.ndet,o.deltamjd,"
        f"o.gmag,o.rmag,o.imag,o.zmag,o.vrmag "
        f"from nsc_dr2.object o join nsc_dr2.meas m on m.objectid=o.id "
        f"where {C.inside(box, 'o')} and o.deltamjd>100 and o.ndet>=3"
    )
    note = C.keep(out, lambda: C.query(sql))
    rows = pq.ParquetFile(out).metadata.num_rows
    print(f"stars {note} ({rows:,d} rows)", flush=True)
    return rows * 170.0


def fetch_areas(names: list[str], *, three_way: bool = True, most_bytes: float = MOST_BYTES, streams: int = STREAMS) -> None:
    spent = 0.0
    lock = threading.Lock()
    seen_stars: set[str] = set()
    t_start = time.monotonic()

    for name in names:
        area = area_of(name)
        folder = tile_dir(name)
        folder.mkdir(parents=True, exist_ok=True)
        spent += fetch_stars(area, seen_stars)
        boxes = area_boxes(area)
        bad_df = noisy_table(area)
        bright = bright_sql(name)
        existing_rows = sum(
            pq.ParquetFile(tile_path(folder, b)).metadata.num_rows
            for b in boxes if tile_path(folder, b).is_file()
        )
        spent += existing_rows * ROW_BYTES
        print(f"fetch {name}: {len(boxes)} boxes, {len(bad_df)} noisy exp, existing~{existing_rows * ROW_BYTES / 1e6:.1f} MB", flush=True)

        done_count = [0]

        def one(box: Box) -> str:
            nonlocal spent
            path = tile_path(folder, box)
            if path.is_file():
                return "kept"
            with lock:
                if spent > most_bytes - streams * 10e6:
                    return "over budget"
            if shutil.disk_usage(C.OUT).free < LEAST_FREE:
                return "disk nearly full"
            bad = noisy_near(box, bad_df)
            sql = build_sql(box, bright, bad, three_way=three_way)
            try:
                C.keep(path, lambda: C.query(sql))
            except Exception as exc:
                print(f"{name}/{path.name} FAILED: {str(exc)[:180]}", flush=True)
                return "failed"
            rows = pq.ParquetFile(path).metadata.num_rows
            with lock:
                spent += rows * ROW_BYTES
                done_count[0] += 1
                if done_count[0] % 25 == 0 or done_count[0] <= 3:
                    print(
                        f"  {name}: +{done_count[0]} fetched ({path.name}: {rows:,d} rows), "
                        f"est {spent / 1e6:.1f} MB total, {time.monotonic() - t_start:.0f} s",
                        flush=True,
                    )
            return "fetched"

        with ThreadPoolExecutor(streams) as pool:
            ends = list(pool.map(one, boxes))
        summary = {k: ends.count(k) for k in sorted(set(ends))}
        print(f"fetch {name} done: {json.dumps(summary)} (est {spent / 1e6:.1f} MB total)", flush=True)
        if summary.get("over budget"):
            raise SystemExit(f"stopped at budget cap ({most_bytes / 1e6:.0f} MB)")


def join_frames(clean: pd.DataFrame, tile_paths: list[Path], *, min_match: float = 0.999) -> tuple[pd.DataFrame, float]:
    """Matches shape tiles onto `clean` by exact (exposure, ra, dec), preserving exact row order."""
    clean_keys = clean[["exposure", "ra", "dec"]].copy()
    clean_keys["_row"] = np.arange(len(clean_keys), dtype=np.int64)
    # Build lookup set of exposures present in clean.parquet to shrink streamed batches
    wanted_exp = set(clean_keys["exposure"].unique().tolist())

    out = np.full((len(clean_keys), len(SHAPE_COLS)), np.nan, dtype=np.float32)
    matched = np.zeros(len(clean_keys), dtype=bool)
    indexed = clean_keys.set_index(["exposure", "ra", "dec"])["_row"]
    # If clean.parquet itself had duplicates on (exposure, ra, dec), handle via merge
    has_dup = bool(indexed.index.duplicated().any())

    for path in tile_paths:
        pf = pq.ParquetFile(path)
        for batch in pf.iter_batches(batch_size=300_000, columns=["exposure", "ra", "dec", *SHAPE_COLS]):
            df = batch.to_pandas()
            if not len(df):
                continue
            df = df[df["exposure"].isin(wanted_exp)]
            if not len(df):
                continue
            df = df.drop_duplicates(["exposure", "ra", "dec"])
            if has_dup:
                m = clean_keys.merge(df, on=["exposure", "ra", "dec"], how="inner")
                if len(m):
                    rows = m["_row"].to_numpy()
                    out[rows] = m[list(SHAPE_COLS)].to_numpy(dtype=np.float32)
                    matched[rows] = True
            else:
                idx = pd.MultiIndex.from_frame(df[["exposure", "ra", "dec"]])
                pos = indexed.index.get_indexer(idx)
                hit = pos >= 0
                if hit.any():
                    rows = indexed.to_numpy()[pos[hit]]
                    out[rows] = df.loc[hit, list(SHAPE_COLS)].to_numpy(dtype=np.float32)
                    matched[rows] = True

    rate = float(matched.mean()) if len(matched) else 1.0
    result = pd.DataFrame(out, columns=list(SHAPE_COLS))
    if rate < min_match:
        raise RuntimeError(f"shape match rate {rate:.4%} below required {min_match:.4%} ({int((~matched).sum())} unmatched of {len(matched)})")
    return result, rate


def join_area(name: str, *, min_match: float = 0.999) -> None:
    area = area_of(name)
    clean_path = C.OUT / area.name / "clean.parquet"
    if not clean_path.is_file():
        print(f"join {name}: skipped (no {clean_path})", flush=True)
        return
    folder = tile_dir(name)
    paths = sorted(folder.glob("s_*.parquet"))
    if not paths:
        raise FileNotFoundError(f"no shape tiles found in {folder}")
    t0 = time.monotonic()
    clean = pd.read_parquet(clean_path, columns=["exposure", "ra", "dec"])
    shape_df, rate = join_frames(clean, paths, min_match=min_match)
    out_path = C.OUT / area.name / "shape.parquet"
    tmp = out_path.with_suffix(".part")
    shape_df.to_parquet(tmp, index=False)
    tmp.rename(out_path)
    stats = {
        c: {
            "non_null": int(shape_df[c].notna().sum()),
            "min": round(float(np.nanmin(shape_df[c].to_numpy())), 4),
            "med": round(float(np.nanmedian(shape_df[c].to_numpy())), 4),
            "max": round(float(np.nanmax(shape_df[c].to_numpy())), 4),
        }
        for c in SHAPE_COLS
    }
    print(
        f"join {name} -> {out_path} ({out_path.stat().st_size / 1e6:.2f} MB): "
        f"{len(shape_df):,d} rows, match={rate:.4%}, {time.monotonic() - t0:.1f} s\n  stats={json.dumps(stats)}",
        flush=True,
    )


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("step", choices=("probe", "fetch", "join"))
    ap.add_argument("areas", nargs="*", help="develop_a east west milky_way_both milky_way")
    ap.add_argument("--two-way", action="store_true", help="use 2-way object+meas join instead of 3-way with exposure")
    ap.add_argument("--most-gb", type=float, default=MOST_BYTES / 1e9, help="CSV budget cap in GB")
    ap.add_argument("--min-match", type=float, default=0.999, help="minimum match rate for join")
    a = ap.parse_args()
    if a.step == "probe":
        probe()
    elif a.step == "fetch":
        if not a.areas:
            ap.error("fetch requires at least one area")
        fetch_areas(a.areas, three_way=not a.two_way, most_bytes=a.most_gb * 1e9)
    else:
        if not a.areas:
            ap.error("join requires at least one area")
        for name in a.areas:
            join_area(name, min_match=a.min_match)


if __name__ == "__main__":
    main()
