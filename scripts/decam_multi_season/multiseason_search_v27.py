"""Night search with the v27 "three" fast search and production v33_field blocked-strip builder.

    V10_DEVICE=metal .venv/bin/python -B scripts/decam_multi_season/multiseason_search_v27.py TILE [TILE...]
    V10_DEVICE=metal .venv/bin/python -B scripts/decam_multi_season/multiseason_search_v27.py --field c1
    V10_DEVICE=metal .venv/bin/python -B scripts/decam_multi_season/multiseason_search_v27.py --mode tile TILE...
    V10_DEVICE=metal .venv/bin/python -B scripts/decam_multi_season/multiseason_search_v27.py --mode v33 --field e1 t+03+03 t+00+01

Local images only; results in data/decam_multi_season/multiseason_v27/.

v27_three is the v17_fast night search with the exact v23 anchor scan, the v26 motion bank and three-plane linker,
and v27's three distance-banded anchor shortlists (v27_bands.ARMS["three"]). Against exact v23 on fresh tiles it
found 2.2% more 250-2,000 AU fakes and 97.8% of the 180-250 AU fakes, about 5x faster (10x against v17).
Its evaluation (plans/v32_three_evaluation.json) failed the frozen speed criterion (median 4.95x < 5x). On
19 December 2026 the user made an explicit exception and chose it anyway; see plans/v27_three_exception.json.

v33_field (v22 blocked-strip streaming + v27_three) passed validation (validate_v33_field, 2 tiles) and
evaluation (evaluate_v33_field, 3 tiles; pooled 2,084 -> 2,079 main and 1,981 -> 1,972 near of 3,000 fakes),
and was approved for production 3-season map building on 20 December 2026. In default --mode auto, multi-tile
3-season runs (or --field runs where all selected tiles are 3-season) use v33_field; single tiles and
non-3-season tiles use the per-tile v20 streaming worker.
"""
from __future__ import annotations

import argparse
from collections import defaultdict
import json
import os
from pathlib import Path
import sys
import time
from unittest.mock import patch

import numpy as np

HERE = Path(__file__).resolve().parent
if str(HERE) not in sys.path:
    sys.path.insert(0, str(HERE))
OUTPUT = HERE.parents[1] / "data" / "decam_multi_season" / "multiseason_v27"


def _check_not_e2(name: str) -> None:
    if name.strip().lower() == "e2" or name.strip().lower().startswith("e2_"):
        raise SystemExit("field E2 is sealed")


def partition_work(
    rows_by_key: dict[str, dict],
    requested_keys: list[str],
    *,
    mode: str = "auto",
    field: str | None = None,
) -> tuple[dict[str, list[dict]], list[str]]:
    """Resolve requested tiles/field into (v33_groups, per_tile_keys)."""
    if mode not in ("auto", "v33", "tile"):
        raise ValueError(f"unknown mode: {mode!r}")
    if field is not None:
        field = field.strip().lower()
        _check_not_e2(field)

    if field and not requested_keys:
        keys = [k for k, r in rows_by_key.items() if r["field"].lower() == field]
        if not keys:
            raise SystemExit(f"no planned tiles found for field {field!r}")
    elif field and requested_keys:
        keys = []
        for raw_key in requested_keys:
            _check_not_e2(raw_key)
            key = raw_key if raw_key in rows_by_key else f"{field}_{raw_key}"
            if key not in rows_by_key:
                raise SystemExit(f"unknown tile {raw_key!r} in plan")
            if rows_by_key[key]["field"].lower() != field:
                raise SystemExit(f"tile {key!r} does not belong to field {field!r}")
            keys.append(key)
    else:
        keys = []
        for raw_key in requested_keys:
            _check_not_e2(raw_key)
            if raw_key not in rows_by_key:
                raise SystemExit(f"unknown tile {raw_key!r} in plan")
            keys.append(raw_key)

    # Deduplicate while preserving order
    keys = list(dict.fromkeys(keys))
    if not keys:
        return {}, []

    if mode == "tile":
        return {}, keys

    if mode == "v33":
        groups: dict[str, list[dict]] = defaultdict(list)
        for key in keys:
            row = rows_by_key[key]
            if row["seasons"] != 3:
                raise SystemExit(f"v33_field requires 3-season tiles; got {key} ({row['seasons']} seasons)")
            groups[row["field"].lower()].append(row)
        return dict(groups), []

    # mode == "auto"
    by_field_season: dict[tuple[str, int], list[tuple[str, dict]]] = defaultdict(list)
    for key in keys:
        row = rows_by_key[key]
        by_field_season[(row["field"].lower(), row["seasons"])].append((key, row))

    v33_groups: dict[str, list[dict]] = {}
    tile_keys: list[str] = []
    for (fname, seasons), items in by_field_season.items():
        if seasons == 3 and (len(items) >= 2 or (field == fname and all(rows_by_key[k]["seasons"] == 3 for k in keys))):
            v33_groups[fname] = [r for _, r in items]
        else:
            tile_keys.extend(k for k, _ in items)
    return v33_groups, tile_keys


def _add_plan_ccds(target: dict, raw: Path, rows: list, *, drop_keys: set[str] = frozenset()) -> None:
    for key, im, mask, chips in rows:
        if key in drop_keys:
            continue
        a, b, paths = target.setdefault(key, (im, mask, {}))
        if (a, b) != (im, mask):
            raise ValueError(f"inconsistent exposure metadata for {key}")
        for _, chip in chips:
            p = (raw / f"{key}_{chip}_img.fits").resolve(strict=True)
            if paths.setdefault(chip, p) != p:
                raise ValueError(f"conflicting CCD path for {key}_{chip}")


def _write_result_atomic(path: Path, data: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(".part")
    tmp.write_text(json.dumps(data, indent=1, allow_nan=False) + "\n")
    tmp.replace(path)


def run_v33_field(field_name: str, rows: list[dict], output: Path = OUTPUT) -> list[dict]:
    """Search 3-season tiles of one field via production v33_field blocked-strip streaming."""
    field_name = field_name.lower()
    _check_not_e2(field_name)
    for row in rows:
        if row["field"].lower() != field_name:
            raise ValueError(f"mixed field {row['field']} in {field_name} group")
        if row["seasons"] != 3:
            raise ValueError(f"v33_field requires 3-season tiles; got {row['field']}_{row['tile']} ({row['seasons']})")

    cached: list[dict] = []
    pending: list[dict] = []
    for row in rows:
        out_file = output / f"{field_name}_{row['tile']}" / "result.json"
        if out_file.is_file():
            cached.append(json.loads(out_file.read_text()))
        else:
            pending.append(row)
    if not pending:
        return cached

    import v22_field
    import v33_field
    from v21_compare import parallax

    with v33_field.engine() as (night, worker):
        adj_name, adj_plan, adj_raw = night.E1_15_17 if field_name == "e1" else night.OTHERS[field_name][0]
        raw_sources = [str(night.home(field_name) / r["tile"] / "raw") for r in pending]
        wide_raw_dir = night.DATA / adj_raw
        sources = [*raw_sources, str(wide_raw_dir)]
        cache = night.Cache()
        missing = [f for f in cache.files(sources, known=True) if not (cache.root / f).is_file()]
        if missing:
            raise FileNotFoundError(f"missing {len(missing)} local input files for {field_name} (first: {missing[0]})")
        night.check_disk_reserve(24_000_000_000)

        with night.images(*sources):
            anchor: dict = {}
            for row in pending:
                raw_dir = night.home(field_name) / row["tile"] / "raw"
                _add_plan_ccds(anchor, raw_dir, json.loads((raw_dir / "plan.json").read_text()))

            wide_doc = json.loads((night.DATA / adj_plan).read_text())
            wide_entries = wide_doc["plan"] if isinstance(wide_doc, dict) else wide_doc
            drop = {v22_field.WIDE_DROP} if field_name == "c2" else frozenset()
            wide: dict = {}
            for entry in wide_entries:
                key, im, mask, chips = entry
                if key in drop:
                    continue
                if chips:
                    _add_plan_ccds(wide, wide_raw_dir, [entry])
                else:
                    found_chips = {
                        p.name.split("_")[3]: p.resolve(strict=True)
                        for p in sorted(wide_raw_dir.glob(f"{key}_*_img.fits"))
                    }
                    if found_chips:
                        a, b, paths = wide.setdefault(key, (im, mask, {}))
                        if (a, b) != (im, mask):
                            raise ValueError(f"inconsistent exposure metadata for {key}")
                        paths.update(found_chips)

            centre, pad = v33_field.field.layout([(r["ra"], r["dec"]) for r in pending])
            plans = {"2016": anchor, adj_name: wide}
            with patch.object(v33_field.field, "union", lambda name, _rows: plans[name]):
                layers = [v33_field.blocks.BlockLayer(name, pending, centre, pad) for name in ("2016", adj_name)]

            by_tile = {r["tile"]: r for r in pending}
            results: list[dict] = []

            def visit(tile: str, maps, load) -> dict:
                t_start = time.time()
                row = by_tile[tile]
                local = row["ra"], row["dec"]
                tile_dir = output / f"{field_name}_{tile}"
                night.use(row, folder=str(tile_dir))
                cfg = night.CFG
                masked, mask_stats = night.mask_static_residuals(
                    list(maps),
                    z_thr=cfg.static_z_thr,
                    dilate_px=cfg.static_dilate_px,
                    var_slack=cfg.static_var_slack,
                    in_place=True,
                )
                perms_all = night.t5.layer_perms(masked)
                with parallax(local, centre):
                    cands, thr, info = night.fast_search(row, masked, perms_all)
                    mjd = np.concatenate([L.mjd for L in maps])
                    passed = night.merge([c for c in cands if thr is not None and c["score"] > thr], mjd)
                    if passed:
                        clean = [p[0] for p in load()]
                        passed = [
                            night.look(c, clean, output / "cutouts" / f"{field_name}_{tile}_{i}.png")
                            for i, c in enumerate(passed)
                        ]
                found = v33_field.localize(passed, local, centre)
                res = dict(
                    row,
                    builder="v33_field",
                    cutoff=None if thr is None else round(float(thr), 3),
                    mask_stats=mask_stats,
                    **info,
                    best=round(max((c["score"] for c in cands), default=0.0), 3),
                    found=found,
                    seconds=round(time.time() - t_start, 1),
                )
                _write_result_atomic(tile_dir / "result.json", res)
                results.append(res)
                print(
                    f"{field_name}_{tile} [v33_field] {info['controls_run']} controls, "
                    f"{len(found)} detections, {res['seconds']} s",
                    flush=True,
                )
                return {k: info[k] for k in ("controls_run", "early_stopped") if k in info}

            v33_field.stream(layers, list(by_tile), worker, output, visit)
    return cached + results


def main(
    tiles: list[str],
    output: Path = OUTPUT,
    *,
    mode: str = "auto",
    field: str | None = None,
) -> None:
    if os.environ.get("V10_DEVICE") != "metal":
        raise SystemExit("V10_DEVICE=metal required")
    if os.environ.get("V24_LIBRARY", "v23") != "v23":
        raise SystemExit("v27_three needs the v23 anchor library")
    import v26_bench
    import v27_bands
    from v20_builder import Builder  # byte-identical maps to the v17_fast worker (bench/v20_parity, v20_stream)

    import multiseason_search_v17 as night

    rows_by_key = {f"{r['field']}_{r['tile']}": r for r in json.loads((night.HOME / "tiles.json").read_text())}
    v33_groups, tile_keys = partition_work(rows_by_key, tiles, mode=mode, field=field)

    for fname, group_rows in v33_groups.items():
        run_v33_field(fname, group_rows, output=output)

    if tile_keys:
        dev = v26_bench.configure()  # installs v23, the v26 bank and linker, and rejects any CPU anchor fallback
        setting = v27_bands.ARMS["three"]
        with dev.knobs(setting), v27_bands.enabled(setting):
            dev.night.run_fast(tile_keys, output=output, builder_class=Builder)


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("tiles", nargs="*", help="tile keys (e.g. e1_t-04+02) or bare tile names with --field")
    ap.add_argument("--field", default=None, help="select planned tiles in this field (e.g. c1, e1, x3)")
    ap.add_argument("--mode", choices=("auto", "v33", "tile"), default="auto", help="map builder mode (default: auto)")
    ap.add_argument("--output", type=Path, default=OUTPUT, help="output directory")
    args = ap.parse_args()
    if not args.tiles and not args.field:
        ap.error("provide at least one tile or --field")
    main(args.tiles, output=args.output, mode=args.mode, field=args.field)
