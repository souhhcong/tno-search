"""Fake-recovery check of the search_x2 port on one Planet X2 tile (data/planet_x2/three/check_plan.json)."""
from __future__ import annotations

from dataclasses import asdict
import gc
import json
import time

from pathlib import Path
import sys

import numpy as np

sys.path.insert(0, str(next(p for p in Path(__file__).resolve().parents if p.name == "scripts")))
import codepaths; codepaths.add()  # noqa: E401,E402

import search_x2 as x3

SEEDS = (20300101, 20300102)  # check 1; check 2 passes its own seeds


def _anchor_track_valid_counts(L_anchor, truth: list[dict], tile_ra: float, tile_dec: float, ref_mjd: float) -> list[int]:
    """Count valid anchor-layer nights along each bright (23.0-24.0) fake's track (-1 for other mags)."""
    from season_layers import _offsets_custom

    h, w = L_anchor.psi.shape[1], L_anchor.psi.shape[2]
    cx, cy = 0.5 * w - 0.5, 0.5 * h - 0.5
    counts: list[int] = []
    for f in truth:
        if not (23.0 <= f["mag"] < 24.0):
            counts.append(-1)
            continue
        off = _offsets_custom(
            L_anchor.mjd, ref_mjd, f["inv_d"], (f["ve"], f["vn"]), False,
            tile_ra=tile_ra, tile_dec=tile_dec, ref_mjd=ref_mjd,
        )
        e, n = f["e0"] + off[:, 0], f["n0"] + off[:, 1]
        ix = np.rint(cx - (e - L_anchor.origin_e) / L_anchor.pix).astype(int)
        iy = np.rint(cy + (n - L_anchor.origin_n) / L_anchor.pix).astype(int)
        n_val = 0
        for k in range(len(L_anchor.mjd)):
            if 0 <= iy[k] < h and 0 <= ix[k] < w:
                q = float(L_anchor.phi[k, iy[k], ix[k]])
                if np.isfinite(q) and q > 0.0:
                    n_val += 1
        counts.append(n_val)
    return counts


def evaluate_bright_health(
    mags,
    hits,
    *,
    near5_hits=None,
    raw_anchor_n=None,
    msk_anchor_n=None,
) -> dict:
    """Check bright-end completeness, detect inversions, and classify missed 23.0-24.0 fakes."""
    mags_a = np.asarray(mags, dtype=float)
    hits_a = np.asarray(hits, dtype=bool)

    def _band(lo: float, hi: float) -> tuple[int, int, float | None]:
        m = (mags_a >= lo) & (mags_a < hi)
        tot = int(m.sum())
        hit = int(hits_a[m].sum())
        return hit, tot, (round(hit / tot, 4) if tot > 0 else None)

    h_230_235, n_230_235, r_230_235 = _band(23.0, 23.5)
    h_235_245, n_235_245, r_235_245 = _band(23.5, 24.5)
    h_230_240, n_230_240, r_230_240 = _band(23.0, 24.0)

    bright_ok = True if n_230_240 < 10 else (r_230_240 >= 0.65)
    no_inv = True if (n_230_235 < 10 or n_235_245 < 10) else (r_230_235 >= r_235_245 - 0.15)

    breakdown = {"anchor_gap": 0, "masked_out": 0, "centroid_shift": 0, "below_cutoff": 0}
    has_an = raw_anchor_n is not None and msk_anchor_n is not None and len(raw_anchor_n) == len(mags_a) and len(msk_anchor_n) == len(mags_a)
    has_n5 = near5_hits is not None and len(near5_hits) == len(mags_a)
    for i in range(len(mags_a)):
        if not (23.0 <= mags_a[i] < 24.0) or hits_a[i]:
            continue
        if has_an and raw_anchor_n[i] == 0:
            breakdown["anchor_gap"] += 1
        elif has_an and raw_anchor_n[i] >= 3 and msk_anchor_n[i] < 2:
            breakdown["masked_out"] += 1
        elif has_n5 and bool(near5_hits[i]):
            breakdown["centroid_shift"] += 1
        else:
            breakdown["below_cutoff"] += 1

    return {
        "by_band": {
            "23.0-23.5": [h_230_235, n_230_235],
            "23.5-24.5": [h_235_245, n_235_245],
            "23.0-24.0": [h_230_240, n_230_240],
        },
        "bright_completeness": bool(bright_ok),
        "no_bright_inversion": bool(no_inv),
        "miss_breakdown": breakdown,
    }


def main(name: str, tile: str | None = None, seeds: tuple[int, ...] = SEEDS, tag: str = "check") -> None:
    from tile_builder import Builder
    import fake_tiles as t5
    from detector import THREE
    from metrics import fit_m50

    rows = json.loads((x3.OUT / name / "tiles.json").read_text())
    row = next(r for r in rows if r["tile"] == tile) if tile else sorted(rows, key=lambda r: (-r["coverage"], r["tile"]))[0]
    THREE.library()  # fail before building maps, not after
    folder = x3.OUT / name / tag / row["tile"]
    folder.mkdir(parents=True, exist_ok=True)
    out = dict(field=name, tile=row["tile"], coverage=row["coverage"], rounds={})
    with x3.ported(name) as ns, Builder(keep=True) as builder:
        ns.use(row, folder=str(folder / "rounds"))
        how = dict(z_thr=ns.CFG.static_z_thr, dilate_px=ns.CFG.static_dilate_px, var_slack=ns.CFG.static_var_slack)
        t = time.time()
        paths = ns.build_maps(row, fixture_seed=0, builder=builder)
        build0 = time.time() - t
        masked, mask_stats = ns.mask_static_residuals(ns.load_fast(paths), **how, in_place=True)
        out["nights"] = {L.name: len(L.mjd) for L in masked}
        t = time.time()
        stop, ns.can_stop = ns.can_stop, lambda *a: None  # all 31 controls: the fakes need the full cutoff
        try:
            cands, thr, info = ns.fast_search(row, masked, t5.layer_perms(masked), THREE)
        finally:
            ns.can_stop = stop
        out["clean"] = dict(build_s=round(build0, 1), search_s=round(time.time() - t, 1), cutoff=thr,
                            above=sum(c["score"] > (thr or 1e9) for c in cands), mask_stats=mask_stats,
                            **{k: info[k] for k in ("covered", "controls_run", "early_stopped")})
        print("clean", out["clean"], flush=True)
        if thr is None:  # early stop gives only a lower bound; the full cutoff is needed for fakes
            raise SystemExit("clean round stopped early; rerun without early stop")
        del masked
        ns.map_files.unlink_maps(paths)
        gc.collect()
        cfg = ns.V17Config(**(asdict(ns.CFG) | {"static_mask": False}))
        mags, hits, three = [], [], 0
        near5_all, raw_an_all, msk_an_all = [], [], []
        for seed in seeds:
            t = time.time()
            paths = ns.build_maps(row, fixture_seed=seed, builder=builder)
            truth = json.loads((t5.ROOT / f"round_{seed}" / "2016" / "truth.json").read_text())["fakes"]
            raw_layers = ns.load_fast(paths)
            raw_an = _anchor_track_valid_counts(raw_layers[0], truth, row["ra"], row["dec"], t5.REF)
            masked, _ = ns.mask_static_residuals(raw_layers, **how, in_place=True)
            msk_an = _anchor_track_valid_counts(masked[0], truth, row["ra"], row["dec"], t5.REF)
            raw_an_all.extend(raw_an)
            msk_an_all.extend(msk_an)
            with ns.ControlBatch(masked, THREE) as batch:  # as fast_search: binds the anchor maps for Metal
                found = [c for c in ns._run_v17(masked, cfg, batch=batch) if c["score"] > thr]
            for f in truth:
                near = [c for c in found if np.hypot(c["e0"] - f["e0"], c["n0"] - f["n0"]) < 2.0]
                near5 = any(np.hypot(c["e0"] - f["e0"], c["n0"] - f["n0"]) < 5.0 for c in found)
                mags.append(f["mag"])
                hits.append(bool(near))
                near5_all.append(bool(near5))
                three += bool(near) and max(int(c.get("n_seasons", 0)) for c in near) >= 3
            out["rounds"][seed] = dict(seconds=round(time.time() - t, 1), fakes=len(truth), found=int(sum(hits[-len(truth):])))
            print(seed, out["rounds"][seed], flush=True)
            del masked
            ns.map_files.unlink_maps(paths)
            gc.collect()
    mags, hits = np.array(mags), np.array(hits)
    m50 = fit_m50(mags, hits)
    bins = np.arange(23.0, 26.01, 0.5)
    bright = evaluate_bright_health(mags, hits, near5_hits=near5_all, raw_anchor_n=raw_an_all, msk_anchor_n=msk_an_all)
    mask_ok = (
        mask_stats.get("anchor_masked_frac", 0.0) <= 0.08
        and mask_stats.get("max_night_hi_frac", 0.0) <= 0.03
    )
    out.update(
        mags=mags.tolist(),
        hits=hits.tolist(),
        near5_hits=near5_all,
        raw_anchor_n=raw_an_all,
        msk_anchor_n=msk_an_all,
        bright_health=bright,
        m50=m50,
        recovered=int(hits.sum()),
        fakes=len(hits),
        three_season=int(three),
        by_mag={f"{a:.1f}-{b:.1f}": [int(hits[(mags >= a) & (mags < b)].sum()), int(((mags >= a) & (mags < b)).sum())]
                for a, b in zip(bins[:-1], bins[1:])},
    )
    out["verdict"] = dict(
        runs=True,
        depth=m50 is not None and m50 >= 23.5,
        bright_completeness=bright["bright_completeness"],
        no_bright_inversion=bright["no_bright_inversion"],
        mask_health=mask_ok,
    )
    out["passed"] = all(out["verdict"].values())
    (folder / "result.json").write_text(json.dumps(out, indent=1) + "\n")
    print(json.dumps(out, indent=1))


def combine(name: str, tiles: list[str], tag: str) -> dict:
    """Pooled verdict over the check's tiles: runs on every tile, depth, bright health, and mask health."""
    from metrics import fit_m50

    res = [json.loads((x3.OUT / name / tag / t / "result.json").read_text()) for t in tiles]
    mags = np.concatenate([r["mags"] for r in res])
    hits = np.concatenate([r["hits"] for r in res]).astype(bool)
    near5 = np.concatenate([r["near5_hits"] for r in res]).astype(bool) if all("near5_hits" in r for r in res) else None
    raw_an = np.concatenate([r["raw_anchor_n"] for r in res]) if all("raw_anchor_n" in r for r in res) else None
    msk_an = np.concatenate([r["msk_anchor_n"] for r in res]) if all("msk_anchor_n" in r for r in res) else None
    bright = evaluate_bright_health(mags, hits, near5_hits=near5, raw_anchor_n=raw_an, msk_anchor_n=msk_an)
    mask_ok = all(r.get("verdict", {}).get("mask_health", True) for r in res)
    m50 = fit_m50(mags, hits)
    bins = np.arange(23.0, 26.01, 0.5)
    out = dict(
        tiles=tiles,
        fakes=len(hits),
        recovered=int(hits.sum()),
        m50=m50,
        three_season=sum(r["three_season"] for r in res),
        bright_health=bright,
        by_mag={f"{a:.1f}-{b:.1f}": [int(hits[(mags >= a) & (mags < b)].sum()), int(((mags >= a) & (mags < b)).sum())]
                for a, b in zip(bins[:-1], bins[1:])},
        per_tile={
            r["tile"]: dict(
                m50=r["m50"],
                cutoff=r["clean"]["cutoff"],
                covered=r["clean"]["covered"],
                real_above=r["clean"]["above"],
                mask_stats=r["clean"].get("mask_stats"),
            )
            for r in res
        },
        verdict=dict(
            runs=True,
            depth=m50 is not None and m50 >= 23.5,
            bright_completeness=bright["bright_completeness"],
            no_bright_inversion=bright["no_bright_inversion"],
            mask_health=mask_ok,
        ),
    )
    out["passed"] = all(out["verdict"].values())
    (x3.OUT / name / tag / "result.json").write_text(json.dumps(out, indent=1) + "\n")
    print(json.dumps(out, indent=1))
    return out
