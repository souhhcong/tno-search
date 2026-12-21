"""Compare a shared C2 sky grid with two independent v20 builds. Exploratory only."""
from __future__ import annotations

import argparse
from contextlib import contextmanager
from dataclasses import replace
import gc
import json
import mmap
from pathlib import Path
from tempfile import TemporaryDirectory
import time

import numpy as np
from scipy.ndimage import map_coordinates

from v21_grid import DIMS, PIX, build_pair, grid, layout, window

RAD = 180 * 3600 / np.pi


def basis(centre):
    a, d = np.deg2rad(centre)
    u = np.array([np.cos(a)*np.cos(d), np.sin(a)*np.cos(d), np.sin(d)])
    e = np.array([-np.sin(a), np.cos(a), 0.0])
    return np.array([e, np.cross(u, e), u])


def transport(local, shared):
    """Convert local gnomonic offsets to shared TAN offsets from the tile centre."""
    change = basis(local) @ basis(shared).T
    zero = change[2, :2] / change[2, 2]

    def project(en):
        rays = np.asarray(en) @ change[:2] + RAD * change[2]
        return (rays[..., :2] / rays[..., 2:] - zero) * RAD

    return project


@contextmanager
def parallax(local, shared):
    """In this isolated process, express parallax on the shared axes. Drift is fitted in those axes."""
    from decam_multi_season import v17_search as search

    s2 = search.s2_common
    original = s2.offsets
    project = transport(local, shared)

    def rotated(mjd, ref, inv, velocity=(0., 0.), ra=None, dec=None):
        if ra is None and dec is None:
            # The unchanged anchor spacing uses the default direction.
            return original(mjd, ref, inv, velocity)
        base = original(mjd, ref, inv, (0., 0.), ra, dec)
        return project(base) + np.outer(np.asarray(mjd) - ref, velocity)

    search._cached_grid_tracks.cache_clear()
    try:
        s2.offsets = rotated
        yield
    finally:
        s2.offsets = original
        search._cached_grid_tracks.cache_clear()


def inspect_maps(first, second, local, centre):
    """Sample the same sky positions in every night, leaving a margin for interpolation."""
    out = {}
    for a, b in zip(first, second, strict=True):
        w, h = DIMS[a.name]
        if a.name != b.name or a.pix != PIX or b.pix != PIX or a.psi.shape[1:] != (h, w):
            raise ValueError("unexpected layer geometry")
        if not np.array_equal(a.mjd, b.mjd):
            raise ValueError(f"night times changed for {a.name}: {a.mjd} vs {b.mjd}")
        dims = b.psi.shape[1:][::-1]
        sl, origin = window(centre, dims, local, (w, h))
        y, x = np.mgrid[12:h-12:19, 12:w-12:19].reshape(2, -1)
        sky = grid(local, (w, h)).all_pix2world(x, y, 0)
        bx, by = grid(centre, dims).all_world2pix(*sky, 0)
        en = np.column_stack(((w/2-.5-x)*PIX, (y-h/2+.5)*PIX))
        exact = np.column_stack(((sl[1].start+w/2-.5-bx)*PIX, (by-sl[0].start-h/2+.5)*PIX)) + origin
        error = np.linalg.norm(transport(local, centre)(en)-exact, axis=1)
        if error.max() > 1.e-6:
            raise ValueError("WCS and projection disagree")
        signals = []
        mismatch = 0
        for i in range(len(a.mjd)):
            p, q = a.psi[i, y, x], a.phi[i, y, x]
            r, s = [map_coordinates(z[i], [by, bx], order=1, prefilter=False) for z in (b.psi, b.phi)]
            mismatch += np.count_nonzero((q > 0) != (s > 0))
            good = (q > 0) & (s > 0)
            signals.append((p[good] / np.sqrt(q[good]), r[good] / np.sqrt(s[good])))
        u, v = np.concatenate(signals, axis=1)
        out[a.name] = dict(nights=len(a.mjd), n=len(u), origin_arcsec=origin.tolist(),
                           registration_max_arcsec=float(error.max()),
                           uncorrected_p95_arcsec=float(np.percentile(np.linalg.norm(exact-en, axis=1), 95)),
                           snr_correlation=float(np.corrcoef(u, v)[0, 1]),
                           abs_delta_snr_p50_p95=np.percentile(abs(u-v), [50, 95]).tolist(),
                           support_disagreement=mismatch/(len(x)*len(a.mjd)))
    return out


def read_window(array, sl):
    """Read original C-order NPY rows in strips, avoiding a page fault per mapped page."""
    y, x = sl
    if not isinstance(array, np.memmap) or not array.flags.c_contiguous or not isinstance(array.base, mmap.mmap):
        return array[:, y, x].copy(order="C")
    n, h, w = array.shape
    out = np.empty((n, y.stop-y.start, x.stop-x.start), dtype=array.dtype)
    buf = np.empty((128, w), dtype=array.dtype)
    with open(array.filename, "rb", buffering=0) as f:
        for i in range(n):
            f.seek(array.offset + (i*h + y.start)*array.strides[1])
            for j in range(0, out.shape[1], len(buf)):
                rows = buf[:out.shape[1]-j]
                dest = memoryview(rows).cast("B")
                while dest:
                    got = f.readinto(dest)
                    if not got:
                        raise OSError("truncated shared map")
                    dest = dest[got:]
                out[i, j:j+len(rows)] = rows[:, x]
    return out


def crop(layers, centre, local):
    out = []
    for layer in layers:
        dims = layer.psi.shape[1:][::-1]
        sl, origin = window(centre, dims, local, DIMS[layer.name])
        out.append(replace(layer, origin_e=float(origin[0]), origin_n=float(origin[1]),
                           psi=read_window(layer.psi, sl), phi=read_window(layer.phi, sl)))
    return out


def score(layers, row):
    from v19_bench_maps import night

    cfg = night.CFG
    layers, masks = night.mask_static_residuals(layers, z_thr=cfg.static_z_thr, dilate_px=cfg.static_dilate_px,
                                               var_slack=cfg.static_var_slack, in_place=True)
    orders = night.t5.layer_perms(layers)
    if len(orders) != 30:
        raise ValueError("expected 30 shuffles")
    # The same reference footprint is used to set the control-area rank for both arms.
    covered = night._covered_fraction(row, layers[0])
    area = (1 + len(orders)) * covered * night.BOX_AREA_DEG2
    scores, maxima = [], []
    cfg = replace(cfg, static_mask=False)
    with night.ControlBatch(layers) as batch:
        real = night._run_v17(layers, cfg, batch=batch)
        for order in [None, *orders]:
            run = night._run_v17(layers, cfg, anti=order is None, order=order, batch=batch)
            values = [float(c["score"]) for c in run]
            scores.extend(values)
            maxima.append(max(values, default=0.))
    cutoff, far, above = night.far_threshold(scores, area, night.OP_FAR)
    passed = night.merge([c for c in real if c["score"] > cutoff], np.concatenate([a.mjd for a in layers]))
    return dict(best=max((float(c["score"]) for c in real), default=0.), cutoff=float(cutoff),
                controls_above=int(above), area=float(area), achieved_far=float(far), controls=len(maxima),
                control_maxima=maxima, passed=len(passed), masks=masks)


def analyze(folder, report):
    from v19_bench_maps import night, TILES
    from v21_grid import inputs

    data = json.loads((folder / "build.json").read_text())
    rows = inputs()
    if rows != data["rows"]:
        raise ValueError("C2 plan changed")
    centre, _ = layout([(r["ra"], r["dec"]) for r in rows.values()])
    result = {key: data[key]["stats"] for key in ("independent", "shared")}
    result["tiles"] = {}

    def load(paths, mmap=True):
        files = {k: Path(p).resolve() for k, p in paths.items()}
        if not all(p.is_relative_to(folder.resolve()) for p in files.values()):
            raise ValueError("map outside scratch directory")
        return night.load_fast(files, mmap=mmap)

    for name in TILES:
        row = rows[name]
        night.use(row, folder=str(folder / name))
        local = (row["ra"], row["dec"])
        ref = data["independent"]["paths"][name]
        pair = data["shared"]["paths"]
        stats = result["tiles"][name] = {}
        stats["maps"] = inspect_maps(load(ref), load(pair), local, centre)
        print(name, stats["maps"], flush=True)
        for arm in ("independent", "shared"):
            t = time.perf_counter()
            layers = load(ref, False) if arm == "independent" else crop(load(pair), centre, local)
            stats[arm + "_load_s"] = time.perf_counter() - t
            if arm == "shared":
                with parallax(local, centre):
                    stats[arm] = score(layers, row)
            else:
                stats[arm] = score(layers, row)
                saved = night.HOME.with_name("multiseason_v17_fast") / name / "result.json"
                if round(stats[arm]["best"], 3) != json.loads(saved.read_text())["best"]:
                    raise ValueError("independent peak does not match night run")
            del layers
            gc.collect()
            print(name, arm, {k: v for k, v in stats[arm].items() if k != "control_maxima"}, flush=True)
            report.write_text(json.dumps(result, indent=2))
    print("Saved", report, flush=True)


def time_loads(data, first):
    from v19_bench_maps import night

    rows = data["rows"]
    centre, _ = layout([(r["ra"], r["dec"]) for r in rows.values()])
    for arm in (first, "shared" if first == "independent" else "independent"):
        paths = data[arm]["paths"]
        times = {}
        for name, row in rows.items():
            night.use(row, folder=str(Path(data["shared"]["paths"]["2016"]).parent / name))
            t = time.perf_counter()
            if arm == "shared":
                source = night.load_fast(paths, mmap=True)
                layers = crop(source, centre, (row["ra"], row["dec"]))
                del source
            else:
                layers = night.load_fast(paths[name])
            times[name] = time.perf_counter()-t
            del layers
            gc.collect()
        data[arm]["stats"]["load_seconds"] = times
        print(arm, "load", times, flush=True)
    # Outside the timers, compare every row with a direct slice of the
    # read-only mapped archive used for the exploratory searches.
    for row in rows.values():
        local = (row["ra"], row["dec"])
        for src in night.load_fast(data["shared"]["paths"], mmap=True):
            sl, _ = window(centre, src.psi.shape[1:][::-1], local, DIMS[src.name])
            for a in (src.psi, src.phi):
                got = read_window(a, sl)
                for i in range(len(a)):
                    if not np.array_equal(got[i].view("u4"), a[i, sl[0], sl[1]].view("u4")):
                        raise ValueError("shared reader differs from direct crop")
                del got
    print("Both crops are byte-identical to direct slices", flush=True)


def main():
    from v19_bench_maps import night

    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--existing", type=Path, help="reuse a private scratch build for analysis")
    ap.add_argument("--shared-first", action="store_true")
    ap.add_argument("--maps-only", action="store_true")
    a = ap.parse_args()
    out = night.HOME.parent / "bench" / "v21_grid"
    out.mkdir(parents=True, exist_ok=True)
    report = out / time.strftime("c2_%Y%m%d_%H%M%S.json")
    if a.existing:
        analyze(a.existing, report)
        return
    with TemporaryDirectory(dir=out) as tmp:
        folder = Path(tmp).resolve()
        build_pair(folder, a.shared_first)
        if a.maps_only:
            data = json.loads((folder / "build.json").read_text())
            time_loads(data, "shared" if a.shared_first else "independent")
            report.write_text(json.dumps({key: data[key]["stats"] for key in ("independent", "shared")}, indent=2))
            print("Saved", report)
        else:
            analyze(folder, report)


if __name__ == "__main__":
    main()
