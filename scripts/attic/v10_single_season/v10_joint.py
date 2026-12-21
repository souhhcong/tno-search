"""Experimental joint scoring before the V9 detection cut, on cached E1 maps."""

import argparse
import ctypes
import os
import subprocess
import tempfile
import time
from functools import lru_cache
from pathlib import Path

import numpy as np
import sys
sys.path.insert(0, str(next(p for p in Path(__file__).resolve().parents if p.name == "scripts")))
import codepaths; codepaths.add()  # noqa: E401,E402
from cross_archive import save
from v9_link import alternatives
from v9_motion import ARC, ESCAPE, Projection, fit, start
from v10_prepare import CROSS, FIELDS, OUT, STAGES, discovery, read


def project(m, q):
    """Vectorized local east/north basis for each individual trial."""
    raw = np.column_stack((q[:, :2] / ARC, np.ones(len(q)))) @ m.center
    unit = raw / np.linalg.norm(raw, axis=1)[:, None]
    east = np.column_stack((-unit[:, 1], unit[:, 0], np.zeros(len(q))))
    east /= np.linalg.norm(east, axis=1)[:, None]
    north = np.cross(unit, east)
    velocity = (q[:, 2:3] * east + q[:, 3:4] * north) @ m.center.T
    return unit @ m.center.T * ARC, velocity


@lru_cache(None)
def sampler():
    with tempfile.TemporaryDirectory() as tmp:
        lib = Path(tmp) / "sample.so"
        subprocess.run(
            [
                os.getenv("CC", "cc"),
                "-O3",
                "-shared",
                "-fPIC",
                str(Path(__file__).with_name("v10_sample.c")),
                "-o",
                str(lib),
                "-lm",
            ],
            check=True,
        )
        func = ctypes.CDLL(str(lib)).sample_grid
    double = np.ctypeslib.ndpointer(dtype=np.float64, flags="C_CONTIGUOUS")
    single = np.ctypeslib.ndpointer(dtype=np.float32, flags="C_CONTIGUOUS")
    func.argtypes = (
        [ctypes.c_int] * 4 + [ctypes.c_double] * 4 + [double] * 2 + [single] * 3
    )
    func.restype = None
    return func


def sample_trials(group, q, base, velocity):
    m, p, f, origin, pix = group
    times = np.column_stack((m.dt, m.delta))
    xyz = np.column_stack((base, velocity, q[:, 4]))
    if (
        p.shape != f.shape
        or len(p) != len(times)
        or min(p.shape[1:]) < 2
        or xyz.shape != (len(q), 7)
        or times.shape != (len(p), 4)
    ):
        raise ValueError("incompatible trajectory or image dimensions")
    sn = np.empty((len(q), len(p)), np.float32)
    sampler()(len(q), *p.shape, pix, *origin, ARC, xyz, times, p, f, sn)
    return sn


def combine(sn, dt, sign, central):
    ok = np.isfinite(sn)
    n = ok.sum(1)
    valid = n >= 5
    if not central:
        valid &= (ok[:, dt < 0].sum(1) >= 2) & (ok[:, dt > 0].sum(1) >= 2)
    return np.where(ok, np.clip(sign * sn, -4, 4), 0).sum(1, dtype=float), n, valid


def optimize(groups, q, sign, gpu=None):
    return score_batch(groups, [(q, sign)], gpu)[0]


def grid_model(m, q):
    _, j = m.local(q)(q)
    flat = j.reshape(-1, 5)
    return np.concatenate(
        (
            q,
            [1 / 2000, 1 / 250],
            j[:, :, 2:].mean(0).ravel(),
            (flat.T @ flat / len(j)).ravel(),
            m.center[:, 2],
            [ESCAPE],
        )
    )


def generated_scores(groups, seeds, gpu):
    m = groups[0][0]
    models = [grid_model(m, q) for q, _ in seeds]
    selected = gpu.generate_batch(models, [s for _, s in seeds])
    rows = []
    for (q, sign), (indices, sizes) in zip(seeds, selected, strict=True):
        if not len(indices):
            rows.append({})
            continue
        # Reconstruct only the finalists at float64 precision, applying the
        # exact CPU constraints before final scores and astrometry.
        # Match the full grid's vectorized matrix product. A short tail
        # can round positional offsets one ulp differently on Apple BLAS.
        padded = np.pad(indices, (0, (-len(indices)) % 16), mode="edge")
        trial = alternatives(m, q, indices=padded)
        if len(trial) != len(padded):
            rows.append(optimize(groups, q, sign))
            continue
        trial = trial[: len(indices)]
        base, v = project(m, trial)
        rows.append(rescore(groups, trial, base, v, sign, (slice(None), sizes)))
    return rows


def score_batch(groups, seeds, gpu):
    if gpu is not None and gpu.generate:
        return generated_scores(groups, seeds, gpu)
    prepared = []
    for q, sign in seeds:
        trial = alternatives(groups[0][0], q)
        base, v = project(groups[0][0], trial)
        prepared.append((trial, base, v, sign))
    selected = gpu.select_batch(prepared) if gpu is not None else [None] * len(prepared)
    return [
        rescore(groups, *row, choice)
        for row, choice in zip(prepared, selected, strict=True)
    ]


def rescore(groups, trial, base, v, sign, choice):
    if choice is not None:
        keep, sizes = choice
        trial, base, v = trial[keep], base[keep], v[keep]
    if not len(trial):
        return {}
    total = np.zeros(len(trial))
    count = np.zeros(len(trial), int)
    eligible = np.ones(len(trial), bool)
    out = {}
    for i, group in enumerate(groups):
        sn = sample_trials(group, trial, base, v)
        sums, n, valid = combine(sn, group[0].dt[:, 0], sign, i == 0)
        total += sums
        count += n
        eligible &= valid
        if not eligible.any():
            break
        if i:
            score = np.where(eligible, total / np.sqrt(count.clip(1)), -np.inf)
            best = score.argmax()
            out[str(2 * i + 1)] = dict(
                score=float(score[best]),
                q=trial[best].tolist(),
                n=int(count[best]),
                trials=int(eligible.sum()) if choice is None else sizes[str(2 * i + 1)],
            )
    return out


def load(tile, seed):
    folder = discovery(tile, seed)
    cfg = read(folder / "input.json")
    tag = cfg["tag"]
    point = cfg["config"][:2]
    groups = []
    for stage in ("central", *STAGES):
        if stage == "central":
            origin = [0.0, 0.0]
            path = folder / (tag + ".npz")
        else:
            name = tile + "_0"
            origin = read(CROSS / f"{name}_{stage}.json")["origin"]
            path = (
                folder / stage / (tag + ".npz")
                if seed
                else CROSS / name / stage / "nightly.npz"
            )
        with np.load(path) as z:
            if float(z["ref"]) != 57702.0:
                raise ValueError(path)
            dates = z["mjd"]
            if not np.all(np.abs(np.rint((dates - 57702) / 365.25)) == len(groups)):
                raise ValueError("season mismatch")
            groups.append(
                (
                    Projection(dates, 57702.0, point),
                    z["psi"],
                    z["phi"],
                    origin,
                    float(z["pix"]),
                )
            )
    return groups, read(folder / f"candidates_wide_{tag}.json")


def faster(profile, n):
    def estimate(d):
        record = profile[d]
        return (
            record["setup"] + (record["total"] - record["setup"]) * n / profile["seeds"]
        )

    return "metal" if estimate("metal") < estimate("cpu") else "cpu"


def batch_size(tile):
    path = OUT / (tile + "_v3_batches.json")
    if not path.exists():
        return 16
    samples = read(path)["timings"]
    return min(
        (i for i in (1, 4, 16, 64) if str(i) in samples),
        key=lambda i: np.median(samples[str(i)]),
    )


def run(tile, seed, device="auto", batch=None):
    start_time = time.monotonic()
    folder = discovery(tile, seed)
    explicit_batch = batch is not None
    batch = batch or batch_size(tile)
    automatic = device == "auto"
    if automatic:
        import sys

        profile = OUT / (tile + "_v3_benchmark.json")
        device = "cpu"
        if (
            sys.platform == "darwin"
            and os.uname().machine == "arm64"
            and profile.exists()
        ):
            tag = read(folder / "input.json")["tag"]
            seeds = read(folder / f"candidates_wide_{tag}.json")
            device = faster(
                read(profile), len(seeds["candidates"]) + len(seeds["controls"])
            )
    dest = folder / ("joint.json" if device == "cpu" else "joint_metal_v3.json")

    def record():
        if automatic:
            save(folder / "auto.json", dict(filename=dest.name, device=device))
        print(tile, seed, device, dest, flush=True)

    replay = explicit_batch and device == "metal" and dest.exists()
    if dest.exists() and not replay:
        record()
        return
    groups, data = load(tile, seed)
    m, p, f, _, pix = groups[0]
    loaded = time.monotonic()
    gpu = None
    if device == "metal":
        from v10_gpu import Metal

        try:
            gpu = Metal(groups)
        except (RuntimeError, OSError, subprocess.CalledProcessError) as exc:
            if not automatic:
                raise
            print("Falling back to CPU", exc, flush=True)
            device = "cpu"
            dest = folder / "joint.json"
            if dest.exists():
                record()
                return
    rows = []
    pending = []
    fit_time = 0.0
    t = time.monotonic()
    for sign, key in ((1, "candidates"), (-1, "controls")):
        signed = p if sign == 1 else -p
        for idx, c in enumerate(data[key]):
            # Above-cut positive astrometry has no negative analogue.
            before = time.monotonic()
            raw = start({k: v for k, v in c.items() if k != "astrometry"}, m.w)
            q, _ = fit(m, signed, f, pix, raw)
            row = {
                "index": idx,
                "sign": sign,
                "1": dict(score=c["score"], q=start(c, m.w).tolist()),
            }
            fit_time += time.monotonic() - before
            rows.append(row)
            pending.append((q, sign))
            if gpu is None or len(pending) == batch or idx + 1 == len(data[key]):
                chunk = score_batch(groups, pending, gpu)
                for target, result in zip(rows[-len(pending) :], chunk, strict=True):
                    target.update(result)
                pending.clear()
            if len(rows) % 250 == 0:
                print(tile, seed, len(rows), round(time.monotonic() - t, 1), flush=True)
    result = dict(
        rows=rows,
        threshold=data["threshold"],
        times=[(g[0].dt[:, 0] + 57702.0).tolist() for g in groups],
    )
    if replay:
        if result != read(dest):
            raise RuntimeError("Batched result differs from cached Metal output")
        print("Matched cached Metal output", flush=True)
    else:
        save(dest, result)
    end = time.monotonic()
    profile = dict(
        device=device,
        batch=batch if gpu else 1,
        load=loaded - start_time,
        setup=t - loaded,
        fit=fit_time,
        search_and_io=end - t - fit_time,
        total=end - start_time,
    )
    save(dest.with_suffix(f".batch{batch}.json" if replay else ".timing.json"), profile)
    record()
    print("done", folder, len(rows), profile, flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument(
        "--device",
        choices=["auto", "cpu", "metal"],
        default=os.getenv("V10_DEVICE", "auto"),
    )
    p.add_argument(
        "--batch",
        type=int,
        choices=[1, 4, 16, 64],
        help="Peaks per Metal command. Recheck cached Metal results without replacing them.",
    )
    p.add_argument("--arm", choices=["clean", "injected", "both"], default="both")
    p.add_argument("--tile", choices=FIELDS)
    args = p.parse_args()
    for tile, seed in FIELDS.items():
        if not args.tile or tile == args.tile:
            for s in (seed, 0):
                if args.arm == "both" or args.arm == ("injected" if s else "clean"):
                    run(tile, s, args.device, args.batch)
