"""Frozen Rubin survey_3. Run as a module. No network, no production entry point."""
from __future__ import annotations

import argparse
from contextlib import contextmanager, ExitStack, redirect_stdout
from datetime import datetime, timezone
import io
import json
import math
import multiprocessing as mp
from pathlib import Path
import shutil
import subprocess
import sys
import time
from unittest.mock import patch

import numpy as np
import psutil

from scripts.rubin import survey_link as S, survey_merge as M, planet_injections as P
from scripts.rubin.brightness import colour_p

PLAN = S.PLANS / "survey_3.json"
ROOT = S.OUT / "survey_3"
SEED = 2026121803
SPLITS = ("validation", "evaluation")
MONTHS = ("2026-12", "2027-01", "2027-02", "2027-03")
MIN_KNOWN = 15
STALL = 1800
RESERVE = 20 * 1024**3
CODE = sorted(set(S.FROZEN_CODE) | {"scripts/rubin/" + name for name in (
    "survey_3.py", "survey_merge.py", "night_merge.py", "brightness.py", "planet_injections.py",
    "rubin_link_snr.py", "rubin_chi_gpu.py", "rubin_chi_metal.m", "rubin_chi_metal.metal",
    "survey_bench.py", "rubin_pilot.py", "golden.py", "test_rubin_chi_gpu.py", "test_rubin_link_snr.py",
    "test_survey_3.py", "test_survey_3_gpu.py", "plans/survey_3.md", "fink_month.py")})


def read(path):
    return json.loads(path.read_text())


def write(path, data):
    with path.open("x") as f:
        json.dump(data, f, indent=2, allow_nan=False)
        f.write("\n")


def specification():
    return dict(name="survey_3", seed=SEED, device="metal", splits=list(SPLITS),
                split_rule="seeded permutation of 64800 one-degree cells, equal halves",
                min_known_per_split=MIN_KNOWN, months=list(MONTHS), first_utc="2026-12-18",
                input_lock="first consecutive complete monthly prefix meeting both minima, before linking",
                window_days=20, early_nights="all anchored", sigma_arcsec=0.14, night_merge=True,
                brightness=dict(rule="per band", p_min=S.P_MIN), distances_au=list(S.DISTANCES),
                injections_per_distance=600, shuffles=20, primary_min_nights=4,
                steps=list(M.STEPS), diagnostics=list(M.EXTRA), criteria=S.CRITERIA,
                watchdog=dict(patch_timeout=None, stall_seconds=STALL, reserve_bytes=RESERVE),
                hashes={f: S._sha(S.ROOT / f) for f in CODE} |
                       {"known_bodies_recall.csv": S._sha(S.RECALL),
                        "golden_manifest": S._sha(S.OUT / "golden/manifest.json")})


def freeze():
    if PLAN.exists() or PLAN.with_suffix(".sha256").exists():
        raise SystemExit("survey_3 is already frozen")
    write(PLAN, dict(frozen=datetime.now(timezone.utc).isoformat(), **specification()))
    with PLAN.with_suffix(".sha256").open("x") as f:
        f.write(S._sha(PLAN) + "\n")


def verify():
    digest = S._sha(PLAN)
    if digest != PLAN.with_suffix(".sha256").read_text().strip():
        raise ValueError("plan checksum changed")
    plan = read(PLAN)
    plan.pop("frozen")
    current = specification()
    if plan != current:
        bad = [k for k, v in current["hashes"].items() if plan["hashes"].get(k) != v]
        raise ValueError(f"frozen settings or hashes differ: {bad}")
    return digest


ORDER = np.random.default_rng(SEED).permutation(360 * 180)


def split_of(cell):
    return (ORDER[cell] >= len(ORDER) // 2).astype(np.int8)


def per_band(flux, err, band):
    return colour_p(flux, err, band, math.inf)


@contextmanager
def isolated(folder, index):
    """One process per split. Restore the original development bindings even on failure."""
    with ExitStack() as stack:
        for module, bindings in (
            (S, dict(OUT=folder, SEED=SEED, split_of=split_of, brightness_p=per_band)),
            (M, dict(OUTDIR=folder / "sealed", SKY=(index,), FAKE_SEED_SPLIT=10 + index, _VISIT=())),
            (P, dict(SEED=SEED)),
        ):
            stack.enter_context(patch.multiple(module, **bindings))
        yield


def monthly(month):
    import pyarrow.parquet as pq

    d = S.EXPORT / f"new_{month}"
    files = sorted((d / "parquet").glob("*.parquet"))
    if not files or list((d / "parquet").glob("*.partial")):
        raise ValueError(f"incomplete export for {month}")
    stats = S.EXPORT / f"stats_{month[:4]}.json"
    table = pq.read_table(files, columns=list(S.COLUMNS))
    # Rubin's Fink nightly statistics use the UTC calendar date.
    from astropy.time import Time
    times, inv = np.unique(table["midpointMjdTai"].to_numpy(), return_inverse=True)
    utc = Time(times, format="mjd", scale="tai").utc.isot
    days, counts = np.unique(np.array([s[:10].replace("-", "") for s in utc])[inv], return_counts=True)
    actual = dict(zip(days, counts))
    expected = {r["f:night"]: int(r["f:alerts"]) for r in read(stats)
                if r["f:night"].startswith(month.replace("-", "")) and r["f:night"] >= "20261218"
                and int(r["f:alerts"]) > 0}
    if not expected or actual != expected:
        raise ValueError(f"nightly counts or dates differ for {month}")
    return table, {str(f.relative_to(S.EXPORT)): S._sha(f) for f in files}, expected


def partition(table):
    if len(np.unique(table["diaSourceId"].to_numpy())) != len(table):
        raise ValueError("duplicate source ids")
    cells = S.cell_of(table["ra"].to_numpy(), table["dec"].to_numpy())
    owner = split_of(cells)
    return [table.filter(owner == i) for i in range(2)]


def eligible(table):
    """Preflight on known detections only, before the single attempt."""
    import pyarrow as pa
    import pyarrow.compute as pc

    t = table.filter(pc.not_equal(table["ssObjectId"], 0))
    if not len(t):
        return 0
    flags = np.zeros(len(t), bool)
    for key in S.QUALITY:
        flags |= pc.fill_null(t[key], False).to_numpy(zero_copy_only=False)
    day = np.floor(t["midpointMjdTai"].to_numpy() - 0.5).astype(np.int64)
    t = t.append_column("flagged", pa.array(flags)).append_column("day", pa.array(day))
    with patch.object(S, "load_input", return_value=t):
        _, truth = S.known_tnos(0)
    return sum(o["best_window"] >= 4 for o in truth)


def current_month():
    return datetime.now(timezone.utc).strftime("%Y-%m")


def bind(digest):
    import pyarrow as pa
    import pyarrow.parquet as pq

    if (ROOT / "inputs.json").exists():
        raise SystemExit("input snapshot is already bound")
    tables, sources, nights = [], {}, {}
    for month in MONTHS:
        if month >= current_month() or not (S.EXPORT / f"new_{month}").exists():
            break
        table, files, counts = monthly(month)
        tables.append(table)
        sources.update(files)
        nights.update(counts)
        pieces = partition(pa.concat_tables(tables))
        numbers = [eligible(t) for t in pieces]
        if min(numbers) < MIN_KNOWN:
            continue
        ROOT.mkdir(parents=True, exist_ok=True)
        storage_guard(ROOT, sum(t.nbytes for t in pieces))
        snapshot = ROOT / "inputs"
        snapshot.mkdir(mode=0o700)
        hashes = {}
        for name, piece in zip(SPLITS, pieces):
            dest = snapshot / name / "parquet"
            dest.mkdir(parents=True)
            path = dest / "part.parquet"
            pq.write_table(piece, path)
            hashes[name] = S._sha(path)
        write(ROOT / "inputs.json", dict(plan=digest, through=month, known=numbers, sources=sources,
                                        nightly_counts=nights, snapshots=hashes))
        with (ROOT / "inputs.sha256").open("x") as f:
            f.write(S._sha(ROOT / "inputs.json") + "\n")
        return month
    raise SystemExit("waiting for complete months with at least 15 eligible known TNOs on each side")


def check_inputs(digest, name):
    path = ROOT / "inputs.json"
    if not path.exists():
        raise SystemExit("no input snapshot bound")
    fingerprint = S._sha(path)
    if fingerprint != (ROOT / "inputs.sha256").read_text().strip():
        raise ValueError("input manifest changed")
    data = read(path)
    if data["plan"] != digest or len(data["known"]) != 2 or min(data["known"]) < MIN_KNOWN:
        raise ValueError("wrong plan or insufficient known TNOs")
    if S._sha(ROOT / "inputs" / name / "parquet/part.parquet") != data["snapshots"][name]:
        raise ValueError("split data changed")
    return fingerprint


def storage_guard(folder, extra=0):
    if shutil.disk_usage(folder).free < RESERVE + extra:
        raise RuntimeError("disk reserve reached")


def parity_cadence(index):
    """Keep the synthetic parity case on development and retired sky only."""
    import pyarrow.parquet as pq
    t = pq.read_table(S.OUT / "input.parquet", filters=[("split", "in", [0, 1])],
                      columns=["ra", "dec", "midpointMjdTai", "day", "one_night", "flagged",
                               "ssObjectId", "isNegative"])
    r, d = S.patch_centres()[index]
    ok = t["one_night"].to_numpy(zero_copy_only=False) & ~t["flagged"].to_numpy(zero_copy_only=False)
    ok &= (t["ssObjectId"].to_numpy() == 0) & ~t["isNegative"].to_numpy(zero_copy_only=False)
    col = {key: t[key].to_numpy()[ok] for key in ("ra", "dec", "midpointMjdTai", "day")}
    idx = S.patch_rows(col, r, d)
    return r, d, col["midpointMjdTai"][idx], col["day"][idx]


def gates():
    from scripts.rubin import survey_bench
    with patch.object(survey_bench, "cadence", parity_cadence):
        S.parity_gate()
    for args in (["unittest", "scripts.rubin.test_rubin_chi_gpu", "scripts.rubin.test_rubin_link_snr",
                  "scripts.rubin.test_survey_3_gpu"],
                 ["scripts.rubin.golden", "check"]):
        subprocess.run([sys.executable, "-B", "-m", *args], check=True, cwd=S.ROOT)


def summarize(folder, area):
    inj = S.score("sealed", 600)["min4"]
    known = S.score("sealed", 0, known=True)["min4"]["by_distance"]["known"]
    by = inj["by_distance"]
    recovered = sum(o["recovered"] for o in by.values())
    kept = sum(o["kept_by_brightness"] for o in by.values())
    mixed = inj["mixed_links"]
    clean = sum(len(x["fakes"]) == 1 and x["fakes"] != [-1] for x in S.merged("sealed", "inj600", 4))
    total = mixed + clean
    shuffle = np.zeros(20, dtype=int)
    for path in sorted((folder / "sealed").glob("patch*_pos.json")):
        row = read(path)
        if row["detections"] >= 10:
            ctrl = row["min4"]["controls"]
            if len(ctrl) != 20:
                raise ValueError("incomplete shuffles")
            shuffle += [c["kept"] for c in ctrl]
    negative = sum(x["brightness_p"] >= S.P_MIN for x in S.merged("sealed", "neg", 4))
    if area <= 0 or known["eligible"] < MIN_KNOWN:
        raise ValueError("insufficient area or known TNOs")
    rates = [float(shuffle.mean()) * 1000 / area, negative * 1000 / area]
    criteria = dict(
        recovery=all(o["eligible"] > 0 and 10 * o["recovered"] >= 9 * o["eligible"]
                     for o in by.values()) and 50 * mixed <= total,
        brightness=recovered > 0 and 20 * kept >= 19 * recovered and known["recovered"] > 0 and
                   10 * known["kept_by_brightness"] >= 9 * known["recovered"],
        known=5 * known["recovered"] >= 4 * known["eligible"],
        chance=max(rates) <= 0.5, complete=True)
    diagnostics = {tag: M.score_hard("sealed", tag)["min4"] for tag in M.EXTRA}
    return dict(criteria=criteria, passed=all(criteria.values()), area=area, injections=by,
                mixed=mixed, clean=clean, known=known, shuffles=shuffle.tolist(),
                negatives=int(negative), rates_per_1000=rates, diagnostics=diagnostics)


def process_split(name, progress):
    from scripts.rubin import rubin_link_snr as linker

    folder = ROOT / name
    index = SPLITS.index(name)
    original = linker._extend_seeds

    def advance(*args, **kwargs):
        result = original(*args, **kwargs)
        progress.value += 1
        return result

    with isolated(folder, index), patch.object(linker, "_extend_seeds", advance), redirect_stdout(io.StringIO()):
        sealed = folder / "sealed"
        sealed.mkdir(mode=0o700)
        with patch.multiple(S, EXPORT=ROOT / "inputs", JOBS=(name,)):
            S.prepare()
        area = S.searched_area(index)
        if not area:
            raise ValueError("no searchable area")
        expected = set()
        for tag in (*M.STEPS, *M.EXTRA):
            storage_guard(folder)
            col, patches = M.step_input(tag)
            if not patches:
                raise ValueError(f"no patches for {tag}")
            for p in patches:
                kw = M.step_kw(tag)
                row = M.run_patch(col, p, "metal", shuffles=kw.get("shuffles", 0),
                                  near=kw.get("known", False), sigma="fixed", window="all")
                if row["patch"] != p["index"]:
                    raise ValueError("patch identity mismatch")
                path = sealed / f"patch{p['index']:05d}_{tag}.json"
                write(path, row)
                expected.add(path)
                progress.value += 1
            del col
        if set(sealed.glob("patch*_*.json")) != expected:
            raise ValueError("incomplete patch set")
        write(sealed / "summary.json", dict(patches=len(expected), **summarize(folder, area)))


def monitor(worker, progress, folder):
    last, tick = time.monotonic(), progress.value
    with (folder / "watchdog.jsonl").open("x") as log:
        while worker.is_alive():
            worker.join(15)
            if not worker.is_alive():
                break
            storage_guard(folder)
            if progress.value != tick:
                tick, last = progress.value, time.monotonic()
            idle = time.monotonic() - last
            try:
                rss = psutil.Process(worker.pid).memory_info().rss
            except psutil.NoSuchProcess:
                continue
            print(json.dumps(dict(time=time.time(), progress=tick, idle=idle, rss=rss,
                                  free=shutil.disk_usage(folder).free)), file=log, flush=True)
            if idle >= STALL:
                raise TimeoutError("no completed subset or patch for 30 minutes")
    worker.join()
    if worker.exitcode != 0:
        raise RuntimeError(f"worker exited with status {worker.exitcode}")


def attempt(name, digest):
    if name == "evaluation":
        previous = ROOT / "validation/verdict.json"
        if not previous.is_file() or read(previous).get("passed") is not True:
            raise SystemExit("evaluation requires passed validation")
        v = read(previous)
        if v["plan"] != digest or v["inputs"] != check_inputs(digest, "validation"):
            raise ValueError("validation used different inputs or plan")
    folder = ROOT / name
    if folder.exists():
        raise SystemExit("attempt already started, no retries")
    inputs = check_inputs(digest, name)
    storage_guard(ROOT)
    gates()
    if verify() != digest or check_inputs(digest, name) != inputs:
        raise ValueError("freeze changed during preflight")
    folder.mkdir(mode=0o700)
    worker = None
    try:
        write(folder / "started.json", dict(plan=digest, inputs=inputs, time=time.time()))
        ctx = mp.get_context("spawn")
        progress = ctx.Value("Q", 0, lock=False)
        worker = ctx.Process(target=process_split, args=(name, progress))
        worker.start()
        monitor(worker, progress, folder)
        if verify() != digest or check_inputs(digest, name) != inputs:
            raise ValueError("freeze changed during run")
        report = read(folder / "sealed/summary.json")
    except BaseException as exc:
        if worker is not None and worker.is_alive():
            worker.kill()
            worker.join()
        write(folder / "verdict.json", dict(plan=digest, inputs=inputs, passed=False, error=type(exc).__name__))
        raise
    write(folder / "verdict.json", dict(plan=digest, inputs=inputs, **report))
    if not report["passed"]:
        raise SystemExit("failed criteria")
    print(f"{name} passed")


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("action", choices=("freeze", "verify", "bind", "gates", *SPLITS))
    action = ap.parse_args().action
    if action == "freeze":
        freeze()
    digest = verify()
    if action in ("freeze", "verify"):
        print("survey_3 plan, code and reference hashes match", digest)
        if (ROOT / "inputs.json").exists():
            for name in SPLITS:
                check_inputs(digest, name)
            print("both input snapshots match")
        else:
            print("future inputs not bound")
    elif action == "bind":
        print("bound through", bind(digest))
    elif action == "gates":
        gates()
    else:
        attempt(action, digest)


if __name__ == "__main__":
    main()
