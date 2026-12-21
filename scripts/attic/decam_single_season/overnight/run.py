"""Overnight search of the DES supernova fields, E2 excluded. Run from the project root.

    run.py download FIELD | inject FIELD | search FIELD | all FIELD...

`all` downloads fields in order and searches each one when its images are complete. Every step
resumes. Images are whole archive files checked by MD5, keeping only the CCDs the search needs.
"""
import concurrent.futures as cf
import json
import os
import shutil
import subprocess
import sys
import threading
import time
from pathlib import Path
sys.path.insert(0, str(next(p for p in Path(__file__).resolve().parents if p.name == "scripts")))
import codepaths  # noqa: E402

HERE = Path("data/decam_single_season/overnight")
CODE = Path(__file__).resolve().parent
codepaths.add()
sys.path.insert(0, str(CODE))
(HERE/"tmp").mkdir(exist_ok=True)
os.environ["TMPDIR"] = str((HERE/"tmp").resolve())
os.environ.setdefault("V10_DEVICE", "metal")  # stop if the GPU fails, never fall back to the CPU

import field_search as fs  # noqa: E402
from archive_pool import ArchivePool  # noqa: E402
from plan import CENTRES, HIGH, LO, OLD  # noqa: E402

SPEED = fs.np.sqrt(2)*0.01720209895*206264.806/fs.D_MIN**1.5  # as Field.__init__ for V9
FLOOR = 25_000_000_000
OLD = [*OLD, Path("data/decam_single_season/s1_blind/raw"), Path("data/decam_single_season/v4/long_x1/raw"), Path("data/decam_single_season/v4/c2/short/raw")]


# Image files damaged in the archive itself: two servers give the same wrong MD5 and the CCD cannot be decoded.
# These exposures are fetched without a checksum, for their other CCDs. The listed CCD is never searched.
DAMAGED = {"x3": {("c4d_161201_012249", "N11")}}


def say(*a):
    line = time.strftime("%H:%M:%S ") + " ".join(map(str, a))
    print(line, flush=True)
    with (HERE/"log.txt").open("a") as f:
        f.write(line+"\n")


def source(name):
    return dict(ra=CENTRES[name][0], dec=CENTRES[name][1], lo=LO, hi=HIGH.get(name, 57724.0),
                raw=str(HERE/name/"plan"), code="scripts/common/v9/code")


def setup(name):
    assert name in CENTRES and name != "e2"
    fs.SOURCES[name] = source(name)


def needs(name):
    setup(name)
    plan, tiles = fs.layout(dict(fs.SOURCES[name], speed=SPEED))
    union = [sorted({tuple(w) for t in tiles for w in t["want"][k]}) for k in range(len(plan))]
    return plan, tiles, union


def download(name):
    plan, tiles, union = needs(name)
    f = fs.Field.__new__(fs.Field)
    f.root, f.raw = HERE/name, Path("data/common/field_runs")/name/"raw"
    f.raw.mkdir(parents=True, exist_ok=True)
    linked = 0
    for (key, *_), want in zip(plan, union):
        for _, ext in want:
            for kind in ("img", "dqm"):
                p = f.path(key, ext, kind)
                if not p.exists():
                    src = next((d/p.name for d in OLD if (d/p.name).exists()), None)
                    if src:
                        p.symlink_to(src.resolve())
                        linked += 1
    say(name, len(tiles), "tiles,", len(plan), "exposures,", sum(map(len, union)), "CCDs,", linked, "files reused")
    start = time.time()
    known = {key for key, _ in DAMAGED.get(name, ())}
    broken = set()
    for attempt in range(6):
        jobs = []
        for (key, im, mk, _), want in zip(plan, union):
            for kind, meta in (("dqm", mk), ("img", im)):
                miss = [w for w in want if not f.path(key, w[1], kind).exists()]
                if miss and (key, kind) not in broken:
                    jobs.append((key, kind, meta["md5sum"], miss))
        if not jobs:
            break
        say(name, "round", attempt+1, len(jobs), "files to fetch")
        errors = []

        def get(job, pool):
            while shutil.disk_usage(".").free < FLOOR:
                say(name, "waiting for disk space")
                time.sleep(120)
            try:
                whole = len(job[3]) >= 12 and not (job[0] in known and job[1] == "img")
                f.retrieve(*job, pool=pool, force_stream=whole, force_hdus=not whole, verify_md5=True)
            except fs.DamagedFile as ex:
                broken.add(job[:2])
                say(name, "DAMAGED", ex)
            except Exception as ex:
                errors.append((job[0], job[1], repr(ex)[:150]))

        with ArchivePool(per_host=3) as pool, cf.ThreadPoolExecutor(min(9, pool.capacity)) as ex:
            list(ex.map(lambda j: get(j, pool), jobs))
        if errors:
            say(name, len(errors), "failed this round", errors[:2])
            time.sleep(60)
    missing = sum(not f.path(k, w[1], kind).exists() for (k, *_), want in zip(plan, union) for w in want for kind in ("img", "dqm"))
    say(name, "download done in %.1f min, missing files" % ((time.time()-start)/60), missing)
    return missing


def inject(name):
    """120 simulated objects in the central tile, to show the search works in this field."""
    import v9_search as v9

    out = HERE/name/"injection"
    tag = f"{name}_centre"
    if list(out.glob("*/seed_*/ranked.json")):
        return
    shutil.rmtree(out, ignore_errors=True)
    out.mkdir(parents=True)
    plan, tiles, _ = needs(name)
    raw = out/"raw"
    raw.mkdir()
    t = tiles[0]
    rows = [[k, im, mk, w] for (k, im, mk, _), w in zip(plan, t["want"]) if w]
    (raw/"plan.json").write_text(json.dumps(rows))
    for k, _, _, want in rows:
        for _, ext in want:
            for kind in ("img", "dqm"):
                n = f"{k}_{ext}_{kind}.fits"
                (raw/n).symlink_to((Path("data/common/field_runs")/name/"raw"/n).resolve())
    v9.ROOT = out
    v9.FIELDS[tag] = (t["ra"], t["dec"], LO, HIGH.get(name, 57724.0), str(raw))
    work = v9.run(tag, tag, 20271213, model=Path("scripts/common/v9/model.json"),
                  process_driver=Path("scripts/common/v10_process.py").resolve(), stack_driver=Path("scripts/common/v10_stack.py").resolve())
    r = json.loads(next(work.glob("evaluation_wide_*.json")).read_text())["recovery"]
    say(name, "injection test", t["name"], "recovered", sum(x["recovered"] for x in r), "of", len(r))
    for p in work.glob("*.npz"):
        p.unlink()


def search(name):
    setup(name)
    from v10_field import FastField

    try:
        f = FastField(name, HERE/name/"field")
        for t in f.tiles:
            t["want"] = [[w for w in want if (key, w[1]) not in DAMAGED.get(name, ())]
                         for (key, *_), want in zip(f.plan, t["want"])]
        f.run()
    except SystemExit:
        # A tile with almost no images has no inverted-image peaks to set its cutoff. It stays
        # listed as failed; any other failure still stops the field.
        failed = json.loads((HERE/name/"field/summary.json").read_text())["failed"]
        tiles = [f[0] if isinstance(f, list) else f for f in failed]
        logs = [HERE/name/"field/tiles"/t/"seed_0/stack.log" for t in tiles]
        if not tiles or not all(p.exists() and "no box could be searched" in p.read_text() for p in logs):
            raise
        say(name, "not searchable, too little coverage:", *tiles)
    from finish import finish

    finish(name)


def child(step, name):
    with (HERE/name/f"{step}.log").open("a") as log:
        return subprocess.run([sys.executable, "-B", str(CODE/"run.py"), step, name], stdout=log, stderr=subprocess.STDOUT).returncode


def everything(names):
    """Downloads run ahead while searches follow, one field at a time."""
    ready = {n: threading.Event() for n in names}
    bad = {}

    def feed():
        for n in names:
            try:
                bad[n] = download(n)
            except Exception as ex:
                bad[n] = repr(ex)
                say(n, "DOWNLOAD FAILED", repr(ex)[:300])
            ready[n].set()

    threading.Thread(target=feed, daemon=True).start()
    for n in names:
        ready[n].wait()
        if bad[n]:
            say(n, "skipped, images incomplete:", bad[n])
            continue
        for step in ("inject", "search"):
            t = time.time()
            for k in range(2):
                code = child(step, n)
                if not code:
                    break
                say(n, step, "exit", code, "attempt", k+1)
            say(n, step, "finished" if not code else "FAILED", "in %.1f min" % ((time.time()-t)/60))
        s = HERE/n/"field/summary.json"
        if s.exists():
            d = json.loads(s.read_text())
            say(n, "RESULT searched", d["searched"], "of", d["boxes"], "above", d["above"], "extended", d["extended"],
                "priority", d["priority"], "failed", len(d["failed"]))
    say("ALL DONE")


if __name__ == "__main__":
    step, *names = sys.argv[1:]
    if step == "all":
        everything(names)
    else:
        sys.exit(bool(dict(download=download, inject=inject, search=search)[step](names[0])))
