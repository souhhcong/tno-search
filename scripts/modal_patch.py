"""Run the current (frozen, held-out tested) patch search on Modal CPUs and compare with a local run.

The code directory of an existing local run is sent unchanged. Images are fetched from the public
NOIRLab archive inside the container and checked against the local SHA-256 list before searching.

    modal run scripts/modal_patch.py                                  # reference: data/search_runs/e1_measured
    modal run scripts/modal_patch.py --run e1_measured --seed 20261223 --cores 4

Output: data/modal_patch/<run>_<seed>_c<cores>/ (never overwrites). Joint astrometry is not run here.
"""
import json
import os
from pathlib import Path
import time

import modal

API = "https://astroarchive.noirlab.edu/api"
image = (
    modal.Image.debian_slim(python_version="3.14")
    .apt_install("gcc", "libc6-dev")
    .pip_install("numpy==2.5.5", "scipy==1.18.1", "astropy==8.0.3", "requests==2.34.2")
    .env({"PYTHONUNBUFFERED": "1"})
)
app = modal.App("tno-search-patch", image=image)


def _search(code, raw_dir, out, plan, hashes, seed, workers, threads, native=False):
    import concurrent.futures as cf
    import hashlib
    import resource
    import subprocess
    import sys
    import tempfile

    import requests
    from astropy.io import fits

    os.chdir(tempfile.mkdtemp())
    raw = Path(raw_dir)
    raw.mkdir(parents=True)
    (raw / "plan.json").write_text(json.dumps(plan))
    root = Path(out)
    (root / "code").mkdir(parents=True)
    for name, text in code.items():
        (root / "code" / name).write_text(text)

    # ---- download: same archive requests and byte-level HDU split as validation_download.py
    def get(job):
        key, kind, md5, want = job
        url = f"{API}/retrieve/{md5}/?hdus=" + ",".join(str(i) for i, _ in want)
        for attempt in range(4):
            try:
                t0 = time.monotonic()
                with tempfile.NamedTemporaryFile(dir=raw) as tmp:
                    with requests.get(url, stream=True, timeout=240) as r:
                        r.raise_for_status()
                        first = time.monotonic() - t0
                        for block in r.iter_content(1 << 20):
                            tmp.write(block)
                    tmp.flush()
                    total = time.monotonic() - t0
                    size = os.path.getsize(tmp.name)
                    with fits.open(tmp.name, disable_image_compression=True) as hdus, open(tmp.name, "rb") as s:
                        if {h.name for h in hdus[1:]} != {ext for _, ext in want}:
                            raise ValueError(f"unexpected extensions for {key}")
                        primary = s.read(hdus.fileinfo(1)["hdrLoc"])
                        for i, h in enumerate(hdus[1:], 1):
                            info = hdus.fileinfo(i)
                            s.seek(info["hdrLoc"])
                            n = info["datLoc"] + info["datSpan"] - info["hdrLoc"]
                            data = s.read(n)
                            if len(data) != n:
                                raise ValueError(f"truncated {key}")
                            (raw / f"{key}_{h.name}_{kind}.fits").write_bytes(primary + data)
                return dict(bytes=size, first=first, total=total, retries=attempt)
            except (OSError, ValueError) as ex:
                print(key, kind, ex)
                if attempt == 3:
                    raise
                time.sleep(5 * (attempt + 1))

    jobs = [(key, kind, rec["md5sum"], want) for key, im, mk, want in plan for kind, rec in (("img", im), ("dqm", mk))]
    t0 = time.monotonic()
    with cf.ThreadPoolExecutor(workers) as pool:
        requests_log = list(pool.map(get, jobs))
    download = time.monotonic() - t0
    print(f"download {download:.0f}s", flush=True)
    mismatched = [n for n, h in hashes.items()
                  if hashlib.sha256((raw / n).read_bytes()).hexdigest() != h]

    # ---- same three steps as scripts/v4/long_search.py run()
    tag = "nightly_fakes120" if seed else "nightly"
    folder = root / f"seed_{seed}"
    folder.mkdir()
    env = dict(os.environ, S2_THREADS=str(threads), S2_PREP_THREADS="2")
    if native:  # same C source, compiled for this container's CPU
        cc = root / "cc"
        cc.write_text('#!/bin/sh\nexec gcc -march=native -funroll-loops "$@"\n')
        cc.chmod(0o755)
        env["CC"] = str(cc.resolve())
    seconds, cpu, logs = {}, {}, {}
    for step in ("process", "stack", "evaluate"):
        params = (["--seed", str(seed), "--fakes", str(120 if seed else 0)] if step == "process"
                  else [str(folder / f"{tag}.npz")])
        before = resource.getrusage(resource.RUSAGE_CHILDREN)
        t0 = time.monotonic()
        p = subprocess.run([sys.executable, "-B", str(root / "code" / f"s2_{step}.py"), *params], env=env,
                           capture_output=True, text=True)
        seconds[step] = time.monotonic() - t0
        after = resource.getrusage(resource.RUSAGE_CHILDREN)
        cpu[step] = after.ru_utime + after.ru_stime - before.ru_utime - before.ru_stime
        logs[step] = (p.stdout + p.stderr)[-6000:]
        print(step, f"{seconds[step]:.1f}s", flush=True)
        if p.returncode:
            raise RuntimeError(f"{step} failed\n{logs[step]}")
    model = next((l.split(":")[1].strip() for l in open("/proc/cpuinfo") if l.startswith("model name")), "?")
    files = {p.name: p.read_bytes() for p in folder.iterdir() if p.suffix in (".json", ".npy")}
    stats = dict(download=download, requests=requests_log, files=len(hashes), mismatched=mismatched,
                 seconds=seconds, cpu_seconds=cpu, peak_rss_kb=resource.getrusage(resource.RUSAGE_CHILDREN).ru_maxrss,
                 cpu_model=model, native=native, flags=sorted({f for l in open("/proc/cpuinfo") if l.startswith("flags")
                                                               for f in l.split() if f.startswith(("avx", "fma"))}),
                 usable_cpus=len(os.sched_getaffinity(0)), logical_cpus=os.cpu_count(), region=os.environ.get("MODAL_REGION"),
                 cloud=os.environ.get("MODAL_CLOUD_PROVIDER"), workers=workers, threads=threads)
    return dict(files=files, stats=stats, logs=logs)


@app.function(cpu=4.0, memory=6144, timeout=1800, max_containers=1, retries=0)
def search_patch(*args):
    return _search(*args)


@app.function(cpu=0.5, memory=1024, timeout=900, max_containers=1, retries=0)
def whole_exposure(md5s):
    """Time one complete exposure (all CCDs), image then mask. Nothing is kept."""
    import requests
    out = []
    for md5 in md5s:
        t0 = time.monotonic()
        with requests.get(f"{API}/retrieve/{md5}/", stream=True, timeout=600) as r:
            r.raise_for_status()
            first = time.monotonic() - t0
            size = sum(len(b) for b in r.iter_content(1 << 20))
        out.append(dict(bytes=size, first=first, total=time.monotonic() - t0))
    return out, os.environ.get("MODAL_REGION")


@app.local_entrypoint()
def main(run: str = "e1_measured", seed: int = 20261223, cores: float = 4.0, workers: int = 5,
         region: str = "", native: bool = False, whole: bool = False):
    here = Path(__file__).resolve().parent.parent
    os.chdir(here)
    source = Path("data/search_runs") / run
    code = {p.name: p.read_text() for p in (source / "code").iterdir() if p.is_file()}
    scope = {}
    exec(code["fields.py"], scope)
    raw = Path(scope["RAW_DIR"])
    plan = json.loads((raw / "plan.json").read_text())
    import hashlib
    names = [f"{k}_{ext}_{kind}.fits" for k, _, _, want in plan for _, ext in want for kind in ("img", "dqm")]
    hashes = {n: hashlib.sha256((raw / n).read_bytes()).hexdigest() for n in names}
    placed = dict(region=region) if region else {}
    if whole:
        _, im, mk, _ = plan[0]
        print(whole_exposure.with_options(**placed).remote([im["md5sum"], mk["md5sum"]]))
        return
    out = Path("data/modal_patch") / (f"{run}_{seed}_c{cores:g}" + (f"_{region}" if region else "") + ("_native" if native else ""))
    out.mkdir(parents=True)  # refuses to overwrite
    start = time.monotonic()
    f = search_patch.with_options(cpu=(cores, cores), memory=6144, **placed)
    r = f.remote(code, scope["RAW_DIR"], scope["OUT"], plan, hashes, seed, workers, 8, native)
    r["stats"]["wall_including_start"] = time.monotonic() - start
    for name, data in r["files"].items():
        (out / name).write_bytes(data)
    (out / "logs.json").write_text(json.dumps(r["logs"], indent=1))
    (out / "stats.json").write_text(json.dumps(r["stats"], indent=1))
    s = r["stats"]
    print({k: s[k] for k in s if k != "requests"})
    print("saved", out)
