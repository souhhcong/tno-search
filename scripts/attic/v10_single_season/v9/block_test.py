"""Same fakes, same sky: 3x3 boxes prepared together against nine boxes prepared separately."""
import json, os, re, shutil, subprocess, sys, time
from pathlib import Path
import numpy as np
sys.path.insert(0, str(next(p for p in Path(__file__).resolve().parents if p.name == "scripts")))
import codepaths  # noqa: E402
ROOT, CODE, RAW = Path("data/decam_single_season/v9/block"), Path("scripts/common/v9/code"), Path("data/common/field_runs/e1/raw")
sys.path.insert(0, str(CODE.resolve())); codepaths.add(1)
import s2_common, field_search
src = field_search.SOURCES["e1"]
_, tiles = field_search.layout(src)
tiles = {t["name"]: t for t in tiles}
SEED = 20261240


def setup(folder, ra, dec, block):
    shutil.rmtree(folder, ignore_errors=True)
    (folder/"raw").mkdir(parents=True); (folder/f"seed_{SEED}").mkdir()
    shutil.copytree(CODE, folder/"code", ignore=shutil.ignore_patterns("__pycache__"))
    (folder/"code/fields.py").write_text(f"RA, DEC, LO, HI, RAW_DIR = {(ra, dec, src['lo'], src['hi'], str(folder/'raw'))!r}\nOUT = {str(folder)!r}\nBLOCK = {block}\n")
    field_search.BOX_ARCMIN = 10.*block
    plan, t = wants(ra, dec)
    (folder/"raw/plan.json").write_text(json.dumps(plan)); n = 0
    for key, _, _, w in plan:
        for _, ext in w:
            for kind in ("img", "dqm"):
                f = RAW/f"{key}_{ext}_{kind}.fits"
                if f.exists(): (folder/"raw"/f.name).symlink_to(f.resolve())
                else: n += 1
    if n: print(folder, "missing files", n)


def wants(ra0, dec0):
    plan = json.loads(Path(src["raw"], "plan.json").read_text()); ref = (src["lo"]+src["hi"])/2
    mj = np.array([im["mjd_obs"] for _, im, _, _ in plan]); low, high = field_search.footprint(ra0, dec0, mj, ref); out = []
    for k, (key, im, mk, _) in enumerate(plan):
        need = []
        for i, h in enumerate(json.loads(Path(src["raw"], f"{key}_hdr.json").read_text())[1:], 1):
            w, nx, ny = field_search.ccd_wcs(h); r, d = w.all_pix2world([0, nx, 0, nx, nx/2], [0, 0, ny, ny, ny/2], 0)
            en = np.array([(r-ra0)*np.cos(np.radians(dec0)), d-dec0])*3600
            if (en.max(1) > low[k]).all() and (en.min(1) < high[k]).all(): need.append([i, h["EXTNAME"]])
        if need: out.append([key, im, mk, need])
    return out, None


def step(folder, name, *params, env=dict(S2_THREADS="8", S2_PREP_THREADS="4")):
    t0 = time.time(); log = folder/f"seed_{SEED}/{name}.log"
    with log.open("w") as f:
        r = subprocess.run(["/usr/bin/time", "-l", sys.executable, "-B", str(folder/"code"/f"s2_{name}.py"), *map(str, params)], env=dict(os.environ, **env), stdout=f, stderr=f)
    s = log.read_text()
    if r.returncode: print(s[-1500:]); raise SystemExit(1)
    cpu = re.search(r"([\d.]+) real\s+([\d.]+) user\s+([\d.]+) sys", s)
    return time.time()-t0, float(cpu[2])+float(cpu[3]), int(re.search(r"(\d+)\s+maximum resident", s)[1])/1e9


def score(folder, fakes, inside=None):
    c = json.loads(next((folder/f"seed_{SEED}").glob("candidates_wide_*.json")).read_text())
    cand = [p for p in c["candidates"] if p["score"] > p["threshold"]]
    cr, cd = np.array([p["ra"] for p in cand]), np.array([p["dec"] for p in cand])
    hit = {}
    used = np.zeros(len(cand), bool)
    for i, f in enumerate(fakes):
        if len(cand):
            m = np.hypot((cr-f["ra"])*np.cos(np.radians(f["dec"])), cd-f["dec"])*3600 < 2
            if m.any(): hit[i] = max(cand[k]["score"] for k in np.flatnonzero(m)); used |= m
    return hit, c, [p for p, u in zip(cand, used) if not u]


if __name__ == "__main__":
    ref = tiles["t+00+00"]
    big = ROOT/"block"
    tag = "nightly_fakes1080.npz"
    setup(big, ref["ra"], ref["dec"], 3)
    tp = step(big, "process", "--seed", SEED, "--fakes", 1080); print("block process: wall, cpu s, GB", np.round(tp, 1), flush=True)
    ts = step(big, "stack", big/f"seed_{SEED}"/tag); print("block stack:", np.round(ts, 1), flush=True)
    fakes = json.loads((big/f"seed_{SEED}/fakes.json").read_text())
    B, _, other = score(big, fakes)
    S, so, T = {}, [], np.zeros((2, 2))
    for i in (-1, 0, 1):
        for j in (-1, 0, 1):
            t = tiles[f"t{i:+03d}{j:+03d}"]; f = ROOT/t["name"]
            setup(f, t["ra"], t["dec"], 1)
            a = step(f, "process", "--seed", SEED, "--fakes-file", big/f"seed_{SEED}/fakes.json"); b = step(f, "stack", f/f"seed_{SEED}"/tag)
            T += [a[:2], b[:2]]
            h, _, o = score(f, fakes); so += o
            for k, v in h.items(): S[k] = max(v, S.get(k, 0))
            (f/f"seed_{SEED}"/tag).unlink()
    print("nine singles: process wall/cpu, stack wall/cpu", T.round(0).tolist())
    both = set(B) & set(S)
    print(f"fakes {len(fakes)}: block {len(B)}, singles {len(S)}, both {len(both)}, block only {len(set(B)-both)}, singles only {len(set(S)-both)}")
    print("median score change", np.median([B[k]-S[k] for k in both]), "other peaks block/singles", len(other), len(so))
    json.dump(dict(block=B, single=S), open(ROOT/"result.json", "w"))
