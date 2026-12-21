"""Development test on E1: old speed box against the bound-orbit limit, on identical injected maps."""
import json, os, shutil, subprocess, sys, time
from pathlib import Path
import numpy as np
sys.path.insert(0, str(next(p for p in Path(__file__).resolve().parents if p.name == "scripts")))
import codepaths  # noqa: E402
ROOT = Path("data/decam_single_season/v9/speed")
OLD, NEW = Path("data/decam_single_season/search_runs/e1_measured/code"), Path("scripts/common/v9/code")
RAW = Path("data/common/field_runs/e1/raw")
sys.path.insert(0, str(NEW.resolve()))
codepaths.add(1)
import field_search          # picks up s2_common from NEW, so the CCD margin is the wider one
src = field_search.SOURCES["e1"]
plan, tiles = field_search.layout(src)
tiles = {t["name"]: t for t in tiles}
names = sys.argv[1:]
for k, name in enumerate(names):
    t, base = tiles[name], ROOT/name
    if (base/"done").exists():
        continue
    shutil.rmtree(base, ignore_errors=True)
    (base/"raw").mkdir(parents=True)
    p = [[key, im, mk, w] for (key, im, mk, _), w in zip(plan, t["want"]) if w]
    (base/"raw/plan.json").write_text(json.dumps(p))
    for key, _, _, w in p:
        for _, ext in w:
            for kind in ("img", "dqm"):
                f = RAW/f"{key}_{ext}_{kind}.fits"
                if f.exists():
                    (base/"raw"/f.name).symlink_to(f.resolve())
                else:
                    print("missing", f.name)
    seed = f"seed_{20261230+k}"
    env = dict(os.environ, S2_THREADS="8", S2_PREP_THREADS="4")
    for arm, code in (("new", NEW), ("old", OLD)):
        shutil.copytree(code, base/arm/"code", ignore=shutil.ignore_patterns("__pycache__"))
        (base/arm/"code/fields.py").write_text(f"RA, DEC, LO, HI, RAW_DIR = {(t['ra'], t['dec'], src['lo'], src['hi'], str(base/'raw'))!r}\nOUT = {str(base/arm)!r}\n")
        (base/arm/seed).mkdir()
        maps = base/arm/seed/"nightly_fakes120.npz"
        steps = []
        if arm == "new":
            steps.append(["process", "--seed", seed[5:], "--fakes", "120"])
        else:
            maps.symlink_to((base/"new"/seed/maps.name).resolve())
            shutil.copyfile(base/"new"/seed/"fakes.json", maps.with_name("fakes.json"))
        for cmd in steps+[["stack", str(maps)], ["evaluate", str(maps)]]:
            t0 = time.time()
            with (base/arm/seed/f"{cmd[0]}.log").open("w") as f:
                subprocess.run([sys.executable, "-B", str(base/arm/"code"/f"s2_{cmd[0]}.py"), *cmd[1:]], env=env, stdout=f, stderr=f, check=True)
            print(name, arm, cmd[0], round(time.time()-t0, 1), "s", flush=True)
    (base/"done").touch()
tot = {}
for name in names:
    for arm in ("old", "new"):
        d = next((ROOT/name/arm).glob("seed_*"))
        e, c = (json.loads((d/f"{x}_wide_nightly_fakes120.json").read_text()) for x in ("evaluation", "candidates"))
        s = tot.setdefault(arm, dict(hit=[], mag=[], dist=[], track=[], other=0, tracks=0, cut=[]))
        for r in e["recovery"]:
            s["hit"].append(r["recovered"]); s["track"].append(r["track_recovered"]); s["mag"].append(r["mag"]); s["dist"].append(r["dist_au"])
        s["other"] += len(e["candidates"]); s["tracks"] = c["trajectories"]; s["cut"].append(round(c["threshold"], 2))
for arm, s in tot.items():
    h, tr, d = np.array(s["hit"]), np.array(s["track"]), np.array(s["dist"])
    print(arm, "recovered", h.sum(), "/", len(h), "right track", tr.sum(), "other peaks", s["other"], "paths", s["tracks"], "cutoffs", s["cut"])
    for lo, hi in ((250, 300), (300, 372), (372, 500), (500, 2000)):
        q = (d >= lo) & (d < hi)
        print(f"   {lo}-{hi} AU: {h[q].sum()}/{q.sum()}, right track {tr[q].sum()}")
