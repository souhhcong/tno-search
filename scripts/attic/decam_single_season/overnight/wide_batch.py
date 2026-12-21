"""Wider 2015/2017 check of many detections, a few at a time so the disk does not fill. Resumes.

    wide_batch.py run FIELD...          lists, motion errors, downloads, maps, calibration, scores, cleanup
    wide_batch.py judge FIELD NAME      one detection whose maps exist

Same nights, paths, score and cutoff as wide_check.py: 6.0, and 4 without the best night. The cutoff was fixed first."""
import json
import os
import shutil
import subprocess
import sys
import time
from pathlib import Path
sys.path.insert(0, str(next(p for p in Path(__file__).resolve().parents if p.name == "scripts")))
import codepaths  # noqa: E402

os.environ.setdefault("ARCHIVE_WORKERS", "12")
os.environ.setdefault("V10_DEVICE", "metal")  # stop if the GPU fails, never fall back to the CPU
codepaths.add()
sys.path.insert(0, str(Path(__file__).resolve().parent))
import numpy as np  # noqa: E402
import cross_archive as ca  # noqa: E402

step, fields = sys.argv[1], sys.argv[2:3] if sys.argv[1] == "judge" else sys.argv[2:]
HERE = Path("data/decam_single_season/overnight/seasons")
CUT, DROP, MARGIN, SIZE, SIG = 6.0, 4.0, 38 + 100, 4, 1.6/2.355
DONE = {("x2", "t-03+02_1"), ("x1", "t+02+01_0"), ("c3", "t+00+00_0"), ("c3", "t+03-04_1"), ("x3", "t+05-01_0")}


def home(field):
    return Path("data/decam_single_season/e1_v10_3/field/tiles" if field == "e1" else f"data/decam_single_season/overnight/{field}/field/tiles")


def point_to(field):
    """cross_maps copies these two paths when it is imported, so one process serves one field."""
    ca.RAW, ca.ROOT = HERE/field/"raw", HERE/"wide_all"/field
    ca.RAW.mkdir(parents=True, exist_ok=True)
    ca.ROOT.mkdir(parents=True, exist_ok=True)


def detections(field):
    """Priority detections, or every compact one in E1. The same peak found twice counts once."""
    from v9_motion import Projection, refine_candidates, start
    path = ca.ROOT/"queue.json"
    if path.exists():
        return ca.read(path)
    jobs = []
    for review in sorted(home(field).glob("*/seed_0/review.json")):
        good = [r for r in ca.read(review) if not r["extended"] and (r["priority"] or field == "e1")]
        if not good:
            continue
        tile, arm = review.parents[1].name, review.parent
        point = ca.read(arm/"input.json")["config"][:2]
        cand = ca.read(arm/"candidates_wide_nightly.json")["candidates"]
        with np.load(arm/"nightly.npz") as z:
            ref, times = float(z["ref"]), z["mjd"]
            m, seen = Projection(times, ref, point), []
            for r, a in zip(good, refine_candidates(z, point, [cand[r["index"]] for r in good])):
                q = start(a, m.w)
                name = f"{tile}_{r['index']}"
                if (field, name) in DONE or any(np.linalg.norm(m.track(q)-t, axis=1).max() < 2 for t in seen):
                    continue
                seen.append(m.track(q))
                jobs.append(dict(name=name, tile=tile, point=point, ref=ref, times=times.tolist(), q=q.tolist(),
                                 rank=r["rank"], discovery=r["score"]))
    ca.save(path, jobs)
    return jobs


def motion_errors(field, jobs):
    """Motion errors of faint simulated objects in one well covered tile of the field."""
    import v9_search as v9
    from v9_motion import Projection, refine_candidates, start
    out = HERE/field/"errors.json"
    if out.exists():
        return
    old = [p for p in Path("data/decam_single_season/prediction_check").glob(f"errors_{field}_*.json")]
    rows = [e for p in old for e in ca.read(p)]
    if not old:
        tile = max({j["tile"] for j in jobs}, key=lambda t: ca.read(home(field)/t/"done.json")["covered"])
        src, ns = home(field)/tile, {}
        exec((src/"code/fields.py").read_text(), ns)
        v9.ROOT = HERE/field/"errors"
        v9.ROOT.mkdir(exist_ok=True)
        for seed in (7101, 7102, 7103, 7104):
            name = f"{field}_{seed}"
            shutil.rmtree(v9.ROOT/name, ignore_errors=True)
            v9.FIELDS[name] = (ns["RA"], ns["DEC"], ns["LO"], ns["HI"], str(src/"raw"))
            work = v9.run(name, name, seed, model=Path("scripts/common/v9/model.json"), process_driver=Path("scripts/common/v10_process.py").resolve(),
                          stack_driver=Path("scripts/common/v10_stack.py").resolve())
            point = (ns["RA"], ns["DEC"])
            with np.load(work/"nightly_fakes120.npz") as z:
                z = dict(z)
            m = Projection(z["mjd"], float(z["ref"]), point)
            cand = ca.read(work/"candidates_wide_nightly_fakes120.json")["candidates"]
            at = np.array(m.w.world_to_pixel_values([c["ra"] for c in cand], [c["dec"] for c in cand])).T
            for k in ca.read(work/"fakes.json"):
                true = np.r_[np.array(m.w.world_to_pixel_values(k["ra"], k["dec"])), k["ve"], k["vn"], k["inv_d"]]
                hit = [c for c, x in zip(cand, at) if np.hypot(*(x-true[:2])) < 2 and c["score"] > c["threshold"]]
                if hit:
                    c = max(hit, key=lambda c: c["score"])
                    rows.append(dict(score=c["score"], q=start(next(refine_candidates(z, point, [c])), m.w).tolist(), qt=true.tolist(), seed=seed))
            (work/"nightly_fakes120.npz").unlink()
    ca.save(out, rows)
    print(field, "motion errors from", sum(e["score"] < 8.5 for e in rows), "faint simulated objects", flush=True)


def outline(field, job, rows):
    from known_query import ccd_wcs
    from v9_motion import Projection
    from wide_paths import family, tracks
    path = ca.ROOT/f"{job['name']}_adjacent.json"
    if path.exists():
        return ca.read(path)["plan"]
    q, m = np.array(job["q"]), Projection(np.array([r[1]["mjd_obs"] for r in rows]), job["ref"], job["point"])
    xy = tracks(m, q, family(Projection(np.array(job["times"]), job["ref"], job["point"]), q))
    lo, hi, plan = xy.min(0) - MARGIN, xy.max(0) + MARGIN, []
    for k, (key, im, mk, _) in enumerate(rows):
        want = []
        for i, h in enumerate(ca.read(ca.RAW/f"{key}_hdr.json")[1:], 1):
            w, nx, ny = ccd_wcs(h)
            box = np.array(m.w.world_to_pixel_values(*w.all_pix2world([0, nx, 0, nx, nx/2], [0, 0, ny, ny, ny/2], 0))).T
            if (box.max(0) > lo[k]).all() and (box.min(0) < hi[k]).all():
                want.append([i, h["EXTNAME"]])
        if want:
            plan.append([key, im, mk, want])
    lo, hi = lo.min(0), hi.max(0)
    ca.save(path, dict(origin=((lo+hi)/2).tolist(), extent=np.ceil((hi-lo)/2+20).astype(int).tolist(), plan=plan))
    return plan


def lose(jobs, key, exts, why):
    """Leave CCDs that cannot be fetched or read out of these maps."""
    print("left out", key, sorted(exts), why, flush=True)
    for job in jobs:
        path = ca.ROOT/f"{job['name']}_adjacent.json"
        d = ca.read(path)
        for r in d["plan"]:
            if r[0] == key:
                r[3] = [w for w in r[3] if w[1] not in exts]
        d["plan"] = [r for r in d["plan"] if r[3]]
        ca.save(path, d)


def download(field, jobs, rows):
    import field_search as fs
    from archive_pool import ArchivePool
    union = {}
    for job in jobs:
        for key, im, mk, want in outline(field, job, rows):
            union.setdefault(key, [key, im, mk, set()])[3].update(map(tuple, want))
    plan = [[k, im, mk, sorted(map(list, w))] for k, im, mk, w in union.values()]
    missing = [(r, [w for w in r[3] for s in ("img", "dqm") if not (ca.RAW/f"{r[0]}_{w[1]}_{s}.fits").exists()]) for r in plan]
    if field == "e1":
        for r, miss in missing:
            for w in miss:
                for s in ("img", "dqm"):
                    src, dst = Path("data/decam_single_season/cross_season/raw")/f"{r[0]}_{w[1]}_{s}.fits", ca.RAW/f"{r[0]}_{w[1]}_{s}.fits"
                    if src.exists() and not dst.exists():
                        dst.symlink_to(src.resolve())
    for k in range(3):
        try:
            ca.fetch(plan)
            return
        except Exception as ex:
            print(field, "download attempt", k+1, repr(ex)[:120], flush=True)
            time.sleep(30)
    f = fs.Field.__new__(fs.Field)
    f.root, f.raw = ca.ROOT, ca.RAW
    with ArchivePool(per_host=2) as pool:
        for key, im, mk, want in plan:
            for s, meta in (("img", im), ("dqm", mk)):
                miss = [w for w in want if not f.path(key, w[1], s).exists()]
                if miss:
                    try:
                        f.retrieve(key, s, meta["md5sum"], miss, pool=pool, force_stream=True, verify_md5=True)
                    except Exception as ex:
                        lose(jobs, key, {w[1] for w in miss}, repr(ex)[:120])


def maps(job):
    import cross_maps
    try:
        return cross_maps.build(job, "adjacent")
    except RuntimeError as ex:
        if "disk reserve" in str(ex):
            raise
    except Exception:
        pass
    from astropy.io import fits
    for key, _, _, want in ca.read(ca.ROOT/f"{job['name']}_adjacent.json")["plan"]:
        for _, ext in want:
            try:
                for s in ("img", "dqm"):
                    with fits.open(ca.RAW/f"{key}_{ext}_{s}.fits") as h:
                        h[-1].data.sum()
            except Exception as ex:
                lose([job], key, {ext}, repr(ex)[:100])
    return cross_maps.build(job, "adjacent")


def judge(field, name, n=60):
    """Empty positions and simulated objects first, then the detection itself."""
    import cross_season
    import v9_link
    from scipy.ndimage import map_coordinates
    from v9_motion import ESCAPE, HIGH, LOW, Projection
    from wide_paths import family
    v9_link.alternatives = family
    job = next(j for j in detections(field) if j["name"] == name)
    q0, ref, point = np.array(job["q"]), job["ref"], job["point"]
    old = Projection(np.array(job["times"]), ref, point)
    path, origin = maps(job)
    with np.load(path) as z:
        z = dict(z)
    origin, m = np.array(origin), Projection(z["mjd"], ref, point)
    pix, half = float(z["pix"]), np.array([z["nx"], z["ny"]])/2 - .5

    def search(q, psi=z["psi"]):
        return v9_link.search(old, m, (psi, z["phi"], pix), q, origin)

    with np.load(home(field)/job["tile"]/"seed_0/nightly.npz") as d:
        xy = old.track(q0)*[-1, 1]/float(d["pix"]) + np.array([d["nx"], d["ny"]])/2 - .5
        p, f = (np.array([map_coordinates(a[k], xy[k, ::-1, None], order=1)[0] for k in range(len(a))]) for a in (d["psi"], d["phi"]))
    flux = p[f > 0].sum()/f[f > 0].sum()
    rng = np.random.default_rng(20261213)
    noise = []
    for _ in range(n//2):
        a, r = rng.uniform(0, 2*np.pi), rng.uniform(25, 95)
        noise += [[s["score"], s["drop"]] for s in search(q0 + np.r_[r*np.cos(a), r*np.sin(a), 0, 0, 0]) if s]
    errors = [e for e in ca.read(HERE/field/"errors.json") if e["score"] < 8.5]
    sims = {}
    for scale in (1.0, 0.8):
        sims[str(scale)] = rows = []
        for _ in range(n):
            e = errors[rng.integers(len(errors))]
            true = q0 + np.r_[rng.uniform(-15, 15, 2), 0, 0, 0]
            q = true + np.array(e["q"]) - e["qt"]
            q[4] = np.clip(q[4], LOW, HIGH)
            q[2:4] *= min(1, ESCAPE*q[4]**1.5/max(1e-30, np.linalg.norm(q[2:4])))
            psi = z["psi"].copy()
            for k, (x, y) in enumerate((m.track(true) - origin)*[-1/pix, 1/pix] + half):
                s = np.s_[max(round(y)-12, 0):round(y)+13, max(round(x)-12, 0):round(x)+13]
                yy, xx = np.mgrid[s]
                psi[k][s] += scale*flux*z["phi"][k][s]*np.exp(-((xx-x)**2+(yy-y)**2)*pix**2/(4*SIG**2))
            pos, _ = search(q, psi)
            if not pos:
                rows.append([0, 0, 99, True])
                continue
            got = np.array(pos["q"])
            off = float(np.sqrt(((m.track(got)-m.track(true))**2).sum(1).mean()))
            rows.append([pos["score"], pos["drop"], off, cross_season.measure(m, dict(z, psi=psi), origin, got, ref)[0]["extended"]])
    pos, neg = search(q0)
    out = dict(job, nights=len(m.dt), noise=noise, sims=sims, positive=pos, negative=neg, passed=False)
    if pos:
        q = np.array(pos["q"])
        row, track = cross_season.measure(m, z, origin, q, ref)
        cross_season.stamps(z, track, row, ca.ROOT/name/"cutouts.png")
        out.update(measured=row, passed=bool(pos["score"] >= CUT and pos["drop"] >= DROP and not row["extended"]))
    ca.save(ca.ROOT/name/"result.json", out)
    caught = {k: np.mean([r[0] >= CUT and r[1] >= DROP and r[2] < 2 and not r[3] for r in v]) for k, v in sims.items()}
    print(field, name, "score %.2f drop %.2f nights %d of %d | inverted %.2f | noise max %.2f | catch %.0f%% / %.0f%% | %s" % (
        *((pos["score"], pos["drop"], pos["nights"]) if pos else (0, 0, 0)), len(m.dt), neg["score"] if neg else 0,
        max([s[0] for s in noise], default=0), 100*caught["1.0"], 100*caught["0.8"], "PASSED" if out["passed"] else "no link" if pos else "too few nights"), flush=True)


def run(field):
    from season_lists import choose
    jobs = detections(field)
    if field == "e1":
        for p in Path("data/decam_single_season/cross_season/raw").glob("*_hdr.json"):
            if not (ca.RAW/p.name).exists():
                (ca.RAW/p.name).symlink_to(p.resolve())
    print(time.strftime("%H:%M:%S"), field, len(jobs), "detections", flush=True)
    rows = choose(field, jobs[0]["ref"], ca.RAW)
    motion_errors(field, jobs)
    keep = {p.name for p in ca.RAW.glob("*.fits")} if not (ca.ROOT/"keep.json").exists() else set(ca.read(ca.ROOT/"keep.json"))
    ca.save(ca.ROOT/"keep.json", sorted(keep))
    todo = sorted((j for j in jobs if not (ca.ROOT/j["name"]/"result.json").exists()), key=lambda j: (j["point"][1], j["point"][0]))
    for first in range(0, len(todo), SIZE):
        batch = todo[first:first+SIZE]
        t = time.time()
        download(field, batch, rows)
        print(time.strftime("%H:%M:%S"), field, [j["name"] for j in batch], "downloaded in %.1f min, free %.0f GB" % ((time.time()-t)/60, shutil.disk_usage(".").free/1e9), flush=True)
        for job in batch:
            try:
                maps(job)
            except Exception as ex:
                print("MAPS FAILED", field, job["name"], repr(ex)[:200], flush=True)
        work = [subprocess.Popen([sys.executable, "-B", __file__, "judge", field, j["name"]]) for j in batch if (ca.ROOT/j["name"]/"adjacent/maps.json").exists()]
        for w in work:
            w.wait()
        later = {f"{r[0]}_{w[1]}_{s}.fits" for j in todo[first+SIZE:] for r in outline(field, j, rows) for w in r[3] for s in ("img", "dqm")}
        for job in batch:
            result = ca.ROOT/job["name"]/"result.json"
            if result.exists() and not ca.read(result)["passed"]:
                (ca.ROOT/job["name"]/"adjacent/nightly.npz").unlink(missing_ok=True)
                (ca.ROOT/job["name"]/"adjacent/maps.json").unlink(missing_ok=True)
            else:  # keep the images of anything that passed or failed to run
                later |= {f"{r[0]}_{w[1]}_{s}.fits" for r in outline(field, job, rows) for w in r[3] for s in ("img", "dqm")}
        for p in ca.RAW.glob("*.fits"):
            if p.name not in later and p.name not in keep:
                p.unlink()
    print(time.strftime("%H:%M:%S"), field, "finished", sum((ca.ROOT/j["name"]/"result.json").exists() for j in jobs), "of", len(jobs), flush=True)


if __name__ == "__main__":
    if step == "judge":
        point_to(fields[0])
        judge(fields[0], sys.argv[3])
    elif len(fields) > 1:
        for name in fields:
            if subprocess.run([sys.executable, "-B", __file__, "run", name]).returncode:
                print("FIELD FAILED", name, flush=True)
        print("ALL FINISHED", flush=True)
    else:
        point_to(fields[0])
        run(fields[0])
