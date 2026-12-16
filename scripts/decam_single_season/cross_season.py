"""Run E1 cross-season follow-up from the project root. Offline unless --fetch."""

import argparse
import concurrent.futures as cf
import threading

import numpy as np
from astropy.time import Time
import sys
from pathlib import Path
sys.path.insert(0, str(next(p for p in Path(__file__).resolve().parents if p.name == "scripts")))
import codepaths; codepaths.add()  # noqa: E401,E402
from cross_archive import ROOT, fetch, inventory, read, save
from cross_fit import catalog, fit, peaks
from cross_maps import build, inputs
from cross_plan import STRICT, prepare, queue
from PIL import Image, ImageDraw
from scipy.ndimage import map_coordinates
from v9_link import search
from v9_motion import Projection
from v9_rank import morphology, sample


def stats(t, ref, values):
    good = np.isfinite(values)
    s = np.clip(values[good], -4, 4)
    n = len(s)
    score = float(s.sum() / np.sqrt(n)) if n else None
    drop = float((s.sum() - s.max()) / np.sqrt(n - 1)) if n >= 2 else None
    eligible = n >= 5 and min(sum(t[good] < ref), sum(t[good] > ref)) >= 2
    years = Time(t, format="mjd").datetime
    return dict(
        nights=n,
        score=score,
        drop=drop,
        eligible=bool(eligible),
        accepted=bool(eligible and score >= 6.5 and drop >= 4),
        nightly={
            d.date().isoformat(): float(v) if np.isfinite(v) else None
            for d, v in zip(years, values, strict=True)
        },
    )


def stamps(z, track, summary, path):
    w = 180
    canvas = Image.new("RGB", (4 * w, w * ((len(track) + 3) // 4)), "#102139")
    draw = ImageDraw.Draw(canvas)
    dy, dx = np.mgrid[-24:25, -24:25]
    center = np.array([z["nx"], z["ny"]]) / 2 - 0.5
    for k, ((date, value), xy, p, f) in enumerate(
        zip(summary["nightly"].items(), track, z["psi"], z["phi"], strict=True)
    ):
        x, y = center + xy * [-1, 1] / float(z["pix"])
        coord = [y - dy, x + dx]
        a, b = (map_coordinates(m, coord, order=1, cval=0) for m in (p, f))
        gray = np.clip(110 + 30 * a / np.sqrt(np.maximum(b, 1e-30)), 0, 255).astype(
            "uint8"
        )
        rgb = np.repeat(gray[:, :, None], 3, axis=2)
        rgb[b <= 0] = [29, 62, 97]
        left, top = k % 4 * w, k // 4 * w
        canvas.paste(Image.fromarray(rgb).resize((147, 147)), (left + 16, top + 6))
        draw.ellipse((left + 77, top + 67, left + 101, top + 91), outline="#ffb450")
        draw.text(
            (left + 16, top + 156),
            date + "   " + ("masked" if value is None else f"{value:+.2f}"),
            fill="white",
        )
    canvas.save(path)


def measure(m, z, origin, q, ref):
    track = m.track(q) - origin
    stamp = sample(z, track[None], np.ones(1), True)[0]
    row = stats(z["mjd"], ref, stamp[:, 0].astype(float))
    _, veto = morphology(stamp)
    row["extended"] = bool(veto)
    row["accepted"] &= not veto
    return row, track


def evaluate(job, stage, adj=None):
    path, origin = build(job, stage)
    with np.load(path) as maps:
        z = dict(maps)
    t = z["mjd"]
    ref = job["ref"]
    m = Projection(t, ref, job["point"])
    q = np.array(job["q"])
    row = {}
    if stage == "adjacent":
        discovery = Projection(np.array(job["times"]), ref, job["point"])
        pos, neg = search(
            discovery, m, (z["psi"], z["phi"], float(z["pix"])), q, origin
        )
        row.update(
            positive=pos, negative=neg, baseline=measure(m, z, origin, q, ref)[0]
        )
        if pos:
            q = np.array(pos["q"])
    else:
        if adj is None:
            raise ValueError("missing adjacent result")
        if adj["accepted"]:
            q = np.array(adj["q"])
        row["source"] = "linked" if adj["accepted"] else "discovery"
    summary, track = measure(m, z, origin, q, ref)
    row.update(summary, q=q.tolist())
    if stage == "adjacent":
        row["accepted"] = bool(pos and pos["accepted"] and row["accepted"])
        row["catalog"] = catalog(job, q)
        if row["accepted"]:
            tile = job["name"].rsplit("_", 1)[0]
            with np.load(STRICT / ("replay_" + tile) / "seed_0/nightly.npz") as disc:
                data = peaks(disc, job, q, [0, 0]) + peaks(z, job, q, origin)
            row["orbit"] = fit(job, q, data)
    stamps(z, track, row, path.parent / "cutouts.png")
    save(path.parent / "score.json", row)
    print(job["name"], stage, row["nights"], row["score"], row["accepted"], flush=True)
    return row


def fmt(x):
    return "—" if x is None else f"{x:+.2f}"


def report(results):
    save(ROOT / "results.json", results)
    lines = [
        "# E1 cross-season review",
        "",
        "The adjacent score is the best of many trajectories on 2015 and 2017 images. The negative control uses the same search with inverted flux. Scores are not Gaussian significances. The 2014 and 2018 check uses a fixed prediction, reverting to the discovery trajectory when the link fails.",
        "",
        "The links open 24″ matched-filter stamps. North is up, blue is masked and the circle marks the prediction. No automatic MPC submission.",
        "",
        "| Candidate | Priority | 2016 extra | Fixed | Adjacent | Drop best | Inverted | Reserve | Status |",
        "|---|---|---:|---:|---:|---:|---:|---:|---|",
    ]
    for r in results:
        a, b = r["adjacent"], r.get("reserve")

        def cell(stage, d):
            if not d:
                return "—"
            return f"[{fmt(d['score'])} ({d['nights']} nights)]({r['name']}/{stage}/cutouts.png)"

        lines.append(
            " | ".join(
                [
                    r["name"],
                    ["High", "Medium", "Low"][r["tier"]],
                    fmt(r["score"]),
                    fmt(a["baseline"]["score"]),
                    cell("adjacent", a),
                    fmt(a["drop"]),
                    fmt((a["negative"] or {}).get("score")),
                    cell("reserve", b),
                    r["status"],
                ]
            )
        )
    (ROOT / "REPORT.md").write_text("\n".join(lines) + "\n")


def _run_stage(stage, plan, jobs, allow_fetch, parser, evaluate_fn):
    missing = sum(not f.is_file() for f in inputs(plan))
    print(stage, len(plan), "exposures, missing", missing, "files", flush=True)
    if missing:
        if not allow_fetch:
            parser.error("incomplete cache, run with --fetch")
        if len(jobs) > 1:
            manifests = {
                job["name"]: list(
                    inputs(read(ROOT / f"{job['name']}_{stage}.json")["plan"])
                )
                for job in jobs
            }
            priority = {f.name for f in manifests[jobs[0]["name"]]}
            pending = list(jobs)
            futures = {}
            lock = threading.Lock()
            with cf.ThreadPoolExecutor(1) as eval_pool:

                def dispatch():
                    with lock:
                        ready = [
                            j
                            for j in pending
                            if all(f.is_file() for f in manifests[j["name"]])
                        ]
                        for j in ready:
                            pending.remove(j)
                            futures[j["name"]] = eval_pool.submit(evaluate_fn, j)

                dispatch()
                fetch(plan, on_done=dispatch, priority=priority)
                dispatch()
                return [futures[j["name"]].result() for j in jobs]
        fetch(plan)
    return [evaluate_fn(job) for job in jobs]


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument(
        "--fetch", action="store_true", help="Retrieve missing public headers and CCDs"
    )
    p.add_argument(
        "--plan", action="store_true", help="Show missing files without building maps"
    )
    p.add_argument("--adjacent-only", action="store_true")
    p.add_argument(
        "--linked-reserve",
        action="store_true",
        help="Only fetch and evaluate reserve years for candidates that linked in adjacent",
    )
    p.add_argument(
        "--narrow-reserve",
        action="store_true",
        help="Use a 38\" fixed-track reserve box instead of the full 50\"/yr corridor (faster, may shift scores by ~0.05)",
    )
    args = p.parse_args()
    if not (ROOT / "inventory.json").exists():
        if not args.fetch:
            p.error("missing inventory, run with --fetch")
        inventory()
    if (ROOT / "queue.json").exists() and read(ROOT / "queue.json") != queue():
        p.error(
            "E1 inputs changed, archive the previous cross_season folder before restarting"
        )
    adj_path = ROOT / "adjacent.json"
    adj_plan = read(adj_path) if adj_path.exists() else prepare(False)
    if args.plan:
        missing = sum(not f.is_file() for f in inputs(adj_plan))
        print("adjacent", len(adj_plan), "exposures, missing", missing, "files", flush=True)
        if not args.adjacent_only:
            res_path = ROOT / "reserve.json"
            if res_path.exists():
                res_plan = read(res_path)
            elif args.narrow_reserve:
                jobs = read(ROOT / "queue.json")
                trajs = {j["name"]: j["q"] for j in jobs if j["tier"] == 0}
                res_plan = prepare(True, trajectories=trajs, write=False)
            else:
                res_plan = prepare(True, write=False)
            missing = sum(not f.is_file() for f in inputs(res_plan))
            print("reserve", len(res_plan), "exposures, missing", missing, "files", flush=True)
        return
    jobs = read(ROOT / "queue.json")
    adj_results = _run_stage(
        "adjacent", adj_plan, jobs, args.fetch, p, lambda job: evaluate(job, "adjacent")
    )
    results = []
    for job, a in zip(jobs, adj_results, strict=True):
        row = dict(
            job,
            adjacent=a,
            status="Insufficient coverage" if not a["positive"] else "No link",
        )
        if a["accepted"]:
            row["status"] = "Link for review"
        results.append(row)
    if not args.adjacent_only:
        reserve_rows = [
            row
            for row in results
            if row["tier"] == 0
            and (not args.linked_reserve or row["adjacent"]["accepted"])
        ]
        if reserve_rows:
            res_path = ROOT / "reserve.json"
            if res_path.exists():
                res_plan = read(res_path)
            else:
                names = (
                    {row["name"] for row in reserve_rows}
                    if args.linked_reserve
                    else None
                )
                if args.narrow_reserve:
                    trajs = {
                        row["name"]: (
                            row["adjacent"]["q"]
                            if row["adjacent"]["accepted"]
                            else row["q"]
                        )
                        for row in reserve_rows
                    }
                    res_plan = prepare(True, trajectories=trajs, names=names)
                else:
                    res_plan = prepare(True, trajectories=None, names=names)
            res_results = _run_stage(
                "reserve",
                res_plan,
                reserve_rows,
                args.fetch,
                p,
                lambda row: evaluate(row, "reserve", row["adjacent"]),
            )
            for row, b in zip(reserve_rows, res_results, strict=True):
                a = row["adjacent"]
                row["reserve"] = b
                if a["accepted"] and b["accepted"]:
                    row["status"] = "Review both stages"
                elif b["accepted"]:
                    row["status"] = "Review reserve only"
    if args.adjacent_only:
        save(ROOT / "adjacent_results.json", results)
    else:
        report(results)


if __name__ == "__main__":
    main()
