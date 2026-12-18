"""Frozen reference inputs and outputs of the Rubin linker, per stage, to check new versions quickly (docs/rubin.md).

    .venv/bin/python -B -m scripts.rubin.golden record              # once: build data/rubin/survey_link/golden/
    .venv/bin/python -B -m scripts.rubin.golden check [--slow]      # after any change: stages, then whole patches

`record` takes a fixed selection of development patches per step (typical, busy and deep-drilling ones), and for each:
- rows.npz: the patch's exact input rows (real background plus injected or known detections), so the patch can be rerun
  alone in seconds without loading the 18 M alert export;
- result.json: links, shuffle identities and counts copied from the run named by --reference;
- stages.pkl.gz (quick patches only): sampled calls of each stage with their outputs, recorded while rerunning the patch
  with the NumPy path (rubin_link_snr.GPU_CHI = False): night merge, neighbour search (gpu_balls), chi-square thinning
  (_hopeless_w), seed fits (fit_w), late-night choice (_best_late_w) and, per seed subset, the seeds whose fit passes.
  Large calls are recorded on a random subset of their rows (each of those stages works row by row).
Recording also reruns each patch end to end and stops if that differs from result.json. manifest.json holds the sha256
of every file and the code they were made with. Nothing in golden/ is ever rewritten by `check`.

`check` replays every recorded stage call with the current code and compares exactly (fits: state, covariance and chi
equal to the last bit), then reruns each patch end to end (--slow adds the COSMOS known-TNO patch, about 13 min) and
compares links and shuffle identities and counts with result.json. It names the first stage that differs.
"""
from __future__ import annotations

import argparse
import gzip
import hashlib
import json
import pickle
import time
from pathlib import Path

import numpy as np

from scripts.rubin import night_merge
from scripts.rubin import rubin_link_gpu as G
from scripts.rubin import rubin_link_snr as R
from scripts.rubin import survey_merge as M
from scripts.rubin import survey_link as S
from scripts.rubin.rubin_link import Night

GOLD = S.OUT / "golden"
WINDOW = "all"
# step -> (quick patches, slow patches). Quick: under about 40 s each with the NumPy path, chosen by hand from the
# merge_win_dev run: median-sized, busy and deep-drilling (382 EDFS, 383, 451, 1767 next to COSMOS) patches.
SELECTION = {
    "pos": ((1307, 1665, 1767, 382, 451), ()),
    "neg": ((1307, 1665, 382), ()),
    "inj600": ((1307, 1665, 1767, 382), ()),
    "known": ((1009, 1010, 1724), (1768,)),
    "inj600h_v2_icegiant": ((1307, 1665), ()),
}
CALLS = 40          # recorded calls per stage and patch (reservoir sample)
ROWS = 100_000      # rows kept from a larger row-wise call
CODE = ("scripts/rubin/survey_merge.py", "scripts/rubin/night_merge.py", "scripts/rubin/rubin_link_snr.py",
        "scripts/rubin/rubin_chi_gpu.py", "scripts/rubin/rubin_chi_metal.metal", "scripts/rubin/rubin_chi_metal.m",
        "scripts/rubin/rubin_link_gpu.py", "scripts/rubin/rubin_link_metal.metal", "scripts/rubin/rubin_link_metal.m",
        "scripts/rubin/rubin_link.py", "scripts/rubin/survey_link.py", "scripts/rubin/fink_fields.py")


def sha(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


same_result = M.same_result


def patch_args(step: str, idx: int) -> dict:
    _, plist = M.step_input(step)
    p = next(q for q in plist if q["index"] == idx)
    kw = M.step_kw(step)
    return dict(patch=p, shuffles=kw.get("shuffles", 0), near=kw.get("known", False))


def run(rows: dict, args: dict) -> dict:
    return M.run_patch(rows, args["patch"], "metal", shuffles=args["shuffles"], near=args["near"], window=WINDOW)


# ---------------------------------------------------------------- recording

def _nights_state(nights) -> list:
    return [dict(xy=n.xy, t=n.t, earth=n.earth, ids=n.ids) for n in nights]


def _night(d) -> Night:
    return Night(np.asarray(d["xy"]), np.asarray(d["t"]), np.asarray(d["earth"]), np.asarray(d["ids"]))


def _fit_state(f):
    return None if f is None else dict(ids=f.ids, state=f.state, cov=f.cov, chi=f.chi)


def _points_state(pts):
    return [(np.asarray(p[0]), float(p[1]), np.asarray(p[2]), int(p[3])) for p in pts]


class Recorder:
    """Wraps the stage functions while one patch runs; keeps a reservoir sample of CALLS calls per stage."""

    def __init__(self, seed: int):
        self.rng = np.random.default_rng(seed)
        self.calls: dict[str, list] = {}
        self.seen: dict[str, int] = {}
        self.live = True  # False while shuffled nights are searched (their Night objects are throwaway)

    def keep(self, stage: str, make):
        k = self.seen.get(stage, 0)
        self.seen[stage] = k + 1
        bag = self.calls.setdefault(stage, [])
        if len(bag) < CALLS:
            bag.append(make())
        else:
            j = self.rng.integers(0, k + 1)
            if j < CALLS:
                bag[j] = make()

    def subset(self, n: int):
        return np.sort(self.rng.choice(n, ROWS, replace=False)) if n > ROWS else np.arange(n)

    def install(self):
        orig = dict(merge=M.merge, balls=G.gpu_balls, hopeless=R._hopeless_w_cpu, fit=R.fit_w, late=R._best_late_w,
                    seeds=R.seeds_w, shuffled=None, search=M.search)
        rec = self

        def merge(nights, *, near=False):
            out = orig["merge"](nights, near=near)
            rec.keep("merge", lambda: dict(nights=_nights_state(nights), near=near, out=_nights_state(out[0]), members=out[1]))
            return out

        def balls(n, centres, radii):
            lens, flat = orig["balls"](n, centres, radii)
            if rec.live:
                def make():
                    k = rec.subset(len(centres))
                    ends = np.cumsum(lens)
                    parts = [flat[e - l:e] for e, l in zip(ends[k], lens[k])]
                    return dict(night=_nights_state([n])[0], centres=centres[k], radii=radii[k], lens=lens[k],
                                flat=np.concatenate(parts) if parts else np.zeros(0, np.int64))
                rec.keep("gpu_balls", make)
            return lens, flat

        def hopeless(nights, cols, near, limit, chunk=1_000_000):
            out = orig["hopeless"](nights, cols, near, limit, chunk)
            if rec.live:
                def make():
                    k = rec.subset(len(out))
                    return dict(nights=_nights_state(nights), cols=[np.asarray(c)[k] for c in cols], near=near,
                                limit=limit, out=out[k], sigma=[R._sig(n) for n in nights])
                rec.keep("hopeless", make)
            return out

        def fit(points, *, near=False):
            f = orig["fit"](points, near=near)
            if rec.live:
                rec.keep("fit", lambda: dict(points=_points_state(points), near=near, out=_fit_state(f),
                                             sigma=[R.SIGMA[int(p[3])] for p in points]))
            return f

        def late(f, pts, choices, near, most=4_000_000):
            out = orig["late"](f, pts, choices, near, most)
            if rec.live:
                rec.keep("best_late", lambda: dict(f=_fit_state(f), pts=_points_state(pts),
                                                   choices=[[None if c is None else _points_state([c])[0] for c in ch]
                                                            for ch in choices],
                                                   near=near, out=_fit_state(out),
                                                   sigma={int(p[3]): R.SIGMA[int(p[3])] for p in pts +
                                                          [c for ch in choices for c in ch if c is not None]}))
            return out

        def seeds(nights, *, near=False):
            rows = list(orig["seeds"](nights, near=near))
            if rec.live:
                def make():
                    good = sorted(tuple(int(p[3]) for p in r) for r in rows if orig["fit"](r, near=near) is not None)
                    return dict(nights=_nights_state(nights), near=near, fitting=good,
                                sigma=[R._sig(n) for n in nights])
                rec.keep("seeds", make)
            yield from rows

        from scripts.rubin import fink_fields
        orig["shuffled"] = fink_fields.shuffled

        throwaway = set()

        def shuffled(nights, rng):
            out = orig["shuffled"](nights, rng)
            throwaway.add(id(out))
            return out

        def search(nights, *a, **k):
            rec.live = id(nights) not in throwaway
            try:
                return orig["search"](nights, *a, **k)
            finally:
                rec.live = True

        M.merge, G.gpu_balls, R._hopeless_w_cpu, R.fit_w, R._best_late_w, R.seeds_w = merge, balls, hopeless, fit, late, seeds
        M.search = search
        fink_fields.shuffled = shuffled
        return orig

    @staticmethod
    def uninstall(orig):
        from scripts.rubin import fink_fields
        M.merge, G.gpu_balls, R._hopeless_w_cpu, R.fit_w, R._best_late_w, R.seeds_w = (
            orig["merge"], orig["balls"], orig["hopeless"], orig["fit"], orig["late"], orig["seeds"])
        M.search = orig["search"]
        fink_fields.shuffled = orig["shuffled"]


def record(reference: str) -> None:
    if (GOLD / "manifest.json").is_file():
        raise SystemExit(f"{GOLD} exists; it is frozen. Move it aside to record a new reference.")
    GOLD.mkdir(parents=True)
    R.GPU_CHI = False
    manifest = dict(made=time.strftime("%Y-%m-%dT%H:%M:%S%z"), reference=reference, window=WINDOW,
                    code={c: sha(Path(c)) for c in CODE}, patches={}, files={})
    for step, (quick, slow) in SELECTION.items():
        col, _ = M.step_input(step)
        for idx in (*quick, *slow):
            d = GOLD / step / f"patch{idx:05d}"
            d.mkdir(parents=True)
            args = patch_args(step, idx)
            k = S.patch_rows(col, args["patch"]["ra"], args["patch"]["dec"])
            rows = {c: v[k] for c, v in col.items()}
            np.savez_compressed(d / "rows.npz", **rows)
            ref = json.loads((S.OUT / reference / f"patch{idx:05d}_{step}.json").read_text())
            (d / "result.json").write_text(json.dumps(ref, indent=1))
            entry = dict(step=step, patch=idx, slow=idx in slow, rows=len(k), reference_seconds=ref.get("seconds"),
                         args=args)
            if idx in quick:
                rec = Recorder(seed=idx)
                orig = rec.install()
                start = time.time()
                try:
                    new = run(rows, args)
                finally:
                    Recorder.uninstall(orig)
                if not same_result(new, ref):
                    raise SystemExit(f"{step} patch {idx}: the recording run differs from {reference}; nothing recorded")
                with gzip.open(d / "stages.pkl.gz", "wb") as f:
                    pickle.dump(dict(args=dict(shuffles=args["shuffles"], near=args["near"]), calls=rec.calls,
                                     seen=rec.seen), f, protocol=5)
                entry.update(record_seconds=round(time.time() - start, 1), calls={s: len(v) for s, v in rec.calls.items()},
                             seen=rec.seen)
            manifest["patches"][f"{step}/{idx}"] = entry
            print(f"{step} patch {idx}: {entry}", flush=True)
    for f in sorted(GOLD.rglob("*")):
        if f.is_file():
            manifest["files"][str(f.relative_to(GOLD))] = sha(f)
    (GOLD / "manifest.json").write_text(json.dumps(manifest, indent=1))
    for f in GOLD.rglob("*"):
        f.chmod(0o444 if f.is_file() else 0o555)
    print(f"golden set written to {GOLD} and made read-only")


# ---------------------------------------------------------------- checking

def _same_fit(a, b) -> bool:
    if a is None or b is None:
        return a is None and b is None
    return tuple(a.ids) == tuple(b["ids"]) and np.array_equal(a.state, b["state"]) and \
        np.array_equal(a.cov, b["cov"]) and a.chi == b["chi"]


def _set_sigma(nights, sigmas):
    ids = np.concatenate([n.ids for n in nights])
    R.set_sigma(ids, np.concatenate(sigmas))


def check_stage(stage: str, c: dict) -> bool:
    if stage == "merge":
        out, members = M.merge([_night(n) for n in c["nights"]], near=c["near"])
        return members == c["members"] and all(
            all(np.array_equal(getattr(a, k), b[k]) for k in ("xy", "t", "earth", "ids")) for a, b in zip(out, c["out"])) \
            and len(out) == len(c["out"])
    if stage == "gpu_balls":
        n = _night(c["night"])
        from scripts.rubin import rubin_chi_gpu
        fn = rubin_chi_gpu.gpu_balls if R.GPU_CHI else G.gpu_balls
        lens, flat = fn(n, c["centres"], c["radii"])
        return np.array_equal(lens, c["lens"]) and np.array_equal(flat, c["flat"])
    if stage == "hopeless":
        nights = [_night(n) for n in c["nights"]]
        _set_sigma(nights, c["sigma"])
        out = R._hopeless_w(nights, c["cols"], c["near"], c["limit"])
        return np.array_equal(out, c["out"])
    if stage == "fit":
        pts = c["points"]
        R.set_sigma([p[3] for p in pts], c["sigma"])
        return _same_fit(R._exact_fit_w(pts, near=c["near"]), c["out"])
    if stage == "best_late":
        R.set_sigma(list(c["sigma"]), list(c["sigma"].values()))
        f = c["f"]
        from scripts.rubin.rubin_link import Fit
        f = Fit(tuple(f["ids"]), f["state"], f["cov"], f["chi"])
        choices = [[None if p is None else p for p in ch] for ch in c["choices"]]
        return _same_fit(R._best_late_w(f, c["pts"], choices, c["near"]), c["out"])
    if stage == "seeds":
        nights = [_night(n) for n in c["nights"]]
        _set_sigma(nights, c["sigma"])
        good = sorted(tuple(int(p[3]) for p in r) for r in R.seeds_w(nights, near=c["near"])
                      if R.fit_w(r, near=c["near"]) is not None)
        return good == c["fitting"]
    raise ValueError(stage)


def check(slow: bool, only_stages: bool) -> bool:
    manifest = json.loads((GOLD / "manifest.json").read_text())
    bad = [f for f, h in manifest["files"].items() if sha(GOLD / f) != h]
    if bad:
        raise SystemExit(f"golden files changed since recording: {bad[:5]}")
    ok = True
    for key, entry in manifest["patches"].items():
        if entry["slow"] and not slow:
            continue
        d = GOLD / entry["step"] / f"patch{entry['patch']:05d}"
        if (d / "stages.pkl.gz").is_file():
            with gzip.open(d / "stages.pkl.gz", "rb") as f:
                rec = pickle.load(f)
            for stage, calls in rec["calls"].items():
                start = time.time()
                fails = [i for i, c in enumerate(calls) if not check_stage(stage, c)]
                ok &= not fails
                print(f"{key} {stage}: {len(calls) - len(fails)}/{len(calls)} same"
                      f"{'' if not fails else ' DIFFERENT: calls ' + str(fails[:5])} ({time.time() - start:.1f} s)", flush=True)
        if only_stages:
            continue
        with np.load(d / "rows.npz", allow_pickle=True) as z:  # our own file, checksum verified above (band is an object array)
            rows = {k: z[k] for k in z.files}
        args = entry["args"]
        start = time.time()
        new = run(rows, args)
        same = same_result(new, json.loads((d / "result.json").read_text()))
        ok &= same
        print(f"{key} whole patch: {'same' if same else 'DIFFERENT'} ({time.time() - start:.1f} s, reference "
              f"{entry['reference_seconds']} s)", flush=True)
    print("ALL SAME" if ok else "DIFFERENCES FOUND")
    return ok


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("what", choices=("record", "check"))
    ap.add_argument("--reference", default="merge_win_audit_dev", choices=tuple(M.VARIANTS))
    ap.add_argument("--slow", action="store_true", help="check: also the slow patches (COSMOS known, ~13 min)")
    ap.add_argument("--stages", action="store_true", help="check: stage replays only, no whole-patch reruns")
    ap.add_argument("--numpy", action="store_true", help="check: with rubin_link_snr.GPU_CHI = False")
    a = ap.parse_args()
    if a.what == "record":
        record(a.reference)
    else:
        R.GPU_CHI = not a.numpy
        raise SystemExit(0 if check(a.slow, a.stages) else 1)


if __name__ == "__main__":
    main()
