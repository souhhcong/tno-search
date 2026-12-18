"""survey_link with each night's repeat detections merged first (night_merge), on the second development sky.

    .venv/bin/python -B -m scripts.rubin.survey_merge run --device metal --step pos [--patch N ...] [--workers N]
    .venv/bin/python -B -m scripts.rubin.survey_merge run --device metal --step all
    .venv/bin/python -B -m scripts.rubin.survey_merge verdict
    .venv/bin/python -B -m scripts.rubin.survey_merge run --device metal --step inj600 --no-merge --patch N ...  # A/B
    .venv/bin/python -B -m scripts.rubin.survey_merge compare      # merged against unmerged, patch by patch
    .venv/bin/python -B -m scripts.rubin.survey_merge run --device metal --step all --sigma snr   # rubin_link_snr
    .venv/bin/python -B -m scripts.rubin.survey_merge verdict --sigma snr
    .venv/bin/python -B -m scripts.rubin.survey_merge compare --sigma snr   # S/N-scaled against fixed sigma, both merged
    .venv/bin/python -B -m scripts.rubin.survey_merge run --device metal --step inj600h [--window all]   # harder set
    .venv/bin/python -B -m scripts.rubin.survey_merge hard [--window all]   # its recovery
    .venv/bin/python -B -m scripts.rubin.survey_merge run --device metal --window all --step inj600h_v2_icegiant

Development only (docs/rubin.md, "Deep-drilling fields after survey_2"). The sky is survey_link's development split
plus its validation split, which the user retired to development after survey_2 failed there on 17 December 2026.
The evaluation split is never read. Steps and criteria are survey_link's: plain with 20 shuffles, negatives,
600 injections per distance, known TNOs. The one change is night_merge.merge on every patch's nights (real,
injected, shuffled and negative alike) before linking. survey_link.py and the linkers are imported, not changed.

Outputs: data/rubin/survey_link/merge_dev/; with --no-merge (the same steps without merging, for comparison; leave
out the deep fields, which do not finish) data/rubin/survey_link/nomerge_dev/. Links keep the merged-in detections as `members`; a link's `fakes` lists
the objects of every member, so a group that joined an object with a real detection counts as mixed.

With --window all the early window holds every night within 20 days of its first night, instead of fink_fields'
first 6, and rubin_link_snr.link(anchored=True) tries each night subset once. Outputs: merge_win_dev/ (fixed
sigma), merge_win_snr_dev/ (with --sigma snr).

The harder injection set (step inj600h, fakes600_hard.json) is fakes600.json with what injections skip put back:
positional noise doubled (extra Gaussian noise of sqrt(3) times each detection's own), and detections removed that
Rubin's 1" association would have joined to a multi-night diaObject, so that the one-night filter drops them: an
object's own detections on different nights within 1" of each other, and detections within 1" of a real
multi-night diaObject. The 1" radius is an assumption. Eligibility is recounted after the removal.

With --sigma snr the linker is rubin_link_snr: each detection's astrometric sigma is max(0.14", sigma x S/N of its
visit (visit_stats.json) / its S/N), for real and injected detections alike. Outputs: merge_snr_dev/.
"""
from __future__ import annotations

import argparse
import json
import math
import time

import numpy as np

from scripts.rubin import survey_link as S
from scripts.rubin.night_merge import merge

SKY = (0, 1)            # survey_link splits: development, and validation retired to development
NAME = "merge_dev"      # output folder under survey_link.OUT; also passed to survey_link.score and merged as `split`
OUTDIR = S.OUT / NAME
VARIANTS = {"merge_dev": (True, "fixed", "six"), "nomerge_dev": (False, "fixed", "six"),
            "merge_snr_dev": (True, "snr", "six"), "merge_win_dev": (True, "fixed", "all"),
            "merge_win_snr_dev": (True, "snr", "all"), "merge_win_gpu_dev": (True, "fixed", "all"),
            "merge_win_audit_dev": (True, "fixed", "all")}
# merge_win_gpu_dev: merge_win_dev rerun with rubin_chi_gpu (GPU thinning and fit screen), to check it gives the same
# links on every patch (survey_merge compare_runs) and to time it. merge_win_dev itself ran with NumPy only.


def windows_all(nights: list, span: float = 20.0, late_span: float = 150.0, most_late: int = 6):
    """fink_fields.windows without the cap of 6 early nights: every night within `span` days of the first."""
    for i, first in enumerate(nights):
        early = [n for n in nights[i:] if n.t.min() - first.t.min() <= span]
        if len(early) < 3:
            continue
        late = [n for n in nights[i + len(early):] if n.t.min() - first.t.min() <= late_span][:most_late]
        yield early, late
FAKE_SEED_SPLIT = 3     # seeds make_fakes apart from the development (0) and validation (1) injections
STEPS = {"pos": dict(shuffles=20), "neg": dict(negative=True), "inj600": dict(inject=600), "known": dict(known=True)}
# Band minus r (mag) of bodies unlike the TNOs the brightness rule assumes (survey_link.COLOUR). Estimates from
# reflectance relative to solar colours (Sun g-r 0.44, r-i 0.11, i-z 0.03), uncertain by about 0.5 mag:
# icegiant - Neptune-like methane absorption, geometric albedo about 0.45, 0.25, 0.08, 0.03 in g, r, i, z;
# neutral - grey (solar colours), a bare rocky or icy body; red - Sedna-like, g-r 1.1, r-i 0.5, i-z 0.3.
PLANET_COLOURS = dict(icegiant=dict(g=-0.20, r=0.0, i=1.13, z=2.16, y=2.2),
                      neutral=dict(g=0.44, r=0.0, i=-0.11, z=-0.14, y=-0.15),
                      red=dict(g=1.10, r=0.0, i=-0.50, z=-0.80, y=-0.90))
EXTRA = {"inj600h": dict(inject=600, hard=True),  # not part of the five criteria
         **{f"inj600h_v2_{k}": dict(inject=600, hard=True, colours=k) for k in PLANET_COLOURS}}
HARD_NOISE = 2.0    # total positional noise, in units of the injected noise
ASSOC = 1.0         # arcsec, assumed Rubin DIA association radius


def step_kw(tag: str) -> dict:
    return {**STEPS, **EXTRA}[tag]


def _sky(_split: int):
    """Input rows of SKY, whatever split is asked for."""
    import pyarrow.parquet as pq

    return pq.read_table(S.OUT / "input.parquet", filters=[("split", "in", list(SKY))])


# survey_link's candidates, make_fakes, known_tnos and patches_for read through load_input. Here they read SKY.
def development_input(function, *args, **kwargs):
    original = S.load_input
    try:
        S.load_input = _sky
        return function(*args, **kwargs)
    finally:
        S.load_input = original


def patches() -> list[dict]:
    path = OUTDIR / "patches.json"
    if not path.is_file():
        OUTDIR.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps(development_input(S.patches_for, 0), indent=1))
    return json.loads(path.read_text())


def searched_area() -> float:
    return sum(S.searched_area(s) for s in SKY)


def step_input(tag: str) -> tuple[dict, list[dict]]:
    """Columns and patch list of a step; fakes and known TNOs are written once and reused."""
    kw = step_kw(tag)
    rows = None
    if kw.get("hard"):
        path = OUTDIR / "fakes600_hard.json"
        if not path.is_file():
            step_input("inj600")
            harden(OUTDIR / "fakes600.json", path)
        if kw.get("colours"):
            from scripts.rubin.planet_injections import generate
            path = OUTDIR / f"fakes600_hard_v2_{kw['colours']}.json"
            if not path.is_file():
                generate()
        rows = json.loads(path.read_text())["rows"]
    elif kw.get("inject"):
        path = OUTDIR / "fakes600.json"
        if not path.is_file():
            start = time.time()
            rows, truth = development_input(S.make_fakes, FAKE_SEED_SPLIT, 600)
            path.write_text(json.dumps(dict(rows=rows, truth=truth)))
            print(f"{len(truth)} objects, {len(rows['ra'])} detections injected, {time.time() - start:.0f} s", flush=True)
        rows = json.loads(path.read_text())["rows"]
    if kw.get("known"):
        path = OUTDIR / "known.json"
        if not path.is_file():
            rows, truth = development_input(S.known_tnos, 0)
            path.write_text(json.dumps(dict(rows=rows, truth=truth)))
            print(f"{len(truth)} known TNOs, {len(rows['ra'])} detections put back", flush=True)
        rows = json.loads(path.read_text())["rows"]
    col = development_input(S.candidates, 0, negative=kw.get("negative", False), fakes=rows)
    plist = patches()
    if tag == "known":
        k = col["fake"] >= 0
        sub = {"ra": col["ra"][k], "dec": col["dec"][k]}
        plist = [p for p in plist if len(S.patch_rows(sub, p["ra"], p["dec"]))]
    return col, plist


_VISIT: tuple = ()


def detection_sigma(mjd: np.ndarray, snr: np.ndarray) -> np.ndarray:
    """max(FLOOR, the visit's sigma x S/N / the detection's S/N), arcsec. Visits are found by exact time."""
    from scripts.rubin.rubin_link_snr import FLOOR

    return np.maximum(FLOOR, visit_sigma_snr(mjd) / np.maximum(snr, 1e-9))


def visit_sigma_snr(mjd: np.ndarray) -> np.ndarray:
    """The visit's sigma x S/N (arcsec) for each detection time."""
    global _VISIT
    if not _VISIT:
        vs = json.loads((S.OUT / "visit_stats.json").read_text()).values()
        m = np.array([v["mjd"] for v in vs])
        o = np.argsort(m)
        _VISIT = (m[o], np.array([v["sigma_snr"] for v in vs])[o])
    vm, vsig = _VISIT
    k = np.clip(np.searchsorted(vm, mjd), 1, len(vm) - 1)
    k -= np.abs(vm[k - 1] - mjd) < np.abs(vm[k] - mjd)
    if np.any(np.abs(vm[k] - mjd) > 1e-7):
        raise ValueError("a detection's time matches no visit")
    return vsig[k]


def _unit(ra, dec) -> np.ndarray:
    a, d = np.radians(ra), np.radians(dec)
    return np.c_[np.cos(d) * np.cos(a), np.cos(d) * np.sin(a), np.sin(d)]


def harden(src, dst, *, draws=None) -> dict:
    """The harder injection set: see the module docstring. Writes dst and returns a summary."""
    from scipy.spatial import cKDTree

    fk = json.loads(src.read_text())
    r = {k: np.asarray(v) for k, v in fk["rows"].items()}
    obj, day = r["fake"], r["day"]
    v = _unit(r["ra"], r["dec"])
    rad = math.radians(ASSOC / 3600)
    # Real multi-night diaObjects (not solar-system), at their mean positions.
    t = _sky(0)
    ss, do = t["ssObjectId"].to_numpy(), t["diaObjectId"].to_numpy()
    m = ~t["one_night"].to_numpy(zero_copy_only=False) & (ss == 0) & (do != 0)
    u, inv = np.unique(do[m], return_inverse=True)
    mv = np.zeros((len(u), 3))
    np.add.at(mv, inv, _unit(t["ra"].to_numpy()[m], t["dec"].to_numpy()[m]))
    mv /= np.linalg.norm(mv, axis=1)[:, None]
    static = np.array([bool(x) for x in cKDTree(mv).query_ball_point(v, 2 * math.sin(rad / 2))])
    own = np.zeros(len(obj), bool)
    for o in np.unique(obj):
        k = np.flatnonzero(obj == o)
        for a, b in cKDTree(v[k]).query_pairs(2 * math.sin(rad / 2)):
            if day[k[a]] != day[k[b]]:
                own[k[a]] = own[k[b]] = True
    keep = ~(static | own)
    rng = np.random.default_rng(np.random.SeedSequence([S.SEED, FAKE_SEED_SPLIT, 77]))
    sig = visit_sigma_snr(r["midpointMjdTai"]) / r["snr"] / 3600 * math.sqrt(HARD_NOISE ** 2 - 1)
    if draws is None:
        draws = rng.normal(0, 1, (2, len(obj)))
    dra, ddec = draws * sig
    r["ra"] = (r["ra"] + dra / np.cos(np.radians(r["dec"]))) % 360
    r["dec"] = r["dec"] + ddec
    rows = {k: x[keep].tolist() for k, x in r.items()}
    truth = []
    kd, ko = day[keep], obj[keep]
    for o in fk["truth"]:
        nights = sorted({int(x) for x in kd[ko == o["obj"]]})
        truth.append({**o, "nights": nights, "best_window": S.best_window(nights),
                      "best_window_before": o["best_window"]})
    summary = dict(detections=len(obj), dropped_static=int(static.sum()), dropped_own=int(own.sum()),
                   kept=int(keep.sum()), noise=HARD_NOISE, assoc_arcsec=ASSOC)
    dst.write_text(json.dumps(dict(rows=rows, truth=truth, summary=summary)))
    print(f"harder set: {summary}", flush=True)
    return summary


def score_hard(variant: str, tag: str = "inj600h") -> dict:
    """Recovery of the harder set as criterion 1 counts it, and eligibility lost to the association rule (and, for
    a recoloured set, to the colours)."""
    kw = step_kw(tag)
    name = "fakes600_hard" + (f"_v2_{kw['colours']}" if kw.get("colours") else "") + ".json"
    truth = json.loads((OUTDIR / name).read_text())["truth"]
    rep = dict(variant=variant, step=tag)
    for m in (3, 4):
        links = S.merged(variant, tag, m)
        clean = {}
        mixed = 0
        for x in links:
            f = x["fakes"]
            if len(f) == 1 and f != [-1]:
                clean.setdefault(f[0], x)
            elif len(set(f) - {-1}):
                mixed += 1
        by = {}
        for d in S.DISTANCES:
            was = [o for o in truth if o["distance"] == d and o["best_window_before"] >= m]
            el = [o for o in truth if o["distance"] == d and o["best_window"] >= m]
            got = [o for o in el if o["obj"] in clean and clean[o["obj"]]["nights"] >= m]
            by[str(int(d))] = dict(eligible_before=len(was), eligible=len(el), recovered=len(got),
                                   fraction=round(len(got) / max(1, len(el)), 3),
                                   kept_by_brightness=sum(clean[o["obj"]]["brightness_p"] >= S.P_MIN for o in got))
        rep[f"min{m}"] = dict(by_distance=by, clean_links=len(clean), mixed_links=mixed,
                              mixed_fraction=round(mixed / max(1, len(clean) + mixed), 4))
    (S.OUT / variant / f"score_{tag}.json").write_text(json.dumps(rep, indent=1))
    return rep


def check_device(device, sigma, window):
    if device not in ("metal", "cpu"):
        raise ValueError("pass --device metal or --device cpu")
    if device != "metal" and (window == "all" or sigma == "snr"):
        raise ValueError("--window all and --sigma snr require --device metal")


def search(nights, device: str, min_nights: int, near: bool, sigma: str, window: str = "six"):
    """survey_link.search; with sigma == 'snr' or window == 'all', rubin_link_snr.link (anchored for 'all')."""
    check_device(device, sigma, window)
    from scripts.rubin.fink_fields import windows

    options = {}
    if sigma == "snr" or window == "all":
        from scripts.rubin.rubin_link_snr import link
        options["anchored"] = window == "all"
    elif device == "metal":
        from scripts.rubin.rubin_link_gpu import link
    else:
        from scripts.rubin.rubin_link import link

    found = {}
    for early, late in (windows_all(nights) if window == "all" else windows(nights)):
        if len(early) < min_nights:
            continue
        for _, best in link(early, late or [], device=device, min_nights=min_nights, near=near, **options):
            found.setdefault(tuple(sorted(best.ids)), best)
    out, used = [], set()
    for f in sorted(found.values(), key=lambda f: (-len(f.ids), f.chi)):
        if used.intersection(f.ids):
            continue
        used.update(f.ids)
        out.append(f)
    return out


def run_patch(col: dict, patch: dict, device: str, *, shuffles: int = 0, near: bool = False, merged: bool = True,
              sigma: str = "fixed", window: str = "six") -> dict:
    """survey_link.run_patch with night_merge.merge applied to the nights before linking (unless merged=False), and
    with sigma == 'snr' a sigma per detection (rubin_link_snr)."""
    from scripts.rubin.fink_fields import shuffled

    check_device(device, sigma, window)
    idx = S.patch_rows(col, patch["ra"], patch["dec"])
    c = {k: v[idx] for k, v in col.items()}
    res = dict(patch=patch["index"], ra=patch["ra"], dec=patch["dec"], detections=len(idx),
               injected=int((c["fake"] >= 0).sum()))
    if len(idx) < 10:
        return res
    if sigma == "snr" or window == "all":
        from scripts.rubin.rubin_link_snr import FLOOR, set_sigma

        sig = detection_sigma(c["midpointMjdTai"], c["snr"]) if sigma == "snr" else np.full(len(idx), FLOOR)
        set_sigma(c["diaSourceId"], sig)
        res["sigma_median"] = round(float(np.median(sig)), 3)
        res["sigma_above_floor"] = int((sig > .14).sum())
    nights, _ = S.build_nights(c["ra"], c["dec"], c["midpointMjdTai"], c["day"], c["diaSourceId"], patch["ra"],
                               patch["dec"])
    start = time.time()
    nights, members = merge(nights, near=near) if merged else (nights, {})
    res["merge_seconds"] = round(time.time() - start, 2)
    res["nights"] = len(nights)
    res["after_merge"] = int(sum(len(n.t) for n in nights))
    pos = {int(s): k for k, s in enumerate(c["diaSourceId"])}

    def describe(f):
        k = [pos[i] for i in f.ids]
        allk = [pos[j] for i in f.ids for j in members.get(int(i), [int(i)])]
        return dict(ids=[str(i) for i in f.ids], nights=len(f.ids), distance_au=round(f.distance, 1), chi=round(f.chi, 2),
                    brightness_p=S.brightness_p(c["psfFlux"][k], c["psfFluxErr"][k], c["band"][k]),
                    bands="".join(c["band"][k]), snr=[round(float(s), 1) for s in c["snr"][k]],
                    members=len(allk), fakes=sorted({int(x) for x in c["fake"][allk]}))

    for m in (3, 4):
        start = time.time()
        res[f"min{m}"] = dict(links=[describe(f) for f in search(nights, device, m, near, sigma, window)])
        res[f"min{m}"]["seconds"] = round(time.time() - start, 1)
        if shuffles:
            rng = np.random.default_rng(np.random.SeedSequence([S.SEED, FAKE_SEED_SPLIT, 99, patch["index"], m]))
            ctrl = []
            for _ in range(shuffles):
                got = [describe(f) for f in search(shuffled(nights, rng), device, m, False, sigma, window)]
                ctrl.append(dict(links=len(got), kept=sum(x["brightness_p"] >= S.P_MIN for x in got),
                                 ids=[x["ids"] for x in got]))  # for rescoring other brightness rules (brightness.py)
            res[f"min{m}"]["controls"] = ctrl
    return res


_COL: dict = {}


def _init(col: dict) -> None:
    _COL.clear()
    _COL.update(col)


def _job(job) -> str:
    p, tag, device, variant = job
    merged, sigma, window = VARIANTS[variant]
    out = S.OUT / variant
    kw = step_kw(tag)
    start = time.time()
    res = run_patch(_COL, p, device, shuffles=kw.get("shuffles", 0), near=kw.get("known", False), merged=merged,
                    sigma=sigma, window=window)
    res["seconds"] = round(time.time() - start, 1)
    (out / f"patch{p['index']:05d}_{tag}.json").write_text(json.dumps(res, indent=1))
    n3 = len(res.get("min3", {}).get("links", []))
    n4 = len(res.get("min4", {}).get("links", []))
    return (f"patch {p['index']} ({p['ra']:.1f}, {p['dec']:+.1f}) {tag}: {res['detections']} -> "
            f"{res.get('after_merge', 0)} detections on {res.get('nights', 0)} nights, links {n3}/{n4} (3/4 nights), "
            f"{res['seconds']} s")


def run(tag: str, device: str, only: list[int] | None, workers: int, variant: str = NAME, force: bool = False) -> None:
    check_device(device, *VARIANTS[variant][1:])
    OUTDIR.mkdir(parents=True, exist_ok=True)
    col, plist = step_input(tag)
    out = S.OUT / variant
    out.mkdir(parents=True, exist_ok=True)
    if only is not None:
        plist = [p for p in plist if p["index"] in only]
    jobs = [(p, tag, device, variant) for p in plist if force or not (out / f"patch{p['index']:05d}_{tag}.json").is_file()]
    print(f"{tag}: {len(jobs)} of {len(plist)} patches to run", flush=True)
    if workers > 1:
        from concurrent.futures import ProcessPoolExecutor

        jobs.sort(key=lambda j: -j[0].get("candidates", 0))
        with ProcessPoolExecutor(workers, initializer=_init, initargs=(col,)) as pool:
            for line in pool.map(_job, jobs):
                print(line, flush=True)
    else:
        _init(col)
        for j in jobs:
            print(_job(j), flush=True)


def same_result(x, y):
    for field in ("patch", "detections", "injected", "nights", "after_merge"):
        if x.get(field) != y.get(field):
            return False
    for m in ("min3", "min4"):
        a, b = x.get(m, {}), y.get(m, {})
        if a.get("links") != b.get("links") or a.get("controls") != b.get("controls"):
            return False
        if any("ids" not in c or len(c["ids"]) != c["links"] for c in a.get("controls", [])):
            return False
    return True


def compare_runs(variant: str, other: str, step="all") -> dict:
    """Whether two runs with the same settings found the same links and shuffle identities, per step, and their times."""
    rep = {}
    tags = (*STEPS, *EXTRA, *(f"inj600h_{k}" for k in PLANET_COLOURS))
    for tag in (tags if step == "all" else (step,)):
        a = {f.name: f for f in (S.OUT / variant).glob(f"patch*_{tag}.json")}
        b = {f.name: f for f in (S.OUT / other).glob(f"patch*_{tag}.json")}
        if not a and not b and tag not in STEPS and step == "all":
            continue
        diff, secs = [], [0.0, 0.0]
        for name in sorted(a.keys() & b.keys()):
            x = json.loads(a[name].read_text())
            y = json.loads(b[name].read_text())
            secs[0] += x.get("seconds", 0)
            secs[1] += y.get("seconds", 0)
            if not same_result(x, y) or (tag == "pos" and x["detections"] >= 10 and
                                         any(len(x[m].get("controls", [])) != STEPS["pos"]["shuffles"]
                                             for m in ("min3", "min4"))):
                diff.append(x["patch"])
        rep[tag] = dict(patches=len(a), missing_here=len(set(b) - set(a)), missing_in_other=len(set(a) - set(b)), different=diff,
                        seconds=[round(v, 1) for v in secs])
    return rep


def verdict(variant: str = NAME) -> dict:
    """survey_link's five criteria on this sky (a development dry run, not a pass)."""
    import shutil

    d = S.OUT / variant
    for f in ("fakes600.json", "known.json"):  # survey_link.score reads the truth from the variant's folder
        if not (d / f).is_file():
            shutil.copy(OUTDIR / f, d / f)
    area = searched_area()
    rep = dict(sky="development + retired validation", variant=variant, searched_area_deg2=round(area, 1), criteria={})
    missing = {}
    for tag in STEPS:
        _, plist = step_input(tag)
        miss = [p["index"] for p in plist if not (d / f"patch{p['index']:05d}_{tag}.json").is_file()]
        if miss:
            missing[tag] = miss
    rep["criteria"]["complete"] = dict(missing=missing, pass_=not missing)
    if missing:
        rep["pass"] = False
        return rep
    inj, kn = S.score(variant, 600)["min4"], S.score(variant, 0, known=True)["min4"]
    frac = {d: x["fraction"] for d, x in inj["by_distance"].items()}
    mixed = inj["mixed_links"] / max(1, inj["clean_links"] + inj["mixed_links"])
    rep["criteria"]["recovery"] = dict(by_distance=inj["by_distance"], mixed_fraction=round(mixed, 4),
                                       pass_=all(f >= 0.90 for f in frac.values()) and mixed <= 0.02)
    got = sum(x["recovered"] for x in inj["by_distance"].values())
    kept = sum(x["kept_by_brightness"] for x in inj["by_distance"].values())
    k = kn["by_distance"]["known"]
    bi, bk = kept / max(1, got), k["kept_by_brightness"] / max(1, k["recovered"])
    rep["criteria"]["brightness"] = dict(injected=round(bi, 4), known=round(bk, 4), pass_=bi >= 0.95 and bk >= 0.90)
    per, by_patch = np.zeros(20), {}
    for f in sorted(d.glob("patch*_pos.json")):
        ctrl = json.loads(f.read_text()).get("min4", {}).get("controls")
        if ctrl:
            kept_runs = np.array([c["kept"] for c in ctrl])
            per += kept_runs
            if kept_runs.any():
                by_patch[f.name[5:10].lstrip("0")] = round(float(kept_runs.mean()), 2)
    shuffle_rate = per.mean() / area * 1000
    neg = [x for x in S.merged(variant, "neg", 4) if x["brightness_p"] >= S.P_MIN]
    neg_rate = len(neg) / area * 1000
    rep["criteria"]["chance"] = dict(shuffle_links_per_run=round(float(per.mean()), 3),
                                     shuffle_per_1000_deg2=round(float(shuffle_rate), 3), shuffle_by_patch=by_patch,
                                     negative_links=len(neg), negative_per_1000_deg2=round(neg_rate, 3),
                                     pass_=shuffle_rate <= 0.5 and neg_rate <= 0.5)
    rep["criteria"]["known"] = dict(eligible=k["eligible"], recovered=k["recovered"], fraction=k["fraction"],
                                    pass_=k["fraction"] >= 0.80)
    rep["real_only_links"] = {m: sum(1 for x in S.merged(variant, "pos", m) if x["fakes"] == [-1]) for m in (3, 4)}
    rep["pass"] = all(c["pass_"] for c in rep["criteria"].values())
    (d / "verdict_dry_run.json").write_text(json.dumps(rep, indent=1))
    return rep


def compare(tag: str = "inj600", new: str = NAME, old: str = "nomerge_dev") -> dict:
    """Patches run both ways: objects with a clean link of at least four (and three) nights in each, summed.
    `merged_only` counts objects only `new` finds, `unmerged_only` those only `old` finds."""
    rep = dict(step=tag, new=new, old=old, patches=0)
    for m in (3, 4):
        rep[f"min{m}"] = dict(both=0, merged_only=0, unmerged_only=0, mixed_merged=0, mixed_unmerged=0)
    for f in sorted((S.OUT / old).glob(f"patch*_{tag}.json")):
        g = S.OUT / new / f.name
        if not g.is_file():
            continue
        rep["patches"] += 1
        a, b = json.loads(g.read_text()), json.loads(f.read_text())
        for m in (3, 4):
            def clean(res):
                links = res.get(f"min{m}", {}).get("links", [])
                return ({x["fakes"][0] for x in links if len(x["fakes"]) == 1 and x["fakes"] != [-1] and x["nights"] >= m},
                        sum(1 for x in links if len(x["fakes"]) > 1 and set(x["fakes"]) != {-1}))
            (ca, ma), (cb, mb) = clean(a), clean(b)
            r = rep[f"min{m}"]
            r["both"] += len(ca & cb); r["merged_only"] += len(ca - cb); r["unmerged_only"] += len(cb - ca)
            r["mixed_merged"] += ma; r["mixed_unmerged"] += mb
    (S.OUT / new / f"compare_{tag}_vs_{old}.json").write_text(json.dumps(rep, indent=1))
    return rep


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("what", choices=("run", "verdict", "compare", "hard", "same"))
    ap.add_argument("--against", choices=tuple(VARIANTS), default="merge_win_dev", help="for same: the run to compare with")
    ap.add_argument("--step", choices=(*STEPS, *EXTRA, "all"), default="all")
    ap.add_argument("--device", choices=["cpu", "metal"])
    ap.add_argument("--patch", type=int, nargs="*")
    ap.add_argument("--workers", type=int, default=1)
    ap.add_argument("--no-merge", action="store_true", help="link without merging, into nomerge_dev/ (comparison)")
    ap.add_argument("--sigma", choices=("fixed", "snr"), default="fixed", help="snr: rubin_link_snr, into merge_snr_dev/")
    ap.add_argument("--window", choices=("six", "all"), default="six", help="all: every night within 20 days")
    ap.add_argument("--force", action="store_true", help="rerun patches that already have results")
    ap.add_argument("--into", choices=tuple(VARIANTS), help="write into this variant's folder instead (same settings)")
    a = ap.parse_args()
    if a.no_merge and (a.sigma == "snr" or a.window == "all"):
        raise SystemExit("--no-merge compares the fixed-sigma, six-night linker only")
    variant = "nomerge_dev" if a.no_merge else \
        "merge" + ("_win" if a.window == "all" else "") + ("_snr" if a.sigma == "snr" else "") + "_dev"
    if a.into:
        if VARIANTS[a.into] != VARIANTS[variant]:
            raise SystemExit(f"{a.into} has other settings than {variant}")
        variant = a.into
    if a.what == "same":
        report = compare_runs(variant, a.against, a.step)
        print(json.dumps(report, indent=1))
        if any(not r["patches"] or r["missing_here"] or r["missing_in_other"] or r["different"]
               for r in report.values()):
            raise SystemExit(1)
        return
    if a.what == "verdict":
        print(json.dumps(verdict(variant), indent=1))
        return
    if a.what == "hard":
        print(json.dumps(score_hard(variant, a.step if a.step in EXTRA else "inj600h"), indent=1))
        return
    if a.what == "compare":
        tag = a.step if a.step != "all" else "inj600"
        print(json.dumps(compare(tag) if variant == NAME else compare(tag, variant, NAME), indent=1))
        return
    if a.device is None or (a.device == "cpu" and (a.window == "all" or a.sigma == "snr")):
        ap.error("choose a device explicitly (--window all and --sigma snr require --device metal)")
    for tag in (STEPS if a.step == "all" else (a.step,)):
        run(tag, a.device, a.patch, a.workers, variant, a.force)


if __name__ == "__main__":
    main()
