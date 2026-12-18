"""Frozen x2_shortstack validation on a restored field chunk, and an E1 smoke test of the same code.

    .venv/bin/python -B scripts/x2_shortstack/field_validate.py smoke --device metal     # retired E1, debugging only
    .venv/bin/python -B scripts/x2_shortstack/field_validate.py select PLAN               # draw tiles from header coverage
    .venv/bin/python -B scripts/x2_shortstack/field_validate.py freeze PLAN               # hash plan and code
    .venv/bin/python -B scripts/x2_shortstack/field_validate.py run PLAN --device metal   # resumable
    .venv/bin/python -B scripts/x2_shortstack/field_validate.py report PLAN
    .venv/bin/python -B scripts/x2_shortstack/field_validate.py dev PLAN --device metal --template other_nights
        # exploratory, retired tiles only: no freeze, outputs in data/x2_shortstack/dev_<plan>_<template>/

run refuses to start unless the plan and every code file match the freeze. Outputs stay under
data/x2_shortstack/<plan name>/ on this Mac. Peaks on unplanted maps are leads, not detections.
"""
import argparse
import hashlib
import itertools
import json
from pathlib import Path
import sys
from time import perf_counter

import numpy as np
from scipy.ndimage import maximum_filter

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import field  # noqa: E402  (puts scripts/ groups on sys.path after this folder)
from field_scan import scanner  # noqa: E402
import field_gpu  # noqa: E402
from image_cache import images  # noqa: E402
from search import OUT, basis, observer  # noqa: E402

ROOT = HERE.parents[1]
CODE = [HERE/n for n in ("field.py", "field_scan.py", "field_scan.c", "field_scan.m", "field_scan.metal",
                         "field_gpu.py", "field_gpu.m", "field_gpu.metal", "field_validate.py", "search.py")] + \
       [ROOT/"scripts/common"/n for n in ("orbits.py", "psf_stamps.py", "image_cache.py")]
PEAK_FLOOR = 4.0     # control and planted peaks below this are not stored
SUBTILE = 21         # points per side used to decide which CCDs touch a tile


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


# geometry ----------------------------------------------------------------------------------------

def gnomonic(ra, dec, u, axes):
    v = np.stack([basis(a, d)[0] for a, d in zip(np.ravel(ra), np.ravel(dec))])
    return (v @ axes.T)/(v @ u)[:, None]


def touches(corners, pts):
    """Any of pts (n, 2) inside the convex quadrilateral corners (4, 2), all on one tangent plane."""
    x, y = corners.T
    orient = np.sign(np.sum(x*np.roll(y, -1) - np.roll(x, -1)*y))
    inside = np.ones(len(pts), bool)
    for i in range(4):
        e = corners[(i+1) % 4] - corners[i]
        q = pts - corners[i]
        inside &= (e[0]*q[:, 1] - e[1]*q[:, 0])*orient > 0
    return bool(inside.any())


def tile_rows(layout, entry, geom, folder):
    tile = field.Tile(entry["ra"], entry["dec"], geom["radius_px"], geom["margin_px"], geom["margin_px"],
                      geom["pix_arcsec"])
    u, axes = basis(tile.ra, tile.dec)
    g = np.linspace(-1, 1, SUBTILE)
    pts = np.stack(np.meshgrid(g*tile.X*tile.pix, g*tile.Y*tile.pix), -1).reshape(-1, 2)/field.ASEC
    rows = []
    for r in layout["rows"]:
        files = {}
        for c, info in r["ccds"].items():
            ra, dec = np.array(info["corners"]).T
            if touches(gnomonic(ra, dec, u, axes), pts):
                files[c] = (folder/f"{r['key']}_{c}_img.fits", folder/f"{r['key']}_{c}_dqm.fits")
        if files:
            rows.append(dict(key=r["key"], band=r["band"], mjd=r["mjd"], night=r["night"], files=files))
    return tile, sorted(rows, key=lambda r: r["mjd"])


def windows(rows, plan_windows, center, check_opposition=True):
    t = np.array([r["mjd"] for r in rows])
    nights = [r["night"] for r in rows]
    u = basis(*center)[0]
    out = []
    for w in plan_windows:
        idx = np.array([i for i, n in enumerate(nights) if n <= w["last_night"]], int)
        uniq = sorted({nights[i] for i in idx})
        if len(idx) < 7 or len(uniq) < 3:
            out.append(dict(w, scanned=False, why="fewer than 7 exposures on 3 nights"))
            continue
        tw = t[idx]
        mid = (tw[0] + tw[-1])/2
        obs = observer([mid])[0]
        if check_opposition and u @ obs < np.linalg.norm(obs)*np.cos(np.deg2rad(30)):
            out.append(dict(w, scanned=False, why="midpoint more than 30 deg from opposition"))
            continue
        nid = np.array([uniq.index(nights[i]) for i in idx], np.int32)
        out.append(dict(w, scanned=True, idx=idx, t=tw, mid=mid, nid=nid, pairs=field.trials(tw, w["lo"], w["hi"])))
    return out


def control_times(t, nid, perm):
    """Each exposure keeps its offset from its night's mean time and takes the permuted night's mean time."""
    means = np.array([t[nid == k].mean() for k in range(nid.max()+1)])
    return t - means[nid] + means[np.asarray(perm)[nid]]


def permutations(k, n=30, seed=261218):
    perms = [p for p in itertools.permutations(range(k)) if p != tuple(range(k))]
    if len(perms) <= n:
        return perms
    return [perms[i] for i in np.random.default_rng(seed).choice(len(perms), n, replace=False)]


def peaks(best, floor=PEAK_FLOOR):
    y, x = np.where(np.isfinite(best) & (best >= floor) & (best == maximum_filter(best, size=5)))
    return y, x


# one tile ----------------------------------------------------------------------------------------

def run_tile(out, rows, tile, wins, seeds, fakes, cap, scan, log=print, motion=None, template="band_median",
             gpu=None):
    """Build maps for the clean round and every seed, then scan every window. Resumes per window.
    motion: sky direction for fake orbits and trial tracks; the tile centre unless a smoke test overrides it.
    template: field.filter_frames template ("band_median" is v1, "other_nights" v2).
    gpu: field_gpu.Gpu to build the maps on Metal (identical maps), or None for the CPU."""
    out.mkdir(parents=True, exist_ok=True)
    if all((out/f"w{j}.json").is_file() for j, w in enumerate(wins) if w["scanned"]):
        return
    start = perf_counter()
    t = np.array([r["mjd"] for r in rows])
    center = motion or (tile.ra, tile.dec)
    u, axes = basis(*center)
    ref_mid = (t[0] + t[-1])/2
    truth = {s: field.population(s, t, ref_mid, u, axes, tile.radius, tile.pix, dist=tuple(fakes["distance_au"]),
                                 mags=tuple(fakes["r_mag"]), n=fakes["per_seed"]) for s in seeds}
    log("fakes drawn", round(perf_counter()-start, 1), flush=True)
    tan = tile.wcs()
    worlds = {}
    for s, objects in truth.items():
        xy = np.array([o["track"] for o in objects])
        worlds[s] = tan.all_pix2world(xy[:, :, 0], xy[:, :, 1], 0)
    rngs = {s: np.random.default_rng(s+1000) for s in seeds}
    folders = sorted({str(f.parent) for r in rows for pair in r["files"].values() for f in pair})
    with images(*folders):
        frames = field.project(rows, tile, truth, worlds, rngs, log=log, gpu=gpu)
    maps = {}
    for s in list(frames):
        maps[s] = field.clip(*field.filter_frames(rows, frames.pop(s), *TEMPLATES[template], gpu=gpu), cap)
    log("maps built", round(perf_counter()-start, 1), flush=True)
    (out/"truth.json").write_text(json.dumps(
        dict(rows=[dict(key=r["key"], mjd=r["mjd"], night=r["night"], ccds=sorted(r["files"]), stars=r["stars"],
                        fwhm=r["fwhm"]) for r in rows],
             ref_mid=ref_mid, center=center,
             truth={str(s): [dict(xy=o["xy"], track=o["track"], d=o["d"], mag=o["mag"]) for o in v]
                    for s, v in truth.items()}),
        default=lambda v: v.tolist(), allow_nan=False))
    for j, w in enumerate(wins):
        if not w["scanned"] or (out/f"w{j}.json").is_file():
            continue
        wstart = perf_counter()
        idx = w["idx"]
        shifts = field.offsets(w["t"], w["mid"], center, w["pairs"])/tile.pix
        result = dict(band=w["band"], lo=w["lo"], hi=w["hi"], mid=w["mid"], exposures=len(idx),
                      nights=int(w["nid"].max()+1), trials=len(w["pairs"]), pairs=w["pairs"], maps={}, controls=[])
        for s, (p, f) in maps.items():
            pw, fw = np.ascontiguousarray(p[idx]), np.ascontiguousarray(f[idx])
            best, ids = scan(pw, fw, w["nid"], shifts)
            y, x = peaks(best)
            result["maps"][str(s)] = [[int(a), int(b), float(best[a, b]), int(ids[a, b])] for a, b in zip(y, x)]
            if s == 0:
                clean = (pw, fw)
        k = int(w["nid"].max()+1)
        for perm in [*permutations(k), "reversed"]:
            if perm == "reversed":
                sh = -shifts
            else:
                sh = field.offsets(control_times(w["t"], w["nid"], perm), w["mid"], center, w["pairs"])/tile.pix
            best, _ = scan(*clean, w["nid"], sh)
            y, x = peaks(best)
            result["controls"].append(dict(perm=perm if perm == "reversed" else list(perm),
                                           peaks=sorted((float(best[a, b]) for a, b in zip(y, x)), reverse=True)))
        result["seconds"] = perf_counter() - wstart
        (out/f"w{j}.json").write_text(json.dumps(result, allow_nan=False))
        log(w["band"], len(idx), "exposures,", len(w["pairs"]), "trials,", len(result["controls"]), "controls,",
            round(result["seconds"], 1), "s", flush=True)


# scoring -----------------------------------------------------------------------------------------

def score(tiles, area_px, pix, rate_per_band):
    """tiles: list of (truth.json dict, [window results]). Returns cutoffs, per-fake recovery, leads."""
    area = (area_px*pix/3600)**2
    bands = sorted({w["band"] for _, ws in tiles for w in ws}, key=lambda b: int(b.split("-")[0]))
    cut = {}
    for b in bands:
        pk = sorted((p for _, ws in tiles for w in ws if w["band"] == b for c in w["controls"] for p in c["peaks"]),
                    reverse=True)
        n = sum(len(w["controls"]) for _, ws in tiles for w in ws if w["band"] == b)
        allowed = int(np.floor(rate_per_band*n*area))
        cut[b] = dict(controls=n, area_deg2=n*area, allowed=allowed,
                      cutoff=pk[allowed] if len(pk) > allowed else PEAK_FLOOR)
    fakes, leads = [], []
    radius = (area_px-1)//2
    for ti, (truth, ws) in enumerate(tiles):
        t = np.array([r["mjd"] for r in truth["rows"]])
        for s, objects in truth["truth"].items():
            found = [set() for _ in objects]
            tracks = [np.array(o["track"]) for o in objects]
            for w in ws:
                idx = np.array([i for i, r in enumerate(truth["rows"]) if r["night"] <= w["last_night"]])
                mids = np.array([[np.interp(w["mid"], t, tr[:, a]) for a in (0, 1)] for tr in tracks])
                shifts = field.offsets(t[idx], w["mid"], truth["center"], w["pairs"])
                for y, x, sc, k in w["maps"][s]:
                    if sc <= cut[w["band"]]["cutoff"]:
                        continue
                    xy = (np.array([x, y]) - radius)*pix
                    near = np.flatnonzero(np.hypot(*(mids - xy).T) <= 1.5)
                    for o in near:
                        rms = np.sqrt(np.mean(np.sum((tracks[o][idx] - (xy + shifts[k]))**2, axis=1)))
                        if rms <= 1.5:
                            found[o].add(w["band"])
            for o, f in zip(objects, found):
                fakes.append(dict(tile=ti, seed=int(s), d=o["d"], mag=o["mag"], found=sorted(f)))
        for w in ws:
            for y, x, sc, k in w["maps"]["0"]:
                if sc > cut[w["band"]]["cutoff"]:
                    leads.append(dict(tile=ti, band=w["band"], x=x, y=y, score=sc, au=w["pairs"][k][0],
                                      side=w["pairs"][k][1], mid=w["mid"]))
    return cut, fakes, leads


def fraction(fakes, lo, hi, mag):
    sel = [f for f in fakes if lo <= f["d"] < hi and f["mag"] <= mag]
    return (sum(bool(f["found"]) for f in sel), len(sel))


# plan steps ----------------------------------------------------------------------------------------

def load(plan_path):
    plan = json.loads(Path(plan_path).read_text())
    layout = json.loads((ROOT/plan["layout"]).read_text())
    return plan, layout, ROOT/f"data/planet_x2/fields/{plan['field']}/raw/{plan['chunk']}", OUT/plan["name"]


def select(plan_path):
    plan, layout, _, _ = load(plan_path)
    if plan["tiles"]["chosen"]:
        raise SystemExit("Tiles already chosen")
    rows = layout["rows"]
    ok = []
    for t in layout["tiles"]:
        ns = [rows[k]["night"] for k in t["exposures"]]
        if all(sum(n <= w["last_night"] for n in ns) >= 7 and len({n for n in ns if n <= w["last_night"]}) >= 3
               for w in plan["windows"]):
            ok.append(t["name"])
    ok.sort()
    chosen = [str(x) for x in np.random.default_rng(plan["tiles"]["seed"]).choice(ok, plan["tiles"]["count"],
                                                                                 replace=False)]
    plan["tiles"]["chosen"] = chosen
    plan["tiles"]["eligible"] = len(ok)
    Path(plan_path).write_text(json.dumps(plan, indent=2) + "\n")
    print(len(ok), "eligible tiles; chosen", chosen)


def freeze(plan_path):
    plan, _, _, out = load(plan_path)
    if not plan["tiles"]["chosen"]:
        raise SystemExit("Choose tiles first")
    out.mkdir(parents=True, exist_ok=True)
    f = out/"freeze.json"
    if f.exists():
        raise SystemExit("Already frozen")
    f.write_text(json.dumps(dict(plan=str(Path(plan_path).resolve().relative_to(ROOT)), plan_sha256=sha(plan_path),
                                 code={str(p.relative_to(ROOT)): sha(p) for p in CODE}), indent=1))
    print("frozen", f)


def check_freeze(plan_path, out):
    fz = json.loads((out/"freeze.json").read_text())
    bad = [k for k, v in fz["code"].items() if sha(ROOT/k) != v]
    if sha(plan_path) != fz["plan_sha256"] or bad:
        raise SystemExit(f"Plan or code changed since the freeze: {bad or 'plan'}")


def map_device(device, out):
    """Maps follow the scan device: Metal builds them with field_gpu (identical maps), cpu on the CPU."""
    if device == "metal":
        return field_gpu.Gpu(out)
    if device == "cpu":
        return None
    raise ValueError(f"Unknown device {device}")


# map templates: name -> field.filter_frames arguments. band_median is v1, other_nights v2.
TEMPLATES = {"band_median": ("band_median",), "other_nights": ("other_nights", 3)}


def template_of(plan):
    """Plans written before v2 carry no template key: they were frozen with the v1 template."""
    return plan["maps"].get("template", "band_median")


def run(plan_path, device, dev_template=None):
    plan, layout, folder, out = load(plan_path)
    template = template_of(plan)
    if dev_template:
        template = dev_template
        out = OUT/f"dev_{plan['name']}_{template}"
        out.mkdir(parents=True, exist_ok=True)
        print("exploratory run without a freeze: retire these tiles", plan["tiles"]["chosen"], flush=True)
    else:
        check_freeze(plan_path, out)
    if device != plan["device"]:
        raise SystemExit("Device differs from the plan")
    geom = plan["tile_geometry"]
    scan = gpu = None
    for ti, name in enumerate(plan["tiles"]["chosen"]):
        entry = next(t for t in layout["tiles"] if t["name"] == name)
        tile, rows = tile_rows(layout, entry, geom, folder)
        wins = windows(rows, plan["windows"], (tile.ra, tile.dec))
        if not field.in_band(basis(tile.ra, tile.dec)[0]):
            raise SystemExit(f"{name} is outside the X2 band")
        print(name, len(rows), "exposures,", [(w["band"], w["scanned"]) for w in wins], flush=True)
        scan = scan or scanner(device, out, tile.size)
        gpu = gpu or map_device(device, out)
        seeds = [26121800 + 10*ti + k for k in range(1, plan["fakes"]["seeds_per_tile"]+1)]
        run_tile(out/name, rows, tile, wins, seeds, plan["fakes"], plan["maps"]["clip"], scan, template=template,
                 gpu=gpu)
    report(plan_path, out)


def report(plan_path, out=None):
    plan, layout, folder, default = load(plan_path)
    out = out or default
    geom = plan["tile_geometry"]
    tiles = []
    for name in plan["tiles"]["chosen"]:
        truth = json.loads((out/name/"truth.json").read_text())
        ws = []
        for j, w in enumerate(plan["windows"]):
            p = out/name/f"w{j}.json"
            if p.is_file():
                ws.append(dict(json.loads(p.read_text()), last_night=w["last_night"]))
        tiles.append((truth, ws))
    size = 2*geom["radius_px"] + 1
    cut, fakes, leads = score(tiles, size, geom["pix_arcsec"], 5/len(plan["windows"]))
    p1 = fraction(fakes, 400, 800, 24.5)
    p2 = fraction(fakes, 200, 400, 24.0)
    bins = {}
    for lo, hi in ((200, 400), (400, 800)):
        for m in np.arange(23, 27, .5):
            sel = [f for f in fakes if lo <= f["d"] < hi and m <= f["mag"] < m+.5]
            bins[f"{lo}-{hi} AU r {m:.1f}-{m+.5:.1f}"] = [sum(bool(f["found"]) for f in sel), len(sel)]
    res = dict(plan=plan["name"], cutoffs=cut, P1=p1, P2=p2,
               P1_pass=p1[1] > 0 and p1[0]/p1[1] >= .8, P2_pass=p2[1] > 0 and p2[0]/p2[1] >= .8,
               recovered=sum(bool(f["found"]) for f in fakes), fakes=len(fakes), by_bin=bins, leads=leads)
    res["passed"] = res["P1_pass"] and res["P2_pass"]
    (out/"report.json").write_text(json.dumps(dict(res, per_fake=fakes), indent=1))
    print(json.dumps({k: v for k, v in res.items() if k != "leads"}, indent=1))
    print(len(leads), "peaks above the cutoffs on the unplanted maps (leads only, kept local)")


# E1 smoke test -----------------------------------------------------------------------------------

def smoke(device):
    """Exercise the whole loop on the retired E1 tile: 1 seed, 150 fakes, 5 controls. Debugging only."""
    from astropy.time import Time
    from full_tile import CENTER
    from e1_inputs import RAW
    import tempfile
    plan = json.loads((RAW/"plan.json").read_text())
    rows = []
    for key, im, _, want in plan[:19]:
        if im["ifilter"][0] not in "iz":
            continue
        mjd = float(Time(im["dateobs_center"].rstrip("Z")).mjd)
        rows.append(dict(key=key, band=im["ifilter"][0], mjd=mjd, night=str(int(np.floor(mjd - .625))),
                         files={c: (RAW/f"{key}_{c}_img.fits", RAW/f"{key}_{c}_dqm.fits") for _, c in want}))
    tile = field.Tile(*CENTER, 300, 215, 110)   # E1 full_tile margins for its 26-day window
    wins = windows(rows, [dict(band="500-800 AU", lo=500, hi=800, last_night="99999")], CENTER,
                   check_opposition=False)
    obs = observer([wins[0]["mid"]])[0]
    d = obs/np.linalg.norm(obs)   # E1 lies outside the band: move as if at opposition, as e1_trial.geometry does
    motion = (float(np.rad2deg(np.arctan2(d[1], d[0]))), float(np.rad2deg(np.arcsin(d[2]))))
    out = Path(tempfile.mkdtemp(dir=OUT, prefix="smoke_"))
    print(out, flush=True)
    global permutations
    full = permutations
    permutations = lambda k: full(k, n=4)  # noqa: E731
    scan = scanner(device, out, tile.size)
    run_tile(out/"e1", rows, tile, wins, [26121799],
             dict(distance_au=[500, 800], r_mag=[23, 26], per_seed=150), 5.0, scan, motion=motion,
             gpu=map_device(device, out))
    truth = json.loads((out/"e1/truth.json").read_text())
    w = dict(json.loads((out/"e1/w0.json").read_text()), last_night="99999")
    cut, fakes, leads = score([(truth, [w])], tile.size, tile.pix, 5.0)
    print("cutoff", cut, "recovered", sum(bool(f["found"]) for f in fakes), "of", len(fakes),
          "| r<24:", fraction(fakes, 0, 9999, 24.0), "| leads", len(leads))


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("action", choices=("smoke", "select", "freeze", "run", "report", "dev"))
    ap.add_argument("plan", nargs="?")
    ap.add_argument("--device", choices=("cpu", "metal"))
    ap.add_argument("--template", choices=tuple(TEMPLATES), help="dev only")
    a = ap.parse_args()
    if a.action in ("smoke", "run", "dev") and not a.device:
        ap.error("--device is required")
    if a.action != "smoke" and not a.plan:
        ap.error("plan is required")
    if a.action == "smoke":
        return smoke(a.device)
    if a.action == "dev" and not a.template:
        ap.error("dev needs --template")
    if a.action in ("run", "dev"):
        return run(a.plan, a.device, a.template if a.action == "dev" else None)
    dict(select=select, freeze=freeze, report=report)[a.action](a.plan)


if __name__ == "__main__":
    main()
