"""C1 independent follow-up using the C2 selection, simulations and score rule.
Only unused nights contribute to the score. Original nights support the static template.
The local input selection and all results stay in the run directory.
"""
import collections
import concurrent.futures as cf
import hashlib
import json
import os
import sys
import time
from pathlib import Path

import numpy as np
sys.path.insert(0, str(next(p for p in Path(__file__).resolve().parents if p.name == "scripts")))
import codepaths  # noqa: E402

os.environ.setdefault("V10_DEVICE", "metal")
os.environ.setdefault("ARCHIVE_WORKERS", "12")
codepaths.add()
import requests  # noqa: E402

import multiseason_search_v17 as ns  # noqa: E402
from decam_multi_season import tile5 as t5  # noqa: E402

from v35_c1 import ADJ,read
FIELD = "c1"
SOURCE = ns.HOME.parent/"bench/v35_c1/20261219_231215"
HOME = SOURCE.parent/"independent"
SURVIVORS = SOURCE/"stability/20261219_232531/survivors.json"
LEADS = [(r["tile"],r["rank"]) for r in read(SURVIVORS) if r["rank"] in (2,6,15,21)]
if len(LEADS)!=4:
    raise ValueError("expected four C1 candidates")
ns.OTHERS[FIELD] = (ADJ,)
RAW, HDR = HOME / "raw", HOME / "hdr"
SEASONS_DIR = ns.DATA / "decam_single_season/overnight/seasons"
API = "https://astroarchive.noirlab.edu/api"
SEASONS = (2015, 2016, 2017)
SPAN = {2015: ("2015-08-01", "2016-02-28"), 2016: ("2016-08-01", "2017-02-28"), 2017: ("2017-08-01", "2018-02-28")}
NIGHTS_PER_SEASON = 8
MAX_FWHM = 1.6
MARGIN = 215  # arcsec of map around the path, as fresh_v18.py
CAP_GB = 18.0
PIX = 0.5
COLOR = (0.5, 0.25)  # r-i and i-z of the simulated objects, as fresh_images.py
SHIFTS = [(e, n) for e in np.arange(-1.5, 1.6, .75) for n in np.arange(-1.5, 1.6, .75) if np.hypot(e, n) <= 1.51]
FAMILY = np.array([[*a, *b] for a in SHIFTS for b in SHIFTS], float)  # shift (arcsec) and drift (arcsec per year)
RULE = dict(
    data="public DECam r, i and z exposures at the C1 pointing that the search did not use, from nights with no searched exposure, "
         "seasons 2015, 2016 and 2017, seeing at most 1.6 arcsec from the header FWHM, the predicted position on a CCD at least 20 px "
         "from its edge. Per night the sharpest 1 r, 1 i and 2 z; per season the 8 nights with the best mean seeing. "
         "Chosen from archive lists and headers before any pixels are read. Searched exposures of the same season help only to remove stars",
    score="sum of nightly psi / sqrt(sum of phi) over the new nights, best over a constant shift of up to 1.5 arcsec and a drift of up to "
          "1.5 arcsec per year",
    checks_first="48 simulated objects of the lead's brightness (25.19 - 2.5 log10 flux) and 0.25 mag fainter, on parallel paths 20 to 85 "
                 "arcsec away, each with a random path error (shift up to 1 arcsec, drift up to 1 arcsec per year); and empty paths 15 to "
                 "150 arcsec away",
    passes="score at least 5, and at least 4 without its best night",
    rejected="score below 3.5, if at least 80 percent of simulated objects of the same brightness score 3.5 or more",
    open="anything else",
    scope="Candidate follow-up only. All searched nights excluded across the entire field. Use cached C1 inventory and available headers.")
night = lambda t: int(t - 0.625)  # noqa: E731


def season_of(mjd):
    from astropy.time import Time

    d = Time(mjd, format="mjd").datetime
    return d.year - (d.month < 6)


def lead(tile,i):
    row = next(r for r in read(SOURCE/"tiles.json") if r["tile"]==tile)
    ns.use(row,folder=str(HOME/"tiles"/tile))
    c = read(SOURCE/"leads.json")[i-1]
    if c["tile"]!=tile or c["field"]!=FIELD:
        raise ValueError("lead mismatch")
    return c


def searched():
    rows = {p[0]:p for p in read(ns.DATA/ADJ[1])["plan"]}
    for path in ns.home(FIELD).glob("*/raw/plan.json"):
        rows.update({p[0]:p for p in read(path)})
    if len(rows)!=86:
        raise ValueError("discovery manifest")
    return list(rows.values())


def archive_list(year,prod):
    return read(SEASONS_DIR.parent/"c1/plan"/f"{prod}.json" if year==2016 else SEASONS_DIR/"c1"/f"{year}_{prod}.json")


def pairs(year):
    masks = {Path(m["archive_filename"]).name.replace("_ood_", "_ooi_"): m for m in archive_list(year, "dqmask")}
    out = {}
    for im in sorted(archive_list(year, "image"), key=lambda i: i["archive_filename"]):
        n = Path(im["archive_filename"]).name
        if im["ifilter"] and im["ifilter"][0] in "riz" and n in masks:
            out[n.split("_ooi_")[0]] = (n.split("_ooi_")[0], im, masks[n])
    return out


def header(key,im):
    p = HDR/f"{key}_hdr.json"
    return read(p) if p.is_file() else None


def ccds(h,ra,dec):
    """(index, name, wcs, nx, ny) of every CCD with a WCS."""
    from known_query import ccd_wcs

    return [(i, x["EXTNAME"], *ccd_wcs(x)) for i, x in enumerate(h[1:], 1) if "CENRA1" in x and "CTYPE1" in x
            and abs(x["CENRA1"]-ra)<.4 and abs(x["CENDEC1"]-dec)<.4]


def sky(e, n):
    from astropy.wcs import WCS

    w = WCS(naxis=2)
    w.wcs.ctype = ["RA---TAN", "DEC--TAN"]
    w.wcs.crval, w.wcs.crpix, w.wcs.cdelt = [t5.RA, t5.DEC], [1, 1], [1 / 3600, 1 / 3600]
    return w.all_pix2world(np.asarray(e), np.asarray(n), 0)


def offset(ra, dec):
    return np.array([(ra - t5.RA) * np.cos(np.radians(t5.DEC)) * 3600, (dec - t5.DEC) * 3600])


def freeze():
    if (HOME / "freeze.json").exists():
        raise SystemExit("already frozen")
    HDR.mkdir(parents=True, exist_ok=True)
    allp = {y: pairs(y) for y in SEASONS}
    used_keys = {r[0] for r in searched()}
    todo = [(k, im) for y in SEASONS for k, im, _ in allp[y].values() if k not in used_keys]
    print(f"{len(todo)} r/i/z exposures with masks in {SEASONS}; reading headers", flush=True)
    with cf.ThreadPoolExecutor(8) as pool:
        heads = dict(zip([k for k, _ in todo], pool.map(lambda a: header(*a), todo)))
    print("Unavailable headers", [k for k,h in heads.items() if not h],flush=True)
    leads, union = {}, {}
    for tile, i in LEADS:
        c = lead(tile, i)
        used = {p[0] for p in searched()}
        used_nights = {night(p[1]["mjd_obs"]) for p in searched()}
        picked = []
        for y in SEASONS:
            per_night = collections.defaultdict(list)
            for key, im, mk in allp[y].values():
                h = heads.get(key)
                if key in used or not h:
                    continue
                mjd = float(h[0]["MJD-OBS"]) + .5 * float(h[0]["EXPTIME"]) / 86400
                if night(mjd) in used_nights:
                    continue
                fw = [x["FWHM"] for x in h[1:] if x.get("FWHM")]
                see = float(np.median(fw)) * .263 if fw else 99.0
                if see > MAX_FWHM:
                    continue
                ra, dec = (float(v[0]) for v in sky(*ns.track(c, np.array([mjd])).T))
                on = [name for _, name, w, nx, ny in ccds(h,ra,dec)
                      if (lambda x, yy: 20 < x < nx - 20 and 20 < yy < ny - 20)(*(float(v) for v in w.all_world2pix(ra, dec, 0)))]
                if on:
                    per_night[night(mjd)].append((see, key, dict(im, mjd_obs=mjd), mk, on))
            nights = []
            for n, v in per_night.items():
                v.sort(key=lambda r: r[0])
                pick = []
                for b, k in (("r", 1), ("i", 1), ("z", 2)):
                    pick += [r for r in v if r[2]["ifilter"][0] == b][:k]
                if len(pick) == 4:
                    nights.append((float(np.mean([r[0] for r in pick])), n, pick))
            nights = sorted(nights, key=lambda g: g[:2])[:NIGHTS_PER_SEASON]
            print(f"{tile} #{i} {y}: {len(per_night)} usable nights, {len(nights)} kept, seeing {[round(g[0], 2) for g in nights]}", flush=True)
            picked += [r for g in nights for r in g[2]]
        if not picked:
            raise ValueError("no unused nights")
        # CCDs to fetch: every CCD of a chosen exposure that reaches the map around a chosen night's position in its season
        for y in SEASONS:
            mine = [r for r in picked if season_of(r[2]["mjd_obs"]) == y]
            if not mine:
                continue
            pos = ns.track(c, np.array([r[2]["mjd_obs"] for r in mine]))
            for see, key, im, mk, on in mine:
                for idx, x in enumerate(heads[key][1:],1):
                    if "CENRA1" not in x or "CTYPE1" not in x:
                        continue
                    name=x["EXTNAME"]
                    e, n = offset(x["CENRA1"], x["CENDEC1"])
                    if (np.abs(pos - [e, n]) <= [MARGIN + 560, MARGIN + 290]).all(1).any():
                        union.setdefault(key, [key, im, mk, set()])[3].add((idx, name))
        leads[f"{tile}_{i}"] = dict(tile=tile, index=i, lead={k: c[k] for k in ("score", "e0", "n0", "dist_au", "ve", "vn", "flux")},
                                    exposures=[[key, im, mk, on, see] for see, key, im, mk, on in picked])
    plan = [[k, im, mk, sorted(map(list, w))] for k, im, mk, w in union.values()]
    gb = sum(im["filesize"] * len(w) / 60 for _, im, _, w in plan) * 1.1 / 1e9
    print(f"download: {len(plan)} exposures, {sum(len(r[3]) for r in plan)} CCDs, about {gb:.1f} GB with masks", flush=True)
    if gb > CAP_GB:
        raise SystemExit(f"over the {CAP_GB} GB cap; nothing frozen")
    code = hashlib.sha256(Path(__file__).read_bytes()).hexdigest()
    (HOME / "freeze.json").write_text(json.dumps(dict(written=time.strftime("%Y-%m-%d %H:%M:%S"), rule=RULE, code_sha256=code,
                                                     leads=leads, download=plan), indent=1))


def local_files(keys):
    """(key, ccd) -> (img, dqm): the fetched CCDs, the 2015/2017 search CCDs and the tile's 2016 CCDs."""
    out = {}
    dirs = [RAW, SEASONS_DIR / FIELD / "raw", ns.DATA/"common/field_runs/c1/raw"]
    for d in dirs:
        for p in d.glob("c4d_*_img.fits"):
            parts = p.name.split("_")
            k = "_".join(parts[:3])
            m = p.with_name(p.name.replace("_img.fits", "_dqm.fits"))
            if k in keys and (k, parts[3]) not in out and p.exists() and m.exists():
                out[k, parts[3]] = (str(p.resolve()), str(m.resolve()))
    return out


def build(name, c, rows, yr, fake_mag=None, errors=None):
    """Nightly maps along the path in one season. Searched exposures of that season help only to remove stars."""
    from decam_multi_season import prepare

    base = HOME / name / f"maps_{yr}"
    folder, raw = base / ("clean" if fake_mag is None else f"fakes_{fake_mag:.2f}"), base / "raw"
    new_nights = {night(r[1]["mjd_obs"]) for r in rows}
    at = ns.track(c, np.array([r[1]["mjd_obs"] for r in rows]))
    lo, hi = at.min(0) - MARGIN, at.max(0) + MARGIN
    origin, extent = np.round((lo + hi) / 2).astype(int), np.ceil((hi - lo) / 2).astype(int) + 1
    if not (raw / "plan.json").exists():
        raw.mkdir(parents=True, exist_ok=True)
        old = [p for p in searched() if season_of(p[1]["mjd_obs"]) == yr and night(p[1]["mjd_obs"]) not in new_nights]
        files = local_files({p[0] for p in old} | {r[0] for r in rows})
        plan = []
        for key, im in [(r[0], r[1]) for r in rows] + [(p[0], p[1]) for p in old]:
            keep = []
            for (k, ext), pair in sorted(files.items()):
                if k != key:
                    continue
                e, n = offset(*t5.ccd_centre(Path(pair[0])))
                if (np.abs(at - [e, n]) <= [MARGIN + 560, MARGIN + 290]).all(1).any():
                    for src, kind in zip(pair, ("img", "dqm")):
                        link = raw / f"{key}_{ext}_{kind}.fits"
                        if not link.exists():
                            link.symlink_to(src)
                    keep.append([0, ext])
            if keep:
                plan.append([key, im, None, keep])
        chosen, kept, per = {r[0] for r in rows}, [], {}
        for r in sorted(plan, key=lambda r: r[0] not in chosen):  # at most 32 per band, new ones first
            b = r[1]["ifilter"][0]
            per[b] = per.get(b, 0) + 1
            if per[b] <= 32:
                kept.append(r)
        (raw / "plan.json").write_text(json.dumps(sorted(kept, key=lambda r: r[0])))
    plan = json.loads((raw / "plan.json").read_text())
    mjd = np.array([p[1]["mjd_obs"] for p in plan])
    fakes = []
    if fake_mag is not None:
        grid = [(e, k) for e in range(-60, 61, 20) for k in range(-60, 61, 20) if e or k]
        for i, (off, err) in enumerate(zip(grid, errors)):
            en = ns.track(c, mjd) + off + err[:2] + np.outer((mjd - t5.REF) / 365.25, err[2:])
            ra, dec = sky(*en.T)
            mag = [fake_mag + dict(r=0, i=-COLOR[0], z=-COLOR[0] - COLOR[1])[p[1]["ifilter"][0]] for p in plan]
            fakes.append(dict(id=i, e0=float(off[0]), n0=float(off[1]), ra0=float(ra[0]), dec0=float(dec[0]), ra=float(ra[0]),
                              dec=float(dec[0]), inv_d=1 / c["dist_au"], ve=c["ve"], vn=c["vn"], mag=fake_mag,
                              exposures={p[0]: [float(a), float(b), float(g)] for p, a, b, g in zip(plan, ra, dec, mag)}))
    seed = 20281219 + yr
    out = folder / f"seed_{seed}" / (f"nightly_fakes{len(fakes)}.npz" if fakes else "nightly.npz")
    if not out.exists():
        folder.mkdir(parents=True, exist_ok=True)
        (folder / "truth.json").write_text(json.dumps(dict(meta=dict(seed=seed), fakes=fakes)))
        (folder / "fakes_input.json").write_text(json.dumps([{k: v for k, v in f.items() if k != "exposures"} for f in fakes]))
        code = prepare._stage_code(folder, t5.FieldConfig(FIELD, t5.RA, t5.DEC, t5.LO, t5.HI, raw), folder / "truth.json", keep_dq7=False,
                                   d_min=180.0)
        with (code / "fields.py").open("a") as f:
            f.write(f"MAP_ORIGIN = {tuple(map(int, origin))!r}\nMAP_EXTENT = {tuple(map(int, extent))!r}\n")
        prepare.V10_PROCESS = prepare.REPO_ROOT / "scripts/common/v16_process.py"
        prepare._run_process(code, ["--seed", str(seed)] + (["--fakes-file", str(folder / "fakes_input.json")] if fakes else ["--fakes", "0"]),
                             folder / "process.log", keep_dq7=False)
    with np.load(out) as z:
        z = {k: z[k] for k in z.files}
    keep = [i for i, t in enumerate(z["mjd"]) if night(t) in new_nights]
    if not keep:
        raise ValueError("no independent maps")
    return dict(mjd=z["mjd"][keep], psi=z["psi"][keep], phi=z["phi"][keep], origin=origin)


def sums(maps, c, offsets):
    from scipy.ndimage import map_coordinates

    offsets = np.atleast_2d(np.asarray(offsets, float))
    base, (h, w) = ns.track(c, maps["mjd"]), maps["psi"].shape[1:]
    S, P = [], []
    for k, t in enumerate(maps["mjd"]):
        en = base[k] + offsets[:, None] + FAMILY[None, :, :2] + FAMILY[None, :, 2:] * (t - t5.REF) / 365.25 - maps["origin"]
        at = [h / 2 - .5 + en[..., 1] / PIX, w / 2 - .5 - en[..., 0] / PIX]
        psi, phi = (map_coordinates(maps[q][k], at, order=1, cval=0.0) for q in ("psi", "phi"))
        S.append(np.where(phi > 0, psi, 0))
        P.append(np.maximum(phi, 0))
    return np.array(S).reshape(len(S), len(offsets), -1), np.array(P).reshape(len(P), len(offsets), -1), maps["mjd"]


def measure(parts):
    S = np.concatenate([p[0] for p in parts])
    P = np.concatenate([p[1] for p in parts])
    mjd = np.concatenate([p[2] for p in parts])
    score = S.sum(0) / np.sqrt(np.maximum(P.sum(0), 1e-30))
    rows = []
    for j, b in enumerate(score.argmax(1)):
        a, q = S[:, j, b], P[:, j, b]
        nightly = a / np.sqrt(np.maximum(q, 1e-30))
        drop = np.arange(len(a)) != nightly.argmax()
        rows.append(dict(score=float(score[j, b]), without_best=float(a[drop].sum() / np.sqrt(max(q[drop].sum(), 1e-30))),
                         plain=float(score[j, len(FAMILY) // 2]), nights=int((q > 0).sum()), flux=float(a.sum() / max(q.sum(), 1e-30)),
                         shift=FAMILY[b].tolist(),
                         nightly=[[round(float(t), 3), round(float(x), 2) if y > 0 else None] for t, x, y in zip(mjd, nightly, q)]))
    return rows


def test_one(name, spec):
    out = HOME / name / "result.json"
    if out.exists():
        return json.loads(out.read_text())
    c = lead(spec["tile"], spec["index"])
    assert all(abs(c[k] - v) < 1e-9 for k, v in spec["lead"].items()), "the lead changed since the freeze"
    ok = lambda r: r["score"] >= 5 and r["without_best"] >= 4  # noqa: E731
    mag = 25.19 - 2.5 * np.log10(c["flux"])
    rows = {yr: [r[:4] for r in spec["exposures"] if season_of(r[1]["mjd_obs"]) == yr] for yr in SEASONS}
    rows = {yr: [r for r in v if (RAW / f"{r[0]}_{r[3][0]}_img.fits").exists()] for yr, v in rows.items()}
    rows = {yr: v for yr, v in rows.items() if v}
    rng = np.random.default_rng(20281219)
    errors = []
    while len(errors) < 48:
        e = rng.uniform(-1, 1, 4)
        if np.hypot(*e[:2]) <= 1 and np.hypot(*e[2:]) <= 1:
            errors.append(e)
    grid = [(e, k) for e in range(-60, 61, 20) for k in range(-60, 61, 20) if e or k]
    sim = {}
    for extra in (0.0, 0.25):
        fm = round(mag + extra, 2)
        q = measure([sums(build(name, c, v, yr, fm, errors), c, grid) for yr, v in rows.items()])
        sim[extra] = dict(mag=fm, median=round(float(np.median([r["score"] for r in q])), 2), pass_rule=round(np.mean([ok(r) for r in q]), 2),
                          above_3_5=round(np.mean([r["score"] >= 3.5 for r in q]), 2), flux=round(float(np.median([r["flux"] for r in q])), 3))
        print(f"{name} simulated {sim[extra]}", flush=True)
    clean = {yr: build(name, c, v, yr) for yr, v in rows.items()}
    empty = [(e, k) for e in range(-150, 151, 10) for k in range(-150, 151, 10) if np.hypot(e, k) >= 15]
    q = measure([sums(m, c, empty) for m in clean.values()])
    s = np.array([r["score"] for r in q])
    blank = dict(paths=len(q), median=round(float(np.median(s)), 2), above_3_5=round(float((s >= 3.5).mean()), 4),
                 pass_rule=round(np.mean([ok(r) for r in q]), 4), plain_spread=round(float(np.std([r["plain"] for r in q])), 2))
    print(f"{name} empty {blank}", flush=True)
    r = measure([sums(m, c, [(0, 0)]) for m in clean.values()])[0]
    r["chance"] = round(float((s >= r["score"]).mean()), 4)
    verdict = "PASSES" if ok(r) else "rejected" if r["score"] < 3.5 and sim[0.0]["above_3_5"] >= 0.8 else "open"
    print(f"LEAD {name}: score {r['score']:.2f}, without best night {r['without_best']:.2f}, {r['nights']} nights, flux {r['flux']:.3f} "
          f"(search {c['flux']:.3f}), {r['chance']:.1%} of empty paths score as high -> {verdict}", flush=True)
    res = dict(r, verdict=verdict, simulated={str(k): v for k, v in sim.items()}, empty=blank, mag=mag,
               seasons={yr: len(v) for yr, v in rows.items()})
    out.write_text(json.dumps(res, indent=1))
    return res


def test():
    from v19_bench_maps import check_files
    frozen = read(HOME/"freeze.json")
    if hashlib.sha256(Path(__file__).read_bytes()).hexdigest()!=frozen["code_sha256"]:
        raise ValueError("changed code")
    sources = [str(RAW),str(ns.DATA/"common/field_runs/c1/raw"),str(ns.DATA/ADJ[2])]
    cache = ns.Cache()
    if any(not (cache.root/p).is_file() for p in cache.files(sources,known=True)):
        raise FileNotFoundError("local inputs only")
    used = {night(p[1]["mjd_obs"]) for p in searched()}
    with ns.images(*sources):
        check_files(RAW,frozen["download"])
        check_files(ns.DATA/ADJ[2],read(ns.DATA/ADJ[1])["plan"])
        for path in ns.home(FIELD).glob("*/raw/plan.json"):
            check_files(path.parent,read(path))
        for key,im,mk,clips in frozen["download"]:
            if night(im["mjd_obs"]) in used:
                raise ValueError(key)
        for name,spec in frozen["leads"].items():
            ns.check_disk_reserve(24_000_000_000)
            r = test_one(name,spec)
            if any(night(t) in used for t,_ in r["nightly"]):
                raise ValueError("overlap with search")


if __name__=="__main__":
    dict(freeze=freeze,test=test)[sys.argv[1]]()

