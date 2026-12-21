"""Test the v18 lead in E1 t-04+02 on exposures the search never used that are already on this Mac.

    fresh_v18.py freeze    choose the exposures from file names and headers, and write the rule, before any pixels are read
    fresh_v18.py test      simulated objects and empty paths first, then the lead (runs once; the result is kept)

Like fresh_images.py, but for a v18 path across the 2015, 2016 and 2017 seasons, one set of maps per season.
Nothing is downloaded. The lead's position stays on this Mac.
"""
import collections, hashlib, json, os, sys, time
from pathlib import Path

import numpy as np
sys.path.insert(0, str(next(p for p in Path(__file__).resolve().parents if p.name == "scripts")))
import codepaths  # noqa: E402

os.environ.setdefault("V10_DEVICE", "metal")
codepaths.add()
codepaths.add()
import multiseason_search_v17 as night_search  # noqa: E402
import multiseason_search_v18 as v18  # noqa: E402
import unused_images as u  # noqa: E402
from decam_multi_season import tile5 as t5# noqa: E402

FIELD, TILE = "e1", "t-04+02"
HOME = v18.HOME / "fresh"
DATA = night_search.DATA
RULE = dict(
    data="exposures of the public archive list that the v18 search did not use, whose CCD files are already on this Mac (no download) "
         "and contain the predicted position at least 20 px from the edge; DES r, i and z; seasons 2015, 2016 and 2017; no seeing cut. "
         "Searched exposures are used only to remove stars, and never from a night that has a new exposure. "
         "Disclosure: some 2016 ones were an extra check layer of the older cascade stage on this tile, never part of the v18 search",
    score="sum of nightly psi / sqrt(sum of phi) over the new nights, best over a constant shift of up to 1.5 arcsec and a drift of up to 1.5 arcsec per year",
    checks_first="48 simulated objects of the lead's brightness (25.19 - 2.5 log10 flux) and 0.25 mag fainter, on parallel paths 20 to 85 arcsec away, "
                 "each with a random path error (shift up to 1 arcsec, drift up to 1 arcsec per year); and empty paths 15 to 150 arcsec away",
    passes="score at least 5, and at least 4 without its best night",
    rejected="score below 3.5, if at least 80 percent of simulated objects of the same brightness score 3.5 or more",
    open="anything else",
    expected="probably fails: across 30 tiles chance alone gives about 4 detections like this one")
PIX = 0.5
COLOR = (0.5, 0.25)  # r-i and i-z of the simulated objects, as in fresh_images.py
BAD = ("N30", "S30", "S7")
SEASONS = (2015, 2016, 2017)
SHIFTS = [(e, n) for e in np.arange(-1.5, 1.6, .75) for n in np.arange(-1.5, 1.6, .75) if np.hypot(e, n) <= 1.51]
DRIFTS = [(e, n) for e in np.arange(-1.5, 1.6, .75) for n in np.arange(-1.5, 1.6, .75) if np.hypot(e, n) <= 1.51]  # arcsec per year
FAMILY = np.array([[*a, *b] for a in SHIFTS for b in DRIFTS], float)
night = lambda t: int(t - 0.625)  # noqa: E731


def season_of(mjd):
    """Season named by the year it starts in (August to February)."""
    from astropy.time import Time

    d = Time(mjd, format="mjd").datetime
    return d.year - (d.month < 6)


def setup():
    res = json.loads((v18.HOME / f"{FIELD}_{TILE}" / "result.json").read_text())
    row = next(r for r in json.loads((v18.HOME / "tiles.json").read_text()) if r["field"] == FIELD and r["tile"] == TILE)
    night_search.use(row)
    return res["found"][0]


def searched():
    """Plan rows of every exposure the v18 search used, from the three layers."""
    return [p for L in t5.LAYERS for p in json.loads((night_search._raw_for(L, t5.T.others) / "plan.json").read_text())]


def real_files(keys):
    """(key, ccd) -> (img, dqm) for files that are really here, not stubs or broken links. E2 never."""
    out = {}
    for p in DATA.rglob("c4d_*_img.fits"):
        parts = p.name.split("_")
        k = "_".join(parts[:3])
        if k not in keys or "e2" in str(p).lower() or parts[3] in BAD or (k, parts[3]) in out:
            continue
        d = p.with_name(p.name.replace("_img.fits", "_dqm.fits"))
        try:
            if p.resolve().stat().st_size > 1e6 and d.resolve().stat().st_size > 1e5:
                out[k, parts[3]] = (str(p.resolve()), str(d.resolve()))
        except FileNotFoundError:
            pass
    return out


def tangent_sky(ra0, dec0, e, n):
    from astropy.wcs import WCS

    w = WCS(naxis=2)
    w.wcs.ctype = ["RA---TAN", "DEC--TAN"]
    w.wcs.crval, w.wcs.crpix, w.wcs.cdelt = [ra0, dec0], [1, 1], [1 / 3600, 1 / 3600]
    return w.all_pix2world(np.asarray(e), np.asarray(n), 0)


def freeze():
    """Pick the exposures from the archive list, file names and headers only."""
    from astropy.io import fits
    from astropy.wcs import WCS

    if (HOME / "freeze.json").exists():
        raise SystemExit("already frozen")
    c = setup()
    used = {p[0] for p in searched()}
    rows = [r for r in u.table(FIELD) if r["ifilter"] and r["ifilter"][0] in "riz" and r["key"] not in used]
    rows = [r for r in rows if season_of(r["mjd"]) in SEASONS]
    files = real_files({r["key"] for r in rows})
    have = collections.defaultdict(list)
    for k, ext in files:
        have[k].append(ext)
    picked = []
    for r in rows:
        if r["key"] not in have:
            continue
        ra, dec = (float(x[0]) for x in tangent_sky(t5.RA, t5.DEC, *v18.track(c, np.array([r["mjd"]])).T))
        on = []
        for ext in sorted(have[r["key"]]):
            with fits.open(files[r["key"], ext][0]) as f:
                h = f[0].header if f[0].data is not None else f[1].header
            w = WCS(h)
            x, y = (float(v) for v in w.all_world2pix(ra, dec, 0))
            if 20 < x < h["NAXIS1"] - 20 and 20 < y < h["NAXIS2"] - 20:
                on.append(ext)
        if on:
            im = dict(ra_center=r["ra_center"], dec_center=r["dec_center"], ifilter=r["ifilter"], exposure=r["exposure"],
                      dateobs_center=r["dateobs_center"], mjd_obs=r["mjd"], archive_filename=r["archive_filename"])
            picked.append([r["key"], im, None, sorted(have[r["key"]]), on])
    by = collections.Counter(season_of(p[1]["mjd_obs"]) for p in picked)
    print(f"{len(picked)} exposures on {len({night(p[1]['mjd_obs']) for p in picked})} nights; by season {dict(sorted(by.items()))}; "
          f"bands {dict(collections.Counter(p[1]['ifilter'][0] for p in picked))}")
    HOME.mkdir(parents=True, exist_ok=True)
    code = hashlib.sha256(Path(__file__).read_bytes()).hexdigest()
    (HOME / "freeze.json").write_text(json.dumps(dict(written=time.strftime("%Y-%m-%d %H:%M:%S"), field=FIELD, tile=TILE, rule=RULE,
                                                     code_sha256=code, lead={k: c[k] for k in ("score", "e0", "n0", "dist_au", "ve", "vn", "w", "flux")},
                                                     exposures=picked), indent=1))


def build(c, rows, yr, fake_mag=None, errors=None):
    """Nightly maps of a patch along the path in one season. Searched exposures help only to remove stars."""
    from decam_multi_season import prepare

    folder = HOME / f"maps_{yr}" / ("clean" if fake_mag is None else f"fakes_{fake_mag:.2f}")
    raw = HOME / f"maps_{yr}" / "raw"
    at = v18.track(c, np.array([r[1]["mjd_obs"] for r in rows]))
    lo, hi = at.min(0) - 215, at.max(0) + 215
    origin, extent = np.round((lo + hi) / 2).astype(int), np.ceil((hi - lo) / 2).astype(int) + 1
    new_nights = {night(r[1]["mjd_obs"]) for r in rows}
    if not (raw / "plan.json").exists():
        raw.mkdir(parents=True, exist_ok=True)
        shape = u.layout()
        old = [p for p in searched() if season_of(p[1]["mjd_obs"]) == yr and night(p[1]["mjd_obs"]) not in new_nights]
        files = real_files({p[0] for p in old} | {r[0] for r in rows})
        plan = []
        for key, im, *_ in [(r[0], r[1]) for r in rows] + [(p[0], p[1]) for p in old]:
            keep = []
            for ext, (de, dn) in shape.items():
                e = (im["ra_center"] - t5.RA) * np.cos(np.radians(t5.DEC)) * 3600 + de
                d = (im["dec_center"] - t5.DEC) * 3600 + dn
                if (key, ext) in files and lo[0] - 560 < e < hi[0] + 560 and lo[1] - 290 < d < hi[1] + 290:
                    for src, kind in zip(files[key, ext], ("img", "dqm")):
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
            en = v18.track(c, mjd) + off + err[:2] + np.outer((mjd - t5.REF) / 365.25, err[2:])
            ra, dec = tangent_sky(t5.RA, t5.DEC, *en.T)
            mag = [fake_mag + dict(r=0, i=-COLOR[0], z=-COLOR[0] - COLOR[1])[p[1]["ifilter"][0]] for p in plan]
            fakes.append(dict(id=i, e0=float(off[0]), n0=float(off[1]), ra0=float(ra[0]), dec0=float(dec[0]), ra=float(ra[0]), dec=float(dec[0]),
                              inv_d=1 / c["dist_au"], ve=c["ve"], vn=c["vn"], mag=fake_mag,
                              exposures={p[0]: [float(a), float(b), float(g)] for p, a, b, g in zip(plan, ra, dec, mag)}))
    seed = 20281215 + yr
    out = folder / f"seed_{seed}" / (f"nightly_fakes{len(fakes)}.npz" if fakes else "nightly.npz")
    if not out.exists():
        folder.mkdir(parents=True, exist_ok=True)
        (folder / "truth.json").write_text(json.dumps(dict(meta=dict(seed=seed), fakes=fakes)))
        (folder / "fakes_input.json").write_text(json.dumps([{k: v for k, v in f.items() if k != "exposures"} for f in fakes]))
        code = prepare._stage_code(folder, t5.FieldConfig(FIELD, t5.RA, t5.DEC, t5.LO, t5.HI, raw), folder / "truth.json", keep_dq7=False, d_min=180.0)
        with (code / "fields.py").open("a") as f:
            f.write(f"MAP_ORIGIN = {tuple(map(int, origin))!r}\nMAP_EXTENT = {tuple(map(int, extent))!r}\n")
        prepare.V10_PROCESS = prepare.REPO_ROOT / "scripts/common/v16_process.py"
        prepare._run_process(code, ["--seed", str(seed)] + (["--fakes-file", str(folder / "fakes_input.json")] if fakes else ["--fakes", "0"]),
                             folder / "process.log", keep_dq7=False)
    with np.load(out) as z:
        z = {k: z[k] for k in z.files}
    keep = [i for i, t in enumerate(z["mjd"]) if night(t) in new_nights]
    return dict(mjd=z["mjd"][keep], psi=z["psi"][keep], phi=z["phi"][keep], origin=origin)


def sums(maps, c, offsets):
    """Nightly psi and phi along each path of the family, for each offset: arrays (nights, offsets, family)."""
    from scipy.ndimage import map_coordinates

    offsets = np.atleast_2d(np.asarray(offsets, float))
    base, (h, w) = v18.track(c, maps["mjd"]), maps["psi"].shape[1:]
    S, P = [], []
    for k, t in enumerate(maps["mjd"]):
        en = base[k] + offsets[:, None] + FAMILY[None, :, :2] + FAMILY[None, :, 2:] * (t - t5.REF) / 365.25 - maps["origin"]
        at = [h / 2 - .5 + en[..., 1] / PIX, w / 2 - .5 - en[..., 0] / PIX]
        psi, phi = (map_coordinates(maps[q][k], at, order=1, cval=0.0) for q in ("psi", "phi"))
        S.append(np.where(phi > 0, psi, 0))
        P.append(np.maximum(phi, 0))
    return np.array(S).reshape(len(S), len(offsets), -1), np.array(P).reshape(len(P), len(offsets), -1), maps["mjd"]


def measure(parts):
    """Best score over the family, from the nightly sums of all seasons."""
    S = np.concatenate([p[0] for p in parts])
    P = np.concatenate([p[1] for p in parts])
    mjd = np.concatenate([p[2] for p in parts])
    score = S.sum(0) / np.sqrt(np.maximum(P.sum(0), 1e-30))
    best = score.argmax(1)
    rows = []
    for j, b in enumerate(best):
        a, q = S[:, j, b], P[:, j, b]
        nightly = a / np.sqrt(np.maximum(q, 1e-30))
        drop = np.arange(len(a)) != nightly.argmax()
        rows.append(dict(score=float(score[j, b]), without_best=float(a[drop].sum() / np.sqrt(max(q[drop].sum(), 1e-30))),
                         plain=float(score[j, len(FAMILY) // 2]), nights=int((q > 0).sum()), flux=float(a.sum() / max(q.sum(), 1e-30)),
                         shift=FAMILY[b].tolist(), nightly=[[round(float(t), 3), round(float(x), 2) if y > 0 else None] for t, x, y in zip(mjd, nightly, q)]))
    return rows


def test():
    frozen = json.loads((HOME / "freeze.json").read_text())
    out = HOME / "result.json"
    if out.exists():
        raise SystemExit("already tested: " + str(out))
    c = setup()
    assert all(abs(c[k] - v) < 1e-9 for k, v in frozen["lead"].items()), "the lead changed since the freeze"
    assert np.allclose(FAMILY[len(FAMILY) // 2], 0)
    ok = lambda r: r["score"] >= 5 and r["without_best"] >= 4  # noqa: E731
    mag = 25.19 - 2.5 * np.log10(c["flux"])
    rows = {yr: [r for r in frozen["exposures"] if season_of(r[1]["mjd_obs"]) == yr] for yr in SEASONS}
    rows = {yr: v for yr, v in rows.items() if v}
    rng = np.random.default_rng(20281215)
    errors = []
    while len(errors) < 48:
        e = rng.uniform(-1, 1, 4)
        if np.hypot(*e[:2]) <= 1 and np.hypot(*e[2:]) <= 1:
            errors.append(e)
    grid = [(e, k) for e in range(-60, 61, 20) for k in range(-60, 61, 20) if e or k]
    sim = {}
    for extra in (0.0, 0.25):
        fm = round(mag + extra, 2)
        q = measure([sums(build(c, v, yr, fm, errors), c, grid) for yr, v in rows.items()])
        sim[extra] = dict(mag=fm, median=round(float(np.median([r["score"] for r in q])), 2), pass_rule=round(np.mean([ok(r) for r in q]), 2),
                          above_3_5=round(np.mean([r["score"] >= 3.5 for r in q]), 2), flux=round(float(np.median([r["flux"] for r in q])), 3))
        print(f"simulated {sim[extra]}", flush=True)
    clean = {yr: build(c, v, yr) for yr, v in rows.items()}
    empty = [(e, k) for e in range(-150, 151, 10) for k in range(-150, 151, 10) if np.hypot(e, k) >= 15]
    q = measure([sums(m, c, empty) for m in clean.values()])
    s = np.array([r["score"] for r in q])
    blank = dict(paths=len(q), median=round(float(np.median(s)), 2), above_3_5=round(float((s >= 3.5).mean()), 4),
                 pass_rule=round(np.mean([ok(r) for r in q]), 4), plain_spread=round(float(np.std([r["plain"] for r in q])), 2))
    print(f"empty {blank}", flush=True)
    r = measure([sums(m, c, [(0, 0)]) for m in clean.values()])[0]
    r["chance"] = round(float((s >= r["score"]).mean()), 4)
    verdict = "PASSES" if ok(r) else "rejected" if r["score"] < 3.5 and sim[0.0]["above_3_5"] >= 0.8 else "open"
    print(f"LEAD score {r['score']:.2f}, without best night {r['without_best']:.2f}, {r['nights']} nights, flux {r['flux']:.3f} (search {c['flux']:.3f}), "
          f"{r['chance']:.1%} of empty paths score as high -> {verdict}", flush=True)
    out.write_text(json.dumps(dict(r, verdict=verdict, simulated={str(k): v for k, v in sim.items()}, empty=blank, mag=mag,
                                   seasons={yr: len(v) for yr, v in rows.items()}), indent=1))


if __name__ == "__main__":
    globals()[sys.argv[1]]()
