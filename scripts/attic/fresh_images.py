"""Test the clean night-search detections on 2016 nights the search never used.

    fresh_images.py headers    list masks and read headers of unused DES nights (text only)
    fresh_images.py freeze     choose the exposures and write the rule, before any pixels are fetched
    fresh_images.py fetch      download the chosen chips and masks
    fresh_images.py test       simulated objects and empty paths first, then the detections

Field centres and exposure ids are all the archive sees. Detection positions stay on this Mac.
"""
import concurrent.futures as cf
import hashlib, json, os, sys, time
from pathlib import Path

import numpy as np
sys.path.insert(0, str(next(p for p in Path(__file__).resolve().parents if p.name == "scripts")))
import codepaths  # noqa: E402

os.environ.setdefault("V10_DEVICE", "metal")
codepaths.add()
codepaths.add()
import multiseason_search as m  # noqa: E402
import unused_images as u  # noqa: E402
import validation_data as vd  # noqa: E402
from decam_multi_season import tile5 as t5# noqa: E402

HOME = m.HOME / "fresh"
RAW = HOME / "raw"
CENTRE = dict(e1=(7.8744, -43.0096), x2=(35.6645, -6.4121))
SEASON = (57601.0, 57813.0)  # August 2016 to February 2017
MAX_FWHM = 1.6
found = json.loads((m.HOME / "report.json").read_text())
tiles = {(r["field"], r["tile"]): r for r in json.loads((m.HOME / "tiles.json").read_text())}
night = lambda t: int(t - 0.625)  # noqa: E731


def used_nights(field):
    """Every 2016 night that any of the nine detections' searches used."""
    out = set()
    for n in u.CLEAN:
        c = found[n - 1]
        if c["field"] == field:
            m.use(tiles[field, c["tile"]])
            out |= {night(p[1]["mjd_obs"]) for p in json.loads((t5.raw_dir("2016") / "plan.json").read_text())}
    return out


def masks(field):
    import requests

    path = m.HOME / "archive" / f"{field}_masks_2016.json"
    if not path.exists():
        ra, dec = CENTRE[field]
        body = dict(outfields=["md5sum", "archive_filename", "ifilter", "exposure", "dateobs_center", "ra_center", "dec_center", "filesize"],
                    search=[["instrument", "decam"], ["proc_type", "instcal"], ["prod_type", "dqmask"], ["ra_center", ra - .08, ra + .08],
                            ["dec_center", dec - .06, dec + .06], ["caldat", "2016-08-01", "2017-02-28"], ["exposure", 89, 1000]])
        for k in range(6):
            try:
                r = requests.post(f"{vd.API}/adv_search/find/?limit=4000", json=body, timeout=120)
                r.raise_for_status()
                break
            except requests.RequestException as e:
                print("retry", repr(e)[:80], flush=True)
                time.sleep(10)
        path.write_text(json.dumps(r.json()[1:]))
    return {Path(r["archive_filename"]).name.replace("_ood_", "_ooi_"): r for r in json.loads(path.read_text())}


def headers():
    from archive_pool import ArchivePool

    RAW.mkdir(parents=True, exist_ok=True)
    vd.RAW, vd.TARGET_FWHM = RAW, 99.0
    for field in CENTRE:
        mk, old = masks(field), used_nights(field)
        rows = [(r["key"], {k: r[k] for k in ("md5sum", "archive_filename", "ifilter", "exposure", "dateobs_center", "ra_center", "dec_center", "filesize")},
                 mk[Path(r["archive_filename"]).name]) for r in u.table(field)
                if SEASON[0] < r["mjd"] < SEASON[1] and r["proposal"] == "2012B-0001" and r["ifilter"][0] in "riz"
                and night(r["mjd"]) not in old and Path(r["archive_filename"]).name in mk
                and np.hypot((r["ra_center"] - CENTRE[field][0]) * .73, r["dec_center"] - CENTRE[field][1]) < 0.1]
        print(field, len(rows), "exposures on", len({night(u.Time(r[1]["dateobs_center"].rstrip("Z")).mjd) for r in rows}), "unused nights;", len(old), "nights were used", flush=True)
        with ArchivePool(per_host=2) as pool:
            def get(e):
                ip, session = pool.acquire()
                ok = False
                try:
                    res = vd.header(e, session=session)
                    ok = True
                    return res
                except Exception as ex:
                    print("no header", e[0], repr(ex)[:80], flush=True)
                finally:
                    pool.release(ip, ok=ok)
            with cf.ThreadPoolExecutor(min(6, pool.capacity)) as ex:
                got = [list(r) for r in ex.map(get, rows) if r]
        for r in got:
            h = json.loads((RAW / f"{r[0]}_hdr.json").read_text())
            r[1]["seeing"] = float(np.median([x["FWHM"] for x in h[1:] if x.get("FWHM")]) * .263)
        (HOME / f"{field}_exposures.json").write_text(json.dumps(got))
        s = np.array([r[1]["seeing"] for r in got])
        print(field, len(got), "headers; seeing quartiles", np.round(np.percentile(s, [0, 25, 50, 75, 100]), 2), "usable", (s <= MAX_FWHM).sum(), flush=True)


RULE = dict(
    data="2016 season nights no search of these tiles used, seeing at most 1.6 arcsec, DES r, i and z",
    score="sum of nightly psi / sqrt(sum of phi) over those nights, best over a constant shift of up to 1.5 arcsec and a drift of up to 4 arcsec per 60 days",
    checks_first="simulated objects of the detection's brightness on paths with real fitting errors, and empty paths 15 to 150 arcsec away",
    passes="score at least 5, and at least 4 without its best night",
    rejected="score below 3.5, if at least 80 percent of simulated objects of the same brightness score 3.5 or more",
    open="anything else",
    expected="most or all nine fail")
CHIPS = 300  # about 1.6 GB with masks, the approved download
PER_BAND = 26  # leaves room for already searched exposures in the star template, which takes 32
PIX = 0.5
COLOR = (0.5, 0.25)  # r-i and i-z of the simulated objects; checked against the population used for the magnitudes


def chips(key):
    """Footprint of every CCD, from the exposure's headers."""
    from known_query import ccd_wcs

    out = []
    for i, h in enumerate(json.loads((RAW / f"{key}_hdr.json").read_text())[1:], 1):
        if h.get("EXTNAME") and h.get("NAXIS1"):
            w, nx, ny = ccd_wcs(h)
            out.append((i, h["EXTNAME"], w, nx, ny))
    return out


def tangent_sky(ra0, dec0, e, n):
    """Sky position (deg) of tangent-plane offsets (arcsec) about (ra0, dec0)."""
    from astropy.wcs import WCS

    w = WCS(naxis=2)
    w.wcs.ctype = ["RA---TAN", "DEC--TAN"]
    w.wcs.crval, w.wcs.crpix, w.wcs.cdelt = [ra0, dec0], [1, 1], [1 / 3600, 1 / 3600]
    return w.all_pix2world(np.asarray(e), np.asarray(n), 0)


def sky(c, mjd):
    """RA, Dec of the detection's path."""
    e, n = m.track(c, np.atleast_1d(mjd)).T
    return [np.atleast_1d(x) for x in tangent_sky(t5.RA, t5.DEC, e, n)]


def freeze():
    if (HOME / "freeze.json").exists():
        raise SystemExit("already frozen")
    sets = {}
    for field in CENTRE:
        rows = [r for r in json.loads((HOME / f"{field}_exposures.json").read_text()) if r[1]["seeing"] <= MAX_FWHM]
        feet = {r[0]: chips(r[0]) for r in rows}
        for n in u.CLEAN:
            c = found[n - 1]
            if c["field"] != field:
                continue
            m.use(tiles[field, c["tile"]])
            out = []
            for r in rows:
                t = r[1]["mjd_obs"]
                ra, dec = sky(c, t)
                want, on = [], False
                for i, ext, w, nx, ny in feet[r[0]]:
                    if ext in ("N30", "S30", "S7"):
                        continue
                    x, y = (float(v[0]) for v in w.all_world2pix(ra, dec, 0, quiet=True))
                    if -230 < x < nx + 230 and -230 < y < ny + 230:  # simulated objects lie within 60 arcsec
                        want.append([i, ext])
                        on |= 20 < x < nx - 20 and 20 < y < ny - 20
                if on:
                    # nearest dates first: the predicted position is best there
                    out.append((abs(t - t5.REF) > 75, r[1]["seeing"], [r[0], r[1], r[2], want]))
            rows_n, per = [], {}
            for x in sorted(out, key=lambda x: x[:2]):
                b = x[2][1]["ifilter"][0]
                per[b] = per.get(b, 0) + 1
                if per[b] <= PER_BAND:
                    rows_n.append(x[2])
            sets[n] = rows_n
            print(f"#{n}: {len(out)} exposures on {len({night(x[2][1]['mjd_obs']) for x in out})} unused nights cover it", flush=True)
    for k in range(80, 5, -1):  # the same limit for all, within the approved download
        picked = {n: v[:k] for n, v in sets.items()}
        if len({(r[0], w[1]) for v in picked.values() for r in v for w in r[3]}) <= CHIPS:
            break
    files = {(r[0], w[1]) for v in picked.values() for r in v for w in r[3]}
    print(f"{k} exposures each at most, {sum(map(len, picked.values()))} in all, {len({f[0] for f in files})} different, {len(files)} chips")
    code = hashlib.sha256(Path(__file__).read_bytes()).hexdigest()
    (HOME / "freeze.json").write_text(json.dumps(dict(written=time.strftime("%Y-%m-%d %H:%M:%S"), rule=RULE, code_sha256=code,
                                                     exposures={n: v for n, v in picked.items()}), indent=1))


def fetch():
    import cross_archive as ca

    ca.RAW, ca.ROOT, ca.WORKERS, ca.PER_HOST = RAW, HOME, 8, 3
    union = {}
    for v in json.loads((HOME / "freeze.json").read_text())["exposures"].values():
        for key, im, mk, want in v:
            union.setdefault(key, [key, im, mk, set()])[3].update(map(tuple, want))
    plan = [[k, im, mk, sorted(map(list, w))] for k, im, mk, w in union.values()]
    for k in range(6):
        try:
            ca.fetch(plan)
            break
        except Exception as ex:
            print("attempt", k + 1, repr(ex)[:150], flush=True)
            time.sleep(30)
    want = [RAW / f"{k}_{w[1]}_{s}.fits" for k, _, _, q in plan for w in q for s in ("img", "dqm")]
    have = [p for p in want if p.exists()]
    print(f"{len(have)} of {len(want)} files, {sum(p.stat().st_size for p in have) / 1e9:.2f} GB", flush=True)


SHIFTS = [(e, n) for e in np.arange(-1.5, 1.6, .75) for n in np.arange(-1.5, 1.6, .75) if np.hypot(e, n) <= 1.51]
DRIFTS = [(e, n) for e in range(-4, 5) for n in range(-4, 5) if np.hypot(e, n) <= 4.01]
FAMILY = np.array([[*a, *b] for a in SHIFTS for b in DRIFTS], float)


def build(n, c, rows, fake_mag=None):
    """Nightly maps of a patch along the path. The exposures already searched only help to remove stars."""
    from decam_multi_season import prepare

    folder = HOME / f"maps_{n}" / ("clean" if fake_mag is None else f"fakes_{fake_mag:.2f}")
    raw = HOME / f"maps_{n}" / "raw"
    at = m.track(c, np.array([r[1]["mjd_obs"] for r in rows]))
    lo, hi = at.min(0) - 215, at.max(0) + 215
    origin, extent = (lo + hi) / 2, np.ceil((hi - lo) / 2).astype(int) + 1
    origin = np.round(origin).astype(int)
    if not (raw / "plan.json").exists():
        raw.mkdir(parents=True, exist_ok=True)
        old = t5.raw_dir("2016")
        source = next(old.glob("*_img.fits")).resolve().parent
        shape, plan = u.layout(), []
        for (key, im, mk, want), src in [(r, source) for r in json.loads((old / "plan.json").read_text())] + [(r, RAW) for r in rows]:
            keep = []
            for ext, (de, dn) in shape.items():
                e = (im["ra_center"] - t5.RA) * np.cos(np.radians(t5.DEC)) * 3600 + de
                d = (im["dec_center"] - t5.DEC) * 3600 + dn
                files = [src / f"{key}_{ext}_{k}.fits" for k in ("img", "dqm")]
                if ext not in ("N30", "S30", "S7") and all(f.exists() for f in files) and lo[0] - 560 < e < hi[0] + 560 and lo[1] - 290 < d < hi[1] + 290:
                    for f in files:
                        (raw / f.name).symlink_to(f.resolve())
                    keep.append([0, ext])
            if keep:
                plan.append([key, im, mk, keep])
        # at most 32 exposures per filter: leave out already searched ones, which only help the star template
        chosen, kept, per = {r[0] for r in rows}, [], {}
        for r in sorted(plan, key=lambda r: r[0] not in chosen):
            b = r[1]["ifilter"][0]
            per[b] = per.get(b, 0) + 1
            if per[b] <= 32:
                kept.append(r)
        plan = sorted(kept, key=lambda r: r[0])
        (raw / "plan.json").write_text(json.dumps(plan))
    plan = json.loads((raw / "plan.json").read_text())
    mjd = np.array([p[1]["mjd_obs"] for p in plan])
    fakes = []
    if fake_mag is not None:
        err = json.loads((HOME / "path_errors.json").read_text())
        grid = [(e, k) for e in range(-60, 61, 20) for k in range(-60, 61, 20) if e or k]
        pick = np.random.default_rng(20281214 + n).choice(len(err["error"]), len(grid))
        for i, (off, j) in enumerate(zip(grid, pick)):
            wrong = np.stack([np.interp(mjd, err["mjd"], np.array(err["error"][j])[:, a]) for a in (0, 1)], 1)
            en = m.track(c, mjd) + off - wrong  # the error is fitted minus true
            ra, dec = tangent_sky(t5.RA, t5.DEC, *en.T)
            mag = [fake_mag + dict(r=0, i=-COLOR[0], z=-COLOR[0] - COLOR[1])[p[1]["ifilter"][0]] for p in plan]
            fakes.append(dict(id=i, e0=float(off[0]), n0=float(off[1]), ra0=float(ra[0]), dec0=float(dec[0]), ra=float(ra[0]), dec=float(dec[0]),
                              inv_d=1 / c["dist_au"], ve=c["ve"], vn=c["vn"], mag=fake_mag,
                              exposures={p[0]: [float(a), float(b), float(g)] for p, a, b, g in zip(plan, ra, dec, mag)}))
    out = folder / f"seed_{n}" / (f"nightly_fakes{len(fakes)}.npz" if fakes else "nightly.npz")
    if not out.exists():
        folder.mkdir(parents=True, exist_ok=True)
        (folder / "truth.json").write_text(json.dumps(dict(meta=dict(seed=20281214 + n), fakes=fakes)))
        (folder / "fakes_input.json").write_text(json.dumps([{k: v for k, v in f.items() if k != "exposures"} for f in fakes]))
        code = prepare._stage_code(folder, t5.FieldConfig(c["field"], t5.RA, t5.DEC, t5.LO, t5.HI, raw), folder / "truth.json", keep_dq7=False, d_min=180.0)
        with (code / "fields.py").open("a") as f:
            f.write(f"MAP_ORIGIN = {tuple(map(int, origin))!r}\nMAP_EXTENT = {tuple(map(int, extent))!r}\n")
        prepare.V10_PROCESS = prepare.REPO_ROOT / "scripts/common/v16_process.py"
        prepare._run_process(code, ["--seed", str(n)] + (["--fakes-file", str(folder / "fakes_input.json")] if fakes else ["--fakes", "0"]),
                             folder / "process.log", keep_dq7=False)
    with np.load(out) as z:
        z = {k: z[k] for k in z.files}
    new = {night(r[1]["mjd_obs"]) for r in rows}
    keep = [i for i, t in enumerate(z["mjd"]) if night(t) in new]
    return dict(mjd=z["mjd"][keep], psi=z["psi"][keep], phi=z["phi"][keep], origin=origin), [(f["e0"], f["n0"]) for f in fakes]


def measure(maps, c, offsets):
    """Best score over the allowed path errors, for paths parallel to the detection's."""
    from scipy.ndimage import map_coordinates

    offsets = np.atleast_2d(np.asarray(offsets, float))
    base, (h, w) = m.track(c, maps["mjd"]), maps["psi"].shape[1:]
    S, P = [], []
    for k, t in enumerate(maps["mjd"]):
        en = base[k] + offsets[:, None] + FAMILY[None, :, :2] + FAMILY[None, :, 2:] * (t - t5.REF) / 60 - maps["origin"]
        at = [h / 2 - .5 + en[..., 1] / PIX, w / 2 - .5 - en[..., 0] / PIX]
        psi, phi = (map_coordinates(maps[q][k], at, order=1, cval=0.0) for q in ("psi", "phi"))
        S.append(np.where(phi > 0, psi, 0))
        P.append(np.maximum(phi, 0))
    S, P = np.array(S), np.array(P)
    score = S.sum(0) / np.sqrt(np.maximum(P.sum(0), 1e-30))
    best = score.argmax(1)
    rows = []
    for j, b in enumerate(best):
        a, q = S[:, j, b], P[:, j, b]
        nightly = a / np.sqrt(np.maximum(q, 1e-30))
        drop = np.arange(len(a)) != nightly.argmax()
        rows.append(dict(score=float(score[j, b]), without_best=float(a[drop].sum() / np.sqrt(max(q[drop].sum(), 1e-30))),
                         plain=float(score[j, len(FAMILY) // 2]), nights=int((q > 0).sum()), flux=float(a.sum() / max(q.sum(), 1e-30)),
                         shift=FAMILY[b].tolist(), nightly=[[round(float(t), 3), round(float(x), 2) if y > 0 else None] for t, x, y in zip(maps["mjd"], nightly, q)]))
    return rows


def test():
    frozen = json.loads((HOME / "freeze.json").read_text())
    ok = lambda r: r["score"] >= 5 and r["without_best"] >= 4  # noqa: E731
    out = HOME / "result.json"
    done = json.loads(out.read_text()) if out.exists() else {}
    for n in [int(a) for a in sys.argv[2:]] or u.CLEAN:
        c, rows = found[n - 1], frozen["exposures"][str(n)]
        m.use(tiles[c["field"], c["tile"]])
        mag = 25.19 - 2.5 * np.log10(c["flux"])
        assert np.allclose(FAMILY[len(FAMILY) // 2], 0)
        sim = {}
        for extra in (0.0, 0.25):
            maps, at = build(n, c, rows, round(mag + extra, 2))
            q = measure(maps, c, at)
            sim[extra] = dict(median=round(float(np.median([r["score"] for r in q])), 2), pass_rule=round(np.mean([ok(r) for r in q]), 2),
                              above_3_5=round(np.mean([r["score"] >= 3.5 for r in q]), 2), flux=round(float(np.median([r["flux"] for r in q])), 2))
        maps, _ = build(n, c, rows)
        empty = [(e, k) for e in range(-150, 151, 10) for k in range(-150, 151, 10) if np.hypot(e, k) >= 15]
        q = measure(maps, c, empty)
        s = np.array([r["score"] for r in q])
        blank = dict(paths=len(q), median=round(float(np.median(s)), 2), above_3_5=round(float((s >= 3.5).mean()), 4), pass_rule=round(np.mean([ok(r) for r in q]), 4),
                     plain_spread=round(float(np.std([r["plain"] for r in q])), 2))
        print(f"#{n} {c['field']} {c['tile']} mag {mag:.1f}, {len(maps['mjd'])} new nights\n   simulated {sim}\n   empty {blank}", flush=True)
        r = measure(maps, c, [(0, 0)])[0]
        r["chance"] = round(float((s >= r["score"]).mean()), 4)
        verdict = "PASSES" if ok(r) else "rejected" if r["score"] < 3.5 and sim[0.0]["above_3_5"] >= 0.8 else "open"
        print(f"   DETECTION score {r['score']:.2f}, without best night {r['without_best']:.2f}, {r['nights']} nights, flux {r['flux']:.2f} (search {c['flux']:.2f}), "
              f"{r['chance']:.1%} of empty paths score as high -> {verdict}", flush=True)
        done[str(n)] = dict(r, verdict=verdict, simulated=sim, empty=blank, mag=mag, field=c["field"], tile=c["tile"])
        out.write_text(json.dumps(done, indent=1))


if __name__ == "__main__":
    globals()[sys.argv[1]]()
