"""For the clean detections of the night search, list public exposures the search did not use that cover their path.

Uses the field-wide lists in data/decam_multi_season/multiseason/archive. Candidate positions stay on this Mac.
"""
import collections, json, sys
from pathlib import Path
import numpy as np
from astropy.io import fits
from astropy.time import Time
sys.path.insert(0, str(next(p for p in Path(__file__).resolve().parents if p.name == "scripts")))
import codepaths  # noqa: E402

codepaths.add()
import multiseason_search as m  # noqa: E402
from decam_multi_season import tile5 as t5# noqa: E402

HOME, DATA = m.HOME, m.DATA
CLEAN = (6, 8, 9, 10, 11, 12, 14, 15, 17)
COLOR = dict(u=2.0, g=0.5, r=0.0, i=-0.15, z=-0.2, Y=-0.22, V=0.1)  # band minus r, about solar
E2 = (9.5, -43.998)
key = lambda f: "_".join(Path(f).name.split("_")[:3])  # noqa: E731


def table(field):
    best = {}
    for r in json.loads((HOME / "archive" / f"{field}_images.json").read_text()):
        if r["ra_center"] is None or not r["dateobs_center"]:
            continue
        if field == "e1" and np.hypot((r["ra_center"] - E2[0]) * 0.72, r["dec_center"] - E2[1]) < 0.4:
            continue  # sealed field
        k = key(r["archive_filename"])
        if k not in best or r["archive_filename"] > best[k]["archive_filename"]:
            best[k] = r
    rows = list(best.values())
    t = Time([r["dateobs_center"].rstrip("Z") for r in rows]).mjd
    return [dict(r, key=k, mjd=float(x)) for (k, r), x in zip(best.items(), t)]


def layout():
    """Offset (arcsec) of each CCD from the pointing centre, which every CCD header carries as CRVAL."""
    off = collections.defaultdict(list)
    for d in sorted({p.parent for pat in ("*/raw", "*/*/raw", "*/*/*/raw", "*_raw") for p in DATA.glob(pat + "/c4d_*_img.fits")}):
        if "e2" in str(d).lower():
            continue
        for p in sorted(d.glob("c4d_*_img.fits")):
            k = p.name.split("_")[3]
            if len(off[k]) < 5 and p.exists():
                h = fits.getheader(p, 1)
                if all(key in h for key in ("CENRA1", "CENDEC1", "CRVAL1", "CRVAL2")):
                    off[k].append(((h["CENRA1"] - h["CRVAL1"]) * np.cos(np.radians(h["CRVAL2"])) * 3600, (h["CENDEC1"] - h["CRVAL2"]) * 3600))
    return {k: np.median(v, axis=0) for k, v in off.items() if v}


def fill_depth(rows):
    """Most exposures list no depth. Give them the median of their band, scaled by exposure time."""
    norm = collections.defaultdict(list)
    for r in rows:
        if r["depth"]:
            norm[r["ifilter"][0]].append(r["depth"] - 1.25 * np.log10(r["exposure"]))
    for r in rows:
        if not r["depth"] and r["ifilter"][0] in norm:
            r["depth"] = float(np.median(norm[r["ifilter"][0]]) + 1.25 * np.log10(r["exposure"]))
            r["guessed"] = True
    return {k: (len(v), round(float(np.median(v)), 2)) for k, v in norm.items()}


if __name__ == "__main__":
    found = json.loads((HOME / "report.json").read_text())
    tiles = {(r["field"], r["tile"]): r for r in json.loads((HOME / "tiles.json").read_text())}
    tab = {f: table(f) for f in ("e1", "x2")}
    today = Time.now().isot[:10]
    tab = {f: [r for r in q if r["ifilter"] and r["release_date"][:10] <= today] for f, q in tab.items()}
    ccd = layout()
    print(len(ccd), "CCDs mapped", {f: (len(q), "public exposures", fill_depth(q)) for f, q in tab.items()})
    out = []
    for n in CLEAN:
        c = found[n - 1]
        m.use(tiles[c["field"], c["tile"]])
        used = {p[0] for layer in t5.LAYERS for p in json.loads((t5.raw_dir(layer) / "plan.json").read_text())}
        rows = [r for r in tab[c["field"]] if r["ifilter"] and r["depth"]]
        pos = m.track(c, np.array([r["mjd"] for r in rows]))
        ra = t5.RA + pos[:, 0] / 3600 / np.cos(np.radians(t5.DEC))
        dec = t5.DEC + pos[:, 1] / 3600
        mag = 25.19 - 2.5 * np.log10(c["flux"])
        hits = []
        for r, a, d in zip(rows, ra, dec):
            de, dn = (a - r["ra_center"]) * np.cos(np.radians(d)) * 3600, (d - r["dec_center"]) * 3600
            if any(abs(de - x) < 520 and abs(dn - y) < 250 for x, y in ccd.values()):
                b = r["ifilter"][0]
                hits.append(dict(key=r["key"], mjd=r["mjd"], band=b, prop=r["proposal"], exp=r["exposure"], size=r["filesize"], md5=r["md5sum"],
                                 season=int(r["dateobs_center"][:4]) - (int(r["dateobs_center"][5:7]) < 6), used=r["key"] in used,
                                 snr=5 * 10 ** (-0.4 * (mag + COLOR.get(b, 0) - r["depth"]))))
        k = c["score"] / np.sqrt(sum(h["snr"] ** 2 for h in hits if h["used"]))  # scale to the measured strength
        print(f"\n#{n} {c['field']} {c['tile']} {c['dist_au']:.0f} AU  used {sum(h['used'] for h in hits)} of {len(used)} exposures, scale {k:.2f}")
        sea = {}
        for s in sorted({h["season"] for h in hits}):
            q = [h for h in hits if h["season"] == s and not h["used"] and h["band"] in "grizYV"]
            if q:
                e = k * np.sqrt(sum(h["snr"] ** 2 for h in q))
                sea[s] = dict(exposures=len(q), nights=len({int(h["mjd"] - .625) for h in q}), expected=round(float(e), 1))
                riz = [h for h in q if h["band"] in "riz"]
                print(f"   {s}: {len(q):4d} unused ({dict(collections.Counter(h['band'] for h in q))}), {sea[s]['nights']} nights, "
                      f"expected signal {e:.1f} (riz only {k * np.sqrt(sum(h['snr'] ** 2 for h in riz)):.1f}), {sum(h['prop'] == '2012B-0001' for h in q)} from DES")
        out.append(dict(number=n, scale=float(k), seasons=sea, hits=hits))
    (HOME / "archive" / "unused.json").write_text(json.dumps(out))
