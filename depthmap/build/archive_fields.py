"""Turn the downloaded field tables and observing logs into searched.csv, hsc_ssp.csv and outlines.json.

Usage, from the repository root: .venv/bin/python -B depthmap/build/archive_fields.py FOLDER
SOURCES.md lists where each file in FOLDER comes from.
"""
import collections, csv, json, re, sys
from datetime import date
from pathlib import Path

import numpy as np
from scipy.spatial import ConvexHull

HERE = Path(__file__).parent
sys.path.insert(0, str(HERE.parent))
from app import healpix  # noqa: E402

DECAM, HSC, MEGACAM = 1.86, 1.5, 1.   # field diameters, or the side of a square, in degrees


def sexagesimal(ra, dec):
    h, d = ([abs(float(x)) for x in re.split(r"[:\s]+", t.strip().replace("+", ""))] for t in (ra, dec))
    sign = -1 if dec.strip().startswith("-") else 1
    return 15 * (h[0] + h[1] / 60 + h[2] / 3600), sign * (d[0] + d[1] / 60 + d[2] / 3600)


def apart(a, b):
    return np.hypot(((a[0] - b[0] + 180) % 360 - 180) * np.cos(np.radians(a[1])), a[1] - b[1])


def groups(places, radius):
    """Places closer than radius to the first one of a group belong to it."""
    found = []
    for i, p in enumerate(places):
        for g in found:
            if apart(places[g[0]], p) < radius:
                g.append(i)
                break
        else:
            found.append([i])
    return found


def sheppard2019(folder):
    size = {"Subaru": (1.382, None), "CTIO": (DECAM, None), "Magellan": (.45, .45), "LBT": (.4, .4)}
    for line in (folder / "sheppard2019.txt").read_text().split("-" * 80)[-1].splitlines():
        if line[:2] == "20":
            telescope = next(k for k in size if k.lower() in line[14:22].lower())
            yield "sheppard2019", *sexagesimal(line[60:68], line[69:78]), *size[telescope], float(line[38:42])


def sheppard2016(folder):
    """DECam fields with three survey exposures in neighbouring nights, with the paper's limit for the night."""
    nights = json.loads((folder / "decam_nights.json").read_text())
    shots = {}
    for key, rows in nights.items():
        day, limit, _ = key.split("|")
        for r in rows:
            if day > "2012-12" and r["ra_center"] is not None and r["ifilter"].split()[0] in ("r", "VR") and r["exposure"] >= 250 and not r["proposal"].endswith("9999"):
                shots[r["EXPNUM"]] = r["ra_center"], r["dec_center"], date.fromisoformat(day).toordinal(), float(limit)
    shots = sorted(shots.values(), key=lambda s: s[2])
    for g in groups([s[:2] for s in shots], .3):
        days = [shots[i][2] for i in g]
        if any(sum(0 <= d - start <= 2 for d in days) >= 3 for start in days):
            yield "sheppard2016", *shots[g[0]][:2], DECAM, None, max(shots[i][3] for i in g)


def patrol(folder):
    for line in (folder / "patrol.txt").read_text().split("-" * 80)[-1].splitlines():
        if line.strip():
            yield "patrol", *sexagesimal(line[6:14], line[15:24]), 3., 2., None


def larsen2001(folder):
    """The listed right ascension is where a scan starts: the survey's own objects lie 1.3 to 7.0 degrees east of it."""
    for line in (folder / "larsen2001.txt").read_text().split("-" * 80)[-1].splitlines():
        if line[:4].isdigit():
            ra, dec = sexagesimal(line[20:28], line[29:38])
            yield "larsen2001", ra + 3.55, dec, 7.1 * np.cos(np.radians(dec)), .53, None


def subaru_log(folder, *years):
    """(date, filter, seconds, name, ra, dec) of every science exposure in the SMOKA logs."""
    for year in years:
        for line in (folder / f"HSC_{year}.txt").read_text(errors="replace").splitlines()[2:]:
            part = line.split()
            try:
                place = sexagesimal(part[4], part[5])
                m = re.search(r"\d\d:\d\d:\d\d\.\d{3}\s+([\d.]+)\s+[\d.-]+\s+(\S+)\s+\S+\s+(.*?)\s{2,}", line)
                if m[2] == "OBJECT":
                    yield part[1], part[3], float(m[1]), m[3], *place
            except (IndexError, ValueError, TypeError):
                continue


def subaru(folder):
    def fields(key, shots, radius=.2):
        places = [s[4:] for s in shots]
        for g in groups(places, radius):
            yield key, *places[g[0]], HSC, None, None
    log = list(subaru_log(folder, 2016, 2017, 2019, 2020, 2023))
    yield from fields("lids", [s for s in log if s[0] in ("2016-06-09", "2016-06-10") and re.fullmatch(r"F\d+", s[3])])
    nine = [s for s in log if s[3] == "Planet9" or (s[0] in ("2017-09-22", "2017-09-23", "2017-09-24", "2017-09-25", "2017-09-26", "2017-12-16") and s[3].isdigit())]
    yield from fields("hscp9", [s for s in nine if s[1] == "HSC-g" and s[2] == 90])
    yield from fields("fossil", [s for s in log if re.fullmatch(r"JTL50\d|FOSL0\d|FSAU0\d|FSOC0\d", s[3]) or (s[3].startswith("F2F1") and s[0] < "2023-04")], .7)


def classy(folder):
    shots = list({r["observationID"]: r for r in csv.DictReader((folder / "classy.csv").open())}.values())
    nights = collections.defaultdict(list)
    for r in shots:
        nights[r["target_name"], int(float(r["t"]))].append((float(r["ra"]), float(r["d"])))
    places = [tuple(np.mean(p, 0)) for p in nights.values() if len(p) >= 20 and np.ptp(p, 0).max() < .5]
    for g in groups(places, .3):
        yield "classy", *places[g[0]], MEGACAM, MEGACAM, None


def ngvs(folder):
    """The 76 filled squares in Fig. 1 of Chen et al. 2013. Its axes run from RA 200 to 175 and Dec 3 to 20."""
    data = json.loads((folder / "ngvs.json").read_text())
    centres = [(ra, dec) for _, ra, dec, _ in data["f"]]
    squares = [(175 + (518.4 - x) / 17.856, 3 + (y - 43.2) / 20.33) for x, y, grey in data["sq"] if grey < 1]
    assert np.median([min(apart(c, s) for c in centres) for s in squares]) < .05     # the archive's own field centres
    for ra, dec in squares:
        yield "ngvs", ra, dec, MEGACAM, MEGACAM, None


def printed_tables(folder):
    for name, ra, dec in re.findall(r"(w\w\w\d)\s*&\s*([\d:.]+)\s*&\s*([-+\d:.]+)", (folder / "essence.tex").read_text()):
        yield "essence", *sexagesimal(ra, dec), .6, .6, None
    for name, ra, dec in re.findall(r"(NH\d+)\s*&\s*([\d:.]+)\s*&\s*([-+\d:.]+)", (folder / "newhorizons.tex").read_text()):
        yield "nh2004", *sexagesimal(ra, dec), .57, .45, None
    places = [(float(a), float(d)) for a, d in re.findall(r"& (?:A0|A1|B0)\w\s*&\s*([\d.]+)\s*&\s*([-\d.]+)", (folder / "deep.tex").read_text())]
    for g in groups(places, .1):
        yield "deep-other", *places[g[0]], DECAM, None, None


def catalogue_searches(folder):
    for r in csv.DictReader((folder / "highlat.csv").open()):
        yield "sd-highlat", float(r["ra_deg"]), float(r["dec_deg"]), 2 * float(r["radius_deg"]), None, None
    for r in csv.DictReader((folder / "nscp9.csv").open()):
        side = float(r["area"]) ** .5
        yield "sd-nscp9", float(r["ra_c"]), float(r["dec_c"]), side, side, None


REGIONS = [(34.5, -5.4, 38.5, "2014-11"), (180.2, .1, 29.7, "2015-03"), (217.3, .2, 24.6, "2015-03"), (218.5, -1.2, 29.3, "2015-05"),
           (245.5, 43.1, 11.1, "2015-05"), (27.7, -1.1, 79.2, "2015-10"), (340.4, .5, 8.6, "2015-10")]


def hsc_ssp(folder):
    """Places with the six exposures that Chen et al. 2018 assume for their efficiency, near each of their regions."""
    log = [s for s in subaru_log(folder, 2014, 2015) if s[3].upper().startswith("SSP") and s[2] >= 100 and s[1] in ("HSC-g", "HSC-r", "HSC-i")]
    fine = 256
    for i, (ra, dec, area, month) in enumerate(REGIONS):
        n = np.zeros(12 * fine**2, int)
        for s in log:
            if s[0].startswith(month) and abs((s[4] - ra + 180) % 360 - 180) < 16 and abs(s[5] - dec) < 6:
                p = healpix.near(fine, *s[4:], HSC / 2)
                n[p[apart(healpix.pix2ang(fine, p), s[4:]) <= HSC / 2]] += 1
        pixel = np.flatnonzero(n >= 6)
        imaged = len(pixel) * 41252.96 / len(n)
        print("hsc-ssp", ra, dec, "six or more exposures", round(imaged, 1), "deg2; the paper counts every place imaged often enough to link,", area)
        yield from ((i, int(p)) for p in pixel)


def modules(pieces):
    """Outlines of the two NIRCam modules. The archive gives one whole module and the other in pieces."""
    flat = [p * [np.cos(np.radians(11.55)), 1] for p in pieces]
    whole = max(range(len(pieces)), key=lambda i: ConvexHull(flat[i]).volume)
    rest = [i for i in range(len(pieces)) if np.hypot(*(flat[i].mean(0) - flat[whole].mean(0))) > .025]
    points = [pieces[whole], np.vstack([pieces[i] for i in rest])]
    return [p[ConvexHull(p).vertices].round(5).tolist() for p in points]


def outlines(folder):
    tess = [np.array(r["s_region"].split()[1:], float).reshape(-1, 2)[:4].tolist() for s in (18, 19) for r in json.loads((folder / f"tess{s}.json").read_text())]
    jwst = {}
    for r in json.loads((folder / "jwst.json").read_text()):
        tile = {"o001": "T1", "o002": "T3"}.get(r["obs_id"].split("-")[1].split("_")[0])
        if tile:
            jwst[tile] = modules([np.array(p.split(), float).reshape(-1, 2) for p in r["s_region"].split("POLYGON") if p.strip()])
    return dict(tess=np.round(tess, 4).tolist(), jwst=jwst)


def main():
    folder = Path(sys.argv[1])
    rows = [r for source in (sheppard2016, sheppard2019, patrol, larsen2001, ngvs, subaru, classy, printed_tables, catalogue_searches) for r in source(folder)]
    print(collections.Counter(r[0] for r in rows))
    with (HERE / "searched.csv").open("w", newline="") as f:
        out = csv.writer(f, lineterminator="\n")
        out.writerow(["survey", "ra", "dec", "width_deg", "height_deg", "limit"])
        out.writerows([r[0], round(r[1] % 360, 4), round(r[2], 4), round(r[3], 4), "" if r[4] is None else round(r[4], 4), "" if r[5] is None else r[5]] for r in rows)
    with (HERE / "hsc_ssp.csv").open("w", newline="") as f:
        out = csv.writer(f, lineterminator="\n")
        out.writerow(["region", "pixel_nside256"])
        out.writerows(hsc_ssp(folder))
    (HERE / "outlines.json").write_text(json.dumps(outlines(folder), separators=(",", ":")) + "\n")


if __name__ == "__main__":
    main()
