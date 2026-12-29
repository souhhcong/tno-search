"""Build data/surveys.json.gz (footprints and curves) and data/surveys.npz (the same on the map grid).

    .venv/bin/python -B depthmap/build/build_surveys.py SOURCES

SOURCES holds the downloads listed in SOURCES.md. Only this step needs them; the server reads the two built files.
"""
import gzip, json, sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))
from app import curves as C, healpix, raster, shapes
from build import fields, skydex

SOURCES = Path(sys.argv[1]) if len(sys.argv) > 1 else HERE / "sources"
CHAR = SOURCES / "SurveyCharacterizations" / "characterization"


# ---- OSSOS survey files (format: SurveySimulator docs/README.formats)
def sexagesimal(s, scale):
    if ":" not in s:
        return float(s)
    sign = -1 if s.strip().startswith("-") else 1
    return sign * sum(float(p) / 60**i for i, p in enumerate(s.strip().lstrip("+-").split(":"))) * scale


def read_eff(path, speed_at=C.rate):
    """Efficiency table on our grid, magnitudes converted to r."""
    band, cut, parts, now = "r", (0, 1e9), [], None
    for line in path.read_text().splitlines():
        line = line.split("#")[0].strip()
        if "=" not in line:
            continue
        key, value = (x.strip() for x in line.split("=", 1))
        if key == "filter":
            band = {"t": "F606W", "H": "F150W2"}.get(value, value)
        elif key == "rate_cut":
            cut = tuple(map(float, value.split()[:2]))
        elif key == "rates":
            now = dict(rates=tuple(map(float, value.split()[:2])), params=[])
            parts.append(now)
        elif key == "function":
            now["function"] = value
        elif key.endswith("_param"):
            now["params"].append(list(map(float, value.split())))
    m = C.MAGS - C.TO_R[band]
    out = []
    for au in C.AU:
        speed = speed_at(au)
        part = next((p for p in parts if p["rates"][0] <= speed < p["rates"][1]), None)
        # some files start their first rate bin at the rate cut; use it for anything the cut still lets through
        part = part or (parts[0] if speed < parts[0]["rates"][0] else parts[-1])
        if not cut[0] <= speed <= cut[1]:
            out.append(np.zeros(len(m)))
        elif part["function"] == "lookup":
            x, y = np.array(part["params"]).T
            out.append(np.interp(m, x, y, right=0.))
        elif part["function"] == "single":
            top, m50, width, *slope = part["params"][0]
            out.append(C.single(m, top, m50 + (slope[0] * speed if slope else 0), width))
        else:
            out.append(dict(double=C.double, square=C.square)[part["function"]](m, *part["params"][0]))
    return np.clip(out, 0, 1)


def polygon(ra, dec, offsets):
    """Offsets in degrees; the simulator divides the RA offset by cos(dec) of the vertex."""
    x, y = np.asarray(offsets, float).T
    d = dec + y
    return dict(type="polygon", points=np.round(np.column_stack(((ra + x / np.cos(np.radians(d))) % 360, d)), 5).tolist())


def box(ra, dec, width, height):
    w, h = width / 2, height / 2
    return polygon(ra, dec, [(-w, -h), (w, -h), (w, h), (-w, h)])


def read_pointings(path):
    """(shape, julian date, fill, efficiency file) for every pointing."""
    lines = [l.split("#")[0].split() for l in path.read_text().splitlines()]
    lines = [l for l in lines if l]
    i = 0
    while i < len(lines):
        f = lines[i]
        i += 1
        if f[0] == "poly":
            n = int(f[1])
            corners = [tuple(map(float, l[:2])) for l in lines[i:i + n]]
            i += n
            f = f[2:]
            shape = lambda ra, dec: polygon(ra, dec, corners)
        else:
            f = f[1:] if f[0] == "rect" else f
            width, height = float(f[0]), float(f[1])
            f = f[2:]
            shape = lambda ra, dec: box(ra, dec, width, height)
        yield shape(sexagesimal(f[0], 15), sexagesimal(f[1], 1)), float(f[2]), float(f[3]), f[-1]


def ossos_format(folders, speed_at=C.rate, **info):
    regions, tables, number = [], [], {}
    for folder in folders:
        for path in sorted((CHAR / folder).glob("epoch*/pointings.list")) or [CHAR / folder / "pointings.list"]:
            for shape, jd, fill, eff in read_pointings(path):
                table = read_eff(path.with_name(eff), speed_at)
                key = table.tobytes()
                if key not in number:
                    number[key] = len(tables)
                    tables.append(table)
                regions.append(dict(shape=shape, curve=number[key], fill=round(fill, 4), year=round(2000 + (jd - 2451544.5) / 365.25, 2)))
    years = [r["year"] for r in regions]
    return dict(info, regions=regions, curves=tables, years=[int(min(years)), int(max(years))])


def simple(curve, regions, years, **info):
    return dict(info, curves=[curve], regions=[dict(shape=s, curve=0, fill=f) for s, f in regions], years=years)


# ---- the Planet Nine searches: fit each survey's limit from its own list of recovered synthetic planets
def planet_nine():
    rows = [l for l in open(SOURCES / "reference_population.csv") if not l.startswith("#")]
    d = np.genfromtxt(rows[1:], delimiter=",", usecols=(8, 9, 13, 14, 16))
    ra, dec, r = d[:, 0], d[:, 1], d[:, 2] + C.TO_R["V"]
    nside = 16
    pixel = healpix.ang2pix(nside, ra, dec)
    n = np.bincount(pixel, minlength=12 * nside**2)
    where = np.flatnonzero(n >= 5)
    centre, u = shapes.unit(*healpix.pix2ang(nside, where)), shapes.unit(ra, dec)
    m50, top = np.arange(18, 22.6, .1), np.arange(0, 1.001, .05)
    out = {}
    for name, found, width in (("ztf", d[:, 3], .12), ("ps1", d[:, 4], .15)):
        limits = []
        for c in centre:
            sep = u @ c
            use = sep >= np.cos(np.radians(3.))
            if use.sum() < 60:
                use = np.argpartition(-sep, 60)[:60]
            x, y = r[use], found[use] > 0
            p = np.clip(top[:, None, None] * C.fermi(0, (x - m50[None, :, None]) / width), .01, .99)
            like = np.where(y, np.log(p), np.log1p(-p)).sum(-1)
            a, b = np.unravel_index(like.argmax(), like.shape)
            limits.append((top[a], m50[b]))
        out[name] = [(int(p), round(float(a), 2), round(float(m), 1), width) for p, (a, m) in zip(where, limits) if a >= .3]
    return out


def per_pixel(limits, years, au, **info):
    kinds = sorted({l[1:] for l in limits})
    return dict(info, years=years, curves=[C.table(a * C.fermi(0, (C.MAGS - m) / w), *au) for a, m, w in kinds],
                regions=[dict(shape=dict(type="healpix", nside=16, pixels=[p]), curve=kinds.index(tuple(k)), fill=1.) for p, *k in limits])


# ---- footprints published only as a figure, both in Hammer projection with RA 0h at the left edge
def figure(name, x0, x1, y_top, y_bottom, inside):
    """HEALPix pixels (nside 64) whose place on the figure has the footprint's colour."""
    from PIL import Image
    a = np.array(Image.open(SOURCES / name).convert("RGB")).astype(int)
    ra, dec = healpix.pix2ang(64, np.arange(12 * 64**2))
    lam, d = np.radians(ra - 180), np.radians(dec)
    s = np.sqrt(1 + np.cos(d) * np.cos(lam / 2))
    x = np.clip((x0 + x1) / 2 + (x1 - x0) / 2 * np.cos(d) * np.sin(lam / 2) / s * np.sqrt(1), 0, a.shape[1] - 1)
    y = np.clip((y_top + y_bottom) / 2 - (y_bottom - y_top) / 2 * np.sin(d) / s, 0, a.shape[0] - 1)
    size = 3
    votes = np.mean([inside(a[np.clip(y.astype(int) + j, 0, a.shape[0] - 1), np.clip(x.astype(int) + i, 0, a.shape[1] - 1)])
                     for i in range(-size, size + 1) for j in range(-size, size + 1)], 0)
    return np.flatnonzero(votes > .5).tolist()


def surveys():
    p9 = planet_nine()
    megacam = [(.4922, .2487), (.5974, .2487), (.6013, -.2287), (.4959, -.2300), (.4924, -.4877), (-.4961, -.4934),
               (-.5027, -.2359), (-.6080, -.2357), (-.6102, .2415), (-.5050, .2427), (-.5005, .5004), (.4843, .5063)]
    yield ossos_format(["OSSOS_v11"], id="ossos", name="OSSOS", ref="Bannister et al. 2018, ApJS 236, 18",
                       url="https://arxiv.org/abs/1805.11740", footprint="exact")
    yield ossos_format(["CFEPS_g", "CFEPS_r", "CFEPS_presurvey"], id="cfeps", name="CFEPS", ref="Petit et al. 2011, AJ 142, 131",
                       url="https://arxiv.org/abs/1108.4836", footprint="exact")
    yield ossos_format(["HiLat"], id="hilat", name="CFEPS high latitude", ref="Petit et al. 2017, AJ 153, 236",
                       url="https://arxiv.org/abs/1608.02873", footprint="exact")
    yield ossos_format(["MA"], id="ma", name="Alexandersen et al.", ref="Alexandersen et al. 2016, AJ 152, 111",
                       url="https://arxiv.org/abs/1411.7953", footprint="exact")
    yield ossos_format(["DarkEnergySurvey"], id="des", name="DES Y6", ref="Bernardinelli et al. 2022, ApJS 258, 41",
                       url="https://arxiv.org/abs/2109.03758", footprint="exact",
                       note="Curve for low-inclination orbits (half found at r 23.67); 23.77 for all orbits.")
    yield ossos_format(["DEEP"], id="deep", name="DEEP B1", need=4, linked=.94, ref="Smotherman et al. 2024, AJ 167, 136",
                       url="https://arxiv.org/abs/2310.03678", footprint="exact",
                       note="An object counts when found on 4 nights and linked. One curve is used for every night.")
    yield ossos_format(["jwst_sample_a"], id="jwst", name="JWST GO 1568", need=3, speed_at=C.rate_quadrature, ref="Eduardo et al. 2026, AJ 172, 187",
                       url="https://arxiv.org/abs/2609.09044", footprint="exact", note="0.05 deg2, smaller than one map pixel.")
    yield ossos_format(["N26"], id="hst", name="HST deep field", speed_at=C.rate_quadrature, ref="Napier et al. 2026, PSJ 7, 117; images of Bernstein et al. 2004",
                       url="https://arxiv.org/abs/2604.16731", footprint="exact", note="0.02 deg2, smaller than one map pixel.")
    yield ossos_format(["PDSSS07", "PDSSS08"], id="pdsss", name="Palomar distant survey", ref="Schwamb et al. 2010, ApJ 720, 1691",
                       url="https://arxiv.org/abs/1007.2954", footprint="exact",
                       note="Efficiency refitted to objects known today (0.30 a pointing); the paper gives 0.66.")
    yield ossos_format(["DeepEclipticSurvey"], id="dees", name="Deep Ecliptic Survey", ref="Elliot et al. 2005, AJ 129, 1117",
                       url="https://doi.org/10.1086/427395", footprint="exact")
    for folder, key, name, ref, url in (
            ("TJL01", "tjl01", "CFHT 12K survey", "Trujillo, Jewitt & Luu 2001, AJ 122, 457", "https://doi.org/10.1086/321117"),
            ("MKCT", "mkct", "Mauna Kea-Cerro Tololo", "Jewitt, Luu & Chen 1996, AJ 112, 1225", "https://doi.org/10.1086/118093"),
            ("ABM02", "abm02", "Allen et al. deep fields", "Allen, Bernstein & Malhotra 2002, AJ 124, 2949", "https://doi.org/10.1086/343773"),
            ("PET06", "pet06", "Petit et al. CFHT 1999", "Petit et al. 2006, MNRAS 365, 429", "https://doi.org/10.1111/j.1365-2966.2005.09661.x"),
            ("GLA01", "gla01", "Gladman et al. pencil beam", "Gladman et al. 2001, AJ 122, 1051", "https://doi.org/10.1086/322080"),
            ("FH08", "fh08", "Subaru archive fields", "Fuentes & Holman 2008, AJ 136, 83", "https://arxiv.org/abs/0804.3392")):
        yield ossos_format([folder], id=key, name=name, ref=ref, url=url, footprint="exact")

    # LiDO tables 3 and 4. The paper gives the magnitude where 40% of the peak is found; the rest of the curve is typical
    limits = dict(A=25.245, B=25.465, C=25.065, D=25.415, E=25.275, T=25.485, U=25.495, V=25.645)
    fields, blocks = [], sorted(limits)
    for line in open(SOURCES / "lido.txt"):
        f = line.split()
        if len(f) == 4 and f[0].count(":") == 2 and f[2].startswith("2459") and f[3][0] in limits:
            fields.append((polygon(sexagesimal(f[0], 15), sexagesimal(f[1], 1), megacam), blocks.index(f[3][0])))
    assert len(fields) == 42, len(fields)
    def lido(limit):
        m, peak, c, w = C.MAGS - C.TO_R["w"], .88, .008, .15
        half = limit - w * np.log((peak - c * (limit - 21)**2) / (.4 * peak) - 1)
        return C.table(C.square(m, peak, c, half, w), 0, 150)
    yield dict(id="lido", name="LiDO", ref="Alexandersen et al. 2026, PSJ (LiDO)", url="https://arxiv.org/abs/2610.19865", years=[2020, 2021],
               footprint="exact", note="Curve shape assumed; the 40% limits are the paper's.", curves=[lido(limits[b]) for b in blocks],
               regions=[dict(shape=s, curve=b, fill=.9315) for s, b in fields])

    # New Horizons search, table 1: nights with a measured efficiency. HSC's field is a circle 1.5 deg across
    nights = []
    for line in open(SOURCES / "newhorizons.txt"):
        f = line.split()
        if len(f) == 11 and f[0].startswith(("58", "59", "60")) and f[10] in "cfr" and f[6] != "-":
            nights.append([float(x) for x in (f[2], f[3], f[6], f[7], f[8], f[9])])
    assert len(nights) == 16, len(nights)
    def hsc(top, c, m50, w):
        return C.table(np.clip(top - c * np.maximum(C.MAGS - 20, 0)**2, 0, 1) * C.fermi(0, (C.MAGS - m50) / w), 0, 150)
    yield dict(id="nh", name="New Horizons Subaru", ref="Fraser et al. 2024, PSJ 5, 227", url="https://arxiv.org/abs/2407.21142", years=[2020, 2023],
               footprint="exact", note="Single-night efficiencies. Nights without a measured efficiency are left out.",
               curves=[hsc(*n[2:]) for n in nights],
               regions=[dict(shape=dict(type="circle", ra=n[0], dec=n[1], radius=.75), curve=i, fill=.9) for i, n in enumerate(nights)])

    yield per_pixel(p9["ztf"], [2018, 2020], (200, 2000), id="ztf", name="ZTF Planet Nine", ref="Brown & Batygin 2022, AJ 163, 102",
                    url="https://arxiv.org/abs/2110.13117", footprint="fitted",
                    note="Only for bodies beyond about 200 au. Limits fitted per 13 deg2 to the authors' list of recovered synthetic planets, so only their search region counts.")
    yield per_pixel(p9["ps1"], [2009, 2015], (200, 2000), id="ps1", name="Pan-STARRS1 Planet Nine", ref="Brown, Holman & Batygin 2024, AJ 167, 146",
                    url="https://arxiv.org/abs/2401.17977", footprint="fitted",
                    note="Only for bodies beyond about 200 au. Limits fitted per 13 deg2 to the authors' list of recovered synthetic planets, so only their search region counts.")

    v = C.MAGS - C.TO_R["V"]
    yield simple(C.table(C.logistic(v, .98, 19.6, 19.3), 25, 10000), [(dict(type="zone", dec=[-25, 70], gal_lat_min=10), 1.)], [2005, 2012],
                 id="css", name="Catalina bright objects", ref="Brown et al. 2015, AJ 149, 69", url="https://arxiv.org/abs/1501.00941",
                 footprint="approximate", note="Outline from the text; gaps in the coverage are not drawn. Nearly all found to V 19.1.")
    yield simple(C.table(C.logistic(v, .98, 18.9, 18.6), 25, 10000), [(dict(type="zone", dec=[-80, 0], gal_lat_min=15), 1.)], [2005, 2012],
                 id="sss", name="Siding Spring bright objects", ref="Brown et al. 2015, AJ 149, 69", url="https://arxiv.org/abs/1501.00941",
                 footprint="approximate", note="Outline from the text; gaps in the coverage are not drawn. Nearly all found to V 18.6.")

    m = C.MAGS - C.TO_R["R"]
    ogle = figure("sheppard11_fig1.png", *FIG_SHEPPARD, lambda c: c.sum(-1) < 90)
    ra, dec = healpix.pix2ang(64, ogle)
    plane = np.abs(shapes.latitude(ra, dec, shapes.GALACTIC_POLE)) < 15
    yield dict(id="ogle", name="OGLE-Carnegie survey", ref="Sheppard et al. 2011, AJ 142, 98", url="https://arxiv.org/abs/1107.5309", years=[2010, 2011],
               footprint="digitised", note="Outline read from Figure 1. Half found at R 21.6 in good seeing and 21.2 in moderate; 21.4 is used.",
               curves=[C.table(k * C.single(m, .89, 21.4, .25), 0, 300) for k in (1, .85)],
               regions=[dict(shape=dict(type="healpix", nside=64, pixels=np.array(ogle)[k].tolist()), curve=i, fill=1.) for i, k in enumerate((~plane, plane))])
    cyan = figure("rabinowitz12_fig6.png", *FIG_RABINOWITZ, lambda c: (c[:, 1] > c[:, 0] + 50) & (c[:, 1] > 150))
    blue = figure("rabinowitz12_fig6.png", *FIG_RABINOWITZ, lambda c: (c[:, 2] > c[:, 0] + 40) & (c[:, 2] > c[:, 1] + 20))
    blue = sorted(set(blue) - set(cyan))
    yield dict(id="lsq", name="La Silla-QUEST", ref="Rabinowitz et al. 2012, AJ 144, 140", url="https://arxiv.org/abs/1205.5214", years=[2010, 2012],
               footprint="digitised", note="Outline read from Figure 6. Partly dithered fields use 0.6 at the bright end.",
               curves=[C.table(C.single(m, k, 21.44, .39), 0, 200) for k in (.84, .6)],
               regions=[dict(shape=dict(type="healpix", nside=64, pixels=p), curve=i, fill=1.) for i, p in enumerate((cyan, blue))])


# pixel positions of RA 0h, RA 24h, Dec +90 and Dec -90 in the two figures
FIG_RABINOWITZ = (18, 1682, 13, 1190)
FIG_SHEPPARD = (25, 1374, 210, 1118)

MISSING = [
    dict(name="Sheppard & Trujillo", ref="AJ 152, 221 (2016) and AJ 157, 139 (2019)", area=2130, depth="r 24-25.5", why="Field list not public with an efficiency."),
    dict(name="Pan-STARRS1 outer solar system", ref="Weryk et al. 2016, arXiv:1607.04895", area=None, depth=None, why="Most of the sky north of Dec -30, searched for TNOs in 2010-2015 images, with no published efficiency."),
    dict(name="NGVS", ref="Chen et al. 2013, ApJL 775, L8", area=76, depth="g 25.5", why="Outline of the searched part not published. Near RA 187, Dec +12."),
    dict(name="FOSSIL", ref="Chang et al. 2021, PSJ 2, 191", area=None, depth=None, why="Deep Subaru fields near the ecliptic, with no published efficiency per field."),
    dict(name="CLASSY", ref="CFHT Large Program", area=10, depth="r 26.5-26.8", why="Not released yet."),
    dict(name="COIAS / HSC-SSP", ref="Subaru citizen science", area=None, depth=None, why="Volunteers and an app search the HSC-SSP survey images. No published efficiency."),
    dict(name="Rubin / LSST", ref="Rubin Observatory", area=None, depth=None, why="Under way over the southern sky, with no published TNO efficiency yet."),
]


def main():
    data = HERE.parent / "data"
    refresh = sys.argv[1:] == ["--refresh-fields"]
    arrays = {}
    if refresh:
        with gzip.open(data / "surveys.json.gz") as source:
            base = json.load(source)["surveys"]
    else:
        base = [*surveys(), *skydex.surveys(SOURCES / "skydex")]
    deep = next(s for s in base if s["id"] == "deep")
    additions = [fields.spacewatch(box), *fields.discovery(box), fields.deep_nights(deep), fields.cneos(), *fields.community(box), *fields.reviewed(box), *skydex.added()]
    base = [s for s in base if not s.get("depth_only") and s["id"] not in {a["id"] for a in additions}]
    out = []
    if refresh:
        out = base.copy()
        with np.load(data / "surveys.npz") as grid:
            arrays = {name: grid[name] for s in base for name in (f"{s['id']}_{key}" for key in ("pixel", "cover", "row", "eff"))}
    for s in (additions if refresh else base + additions):
        s["curves"] = [np.round(np.asarray(c), 3) for c in s["curves"]]
        s.setdefault("trust", "approximate" if s["footprint"] == "approximate" else "published")
        p, cover, row, eff = raster.raster(s)
        area = cover.sum() * 41252.96 / raster.NPIX
        typical = eff[np.bincount(row).argmax()]
        for level in (.95, .5):
            d, peak = C.depth(typical, level)
            print(f"{s['id']:8s} {len(s['regions']):5d} regions {area:8.1f} deg2  r{100 * level:.0f} " + " ".join(f"{x:5.2f}" for x in d) + f"  peak {peak.max():.2f}")
        s.setdefault("area", round(float(area), 2))
        arrays |= {f"{s['id']}_pixel": p, f"{s['id']}_cover": np.round(cover * 16).astype(np.uint8), f"{s['id']}_row": row, f"{s['id']}_eff": np.round(eff * 250).astype(np.uint8)}
        s["curves"] = [c.tolist() for c in s["curves"]]
        out.append(s)
    coverage = list(fields.coverage(box))
    with np.load(data / "coverage.npz") as masks:
        for s in coverage:
            if "regions" in s:
                # HST pointings are smaller than the grid. Preserve their outlines for point queries.
                centres = np.array([shapes.around(shape)[:2] for shape in s["regions"]])
                pixels = np.unique(healpix.ang2pix(raster.NSIDE, *centres.T))
                s["area"] = round(.045**2 * len(centres), 3)
            else:
                mask = masks[s["id"]]
                assert mask.shape == (raster.NPIX,) and mask.dtype == bool
                pixels = np.flatnonzero(mask)
                s["area"] = round(len(pixels) * 41252.96 / raster.NPIX, 1)
            arrays[s["id"] + "_pixel"] = pixels.astype(np.int32)
    assert len({s["id"] for s in out + coverage}) == len(out) + len(coverage)
    with gzip.GzipFile(data / "surveys.json.gz", "wb", mtime=0) as f:
        f.write(json.dumps(dict(surveys=out, coverage_only=coverage, missing=[*MISSING, *skydex.unmapped(), *fields.unmapped()]), separators=(",", ":")).encode())
    np.savez_compressed(data / "surveys.npz", **arrays)
    print({p.name: p.stat().st_size for p in data.iterdir()})


if __name__ == "__main__":
    main()
