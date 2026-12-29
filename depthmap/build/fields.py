"""Historical search depths and footprints. All input positions are survey fields in ICRS degrees."""
import csv
from pathlib import Path

import numpy as np
from app import curves as C

HERE = Path(__file__).parent


def rows(file):
    with (HERE / file).open() as stream:
        return list(csv.DictReader(stream))


def spacewatch(box):
    # Table 4 gives magnitude bins, with no sensitivity trend across the accepted rates.
    v = C.MAGS - C.TO_R["V"]
    curve = np.interp(v, [18.5, 19.5, 20.5, 21.5, 22], [.92, .81, .53, .11, 0.])
    fields = rows("spacewatch.csv")
    return dict(id="spacewatch", name="Spacewatch distant objects", years=[2003, 2006],
                ref="Larsen et al. 2007, AJ 133, 1247", url="https://doi.org/10.1086/511155",
                footprint="approximate", best_visit=True, curves=[C.table(curve, 30, 1200)],
                regions=[dict(shape=box(*map(float, r.values())), curve=0, fill=1.) for r in fields],
                note="3,923 pairs of nights. Equal-area rectangles approximate the shared sky. Table 4 recovery rates interpolated at bin centres, falling to zero at V 22. Repeated fields count once.")


def discovery(box):
    surveys = [
        ("f08", "CFHT and Blanco ecliptic fields", "Fraser et al. 2008", "0802.2285", [2001, 2004], 100,
         "Seven discovery fields. Confirmation nights omitted. Camera rectangles approximate the published areas."),
        ("fk09", "Subaru deep ecliptic field", "Fraser & Kavelaars 2009", "0810.2296", [2008, 2008], 200,
         "One Suprime-Cam field. Efficiency from artificial objects at 25–200 au."),
        ("fgh09", "Subaru 2002 pencil beam", "Fuentes, George & Holman 2009", "0809.4166", [2002, 2002], 200,
         "One Suprime-Cam field searched over eight hours. Half-peak R 26.76."),
        ("fbs10", "Subaru hot and cold Kuiper belt survey", "Fraser, Brown & Schwamb 2010", "1008.1058", [2009, 2009], 800,
         "All 35 centres in Table 1. Figure 4 gives a common efficiency curve. Camera gaps omitted."),
    ]
    fields = rows("discovery.csv")
    for key, name, ref, paper, years, far, note in surveys:
        regions, curves = [], []
        for r in fields:
            if r["survey"] != key:
                continue
            shape = box(*[float(r[k]) for k in ("ra", "dec", "width_deg", "height_deg")])
            regions.append(dict(shape=shape, curve=len(curves), fill=1.))
            eff = C.single(C.MAGS - C.TO_R[r["band"]], *[float(r[k]) for k in ("peak", "half", "width")])
            curves.append(C.table(eff, 25, far))
        yield dict(id=key, name=name, ref=ref, url=f"https://arxiv.org/abs/{paper}", years=years,
                   footprint="approximate", depth_only=True, note=note, regions=regions, curves=curves)


def deep_nights(deep):
    # Match Table 1 to the actual DECam outlines already used by the multi-year search.
    bounds = [np.asarray(r["shape"]["points"]) for r in deep["regions"]]
    centres = np.array([(p.min(0) + p.max(0)) / 2 for p in bounds])
    regions, curves = [], []
    for r in rows("deep_nights.csv"):
        delta = np.linalg.norm(centres - [float(r["ra"]), float(r["dec"])], axis=1)
        assert delta.min() < .005
        regions.append(deep["regions"][delta.argmin()] | dict(curve=len(curves)))
        eff = C.single(C.MAGS, *[float(r[k]) for k in ("peak", "half", "width")])
        curves.append(C.table(eff, 35, 149))
    return dict(id="deep-night", name="DEEP B1 single nights", years=[2019, 2021], ref="Napier et al. 2024, DEEP V",
                url="https://arxiv.org/abs/2309.09478", footprint="exact", depth_only=True, regions=regions, curves=curves,
                note="Best single-night sensitivity from 20 stacks. Only the separate four-night DEEP B1 search counts toward already found.")


def cneos():
    regions, curves = [], []
    for r in rows("cneos.csv"):
        ra, dec, width, m85, m50 = [float(r[k]) for k in ("ra", "dec", "width_deg", "r85", "r50")]
        half = width / 2
        shape = dict(type="polygon", points=[[ra+x, dec+y] for x, y in [(-half,-half), (half,-half), (half,half), (-half,half)]])
        regions.append(dict(shape=shape, curve=len(curves), fill=1.))
        scale = (m50 - m85) / np.log(.85/.15)
        curves.append(C.table(C.fermi(C.MAGS, (C.MAGS - m50) / scale), 270, 1100))
    return dict(id="cneos14", name="CNEOS14 Planet Nine search", years=[2023, 2023], ref="Socas-Navarro, Table 4",
                url="https://arxiv.org/abs/2504.05473", footprint="digitised", depth_only=True, regions=regions, curves=curves,
                note="52 fields, 270–1,100 au. Paired-image limits from source counts. Logistic fit through 85% and 50%, assuming full bright-source recovery.")


def community(box):
    tables = rows("scl2241.csv")
    curves = []
    for au in C.AU:
        row = min(tables, key=lambda r: abs(float(r["d_au"]) - au))
        peak, m50 = float(row["eta_bright_r24"]), float(row["r_50_rel_plateau"])
        samples = [(m, float(row[key])) for m, key in [(24, "eta_bright_r24"), (25, "eta_r25_0"), (25.5, "eta_r25_5"), (26, "eta_r26_0")]]
        samples.extend([(m50, peak / 2), (26.5, 0.)])
        curves.append(np.interp(C.MAGS, *zip(*sorted(samples))))
    yield dict(id="sd-scl2241", name="CFHT SCL-2241 mosaic", ref="Nikhil Vinay Sharma, SkyDex", years=[2008, 2008],
               url="https://skydex.org/thirteen-archival-cfht-megacam-kbos-scl2241-full-mosaic",
               trust="unverified", footprint="approximate", depth_only=True, curves=[curves], area=.8155,
               regions=[dict(shape=box(340.416538, -9.499967, .91, .89615), curve=0, fill=1.)],
               note="32 CCDs approximated by a rectangle of equal area. Curves from 60,000 trials at 40, 80, 150, 350 and 700 au, using the nearest distance. Assumed zero at r 26.5.")
    # Conditional injection bins times the independent estimate of staying on one detector.
    bins = np.array([111, 102, 122, 116, 102, 86, 74, 38, 5]) / [118, 114, 130, 129, 126, 120, 128, 107, 102]
    bins[:4] = bins[:4].mean()
    eff = np.interp(C.MAGS - C.TO_R["F150W2"], np.arange(26.25, 30.5, .5), bins)
    yield dict(id="sd-go7700", name="JWST GO 7700, tile 2", ref="@lbillings-pixel, SkyDex", years=[2026, 2026],
               url="https://skydex.org/jwst-7700-deep-tno-stack", trust="unverified", footprint="approximate", depth_only=True,
               curves=[C.table(eff, 29, 100)], area=8.8/3600,
               regions=[dict(shape=box(ra, dec, .035, .035), curve=0, fill=.5775)
                        for ra, dec in [(210.951, -11.5804), (210.9684, -11.5373)]],
               note="Two approximate module centres from the post’s diagnostics, 8.8 arcmin² total. Includes detector-edge losses. Half-peak F150W2 ≈ 29.4 is beyond the r 30 grid.")


def shares(band, near, far, points):
    """The same measured shares of objects found, [(magnitude, share), ...], between two distances."""
    return C.table(np.interp(C.MAGS - C.TO_R.get(band, F087_TO_R), *zip(*points)), near, far)


F087_TO_R = .8      # between i and z in wavelength, so between their colours


def megacam_chip(box, ra, dec, chip):
    """CFHT MegaCam: four rows of nine chips, numbered from the north-east corner westward."""
    row, column = divmod(chip, 9)
    return box(ra + .110 * (4 - column) / np.cos(np.radians(dec)), dec + .243 * (1.5 - row), .1064, .2396)


def reviewed(box):
    """SkyDex searches added on 29 December 2026 after their posts and tables were read."""
    common = dict(trust="unverified", footprint="approximate")
    planted = [[float(x) for x in r.values()] for r in rows("xmm_lss.csv")]
    yield dict(common, id="sd-xmmlss", name="Roman XMM-LSS deep field", ref="@lbillings-pixel, SkyDex", years=[2026, 2026],
               url="https://skydex.org/roman-1400-xmm-lss-tnos", area=9.5,
               regions=[dict(shape=dict(type="polygon", points=[[float(r["ra"]), float(r["dec"])] for r in rows("xmm_lss_outline.csv")]), curve=0, fill=.98)],
               curves=[shares("F087", 30, 150, [(low + .1, found / n) for low, n, found in planted])],
               note="Depth from the post's planted objects at 30–150 au. They were planted in the source lists, not the images, so the true depth may be shallower. Outline drawn around its detections. F087 moved to r by 0.8 mag.")

    patches = [(4, 2), *((c, 3) for c in range(2, 7)), *((c, 4) for c in range(2, 7)), *((c, 5) for c in range(2, 6)), (4, 6)]
    yield dict(common, id="sd-cosmos14", name="Subaru HSC COSMOS 2014", ref="David Jiménez Alba, SkyDex", years=[2014, 2014],
               url="https://skydex.org/decam-subaru-hsc-extreme-tnos-farfarout-null", area=.575, best_visit=True,
               regions=[dict(shape=box(150.2475 - .1868 * (c - 4), 2.2315 + .1867 * (r - 4), .1867, .1867), curve=0, fill=1.) for c, r in patches],
               curves=[shares("i", 45, 100, [(25.5, 33 / 48), (26.2, 25 / 48), (26.8, 2 / 48), (27., 0)])
                       + shares("i", 100.1, 160, [(25.5, 89 / 128), (26.2, 49 / 128), (26.8, 1 / 128), (27., 0)])],
               note="Two nights, 16 patches. Shares found of 528 objects planted in the images at i 25.5, 26.2 and 26.8. Brighter objects were not tested; the share at 25.5 is used for them.")

    centre = 177.4142, -3.52817
    known = [11, 12, *range(19, 26)]
    tested = {40: (.6708, .3958, 25.548), 80: (.7417, .4667, 25.572), 150: (.7792, .5583, 25.608), 350: (.7833, .6625, 25.693), 700: (.8125, .7292, 25.723)}
    curve = []
    for au in C.AU:
        bright, faint, m50 = tested[min(tested, key=lambda x: abs(x - au))]
        curve.append(np.interp(C.MAGS - C.TO_R["i"], [24, 25.5, m50, m50 + .4], [bright, faint, bright / 2, 0]))
    yield dict(common, id="sd-wbl360", name="CFHT WBL 360 stack", ref="Nikhil Vinay Sharma, SkyDex", years=[2010, 2010],
               url="https://skydex.org/cfht-wbl360c-faint-shift-and-stack-tno-and-24ccd-census", area=.6117, curves=[curve],
               regions=[dict(shape=megacam_chip(box, *centre, c), curve=0, fill=1. if c in known else (24 - len(known)) / (36 - len(known))) for c in range(36)],
               note="24 of 36 chips were searched. The posts name nine; the other 15 are spread over the remaining chips. Shares found of objects planted in the images, from the first eight chips. Assumed zero 0.4 mag below the half-limit.")

    yield dict(common, id="sd-m31", name="CFHT Andromeda and Triangulum fields", ref="Vedant Badoni, SkyDex", years=[2003, 2012],
               url="https://skydex.org/andromeda-cfht-37-distant-candidates", area=116, best_visit=True,
               regions=[dict(shape=box(float(r["ra"]), float(r["dec"]), .96, .96), curve=0, fill=1.) for r in rows("andromeda.csv")],
               curves=[shares("r", 30, 100, [(23, .67), (24, .34), (25, 0)])],
               note="137 fields, mostly seen on two nights. The post gives 67% found near magnitude 23 and 34% near 24, from objects planted in the images. Flat above 23 and falling to zero at 25 are assumed.")


def coverage(box):
    common = dict(trust="approximate", counted=False, sets_depth=False)
    yield dict(common, id="orbitsift", name="OrbitSift archival survey", ref="Cerati 2026, Fig. 1",
               url="https://arxiv.org/abs/2611.14330v6", years=[2012, 2026], footprint="digitised",
               note="Approximate main outline of the archival searches. The paper reports 27,114 deg² across all methods. Small islands may be missing. Recovery varies by field and method.")
    yield dict(common, id="ps1holman", name="Pan-STARRS1 distant planets", ref="Holman et al. 2025, Fig. 1",
               url="https://arxiv.org/abs/2506.02144", years=[2009, 2017], footprint="digitised",
               note="Approximate input exposure coverage. Search targeted 80 au and beyond. Shares images with the other Pan-STARRS1 searches. No local linking probability inferred.")
    yield dict(common, id="tess", name="TESS ecliptic survey", ref="Han et al. 2026, Fig. 3a",
               url="https://arxiv.org/abs/2611.18452", years=[2018, 2026], footprint="digitised",
               note="572 CCD fields in 95 sectors. Roughly 22–150 au near opposition. The 50% recovery at V 21.6 precedes quality cuts and linking.")
    yield dict(common, id="arrokoth", name="New Horizons HST Arrokoth search", ref="Buie et al. 2024, Table 7",
               url="https://doi.org/10.3847/PSJ/ad676d", years=[2014, 2014], footprint="approximate",
               regions=[box(float(r["ra"]), float(r["dec"]), .045, .045) for r in rows("arrokoth.csv")],
               note="78 usable WFC3 discovery fields, with the two visits averaged and detector rotation omitted. Searched for orbits reachable by New Horizons.")


def unmapped():
    for name, ref, url, area, depth, why in [
        ("Caltech Wide Area Sky Survey", "Trujillo & Brown 2003", "https://web.gps.caltech.edu/~mbrown/papers/ps/wide.pdf", 5108, "RG610 ≈ 20.7", "The survey gives coverage by latitude. Individual field efficiencies are unavailable here."),
        ("Spacewatch outer solar system", "Larsen et al. 2001", "https://doi.org/10.1086/318022", 1483.8, "V ≈ 21.8", "No calibrated discovery efficiency in the survey comparison."),
        ("Subaru Latitude Density Search", "Pike et al. 2021", "https://doi.org/10.3847/PSJ/ac0e29", None, "r ≈ 25.2", "75 HSC fields. The reported threshold does not give the probability of recovery in all four images."),
        ("HST archival ACS near the ecliptic", "Fuentes et al. 2010", "https://arxiv.org/abs/1008.2209", None, None, "Need the searched ACS pointing list with repeated visits identified."),
        ("HST archival ACS high latitudes", "Fuentes et al. 2011", "https://arxiv.org/abs/1108.5213", None, None, "986 pointings. An aggregate efficiency cannot locate the fields."),
        ("New Horizons ground searches", "Buie et al. 2024", "https://arxiv.org/abs/2403.04927", None, None, "Depth varied by visit in 2004–05 and 2011–14. The target grid includes unobserved fields."),
        ("VISTA VIDEO XMM1 and ECDFS3", "Nikhil Vinay Sharma, SkyDex", "https://skydex.org/three-eso-vista-w91-near-ir-tno-locks-and-video-census", 1.0065, "Y 23.3–23.5 (Vega)", "Unverified. The 50 interior tile positions and a reliable conversion to r are missing."),
        ("JWST GO 7700, tiles 1 and 3", "@lbillings-pixel, SkyDex", "https://skydex.org/jwst-7700-tiles-t1-t3", None, None, "Unverified. Partial detector coverage and different dithers prevent using tile 2’s recovery curve."),
    ]:
        yield dict(name=name, ref=ref, url=url, area=area, depth=depth, why=why)
