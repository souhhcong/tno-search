"""Historical search depths and footprints. All input positions are survey fields in ICRS degrees."""
import csv
import json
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
        ("cb99", "Keck pencil beam", "Chiang & Brown 1999", "astro-ph/9905292", [1997, 1997], 120,
         "One 0.009 deg² field, smaller than one map pixel. Half-peak V 27.94. Drawn as a square."),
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


def hits():
    return dict(id="hits", name="HiTS Kuiper belt search", years=[2015, 2015], ref="Whidden et al. 2019, AJ 157, 119", url="https://arxiv.org/abs/1901.02492",
                footprint="approximate", depth_only=True, curves=[C.table(.925 * C.fermi(0, (C.MAGS - C.TO_R["g"] - 24.10) / .14), 25, 130)],
                regions=[dict(shape=dict(type="circle", ra=float(r["ra"]), dec=float(r["dec"]), radius=.977), curve=0, fill=1.) for r in rows("hits.csv")],
                note="50 DECam fields drawn as circles of 3 deg². Depth from objects planted in the images of one field, half found at g 24.10. Motion slower than 1 arcsec/h was not searched.")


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
    """SkyDex searches added after their posts and tables were read."""
    common = dict(trust="unverified", footprint="approximate")
    planted, edge = ([[float(x) for x in r.values()] for r in rows(name)] for name in ("xmm_lss.csv", "xmm_lss_edge_planted.csv"))
    yield dict(common, id="sd-xmmlss", name="Roman XMM-LSS deep field", ref="@lbillings-pixel, SkyDex", years=[2026, 2026],
               url="https://skydex.org/roman-1400-xmm-lss-tnos", area=10.1,
               regions=[dict(shape=dict(type="polygon", points=[[float(r["ra"]), float(r["dec"])] for r in rows("xmm_lss_outline.csv")]), curve=0, fill=.98),
                        dict(shape=dict(type="healpix", nside=2048, pixels=[int(r["pixel"]) for r in rows("xmm_lss_edge.csv")]), curve=1, fill=1.)],
               curves=[shares("F087", 30, 150, [(low + .1, found / n) for low, n, found in planted]),
                       shares("F087", 30, 150, [(low + .25, found / n) for low, n, found in edge] + [(27.25, 0)])],
               note="Depth from the post's planted objects at 30–150 au. They were planted in the source lists, not the images, so the true depth may be shallower. Outline drawn around its detections, plus the strip at the edge that a follow-up searched with later images and tested separately. F087 moved to r by 0.8 mag.")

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


    yield dict(common, id="sd-roman1020", name="Roman 1020 distant movers", ref="@pmcao, Anna Cao and Alex Cao, SkyDex", years=[2026, 2026],
               url="https://skydex.org/roman-eight-distant-mover-candidates", area=2.6,
               regions=[dict(shape=dict(type="circle", ra=float(r["ra"]), dec=float(r["dec"]), radius=.41), curve=0, fill=.70) for r in rows("roman_1020.csv")],
               curves=[C.table(C.logistic(C.MAGS - F087_TO_R, .9, 25.6, 25.2), 30, 150)],
               note="Seven fields, each seen on one date. The post finds half of its planted objects at AB 25.6–26.2; 25.6 is used here. They were planted in the source lists, not the images, so the true depth may be shallower. Curve shape and a move to r by 0.8 mag are assumed. Drawn as circles.")

    outline = [[float(r["ra"]), float(r["dec"])] for r in rows("roman_1400.csv")]
    yield dict(common, id="sd-xmmstack", name="Roman XMM-LSS stack", ref="Gioele Cerati, SkyDex", years=[2026, 2026],
               url="https://skydex.org/gct-roman-xmm-lss-tnos", area=8.14,
               regions=[dict(shape=dict(type="polygon", points=outline), curve=0, fill=8.14 / 9.72)],
               curves=[C.table(C.logistic(C.MAGS - C.TO_R["F150W2"], .89, 27.31, 26.87), 28, 300)],
               note="Same images as the Roman XMM-LSS deep field, added along the motion. Depth from 3,906 objects planted in the images at 28–300 au, for the search step alone. The outline is the sky seen in all three passes; the post searched 84% of it. A later search of 0.24 deg² at the edge has no depth of its own and is left out. Curve shape assumed. F146 moved to r by 1.0 mag.")

    yield dict(common, id="sd-bulge", name="Roman Galactic bulge stack", ref="Gioele Cerati, SkyDex", years=[2026, 2026],
               url="https://skydex.org/gct-roman-bulge-tnos", area=1.6, depth_only=True,
               regions=[dict(shape=dict(type="polygon", points=[[float(r[f"ra{i}"]), float(r[f"dec{i}"])] for i in range(1, 5)]), curve=0, fill=1.) for r in rows("roman_1054.csv")],
               curves=[C.table(C.logistic(C.MAGS - C.TO_R["F150W2"], .9, 25.6, 25.2), 28, 50)],
               note="Six fields on one night, 29–30 September 2026. Half of the planted objects found at about F146 25.6, from 25.3 to 26.1 depending on the star density. The post gives no best share, 95% depth or distance range: 90%, 25.2 and 28–50 au, where its finds lie, are assumed. F146 moved to r by 1.0 mag.")


def searched(box, survey):
    """(shape, limit) of the fields that archive_fields.py wrote for one survey."""
    for r in rows("searched.csv"):
        if r["survey"] == survey:
            ra, dec, width = (float(r[k]) for k in ("ra", "dec", "width_deg"))
            shape = box(ra, dec, width, float(r["height_deg"])) if r["height_deg"] else dict(type="circle", ra=ra, dec=dec, radius=width / 2)
            yield shape, float(r["limit"]) if r["limit"] else None


def from_archives(box):
    """Searches placed on 29 December 2026 from journal tables, figures and public observing logs."""
    common = dict(footprint="approximate")
    for key, years, ref, url, note in [
        ("sheppard2016", [2012, 2015], "Sheppard & Trujillo 2016, AJ 152, 221", "https://arxiv.org/abs/1608.08772",
         "DECam fields only. Field centres are from the NOIRLab archive: every place with three survey exposures. The paper's 110 deg² from other telescopes is not drawn."),
        ("sheppard2019", [2015, 2017], "Sheppard et al. 2019, AJ 157, 139", "https://doi.org/10.3847/1538-3881/ab0895",
         "606 fields in Table 1, from Subaru, DECam, Magellan and LBT."),
    ]:
        fields = list(searched(box, key))
        limits = sorted({m for _, m in fields})
        yield dict(common, id=key, name=f"Sheppard & Trujillo distant search, {years[0]}–{years[1]}", ref=ref, url=url, years=years, depth_only=True, best_visit=True,
                   curves=[C.table(C.logistic(C.MAGS, .9, m, m - .4), 30, 500) for m in limits],
                   regions=[dict(shape=shape, curve=limits.index(m), fill=1.) for shape, m in fields],
                   note=note + " The paper gives the r magnitude where at least half of slow objects would be found in most fields. The curve shape and a 90% peak are assumed.")
    yield dict(common, id="ngvs", name="Virgo Cluster survey (NGVS)", ref="Chen et al. 2013, ApJL 775, L8", url="https://arxiv.org/abs/1308.6041", years=[2009, 2012], depth_only=True,
               curves=[C.table(C.logistic(C.MAGS - C.TO_R["g"], .9, 25.5, 25.1), 25, 400)], regions=[dict(shape=shape, curve=0, fill=1.) for shape, _ in searched(box, "ngvs")],
               note="The 76 searched squares in Fig. 1. Limit g 25.5 from objects planted in the images, taken here as the half limit. The curve shape and a 90% peak are assumed.")
    yield dict(common, id="patrol", name="Automated Patrol Telescope survey", ref="Sheppard et al. 2000, AJ 120, 2687", url="https://arxiv.org/abs/astro-ph/0008445", years=[1999, 1999], depth_only=True,
               curves=[C.table(np.interp(C.MAGS - C.TO_R["R"], [18, 18.25, 18.5, 18.75, 19, 19.25], [.92, .90, .77, .55, .16, 0]), 30, 50)],
               regions=[dict(shape=shape, curve=0, fill=1.) for shape, _ in searched(box, "patrol")],
               note="238 fields. Shares of planted Kuiper belt objects found by eye in Table 4, with zero assumed at R 19.25. Shown at 45 au, where the planted objects moved.")
    yield dict(common, id="hsc-ssp", name="Hyper Suprime-Cam SSP", ref="Chen et al. 2018, PASJ 70, S38", url="https://arxiv.org/abs/1705.01722", years=[2014, 2015],
               curves=[C.table(C.square(C.MAGS, .38, .015, 25.41, .033), 30, 100)],
               regions=[dict(shape=dict(type="healpix", nside=256, pixels=sorted({int(r["pixel_nside256"]) for r in rows("hsc_ssp.csv")})), curve=0, fill=1.)],
               note="Measured recovery peaks at 38%, for six exposures. Only places with six or more are drawn, from the Subaru log. The paper searched 221 deg²; the rest had fewer.")
    outlines = json.loads((HERE / "outlines.json").read_text())
    yield dict(common, id="tess-north", name="TESS northern Milky Way", ref="Rice & Laughlin 2020, PSJ 1, 81", url="https://arxiv.org/abs/2010.13791", years=[2019, 2019], depth_only=True,
               curves=[shares("V", 70, 150, [(21, .9), (21.05, 0)])], regions=[dict(shape=dict(type="polygon", points=p), curve=0, fill=1.) for p in outlines["tess"]],
               note="Sectors 18 and 19. The paper says objects brighter than V 21 are reliably found within about 150 au. Drawn as 90% to V 21 and nothing fainter, which is assumed.")
    # Shares of all planted objects, so detector gaps and lost epochs are included.
    bright = np.arange(26.75, 30.5, .5)
    tested = dict(T1=[84/147, 72/130, 80/136, 83/145, 85/155, 58/144, 49/143, 8/141], T3=[92/153, 113/164, 86/134, 88/158, 76/151, 61/125, 30/116, 9/137])
    yield dict(common, id="sd-go7700b", trust="unverified", name="JWST GO 7700, tiles 1 and 3", ref="@lbillings-pixel, SkyDex", url="https://skydex.org/jwst-7700-tiles-t1-t3", years=[2026, 2026], depth_only=True, area=.0054,
               curves=[shares("F150W2", 29, 100, [(bright[0], np.mean(t[:5])), (bright[4], np.mean(t[:5])), *zip(bright[5:], t[5:]), (30.75, 0)]) for t in tested.values()],
               regions=[dict(shape=dict(type="polygon", points=p), curve=i, fill=1.) for i, t in enumerate(tested) for p in outlines["jwst"][t]],
               note="Shares of 2,280 planted objects found at F150W2 26.5–30.5. Many bright ones are lost off the detectors. Outlines from the archive. Half-peak is near the r 30 grid limit.")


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
               regions=[box(float(r["ra"]), float(r["dec"]), .045, .045) for r in rows("arrokoth.csv")], area=.158,
               note="78 usable WFC3 discovery fields, with the two visits averaged and detector rotation omitted. Searched for orbits reachable by New Horizons.")
    common["footprint"] = "approximate"
    for key, name, ref, url, years, note in [
        ("larsen2001", "Spacewatch outer solar system", "Larsen et al. 2001, AJ 121, 562", "https://doi.org/10.1086/318022", [1995, 1999], "331 scans, to about V 21.8. No recovery rate was given. The scan length of 7.1° is estimated from the times and the survey's own finds."),
        ("lids", "Subaru Latitude Density Search", "Pike et al. 2021", "https://arxiv.org/abs/2001.10144", [2016, 2016], "75 fields from the Subaru log, to r 25.2 at 5 sigma in single images. The chance of finding an object in all four images is not given."),
        ("fossil", "FOSSIL I and II", "Chang et al. 2021; Chen et al. 2025", "https://arxiv.org/abs/2508.02162", [2019, 2023], "29 fields from the Subaru log. Image limits g 24.5 in 2019, r 25.4–25.7 in 2020 and about r 25.6 in 2023. No recovery rate was given."),
        ("classy", "CLASSY", "CFHT Large Program, PI Fraser", "https://www.cadc-ccda.hia-iha.nrc-cnrc.gc.ca/en/cfht/", [2022, 2025], "60 places imaged at least 20 times in one night, from the CFHT archive. They follow the same objects over three years. Goal r 26.5–26.8. Results are not released."),
        ("hscp9", "Subaru Planet Nine search", "Subaru proposals S16B-049 and S17B-044; More et al. 2023", "https://astron-soc.in/asi2023/abstractdetails/ASI2023_588", [2016, 2017], "282 fields in g, 90 s each, from the Subaru log. The 2017 nights are matched by exposure, sky area and proposal, not by name. The abstract reports about 200 deg², deeper than 24. Later nights may be missing."),
        ("essence", "ESSENCE supernova fields", "Becker et al. 2008", "https://arxiv.org/abs/0805.4608", [2002, 2007], "32 fields listed by Miknaitis et al. 2007. R 23.7 is for 5-sigma detections, not objects found."),
        ("nh2004", "New Horizons ground search 2004", "Buie et al. 2024, Table 1", "https://arxiv.org/abs/2403.04927", [2004, 2005], "The planned Subaru grid, to about R 24; a few fields may not have been observed. The deeper 2011–2014 searches moved with the target and are not drawn."),
        ("deep-other", "DEEP A0, A1 and B0", "Trujillo et al. 2024, DEEP II", "https://arxiv.org/abs/2310.19864", [2019, 2022], "DECam fields drawn as circles. No search results have been published for them. The B1 fields are on the map with a depth."),
        ("sd-highlat", "High-latitude DECam search", "@sloan111, SkyDex", "https://skydex.org/high-latitude-nsc-decam-parallax-null", [2012, 2020], "Unverified. 5,559 circles more than 40° from the ecliptic. Different distances were searched in different fields, and most planted objects were missed."),
        ("sd-nscp9", "NOIRLab catalogue Planet Nine search", "Varun Mathur, SkyDex", "https://skydex.org/nsc-dr2-planet-nine-reference-orbit-exclusion", [2012, 2019], "Unverified. 71 areas searched at 200–1,200 au. It found at most 13% of planted objects at any magnitude, too few to give a depth."),
    ]:
        yield dict(common, id=key, name=name, ref=ref, url=url, years=years, note=note, regions=[shape for shape, _ in searched(box, key)]) | (dict(trust="unverified") if key.startswith("sd-") else {})
    yield dict(common, id="stripe82", name="SDSS Stripe 82", ref="Kaib et al. 2009", url="https://arxiv.org/abs/0901.1690", years=[2005, 2007],
               regions=[dict(type="polygon", points=[[300, -1.25], [420, -1.25], [420, 1.25], [300, 1.25]])],
               note="Autumn images of the 300 deg² stripe. Found 2006 SQ372. No recovery rate was given.")
    yield dict(common, id="ps1weryk", name="Pan-STARRS1 outer solar system", ref="Weryk et al. 2016", url="https://arxiv.org/abs/1607.04895", years=[2010, 2015],
               regions=[dict(type="zone", dec=[-30, 90])], note="The sky north of Dec −30, imaged many times. No recovery rate was given, and coverage was uneven.")
    yield dict(common, id="sd-grb040916", trust="unverified", name="Subaru GRB 040916 stack", ref="Nikhil Vinay Sharma, SkyDex", url="https://skydex.org/two-new-subaru-suprime-cam-tnos-grb040916-shift-and-stack", years=[2004, 2004],
               regions=[box(345.323, -5.599, .57, .41)], note="Unverified. One field, near i 26.2. The post does not say how that limit was measured.")


def unmapped():
    for name, ref, url, area, depth, why in [
        ("Caltech Wide Area Sky Survey", "Trujillo & Brown 2003", "https://web.gps.caltech.edu/~mbrown/papers/ps/wide.pdf", 5108, "RG610 ≈ 20.7", "The survey gives coverage by latitude. Individual field efficiencies are unavailable here."),
        ("HST archival ACS near the ecliptic", "Fuentes et al. 2010", "https://arxiv.org/abs/1008.2209", None, None, "Need the searched ACS pointing list with repeated visits identified."),
        ("HST archival ACS high latitudes", "Fuentes et al. 2011", "https://arxiv.org/abs/1108.5213", None, None, "986 pointings. An aggregate efficiency cannot locate the fields."),
        ("VISTA VIDEO XMM1 and ECDFS3", "Nikhil Vinay Sharma, SkyDex", "https://skydex.org/three-eso-vista-w91-near-ir-tno-locks-and-video-census", 1.0065, "Y 23.3–23.5 (Vega)", "Unverified. The 50 interior tile positions and a reliable conversion to r are missing."),
        ("DECam NEO Survey, KBMOD", "Smotherman et al. 2021", "https://arxiv.org/abs/2109.03296", 132, None, "43 groups of pointings. The depth for each is not listed here."),
        ("DECaLS search for distant objects", "Cheng et al. 2025", "https://arxiv.org/abs/2505.15806", None, None, "Found 2017 OF201. The method is to be described in a later paper."),
        ("DECam archive search", "Huang et al., Hugging Face", "https://huggingface.co/datasets/huangzs/decam-tno-candidates", None, None, "Unverified. 510 candidates from 2013–2026 images."),
        ("Palomar 48-inch survey", "Brown 2008", None, None, "R ≈ 20.5", "The 2003–2007 search that found Eris and Sedna. Field efficiencies are unavailable here."),
        ("Mauna Kea 8K CCD survey", "Jewitt, Luu & Trujillo 1998", "https://doi.org/10.1086/300335", 51.5, "R 22.5", "Field positions are not in the paper."),
        ("Palomar and CFHT pencil beams", "Gladman et al. 1998", "https://arxiv.org/abs/astro-ph/9806344", None, "R 24.6–25.6", "Small fields from 1995–1997, up to 0.13 deg² each. Not placed on the map yet."),
        ("Mauna Kea survey 1992–1994", "Jewitt & Luu 1995", "https://doi.org/10.1086/117413", 1.2, "R 24.8", "Not placed on the map yet."),
    ]:
        yield dict(name=name, ref=ref, area=area, depth=depth, why=why) | (dict(url=url) if url else {})
