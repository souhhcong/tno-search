"""TNO searches posted on SkyDex (skydex.org) that this site has not verified.

They are built from the posts' own tables, copied into SOURCES/skydex, and never count unless asked for.
"""
import csv, json
from pathlib import Path

import numpy as np

from app import curves as C, healpix

DECISIONS = Path(__file__).with_name("skydex_decisions.json")       # made by find_skydex.py


def rows(path):
    with open(path, newline="") as f:
        return list(csv.DictReader(f))


def fit(mags, found):
    """Most likely peak, m50 and m95 of a logistic curve through objects that were found or missed."""
    mags, found = np.asarray(mags, float), np.asarray(found, bool)
    peak, m50, width = (x.ravel() for x in np.meshgrid(np.arange(.5, 1, .02), np.arange(mags.min(), mags.max(), .02), np.arange(.1, 1.5, .1), indexing="ij"))
    p = np.clip(C.logistic(mags, *(x[:, None] for x in (peak, m50, m50 - width))), 1e-4, 1 - 1e-4)
    best = np.where(found, np.log(p), np.log(1 - p)).sum(1).argmax()
    return float(peak[best]), float(m50[best]), float(m50[best] - width[best])


def disc(ra, dec, area):
    return dict(type="circle", ra=float(ra), dec=float(dec), radius=round(float(np.sqrt(area / np.pi)), 4))


def survey(id, name, author, years, regions, eff, note):
    return dict(id=f"sd-{id}", name=name, ref=f"{author}, SkyDex", years=years, footprint="unverified", trust="unverified", need=1, curves=[eff],
                regions=[dict(shape=s, curve=0, fill=1.) for s in regions], note=note)


def curve(peak, m50, m95, band="r", au=(0, np.inf)):
    return C.table(C.logistic(C.MAGS - C.TO_R[band], peak, m50, m95), *au)


def surveys(folder):
    tiles = [t for t in rows(folder / "gaia_dr4_tiles_3072.csv") if t["tile_tier"] in ("nat_uncapped", "bulge_rerun_2062")]
    known = rows(folder / "real_tno_calibration_70.csv")
    pixels = sorted({int(healpix.ang2pix(16, [float(t["ra_deg"])], [float(t["dec_deg"])])[0]) for t in tiles})
    assert len(pixels) == len(tiles)
    yield survey("gaia", "Gaia DR4 Planet Nine search", "Jacob West-Roberts", [2014, 2020], [dict(type="healpix", nside=16, pixels=pixels)],
                 curve(*fit([float(k["G_obs"]) for k in known], [k["recovered"] == "1" for k in known]), "V"),
                 "Depth fitted to the 70 known bodies of the post, all within 97 au. Gaia G is treated as V. Varies with Gaia's scanning, which is not drawn."
                 ) | dict(url="https://skydex.org/gaia-dr4-euclid-planet-nine-exclusion")

    yield survey("ps1gal", "Pan-STARRS1 Milky Way census", "Brian Jordan", [2010, 2014], [dict(type="zone", dec=[-30, 90], gal_lat_max=15.45)],
                 curve(.8265, 22.5, 22.4, au=(45, 110)),
                 "281 of 340 injected objects found to the claimed r 22.5, which is fainter than single Pan-STARRS1 exposures usually reach (21.8)."
                 ) | dict(url="https://skydex.org/ps1-galactic-plane-dwarf-planet-census")

    tiles = [t for t in rows(folder / "tile_completeness.csv") if t["campaign"].startswith("C1")]
    tested = {au: [t["syn_recovered"] == "1" for t in tiles if t["syn_r_au"] == f"{au}.0"] for au in (300, 600)}
    eff = np.array([C.logistic(C.MAGS, np.mean(tested[au]), 21.8, 21.5) if au in tested else np.zeros(len(C.MAGS)) for au in C.AU])
    yield survey("p9gal", "Milky Way Planet Nine search", "Marce Coll", [2010, 2014], [dict(type="circle", ra=float(t["ra_deg"]), dec=float(t["dec_deg"]), radius=.28) for t in tiles], eff,
                 "Pan-STARRS1 part only. Linking was tested with injected orbits; the r 21.5 to 21.8 limit is the post's estimate, not a measurement."
                 ) | dict(url="https://skydex.org/planet9-galactic-plane-exclusion-2026-12-11")

    fields = {f["field"]: f for f in rows(folder / "distant_search_fields.csv") if f["used_for_limit"] == "yes"}
    tries = [i for i in rows(folder / "distant_search_injections.csv") if i["field"] in fields]
    yield survey("decam", "DECam distant search", "Brian Jordan", [2016, 2021], [disc(f["ra_deg"], f["dec_deg"], float(f["area_sq_deg"])) for f in fields.values()],
                 curve(*fit([float(i["mag_corrected"]) for i in tries], [i["recovered"] == "1" for i in tries]), au=(70, 400)),
                 f"Fields D5, D7 and D8, drawn as circles. Depth fitted to the post's {len(tries)} injected objects."
                 ) | dict(url="https://skydex.org/outer-solar-system-decam-euclid-survey")

    seen = rows(folder / "ROMAN_ALL18_FULL_AUDIT.csv")
    ra, dec = (np.mean([float(o[k]) for o in seen]) for k in ("ra_14h", "dec_14h"))
    yield survey("roman", "Roman 1083 stack", "Varun Mathur", [2026, 2026], [disc(ra, dec, .28)], curve(.73, 27.5, 27.1, "F150W2", (30, 60)),
                 "Half found at F146 27.5, moved to r with the colour of F150W2. Curve shape assumed. Drawn as a circle."
                 ) | dict(url="https://skydex.org/roman-1083-22-faint-kbo-candidates-pixel-stack")

    for key, name, place, area, share, m50, year, page in (
            ("a1689", "Subaru Abell 1689 stack", (197.873, -1.341), .2252, .7295, 27.11, 2009, "subaru-a1689a-ultra-deep-r27-shift-and-stack-tno-census"),
            ("cfhqs", "Subaru CFHQS J0210 stack", (32.555, -4.939), .2183, .759, 27.12, 2010, "subaru-cfhqs0210a-distant-56au-dual-band-tno-and-r27-census"),
            ("zwcl", "Subaru ZwCl 0857 stack", (135.16443, 20.89793), .212, .7941, 26.6, 2009, "subaru-zwcl0857-two-cold-classical-kbos-and-r27-census")):
        yield survey(key, name, "Nikhil Vinay Sharma", [year, year], [disc(*place, area)], curve(share, m50, m50 - .4),
                     "Half-limit from 14 injected objects on one or two nights. Curve shape assumed. Drawn as a circle around the target."
                     ) | dict(url=f"https://skydex.org/{page}")


def decisions():
    return json.loads(DECISIONS.read_text()) if DECISIONS.exists() else dict(added=[], skipped={})


def added():
    """Posts accepted with find_skydex.py --add. Each block of fields has its own depth and distances."""
    for post in decisions()["added"]:
        blocks, curves, regions = post["blocks"], [], []
        for b in blocks:
            (band, m95), (_, m50) = b["depth"]["95"], b["depth"]["50"]
            regions += [dict(shape=s, curve=len(curves), fill=1.) for s in b["regions"]]
            curves.append(curve(b["depth"]["best"], m50, m95, band, b["au"]))
        years = [y for b in blocks for y in b["years"]]
        yield survey(post["id"], post["name"], post["author"], [min(years), max(years)], [], None,
                     "Fields and depth as stated in the post.") | dict(regions=regions, curves=curves, url=f"https://skydex.org/{post['id']}")


def unmapped():
    for name, author, page, area, depth, why in (
            ("DECam and CFHT sednoid survey", "Brian Jordan", "decam-cfht-sednoid-upper-limit-survey", 82, "VR ~26.6, r ~25.9", "Unverified. The post gives no field positions."),
            ("High-latitude DECam search", "@sloan111", "high-latitude-nsc-decam-parallax-null", 4049, None, "Unverified. The depth of its catalogue search was not measured."),
            ("NOIRLab catalogue Planet Nine search", "Varun Mathur", "nsc-dr2-planet-nine-reference-orbit-exclusion", 772, None, "Unverified. The post gives no field list; few objects had enough nights."),
            ("TESS TNO survey", "David Wilson", "tess-gaia-dr4-highlat-galactic-tno-survey", 131, None, "Unverified. The post gives no field list.")):
        yield dict(name=name, ref=f"{author}, SkyDex", url=f"https://skydex.org/{page}", area=area, depth=depth, why=why)
