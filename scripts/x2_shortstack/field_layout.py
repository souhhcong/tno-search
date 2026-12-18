"""Exposures, CCD footprints and 10-arcminute search tiles of a restored field, from headers and records only.

    .venv/bin/python -B scripts/x2_shortstack/field_layout.py f217-01 s2014_1

Reads FITS headers (never pixel data) of data/planet_x2/fields/FIELD/raw/CHUNK and the public
exposure inventory. Writes data/x2_shortstack/layout_FIELD_CHUNK.json: one row per exposure
(key, band, mid-exposure MJD, local night, exposure time, CCD footprints, header depth) and a grid
of tiles with the exposures and nights covering each tile centre.

Header depth m5_r: per CCD, the 5-sigma point-source depth from the header's zero point, sky noise and
seeing, MAGZERO - 2.5 log10(5 SKYSIGMA sqrt(4 pi) FWHM/2.355), plus the band's colour offset
(field.SCALE) to give r; the exposure's value is the median over its CCDs in the field. The inventory's
m5V is often a placeholder (23.84 for most 40 s VR exposures) and is kept only for reference.
"""
import argparse
import json
import sys
from pathlib import Path

import numpy as np
from astropy.io import fits
from astropy.time import Time
from astropy.wcs import WCS

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
sys.path.insert(1, str(HERE.parent))
import codepaths; codepaths.add(len(sys.path))  # noqa: E401,E402
import next_fields as nf  # noqa: E402
from field import PIX, SCALE  # noqa: E402
from search import OUT, basis  # noqa: E402

ROOT = HERE.parents[1]
TILE = 600          # arcsec between tile centres; a tile searches +-300 arcsec (radius 570 px)


def footprints(folder):
    rows = {}
    for img in sorted(folder.glob("c4d_*_img.fits")):
        key, ccd = img.name[:17], img.name[18:].split("_")[0]
        dqm = img.with_name(img.name.replace("_img.fits", "_dqm.fits"))
        if not dqm.is_file():
            raise SystemExit(f"{img.name}: mask missing")
        with fits.open(img) as z:
            h0, h1 = z[0].header, z[1].header
            band = h0["FILTER"][0]
            ny, nx = h1["ZNAXIS2"] if "ZNAXIS2" in h1 else h1["NAXIS2"], h1["ZNAXIS1"] if "ZNAXIS1" in h1 else h1["NAXIS1"]
            w = WCS(h1)
            corners = w.all_pix2world([[0, 0], [nx-1, 0], [nx-1, ny-1], [0, ny-1]], 0).tolist()
        r = rows.setdefault(key, dict(key=key, band=band, exptime=float(h0["EXPTIME"]), ccds={}))
        r["ccds"][ccd] = dict(corners=corners, shape=[ny, nx], m5_r=m5(h0, h1, band))
    return rows


def m5(h0, h1, band):
    zp = h0.get("MAGZERO") or h1.get("MAGZERO")
    sky = h1.get("SKYSIGMA") or h0.get("SKYSIGMA")
    fwhm = h1.get("FWHM")
    if not (zp and sky and fwhm):
        return None
    return float(zp - 2.5*np.log10(5*sky*np.sqrt(4*np.pi)*fwhm/2.355) + SCALE[band])


def inside(corners, ra, dec):
    """Point inside a CCD quadrilateral, on the tangent plane at the point."""
    u, axes = basis(ra, dec)
    c = np.array([basis(a, d)[0] for a, d in corners])
    xy = (c @ axes.T)/(c @ u)[:, None]
    def cross(e, q):
        return e[0]*q[1] - e[1]*q[0]
    cross = [cross(xy[(i+1) % 4]-xy[i], -xy[i]) for i in range(4)]
    return all(x > 0 for x in cross) or all(x < 0 for x in cross)


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("field")
    ap.add_argument("chunk")
    a = ap.parse_args()
    folder = ROOT/f"data/planet_x2/fields/{a.field}/raw/{a.chunk}"
    plan = json.loads((ROOT/"data/planet_x2/colab/plan.json").read_text())
    fld = next(f for f in plan["fields"] if f["name"] == a.field)
    rows = footprints(folder)
    ex = nf.load("grizYV").set_index("key")
    for key, r in rows.items():
        e = ex.loc[key]
        r["mjd"] = float(Time(e.dateobs_center.rstrip("Z")).mjd)
        r["night"] = str(e.night)
        r["m5V"] = float(e.m5V)
        r["proposal"] = str(e.proposal)
        depths = [c["m5_r"] for c in r["ccds"].values() if c["m5_r"] is not None]
        r["m5_r"] = float(np.median(depths)) if depths else None
    rows = sorted(rows.values(), key=lambda r: r["mjd"])
    nights = sorted({r["night"] for r in rows})
    tiles = []
    n = int(np.ceil(0.98*3600/TILE))
    u0, axes0 = basis(fld["ra"], fld["dec"])
    for i in range(-n, n+1):
        for j in range(-n, n+1):
            if np.hypot(i, j)*TILE > 0.98*3600:
                continue
            v = u0 + (i*TILE*axes0[0] + j*TILE*axes0[1])/206264.806
            v /= np.linalg.norm(v)
            ra, dec = np.rad2deg(np.arctan2(v[1], v[0])) % 360, np.rad2deg(np.arcsin(v[2]))
            cover = [k for k, r in enumerate(rows) if any(inside(c["corners"], ra, dec) for c in r["ccds"].values())]
            tiles.append(dict(name=f"t{i:+03d}{j:+03d}", ra=float(ra), dec=float(dec), exposures=cover,
                              nights=len({rows[k]["night"] for k in cover})))
    out = OUT/f"layout_{a.field}_{a.chunk}.json"
    out.write_text(json.dumps(dict(field=a.field, chunk=a.chunk, pix=PIX, tile_arcsec=TILE, nights=nights,
                                   rows=rows, tiles=tiles), indent=1))
    counts = np.array([len(t["exposures"]) for t in tiles])
    print(out, len(rows), "exposures,", sum(len(r["ccds"]) for r in rows), "CCDs,", len(tiles), "tiles;",
          "exposures at tile centre: median", np.median(counts), "range", counts.min(), counts.max())


if __name__ == "__main__":
    main()
