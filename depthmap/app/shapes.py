"""Sky regions. Every shape is a dict with a type:

polygon  points [[ra, dec], ...]; edges are straight lines in RA and Dec, as in the OSSOS survey files
circle   ra, dec, radius (degrees)
zone     dec [low, high], optional ra [low, high], and optional limits on galactic latitude (gal_lat_min,
         gal_lat_max, both on |b|) and ecliptic latitude (ecl_lat_min, ecl_lat_max, signed)
healpix  nside, pixels (ring order, ICRS)
"""
import numpy as np
from . import healpix

GALACTIC_POLE = 192.85948, 27.12825
ECLIPTIC_POLE = 270., 66.560709


def unit(ra, dec):
    ra, dec = np.radians(ra), np.radians(dec)
    return np.stack([np.cos(dec) * np.cos(ra), np.cos(dec) * np.sin(ra), np.sin(dec)], -1)


def latitude(ra, dec, pole):
    return np.degrees(np.arcsin(np.clip(unit(ra, dec) @ unit(*pole), -1, 1)))


def wrap(ra, about):
    return (np.asarray(ra, float) - about + 180) % 360 - 180


def holds(shape, ra, dec):
    """Which of these places are inside the shape."""
    ra, dec = np.atleast_1d(np.asarray(ra, float)), np.atleast_1d(np.asarray(dec, float))
    kind = shape["type"]
    if kind == "circle":
        return unit(ra, dec) @ unit(shape["ra"], shape["dec"]) >= np.cos(np.radians(shape["radius"]))
    if kind == "healpix":
        return np.isin(healpix.ang2pix(shape["nside"], ra, dec), shape["pixels"])
    if kind == "polygon":
        p = np.asarray(shape["points"], float)
        px, x = wrap(p[:, 0], p[0, 0]), wrap(ra, p[0, 0])
        inside = np.zeros(len(x), bool)
        for (x1, y1), (x2, y2) in zip(np.column_stack((px, p[:, 1])), np.roll(np.column_stack((px, p[:, 1])), -1, 0)):
            if y1 != y2:
                inside ^= ((y1 > dec) != (y2 > dec)) & (x < (x2 - x1) * (dec - y1) / (y2 - y1) + x1)
        return inside
    if kind == "zone":
        low, high = shape.get("dec", (-90, 90))
        ok = (dec >= low) & (dec <= high)
        if "ra" in shape:
            a, b = shape["ra"]
            ok &= (ra - a) % 360 <= (b - a if b - a == 360 else (b - a) % 360)
        if "gal_lat_min" in shape or "gal_lat_max" in shape:
            b = np.abs(latitude(ra, dec, GALACTIC_POLE))
            ok &= (b >= shape.get("gal_lat_min", 0)) & (b <= shape.get("gal_lat_max", 90))
        if "ecl_lat_min" in shape or "ecl_lat_max" in shape:
            e = latitude(ra, dec, ECLIPTIC_POLE)
            ok &= (e >= shape.get("ecl_lat_min", -90)) & (e <= shape.get("ecl_lat_max", 90))
        return ok
    raise ValueError(f"unknown shape type {kind!r}")


def around(shape):
    """A centre and radius that enclose the shape, or None when it can span the sky."""
    kind = shape["type"]
    if kind == "circle":
        return shape["ra"], shape["dec"], shape["radius"]
    if kind == "polygon":
        p = np.asarray(shape["points"], float)
        x = wrap(p[:, 0], p[0, 0])
        ra, dec = p[0, 0] + (x.min() + x.max()) / 2, (p[:, 1].min() + p[:, 1].max()) / 2
        # edges follow RA/Dec lines, so test the bounding box and not only the corners
        dx, dy = np.linspace(x.min(), x.max(), 9) + p[0, 0], np.linspace(p[:, 1].min(), p[:, 1].max(), 9)
        box = np.stack(np.meshgrid(dx, dy), -1).reshape(-1, 2)
        return ra % 360, dec, float(np.degrees(np.arccos(np.clip(unit(*box.T) @ unit(ra, dec), -1, 1))).max())
    if kind == "healpix" and len(shape["pixels"]) == 1:
        ra, dec = healpix.pix2ang(shape["nside"], shape["pixels"][0])
        return float(ra), float(dec), 75 / shape["nside"]
    return None


def pixels(shape, nside):
    """HEALPix pixels whose centres are inside. Empty when the shape slips between the centres."""
    c = around(shape)
    p = np.arange(12 * nside**2) if c is None else healpix.near(nside, *c)
    return np.unique(p[holds(shape, *healpix.pix2ang(nside, p))])


def check(shape):
    """Raise ValueError with a plain reason when a submitted shape cannot be used."""
    if not isinstance(shape, dict) or shape.get("type") not in ("polygon", "circle", "zone", "healpix"):
        raise ValueError("shape.type must be polygon, circle, zone or healpix")
    number = lambda v, low, high, name: None if isinstance(v, (int, float)) and not isinstance(v, bool) and low <= v <= high else _bad(f"{name} must be a number from {low} to {high}")
    kind = shape["type"]
    if kind == "circle":
        number(shape.get("ra"), 0, 360, "ra"), number(shape.get("dec"), -90, 90, "dec"), number(shape.get("radius"), 1e-3, 90, "radius")
    elif kind == "polygon":
        p = shape.get("points")
        if not isinstance(p, list) or not 3 <= len(p) <= 500 or any(not isinstance(q, (list, tuple)) or len(q) != 2 for q in p):
            _bad("points must be 3 to 500 [ra, dec] pairs")
        for q in p:
            number(q[0], 0, 360, "ra"), number(q[1], -89, 89, "dec")
        if np.ptp(wrap([q[0] for q in p], p[0][0])) >= 170:
            _bad("a polygon may span at most 170 degrees of RA; use a zone or split it")
    elif kind == "zone":
        extra = set(shape) - {"type", "dec", "ra", "gal_lat_min", "gal_lat_max", "ecl_lat_min", "ecl_lat_max"}
        if extra:
            _bad(f"unknown zone fields: {', '.join(sorted(extra))}")
        for name, limit in (("dec", 90), ("ra", 360)):
            if name in shape:
                v = shape[name]
                if not isinstance(v, (list, tuple)) or len(v) != 2:
                    _bad(f"{name} must be [low, high]")
                for x in v:
                    number(x, -limit if name == "dec" else 0, limit, name)
        for name in set(shape) & {"gal_lat_min", "gal_lat_max", "ecl_lat_min", "ecl_lat_max"}:
            number(shape[name], -90, 90, name)
    else:
        nside, p = shape.get("nside"), shape.get("pixels")
        if nside not in (1, 2, 4, 8, 16, 32, 64, 128, 256):
            _bad("nside must be a power of two up to 256")
        if not isinstance(p, list) or not 1 <= len(p) <= 50000 or any(not isinstance(x, int) or not 0 <= x < 12 * nside**2 for x in p):
            _bad("pixels must be 1 to 50,000 ring-order pixel numbers for this nside")
    return shape


def _bad(why):
    raise ValueError(why)
