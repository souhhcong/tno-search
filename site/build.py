"""Build site/index.html from the saved search results.

Only field-level totals and published field centres go into the page. Candidate positions, scores and
tiles with detections are never read into it. Run from the project root:

    .venv/bin/python -B site/build.py
"""
import base64, io, json, sys
from pathlib import Path

import numpy as np
from astropy import units as u
from astropy.coordinates import GeocentricTrueEcliptic, SkyCoord
from astropy.io import fits
from astropy_healpix import HEALPix
from PIL import Image

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
sys.path.insert(0, str(ROOT/"scripts"))
from known_query import ccd_wcs
rd = lambda p: json.loads((ROOT/p).read_text())

# Official DES supernova field centres (same values as scripts/decam_single_season/overnight/plan.py and field_search.py).
# E2 is reserved: only its published centre is used here.
CENTRES = dict(x1=(34.4757, -4.9295), x2=(35.6645, -6.4121), x3=(36.45, -4.6), s1=(42.82, 0.), s2=(41.1944, -.9884),
               c1=(54.2743, -27.1116), c2=(54.2743, -29.0884), c3=(52.6484, -28.1), e1=(7.8744, -43.0096))
E2 = (9.5, -43.998)
NINE = "data/attic/p9_coverage/oklo_map/planning-sky-20261201.fits"
TOP = .06                    # % per deg2 at full colour, the same for both planets
level = lambda d: round(float(d/TOP), 2)           # linear, like Oklo's own picture of this model
E1_TESTS = [158, 224]        # two pilot tiles, PROGRESS.md


CELL = .005                  # deg, grid for the coverage outlines
NIGHTS = 5                   # nights of images the search needs (MIN_NIGHTS in scripts/common/field_search.py)


def outline(mask):
    """Closed outlines of the True cells, as corner indices with straight runs merged."""
    m = np.pad(mask, 1)
    nxt = {}
    for y, x in np.argwhere(m):           # edges run with the filled cell on the left
        for side, a, b in (((y - 1, x), (x, y), (x + 1, y)), ((y, x + 1), (x + 1, y), (x + 1, y + 1)),
                           ((y + 1, x), (x + 1, y + 1), (x, y + 1)), ((y, x - 1), (x, y + 1), (x, y))):
            if not m[side]:
                nxt.setdefault(a, []).append(b)
    loops = []
    while nxt:
        start = p = next(iter(nxt))
        loop = []
        while True:
            q = nxt[p].pop()
            if not nxt[p]:
                del nxt[p]
            loop.append(p)
            p = q
            if p == start:
                break
        n = len(loop)
        keep = [loop[i] for i in range(n) if (loop[i][0] - loop[i-1][0])*(loop[(i+1) % n][1] - loop[i][1])
                != (loop[i][1] - loop[i-1][1])*(loop[(i+1) % n][0] - loop[i][0])]
        loops.append([int(v) - 1 for c in keep for v in c])
    return loops


def coverage(name, ra0, dec0, tiles):
    """Sky with enough nights inside the searched tiles, from the detector corners in the image headers.

    Coordinates are degrees east (times cos Dec) and north of the field centre."""
    raw = ROOT/("data/decam_single_season/v5/e1/raw" if name == "e1" else f"data/decam_single_season/overnight/{name}/plan")
    ax = np.arange(-1.4, 1.4, CELL) + CELL/2
    gx, gy = np.meshgrid(ax, ax)
    nights = {}
    for key, im, *_ in json.loads((raw/"plan.json").read_text()):
        m = nights.setdefault(int(im["mjd_obs"] - .625), np.zeros(gx.shape, bool))
        for h in json.loads((raw/f"{key}_hdr.json").read_text())[1:]:
            w, nx, ny = ccd_wcs(h)
            ra, dec = w.all_pix2world([0, nx, nx, 0], [0, 0, ny, ny], 0)
            x, y = ((ra - ra0 + 180) % 360 - 180)*np.cos(np.radians(dec)), dec - dec0
            i0, i1 = np.searchsorted(ax, [x.min(), x.max()])
            j0, j1 = np.searchsorted(ax, [y.min(), y.max()])
            sub = (slice(j0, j1), slice(i0, i1))
            cross = [(x[(k+1) % 4] - x[k])*(gy[sub] - y[k]) - (y[(k+1) % 4] - y[k])*(gx[sub] - x[k]) for k in range(4)]
            m[sub] |= np.all([c > 0 for c in cross], 0) | np.all([c < 0 for c in cross], 0)
    good = sum(n.astype(int) for n in nights.values()) >= NIGHTS
    inside = np.zeros(gx.shape, bool)
    for i, j, ok in tiles:
        if ok:
            inside |= (abs(gx - i/6) <= 1/12) & (abs(gy - j/6) <= 1/12)
    good &= inside
    return outline(good), good.sum()*CELL**2


def fields():
    out = []
    for name, (ra, dec) in CENTRES.items():
        root = Path("data/common/field_runs/e1") if name == "e1" else Path("data/decam_single_season/overnight")/name/"field"
        s = rd(root/"summary.json")
        bad = {t for t, _ in s["failed"]}
        tiles = [[t["i"], t["j"], int(t["name"] not in bad)] for t in rd(root/"layout.json")]
        assert sum(t[2] for t in tiles) == s["searched"], name
        if name == "e1":
            tests = E1_TESTS
        else:
            p, = (ROOT/f"data/decam_single_season/overnight/{name}/injection").glob("*/seed_*/evaluation_wide_nightly_fakes120.json")
            r = json.loads(p.read_text())["recovery"]
            tests = [sum(x["recovered"] for x in r), len(r)]
        cover, area = coverage(name, ra, dec, tiles)
        assert abs(area/s["area_deg2"] - 1) < .03, (name, area, s["area_deg2"])
        print(name, "outline %.2f deg2, recorded %.2f," % (area, s["area_deg2"]), len(cover), "loops", sum(map(len, cover))//2, "corners")
        out.append(dict(id=name.upper(), ra=ra, dec=dec, area=s["area_deg2"], tiles=tiles, tests=tests, cover=cover))
    out.append(dict(id="E2", ra=E2[0], dec=E2[1], reserved=True, tiles=[]))
    return out


def planet_x2(fs):
    """Where Planet X2 could be, from the orbits preferred by Lykawka, Bernardinelli & Horner (2026, arXiv:2611.39197).

    They give no sky position. We take q = 200 au, a = 350-500 au, every tilt from 1 to 15 deg equally likely, and
    random orbit directions and times. The chance per deg2 then depends only on ecliptic latitude."""
    tilt = np.radians(np.linspace(1, 15, 2801))
    edges = np.linspace(-15, 15, 31)
    cdf = np.array([np.mean(.5 + np.arcsin(np.clip(np.sin(b)/np.sin(tilt), -1, 1))/np.pi) for b in np.radians(edges)])
    per_deg2 = np.diff(cdf)/(2*np.pi*np.diff(np.sin(np.radians(edges)))*(180/np.pi)**2)*100
    assert abs(cdf[-1] - cdf[0] - 1) < 1e-9
    step = 5
    cells = []
    for lo, d in zip(edges, per_deg2):
        lon = np.arange(0, 360, step)
        q = SkyCoord(lon=np.c_[lon, lon + step, lon + step, lon]*u.deg, lat=np.broadcast_to([lo, lo, lo + 1, lo + 1], (len(lon), 4))*u.deg,
                     frame=GeocentricTrueEcliptic()).icrs
        ra, dec = q.ra.deg, q.dec.deg
        ra = ra[:, :1] + (ra - ra[:, :1] + 180) % 360 - 180
        cells += [[level(d), *np.round(np.c_[x, y], 2).ravel().tolist()] for x, y in zip(ra, dec)]
    inside, chance = {}, 0.
    for f in fs:
        good = [(f["ra"] + i/6/np.cos(np.radians(f["dec"] + j/6)), f["dec"] + j/6) for i, j, ok in f["tiles"] if ok]
        if good:
            lat = SkyCoord(good, unit="deg").transform_to(GeocentricTrueEcliptic()).lat.deg
            hit = np.abs(lat) < 15
            if hit.any():
                inside[f["id"]] = int(hit.sum())
            chance += per_deg2[np.floor(lat[hit] + 15).astype(int)].sum()*f["area"]/len(good)
    # share of its time spent beyond 250 au, where the search starts
    far = []
    for a in (350, 500):
        e = 1 - 200/a
        E = np.arccos((1 - 250/a)/e)
        far.append(round(float(1 - (E - e*np.sin(E))/np.pi)*100))
    assert per_deg2.max() < TOP
    return dict(cells=cells, inside=inside, chance=float(f"{chance:.1g}"), far=far)


def planet_nine(fs):
    """Oklo's full Planet Nine model (MIX_PROB, 1 December 2026), after the ZTF, DES and Pan-STARRS searches.

    Source: https://oklo.org/planet-nine/coordination/planning-sky-20261201.fits"""
    with fits.open(ROOT/NINE) as h:
        t = h[1]
        assert (t.header["NSIDE"], t.header["ORDERING"], t.header["COORDSYS"]) == (32, "RING", "C")
        p = np.asarray(t.data["MIX_PROB"], float)
    assert abs(p.sum() - 1) < 1e-6
    hp = HEALPix(32, "ring")
    per_deg2 = p/hp.pixel_area.to_value(u.deg**2)*100
    assert per_deg2.max() < TOP
    show = np.flatnonzero(per_deg2 > TOP*.005)            # the rest is too faint to see; it still counts below
    lon, lat = (x.to_value(u.deg) for x in hp.boundaries_lonlat(show, 1))
    ra = hp.healpix_to_lonlat(show)[0].to_value(u.deg)[:, None]
    lon = ra + (lon - ra + 180) % 360 - 180
    cells = [[level(d), *np.round(np.c_[a, b], 1).ravel().tolist()] for d, a, b in zip(per_deg2[show], lon, lat)]
    chance = {}
    for f in fs:
        good = np.array([(f["ra"] + i/6/np.cos(np.radians(f["dec"] + j/6)), f["dec"] + j/6) for i, j, ok in f["tiles"] if ok])
        if len(good):
            chance[f["id"]] = float(per_deg2[hp.lonlat_to_healpix(good[:, 0]*u.deg, good[:, 1]*u.deg)].mean()*f["area"])
    print("planet nine: drawn cells hold %.2f%%, chance per field %s" % (p[show].sum()*100, {k: f"{v:.2g}" for k, v in chance.items()}))
    return dict(cells=cells, chance=float(f"{sum(chance.values()):.1g}"))


def line(c):
    c = c.icrs
    return np.round(np.c_[c.ra.deg, c.dec.deg], 2).tolist()


def planet(n=460):
    """Our own picture: a dark banded planet lit from behind, with a few stars."""
    s = 2
    y, x = np.mgrid[0:n*s, 0:n*s]/(n*s/2) - 1
    R = .70
    r = np.hypot(x, y)/R
    z = np.sqrt(np.clip(1 - r**2, 0, 1))
    lx, ly = np.array([.42, -.91])
    edge = (x*lx + y*ly)/R
    rng = np.random.default_rng(2)
    t = (y*np.cos(.35) + x*np.sin(.35))/R
    band = sum(rng.uniform(.3, 1)/k*np.sin(k*4*t + rng.uniform(0, 6) + .5*np.sin(2*x/R + k)) for k in range(1, 7))
    day = np.clip(edge*1.25 - z*.85 + .12, 0, 1)**1.5
    body = (.035 + .012*band)*(.4 + z) + day*(1 + .10*band)
    rim = np.exp(-((1 - r)/.02)**2)*np.clip(edge + .25, 0, 1)**2
    alpha = np.clip((1 - r)*n*R/2, 0, 1)
    glow = np.exp(-np.clip(r - 1, 0, None)/.07)*np.clip(edge + .1, 0, 1)**2*(r >= 1)
    tint = np.array([.36, .62, 1.])
    im = alpha[..., None]*(np.clip(body, 0, 1)[..., None]*tint + rim[..., None]*np.array([.85, .95, 1.]))
    im += .55*glow[..., None]*tint
    for _ in range(26):
        a, b = rng.uniform(-1, 1, 2)
        if np.hypot(a, b) > R*1.15:
            im += (rng.uniform(.15, .6)*np.exp(-((x - a)**2 + (y - b)**2)/(2*.0028**2)))[..., None]
    fade = np.clip((1 - np.maximum(abs(x), abs(y)))/.12, 0, 1)[..., None]
    im = Image.fromarray((255*np.clip(im*fade, 0, 1)**.85).astype("uint8")).resize((n, n), Image.LANCZOS)
    b = io.BytesIO()
    im.save(b, "JPEG", quality=88)
    return "data:image/jpeg;base64," + base64.b64encode(b.getvalue()).decode()


def test():
    d = rd("data/decam_multi_season/bench/validate_x2_t-03+02/report.json")["detectors"]
    pick = lambda n: d[n]["operating_points"]["far_5"]
    return {k: dict(hits=o["overall"]["hits"], total=o["overall"]["total"], m50=o["m50"],
                    bins=[[b, v["hits"], v["total"]] for b, v in o["by_mag"].items()])
            for k, o in (("one", pick("v10_baseline")), ("three", pick("v13_multiseason")))}


fs = fields()
grid = np.linspace(0, 360, 181)*u.deg
data = dict(fields=fs, cell=CELL, edge=-1.4, top=TOP, x2=planet_x2(fs), nine=planet_nine(fs), test=test(),
            galactic=line(SkyCoord(l=grid, b=0*u.deg, frame="galactic")),
            ecliptic=line(SkyCoord(lon=grid, lat=0*u.deg, frame=GeocentricTrueEcliptic())))
page = (HERE/"template.html").read_text()
page = page.replace("__DATA__", json.dumps(data, separators=(",", ":"))).replace("__PLANET__", planet())
(HERE/"index.html").write_text(page)
print(f"{len(page)/1e3:.0f} KB, {len(fs)-1} fields, {sum(f.get('area', 0) for f in fs):.2f} deg2,",
      sum(t[2] for f in fs for t in f["tiles"]), "tiles", {n: {k: v for k, v in data[n].items() if k != "cells"} for n in ("x2", "nine")})
