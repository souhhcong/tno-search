"""Blind tests: synthetic data with hidden moving bodies, to measure the depth a search method really reaches.

catalogue  detections from ten visits on five nights, to be linked into bodies
images     sixteen exposures of one small field in one night, to be searched for faint movers

Everything is made from a secret seed, so only the seed is stored and the answers are rebuilt when a test is graded.
Positions are geocentric ICRS with light travel time; bodies move under the Sun's gravity alone.
"""
import io
from math import comb

import erfa
import numpy as np

from .shapes import unit

GM = .00029591220828559115      # Sun, au^3 / day^2
LIGHT = 173.1446                # au / day
TILT = np.radians(23.4392911)
BODIES = 40
NIGHTS = (0, 1, 4, 29, 31)
FRAMES, SIDE, SCALE, FWHM, NOISE = 16, 512, .4, 1.1, 20.
TESTS = dict(catalogue="detections to link", images="pixels to search")


def earth(mjd):
    """Heliocentric Earth, ICRS, au."""
    helio, _ = erfa.epv00(2400000.5, np.asarray(mjd, float))
    return np.asarray(helio["p"])


def opposition(ra, dec):
    days = np.arange(60676, 61041.)         # 2025
    return float(days[np.argmax(earth(days) @ unit(ra, dec))])


def bodies(r, ra, dec, spread, au, m95, mjd):
    """Position and velocity at mjd of BODIES made-up objects, and their r magnitudes."""
    a = np.radians(r.uniform(0, 360, BODIES))
    s = spread * np.sqrt(r.uniform(0, 1, BODIES))
    y = dec + s * np.sin(a)
    u = unit(ra + s * np.cos(a) / np.cos(np.radians(y)), y)
    distance = np.exp(r.uniform(np.log(au[0]), np.log(au[1]), BODIES))
    e = earth(mjd)
    along = u @ e
    rho = -along + np.sqrt(along**2 - e @ e + distance**2)
    p = e + rho[:, None] * u
    out = p / np.linalg.norm(p, axis=1)[:, None]
    pole = np.array([0, -np.sin(TILT), np.cos(TILT)])
    east = np.cross(pole, out)
    east /= np.linalg.norm(east, axis=1)[:, None]
    north = np.cross(out, east)
    i = np.radians(r.normal(0, 18, BODIES))[:, None]
    speed = np.sqrt(GM / distance)[:, None]
    v = speed * (r.uniform(.75, 1.2, (BODIES, 1)) * (np.cos(i) * east + np.sin(i) * north) + r.normal(0, .15, (BODIES, 1)) * out)
    return p, v, np.sort(r.uniform(m95 - 2, m95 + .6, BODIES))


def sky(p, v, start, times):
    """RA, Dec of every body at every time: arrays [time, body]."""
    ra, dec = [], []
    for t in times:
        e, light = earth(t), 0
        for _ in range(3):
            q, w, dt = p.copy(), v.copy(), t - light - start
            steps = max(1, int(np.ceil(np.abs(dt).max() / 2)))
            h = np.broadcast_to(np.asarray(dt / steps, float).reshape(-1, 1), (len(p), 1))
            pull = lambda x: -GM * x / np.linalg.norm(x, axis=1)[:, None]**3
            for _ in range(steps):
                w = w + h / 2 * pull(q)
                q = q + h * w
                w = w + h / 2 * pull(q)
            d = q - e
            light = np.linalg.norm(d, axis=1) / LIGHT
        ra.append(np.degrees(np.arctan2(d[:, 1], d[:, 0])) % 360)
        dec.append(np.degrees(np.arcsin(d[:, 2] / np.linalg.norm(d, axis=1))))
    return np.array(ra), np.array(dec)


def scene(test):
    r = np.random.default_rng(int(test["seed"], 16))
    ra, dec, m95 = test["ra"], test["dec"], test["m95"]
    start = opposition(ra, dec)
    if test["kind"] == "catalogue":
        times = np.concatenate([[n, n + 1.2 / 24] for n in NIGHTS]) + start - 15 + np.repeat(r.uniform(-.05, .05, len(NIGHTS)), 2)
        spread = .85
    else:
        times = start + np.linspace(0, 5 / 24, FRAMES)
        spread = SIDE * SCALE / 3600 * .42
    p, v, mag = bodies(r, ra, dec, spread, test["au"], m95, times.mean())
    return r, times, *sky(p, v, times.mean(), times), mag


def catalogue(test):
    """Rows (id, visit, mjd, ra, dec, mag) and the body behind each row, -1 for none."""
    r, times, ra, dec, mag = scene(test)
    ra0, dec0, m50, radius = test["ra"], test["dec"], test["m95"] + .6, 1.
    area, rows = np.pi * radius**2, []
    def disc(n):
        a, s = r.uniform(0, 2 * np.pi, n), radius * np.sqrt(r.uniform(0, 1, n))
        y = dec0 + s * np.sin(a)
        return (ra0 + s * np.cos(a) / np.cos(np.radians(y))) % 360, y
    seen = lambda m: r.uniform(size=np.shape(m)) < 1 / (1 + np.exp((m - m50) / .15))
    faint = lambda n: m50 - .2 - r.exponential(.6, n)
    static, static_mag = np.array(disc(int(50 * area))), faint(int(50 * area))
    n_ast = int(40 * area)
    for k in range(len(times)):
        def add(x, y, m, who):
            n = len(x)
            rows.append(np.column_stack((np.full(n, k), np.full(n, times[k]), (x + r.normal(0, .1, n) / 3600 / np.cos(np.radians(dec0))) % 360, y + r.normal(0, .1, n) / 3600, m + r.normal(0, .08, n), who)))
        ok = seen(mag)
        add(ra[k][ok], dec[k][ok], mag[ok], np.flatnonzero(ok))
        n = r.poisson(120 * area)
        add(*disc(n), faint(n), np.full(n, -1))
        blink = r.uniform(size=len(static_mag)) < .4
        add(*static[:, blink], static_mag[blink], np.full(blink.sum(), -1))
        if k % 2 == 0:                       # asteroids: the same ones in both visits of a night, new ones the next night
            ast, ast_mag = np.array(disc(n_ast)), faint(n_ast)
            speed, angle = r.uniform(20, 45, n_ast), r.normal(np.pi + .4, .3, n_ast)
        hours = (times[k] - times[k - k % 2]) * 24
        ok = seen(ast_mag)
        add((ast[0] + speed * np.cos(angle) * hours / 3600 / np.cos(np.radians(dec0)))[ok] % 360, (ast[1] + speed * np.sin(angle) * hours / 3600)[ok], ast_mag[ok], np.full(ok.sum(), -1))
    rows = np.concatenate(rows)
    rows = rows[r.permutation(len(rows))]
    rows = rows[np.argsort(rows[:, 0], kind="stable")]
    return rows[:, :5], rows[:, 5].astype(int), mag


def catalogue_csv(test):
    rows, *_ = catalogue(test)
    return "id,visit,mjd,ra,dec,mag_r\n" + "".join(f"{i},{int(v)},{t:.6f},{a:.6f},{d:.6f},{m:.2f}\n" for i, (v, t, a, d, m) in enumerate(rows))


def zero_point(m95):
    """Counts scale so that a body at m95 has S/N 9 when all frames are added along its path."""
    s = FWHM / SCALE / 2.3548
    flux = 9 / np.sqrt(FRAMES) * NOISE * np.sqrt(4 * np.pi) * s
    return m95 + 2.5 * np.log10(flux)


def to_pixels(ra, dec, ra0, dec0):
    """Gnomonic projection, east to the left; 0-based pixel centres."""
    a, d, d0 = np.radians(ra - ra0), np.radians(dec), np.radians(dec0)
    c = np.sin(d0) * np.sin(d) + np.cos(d0) * np.cos(d) * np.cos(a)
    x, y = np.cos(d) * np.sin(a) / c, (np.cos(d0) * np.sin(d) - np.sin(d0) * np.cos(d) * np.cos(a)) / c
    k = 3600 / SCALE
    return (SIDE - 1) / 2 - np.degrees(x) * k, (SIDE - 1) / 2 + np.degrees(y) * k


def images(test):
    r, times, ra, dec, mag = scene(test)
    zero, s = zero_point(test["m95"]), FWHM / SCALE / 2.3548
    def paint(frame, x, y, flux):
        for a, b, f in zip(x, y, flux):
            i, j = int(round(a)), int(round(b))
            h = 12
            yy, xx = np.mgrid[max(0, j - h):min(SIDE, j + h + 1), max(0, i - h):min(SIDE, i + h + 1)]
            if yy.size:
                frame[yy, xx] += f / (2 * np.pi * s**2) * np.exp(-((xx - a)**2 + (yy - b)**2) / (2 * s**2))
    stars = np.zeros((SIDE, SIDE))
    n = 120
    paint(stars, r.uniform(0, SIDE, n), r.uniform(0, SIDE, n), 10**(.4 * (zero - r.uniform(test["m95"] - 6, test["m95"] + 1, n))))
    cube = np.empty((FRAMES, SIDE, SIDE), ">i2")
    for k in range(FRAMES):
        frame = stars.copy()
        paint(frame, *to_pixels(ra[k], dec[k], test["ra"], test["dec"]), 10**(.4 * (zero - mag)))
        cube[k] = np.clip(np.round(frame + r.normal(0, NOISE, frame.shape)), -32768, 32767)
    return cube, times, zero, (ra, dec, mag)


def images_fits(test):
    cube, times, zero, _ = images(test)
    c = SCALE / 3600
    cards = [("SIMPLE", True), ("BITPIX", 16), ("NAXIS", 3), ("NAXIS1", SIDE), ("NAXIS2", SIDE), ("NAXIS3", FRAMES), ("WCSAXES", 2),
             ("CTYPE1", "RA---TAN"), ("CTYPE2", "DEC--TAN"), ("CRVAL1", test["ra"]), ("CRVAL2", test["dec"]), ("CRPIX1", (SIDE + 1) / 2), ("CRPIX2", (SIDE + 1) / 2),
             ("CDELT1", -c), ("CDELT2", c), ("CUNIT1", "deg"), ("CUNIT2", "deg"), ("RADESYS", "ICRS"), ("ZEROPNT", round(zero, 4)), ("FWHM", FWHM), ("SKYSIG", NOISE),
             *((f"MJD{k:04d}", round(float(t), 6)) for k, t in enumerate(times))]
    def card(key, v):
        text = "T" if v is True else f"'{v:<8}'".ljust(20) if isinstance(v, str) else str(v) if isinstance(v, int) else repr(float(v))
        return f"{key:<8}= {text:>20}".ljust(80)
    head = "".join(card(*x) for x in cards) + f"{'END':<80}"
    out = io.BytesIO()
    out.write(head.ljust(-(-len(head) // 2880) * 2880).encode())
    out.write(cube.tobytes())
    out.write(b"\0" * (-cube.nbytes % 2880))
    return out.getvalue()


def match(test, answer):
    """(which bodies were found, their magnitudes, number of wrong answers)."""
    found = np.zeros(BODIES, bool)
    if test["kind"] == "catalogue":
        _, who, mag = catalogue(test)
        wrong = 0
        for link in answer:
            ids = np.unique(np.asarray(link, int))
            ids = ids[(ids >= 0) & (ids < len(who))]
            names, n = np.unique(who[ids][who[ids] >= 0], return_counts=True)
            if len(n) and n.max() >= 3 and n.max() >= .75 * len(set(link)):
                found[names[n.argmax()]] = True
            else:
                wrong += 1
        return found, mag, wrong
    _, _, ra, dec, mag = scene(test)
    wrong = 0
    for a in np.asarray(answer, float).reshape(-1, 4):
        sep = [np.hypot((a[2 * j] - ra[k] + 180) % 360 - 180, 0) * np.cos(np.radians(dec[k])) for j, k in ((0, 0), (1, -1))]
        off = [np.hypot(sep[j], a[2 * j + 1] - dec[k]) * 3600 for j, k in ((0, 0), (1, -1))]
        worst = np.maximum(*off)
        if worst.min() <= 1.5:
            found[worst.argmin()] = True
        else:
            wrong += 1
    return found, mag, wrong


def grade(test, answer):
    found, mag, wrong = match(test, answer)
    bright = mag <= test["m95"]
    n, got = int(bright.sum()), int(found[bright].sum())
    chance = np.cumsum([comb(n, k) * .95**k * .05**(n - k) for k in range(n + 1)])
    needed = int(np.argmax(chance > .05))           # a method that really finds 95% falls short one time in twenty at most
    allowed = max(2, int(.1 * (found.sum() + wrong)))
    m50, top = np.arange(test["m95"] - 2.5, test["m95"] + 1.01, .05), np.arange(.05, 1.001, .05)
    p = np.clip(top[:, None, None] / (1 + np.exp((mag - m50[None, :, None]) / .15)), .005, .995)
    like = np.where(found, np.log(p), np.log1p(-p)).sum(-1)
    a, b = np.unravel_index(like.argmax(), like.shape)
    return dict(passed=got >= needed and wrong <= allowed, claimed_r95=round(test["m95"], 2), bodies_to_claimed_depth=n, found_to_claimed_depth=got, needed=needed,
                found_fainter=int(found[~bright].sum()), fainter=int((~bright).sum()), wrong=wrong, wrong_allowed=allowed,
                measured_r50=round(float(m50[b]), 2) if found.any() else None, measured_peak=round(float(top[a]), 2) if found.any() else 0.)
