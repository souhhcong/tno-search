"""Exploratory X2 short-window discovery on small, registered matched-filter cutouts."""
import argparse
import json
from pathlib import Path
from tempfile import mkdtemp

import numpy as np
from astropy.coordinates import get_body_barycentric
from astropy.time import Time
from scipy.ndimage import map_coordinates, maximum_filter

OUT = Path(__file__).resolve().parents[2] / "data/x2_shortstack"
BANDS = ((200, 300, 4), (300, 400, 8), (400, 500, 16), (500, 800, 28))
K = 0.01720209895  # Gaussian gravitational constant, AU and days
ASEC = 180 * 3600 / np.pi
OB = np.deg2rad(23.43928)
POLE = np.array([0, -np.sin(OB), np.cos(OB)])


def observer(mjd):
    t = Time(mjd, format="mjd", scale="utc")
    return (get_body_barycentric("earth", t)-get_body_barycentric("sun", t)).xyz.value.T


def basis(ra, dec):
    a, d = np.deg2rad([ra, dec])
    u = np.array([np.cos(d)*np.cos(a), np.cos(d)*np.sin(a), np.sin(d)])
    east = np.array([-np.sin(a), np.cos(a), 0])
    return u, np.stack((east, np.cross(u, east)))


def templates(t, earth, center, axes, lo, hi):
    """Predicted TAN offsets relative to the window midpoint, in arcseconds.
    Last observer vector is at the midpoint. Distance is heliocentric.
    """
    half = np.ptp(t)/2
    steps = max(1, int(np.ceil((1/lo-1/hi)*ASEC*K*half/0.2)))
    dot = earth[-1] @ center
    for inv in np.linspace(1/lo, 1/hi, steps+1):
        r = 1/inv
        rho = np.sqrt(r*r-earth[-1]@earth[-1]+dot*dot)-dot
        start = earth[-1] + rho*center
        unit = start/r
        pro = np.cross(POLE, unit)
        pro /= np.linalg.norm(pro)
        north = np.cross(unit, pro)
        for side in (-1, 0, 1):
            # Same transverse components as the cadence design. No radial fit here.
            v = K/r*(np.sqrt(400-40000/425)*pro +
                     side*2/3*np.sqrt(320)*np.sin(np.deg2rad(15))*north)
            ray = start + t[:, None]*v - earth[:-1]
            yield r, side, ASEC*(ray@axes.T)/(ray@center)[:, None]


def windows(mjd, night, span):
    for i, first in enumerate(mjd):
        j = np.searchsorted(mjd, first+span, side="right")
        if j-i >= 7 and np.unique(night[i:j]).size >= 3:
            yield slice(i, j)


def stack(psi, phi, nights, xy, motion):
    """Interpolate matched filter maps. Reject partial mask interpolation."""
    num, den, hits, count = np.zeros((4, *xy.shape[1:]))
    for j, delta in enumerate(motion):
        if j == 0 or nights[j] != nights[j-1]:
            seen = np.zeros_like(num, dtype=bool)
        coords = (xy + delta[:, None, None])[::-1]
        p = map_coordinates(psi[j], coords, order=1, cval=np.nan)
        f = map_coordinates(phi[j], coords, order=1, cval=np.nan)
        good = np.isfinite(p) & np.isfinite(f) & (f > 0)
        num[good] += p[good]
        den[good] += f[good]
        hits += good
        count += good & ~seen
        seen |= good
    score = np.full_like(num, -np.inf)
    np.divide(num, np.sqrt(den), out=score, where=(hits >= 7) & (count >= 3))
    return score, hits, count


def search(path, radius, threshold, bands=BANDS):
    with np.load(path, allow_pickle=False) as z:
        t, night = [np.asarray(z[k], float) for k in ("mjd", "night")]
        if "psi" in z and "phi" in z:
            p, f = [np.asarray(z[k], float) for k in ("psi", "phi")]
        else:
            from maps import matched
            p, f = matched(z["images"], z["ivar"], z["psfs"])
        ra, dec, pix = [float(z[k]) for k in ("ra", "dec", "pix")]
    if (p.ndim != 3 or p.shape != f.shape or t.shape != night.shape or
            t.shape != (len(p),) or not len(t) or not np.isfinite(t).all() or
            not np.isfinite(night).all() or np.any(np.diff(t)<0) or np.any(np.diff(night)<0)
            or not np.isfinite([ra, dec, pix, threshold]).all() or pix<=0 or radius<0
            or abs(dec)>90 or min(p.shape[1:])<2*radius+1):
        raise ValueError("Invalid geometry, exposure order or map dimensions")
    bad = ~np.isfinite(p) | ~np.isfinite(f) | (f<=0)
    p[bad] = f[bad] = np.nan
    u, axes = basis(ra, dec)
    if abs(u@POLE)>np.sin(np.deg2rad(16)):
        raise ValueError("Cutout outside the X2 band")
    earth = observer(t)
    y, x = np.indices((2*radius+1,)*2)
    xy = np.stack((x-radius+p.shape[2]//2, y-radius+p.shape[1]//2))
    candidates = []
    trials = eligible = scanned = 0
    for lo, hi, span in bands:
        for sl in windows(t, night, span):
            eligible += 1
            mid = (t[sl][0]+t[sl][-1])/2
            obs = observer([mid])[0]
            if u@obs < np.linalg.norm(obs)*np.cos(np.deg2rad(30)):
                continue
            scanned += 1
            best = np.full(x.shape, -np.inf)
            record = np.zeros((4,*x.shape))
            for r, side, delta in templates(t[sl]-mid, np.vstack((earth[sl], obs)), u, axes, lo, hi):
                trials += 1
                score, hits, nights = stack(p[sl], f[sl], night[sl], xy, delta/pix)
                better = score > best
                best[better] = score[better]
                record[0,better] = r
                record[1,better] = side
                record[2,better] = hits[better]
                record[3,better] = nights[better]
            peaks = (best >= threshold) & (best == maximum_filter(best, size=5))
            for a, b in zip(*np.where(peaks)):
                r, side, hits, nights = record[:,a,b]
                candidates.append(dict(score=float(best[a,b]), mid_mjd=float(mid),
                    x=int(xy[0,a,b]), y=int(xy[1,a,b]), au=float(r), side=int(side),
                    exposures=int(hits), nights=int(nights), span_limit=span,
                    rows=[int(sl.start),int(sl.stop)]))
    return dict(prototype="x2_shortstack", exploratory=True, threshold=threshold,
                radius=radius, eligible_windows=eligible, scanned_windows=scanned,
                motion_trials=trials, candidates=sorted(candidates,key=lambda c:-c["score"]))


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("maps", type=Path)
    ap.add_argument("--device", choices=["cpu"], required=True)
    ap.add_argument("--radius", type=int, default=12)
    ap.add_argument("--threshold", type=float, default=8)
    args = ap.parse_args()
    result = search(args.maps, args.radius, args.threshold)
    result["input"] = str(args.maps.resolve())
    OUT.mkdir(parents=True, exist_ok=True)
    path = Path(mkdtemp(prefix="run_", dir=OUT)) / "peaks.json"
    path.write_text(json.dumps(result, indent=2, allow_nan=False)+"\n")
    print(path, result["motion_trials"], "trials,", len(result["candidates"]), "peaks")
    if result["candidates"]:
        print(result["candidates"][0])


if __name__ == "__main__":
    main()
