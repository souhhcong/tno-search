"""Is a Rubin lead visible in downloaded DECam CCDs? Forced matched-filter photometry along its orbit.

    lead_images.py FOLDER PATCH DISTANCE design    shifted searches and fakes only, the lead stays hidden
    lead_images.py FOLDER PATCH DISTANCE test      the same with fresh shifts, then the lead itself

FOLDER holds plan_new.json (exposures to test), plan.json (exposures used only for subtraction) and
raw/<exposure>_<CCD>_{img,dqm}.fits. PATCH and DISTANCE pick the link in known_catalogue's list.

Each exposure has the same sky from other nights subtracted, in the same band, so stars and galaxies cancel. Many
orbits are drawn from the fit's own errors. Each is scored by its summed signal, weighted by the signal expected
from the Rubin brightness. One exposure adds at most CAP, so a leftover galaxy cannot win alone. The best score is
compared with the same search shifted 8-60 arcsec. The rule is in plans/lead_images_1.md.
"""
import json
import sys
import warnings
from concurrent.futures import ProcessPoolExecutor
from functools import partial
from pathlib import Path

import numpy as np
from astropy.io import fits
from astropy.wcs import WCS
from scipy.ndimage import gaussian_filter, map_coordinates

DRAWS = 1500
SHIFTS = dict(design=(1200, 1), test=(2000, 20261223))  # number, random seed
CAP = 3.0  # most signal one exposure may add
PASS_SHARE, NIGHT_SHARE = 0.0005, 0.01  # of shifted searches allowed to do as well, in all and without the best night
RING = (8.0, 60.0)  # arcsec, how far the shifted searches lie from the predicted path
HALF, STEP = 80.0, 0.263  # arcsec, half-width and pixel of the sky grid around each prediction
BRIGHT = 15.0  # pixels where the other nights show a source this strong are not used
SHARP, BLURRED = 2.6, 3.6  # pixels, common Gaussian width after filtering, for January and for December seeing
R_MAG = 24.4  # Rubin caught it in 10 of 34 r visits, so it is fainter than the 24.1 mean of those detections
FAKE_MAGS = (24.1, 24.4, 24.7)
COLOUR = dict(g=0.5, r=0.0, i=-0.15, z=-0.2)  # magnitude minus r, nearly neutral because Rubin never caught it in i
CLEAR_ZERO = dict(g=25.03, r=25.43, i=25.31, z=24.95)  # one second in a clear sky, from headers that have MAGZPT
warnings.filterwarnings("ignore")


def lead_orbit(patch, distance):
    import pyarrow.compute as pc
    import pyarrow.parquet as pq
    from scripts.rubin import known_catalogue, rubin_backsearch as B, survey_link

    link, = [l for l in json.loads(Path(known_catalogue.OUT).read_text())
             if l["patch"] == patch and l["distance_au"] == distance and not l["rubin_name"]]
    rows = pq.read_table(survey_link.OUT / "input.parquet", columns=["diaSourceId", "midpointMjdTai", "ra", "dec"],
                         filters=pc.field("diaSourceId").isin([int(i) for i in link["ids"]])).to_pylist()
    rows.sort(key=lambda r: r["midpointMjdTai"])
    return B.fit([B.Detection(r["midpointMjdTai"], r["ra"], r["dec"], 0.14, str(r["diaSourceId"])) for r in rows], "cpu")


def paths(fitted, mjds, rng):
    """Sky positions (degrees) of the best orbit and of DRAWS orbits, shape (exposure, 1 + DRAWS)."""
    from scripts.common.rubin_orbit import AS, Observation

    model, frame, orbit = fitted
    epochs = [Observation.make(frame, "W84", float(t), 0.0, 0.0, 0.1, "decam") for t in mjds]
    xy, jac = model.evaluate(orbit.state, epochs)
    steps = np.vstack([np.zeros(6), rng.multivariate_normal(np.zeros(6), orbit.covariance, DRAWS)])
    plane = xy[:, None] + np.einsum("eij,dj->edi", jac, steps)
    rays = np.concatenate([plane / AS, np.ones(plane.shape[:2] + (1,))], axis=2) @ frame
    ra = np.degrees(np.arctan2(rays[..., 1], rays[..., 0])) % 360
    return ra, np.degrees(np.arctan2(rays[..., 2], np.hypot(rays[..., 0], rays[..., 1])))


def load(folder, row):
    """Background-subtracted counts, good pixels, sky coordinates and point-source width of one CCD."""
    stem = Path(folder) / "raw" / f"{row['key']}_{row['ccd']}"
    with fits.open(f"{stem}_img.fits") as h:
        image, head = h[1].data.astype("f4"), h[1].header
    with fits.open(f"{stem}_dqm.fits") as h:
        good = (h[1].data == 0) & np.isfinite(image)
        assert h[1].header["EXTNAME"] == head["EXTNAME"] == row["ccd"]
    return np.where(good, image - np.median(image[good]), 0), good, WCS(head), head["FWHM"] / 2.35482


def grids(job):
    """Point-source counts of one CCD on the sky grid of every exposure, at both common widths."""
    folder, row, centres = job
    image, good, wcs, psf = load(folder, row)
    out = {}
    for width in (SHARP, BLURRED):
        kernel = np.sqrt(max(width**2 - psf**2, 0.01))
        broad = np.sqrt((3 * width)**2 - psf**2)
        cover = gaussian_filter(good.astype("f4"), kernel)
        counts = gaussian_filter(image, kernel) - gaussian_filter(image, broad)
        counts *= 2 * np.pi / (width**-2 - (3 * width)**-2)
        counts[(cover < 0.9) | ~good] = np.nan
        for j, centre in enumerate(centres):
            x, y = grid_pixels(wcs, centre)
            if x.max() > 0 and y.max() > 0 and x.min() < image.shape[1] and y.min() < image.shape[0]:
                out[j, width] = map_coordinates(counts, [y, x], order=1, cval=np.nan).astype("f4")
    return out, psf


def grid_pixels(wcs, centre):
    """Image pixels of the sky grid, interpolated from a coarse exact grid."""
    n = int(2 * HALF / STEP) + 1
    coarse = np.linspace(-HALF, HALF, 17) / 3600
    north, east = np.meshgrid(coarse, coarse, indexing="ij")
    x, y = wcs.all_world2pix(centre[0] + east / np.cos(np.radians(centre[1])), centre[1] + north, 0, quiet=True)
    fine = np.mgrid[0:16:n * 1j, 0:16:n * 1j]
    return [map_coordinates(v, fine, order=3, mode="nearest") for v in (x, y)]


def difference(j, rows, sampled):
    """Exposure j minus the other nights on its own grid, and the flux ratio of each night's image to it."""
    refs = [i for i, r in enumerate(rows) if r["band"] == rows[j]["band"] and r["date"] != rows[j]["date"]]
    blurred = lambda i: sampled[i][1] > SHARP - 0.3
    width = BLURRED if blurred(j) else SHARP
    refs = [i for i in refs if (j, width) in sampled[i][0]]
    if width == SHARP and any(not blurred(i) for i in refs):
        refs = [i for i in refs if not blurred(i)]
    elif any(blurred(i) for i in refs):
        width = BLURRED
    own, total, weights, ratios = sampled[j][0][j, width], 0, 0, {}
    for i in refs:
        other = sampled[i][0][j, width]
        both = np.isfinite(own) & np.isfinite(other)
        if both.mean() < 0.3:
            continue
        bright = both & (other > 10 * mad(other[both])) & (own > 10 * mad(own[both]))
        ratios[i] = float(np.median(own[bright] / other[bright]))
        scaled = other * ratios[i]
        weight = np.isfinite(scaled) / mad(scaled[both])**2
        total, weights = total + weight * np.where(np.isfinite(scaled), scaled, 0), weights + weight
    if not ratios:
        return None
    with np.errstate(invalid="ignore", divide="ignore"):
        fixed = total / weights
    out = own - fixed
    out[fixed * np.sqrt(np.maximum(weights, 1e-30)) > BRIGHT] = np.nan
    if np.isfinite(out).mean() < 0.3:
        return None
    return dict(counts=out, noise=float(mad(out[np.isfinite(out)])), ratios=ratios, own=own, fixed=fixed, width=width * STEP)


def zero_points(heads, diffs):
    """Header zero points, carried by the flux ratios to exposures without one, else the clear-sky value."""
    known = {j: h["MAGZERO"] for j, h in enumerate(heads) if h.get("MAGZERO")}
    links = [(j, i, 2.5 * np.log10(q)) for j, d in enumerate(diffs) if d for i, q in d["ratios"].items()]
    links += [(i, j, -step) for j, i, step in links]
    while new := {j for j, i, _ in links if i in known} - known.keys():
        known |= {j: float(np.median([known[i] + step for k, i, step in links if k == j and i in known])) for j in new}
    return [known[j] if j in known else clear_zero(h) for j, h in enumerate(heads)]


def clear_zero(head):
    """AVSKY / SKYSUB is the CCD's flux unit relative to the whole camera's: some CCDs differ by a factor of two."""
    return CLEAR_ZERO[head["FILTER"][0]] + 2.5 * np.log10(head["EXPTIME"] * head["AVSKY"] / head["SKYSUB"])


def mad(a):
    return 1.4826 * np.median(np.abs(a - np.median(a)))


def signal_at(diff, centre, ra, dec):
    x = (ra - centre[0]) * np.cos(np.radians(centre[1])) * 3600
    y = (dec - centre[1]) * 3600
    return map_coordinates(diff["counts"] / diff["noise"], [(y + HALF) / STEP, (x + HALF) / STEP], order=1, cval=np.nan)


def score(signal, weight):
    """Weighted sum over exposures (first axis) in units of its own noise. Unusable pixels carry no weight."""
    seen = np.isfinite(signal)
    w = weight.reshape(-1, *[1] * (signal.ndim - 1)) * seen
    capped = np.where(seen, np.minimum(signal, CAP), 0)
    return (w * capped).sum(0) / np.maximum(np.sqrt((w**2).sum(0)), 0.5 * np.sqrt((weight**2).sum()))


def shifts(count, rng):
    r, a = rng.uniform(*RING, count), rng.uniform(0, 2 * np.pi, count)
    return np.c_[r * np.cos(a), r * np.sin(a)] / 3600


def signals(field, east=0.0, north=0.0):
    ra, dec = field["ra"], field["dec"]
    return np.stack([signal_at(d, c, ra[j] + east / np.cos(np.radians(dec[j])), dec[j] + north)
                     for j, (d, c) in enumerate(zip(field["diffs"], field["centres"]))])


def summary(field, signal):
    """Best score over the drawn orbits, which orbit it is, and its score without its strongest night."""
    total = score(signal, field["weight"])
    k = int(total.argmax())
    nights = {n: float(score(signal[field["night"] == n, k], field["weight"][field["night"] == n])) for n in set(field["night"])}
    rest = field["night"] != max(nights, key=nights.get)
    return float(total[k]), k, float(score(signal[rest, k], field["weight"][rest]))


def shifted_search(field, job):
    """Summary of one shifted search, empty and then with a fake of each magnitude on orbit `truth`."""
    (east, north), truth = job
    signal = signals(field, east, north)
    ra, dec = field["ra"], field["dec"]
    apart = np.hypot((ra - ra[:, [truth]]) * np.cos(np.radians(dec)), dec - dec[:, [truth]]) * 3600
    source = field["weight"][:, None] * np.exp(-0.5 * (apart / np.array([d["width"] for d in field["diffs"]])[:, None])**2)
    return [summary(field, signal + bright * source)[::2] for bright in [0, *(10**(0.4 * (R_MAG - m)) for m in FAKE_MAGS)]]


def prepare(folder, patch, distance):
    new, old = (json.loads((folder / f).read_text()) for f in ("plan_new.json", "plan.json"))
    rows = new + old
    heads = []
    for r in rows:
        with fits.open(folder / "raw" / f"{r['key']}_{r['ccd']}_img.fits") as h:
            heads.append({k: h[i].header.get(k) for i, ks in ((0, ("MJD-OBS", "EXPTIME", "FILTER", "MAGZERO", "SKYSUB")), (1, ("AVSKY",))) for k in ks})
    mjd = np.array([h["MJD-OBS"] + (h["EXPTIME"] / 2 + 37) / 86400 for h in heads[:len(new)]])
    ra, dec = paths(lead_orbit(patch, distance), mjd, np.random.default_rng(41))
    centres = list(zip(ra[:, 0], dec[:, 0]))
    with ProcessPoolExecutor(6) as pool:
        sampled = list(pool.map(grids, [(folder, r, centres) for r in rows]))
    diffs = [difference(j, rows, sampled) if any(k[0] == j for k in sampled[j][0]) else None for j in range(len(new))]
    zeros = zero_points(heads, diffs + [None] * len(old))
    use = [j for j, d in enumerate(diffs) if d]
    weight = [10**(0.4 * (zeros[j] - R_MAG - COLOUR[rows[j]["band"]])) / diffs[j]["noise"] for j in use]
    return dict(rows=[rows[j] for j in use], diffs=[diffs[j] for j in use], centres=[centres[j] for j in use], ra=ra[use],
                dec=dec[use], weight=np.array(weight), night=np.array([rows[j]["date"] for j in use]))


def compare(field, count, seed):
    """Shifted searches and fakes: arrays of (score, score without the best night), first the empty ones."""
    rng = np.random.default_rng(seed)
    jobs = list(zip(shifts(count, rng), rng.integers(1, DRAWS + 1, count)))
    with ProcessPoolExecutor(8) as pool:
        return np.array(list(pool.map(partial(shifted_search, field), jobs, chunksize=25))).transpose(1, 0, 2)


def passes(found, empty):
    """The frozen rule for (score, score without the best night), given those of the shifted searches."""
    found = np.atleast_2d(found)
    share = lambda k: (empty[:, k] >= found[:, [k]]).mean(1)
    return (share(0) <= PASS_SHARE) & (share(1) <= NIGHT_SHARE)


def main(folder, patch, distance, step):
    folder = Path(folder)
    field = prepare(folder, patch, distance)
    empty, *fakes = compare(field, *SHIFTS[step])
    result = dict(exposures=len(field["rows"]), nights=len(set(field["night"])), expected=float(np.sqrt((field["weight"]**2).sum())),
                  shifted=dict(zip(("median", "99%", "99.9%", "max"), np.quantile(empty[:, 0], (0.5, 0.99, 0.999, 1)).tolist())),
                  fakes_passing={str(m): float(passes(f, empty).mean()) for m, f in zip(FAKE_MAGS, fakes)},
                  fakes_5_percent_score={str(m): float(np.quantile(f[:, 0], 0.05)) for m, f in zip(FAKE_MAGS, fakes)})
    if step == "test":
        signal = signals(field)
        best, k, rest = summary(field, signal)
        result["lead"] = dict(
            score=best, without_best_night=rest, as_good=int((empty[:, 0] >= best).sum()),
            without_best_night_as_good=int((empty[:, 1] >= rest).sum()), central_orbit=float(score(signal[:, 0], field["weight"])),
            confirmed=bool(passes([best, rest], empty)[0]),
            exposures=[dict(key=r["key"], date=r["date"], band=r["band"], signal=float(s), central=float(c), expected=float(w),
                            ra=float(a), dec=float(d)) for r, s, c, w, a, d in
                       zip(field["rows"], signal[:, k], signal[:, 0], field["weight"], field["ra"][:, k], field["dec"][:, k])])
        np.savez_compressed(folder / "differences_new.npz", centres=field["centres"], noise=[d["noise"] for d in field["diffs"]],
                            **{name: np.stack([d[name] for d in field["diffs"]]) for name in ("counts", "own", "fixed")})
    (folder / f"result_{step}.json").write_text(json.dumps(result, indent=1))
    shown = {**result, "lead": {k: v for k, v in result.get("lead", {}).items() if k != "exposures"}}
    print(json.dumps(shown, indent=1))


if __name__ == "__main__":
    main(sys.argv[1], int(sys.argv[2]), float(sys.argv[3]), sys.argv[4])
