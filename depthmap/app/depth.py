"""How deep the sky has been searched: the published surveys, plus searches reported by users."""
import gzip, json
from pathlib import Path

import numpy as np

from . import healpix, raster, shapes
from .curves import AU, MAGS, TO_R, depth, drift, logistic, table

DATA = Path(__file__).parents[1] / "data"
LEVELS = (95, 50)
MIN_PEAK = .5               # a search sets the depth of a place only if it finds at least half of the bright objects there
COARSE = MAGS[::2]          # magnitudes for the share already found
PIXEL_AREA = 41252.96 / raster.NPIX
COUNTED = ("published", "approximate", "tested")   # unverified surveys and self-reports are shown, and counted only on request


class Search:
    """One survey or report, on the map grid and at exact places."""

    def __init__(self, info, grid=None):
        self.info = {k: v for k, v in info.items() if k not in ("regions", "curves")}
        self.exact = {k: info[k] for k in ("regions", "curves", "need", "linked", "depth_only", "best_visit") if k in info}
        self.pixel, self.cover, self.row, self.eff = grid or raster.raster(self.exact)
        self.bounds = raster.bounds(self.exact)
        self.limits = {level: depth(self.eff, level / 100) for level in LEVELS}

    def at(self, ra, dec):
        return raster.at(self.exact, ra, dec, self.bounds)


class Coverage:
    """A published search area with no calibrated depth or discovery probability."""

    def __init__(self, info, pixels):
        self.info = {k: v for k, v in info.items() if k != "regions"}
        self.regions = info.get("regions")
        self.pixel = pixels

    def contains(self, ra, dec):
        if self.regions:
            return any(shapes.holds(r, ra, dec)[0] for r in self.regions)
        return healpix.ang2pix(raster.NSIDE, ra, dec) in self.pixel


def load():
    built = json.loads(gzip.decompress((DATA / "surveys.json.gz").read_bytes()))
    grid = np.load(DATA / "surveys.npz")
    part = lambda s: (grid[f"{s}_pixel"], grid[f"{s}_cover"].astype(np.float32) / 16, grid[f"{s}_row"], grid[f"{s}_eff"].astype(np.float32) / 250)
    with grid:
        searches = [Search(s, part(s["id"])) for s in built["surveys"]]
        coverage = [Coverage(s, grid[s["id"] + "_pixel"]) for s in built["coverage_only"]]
    return searches, coverage, built["missing"]


def from_report(report):
    """The same structure for a search a user reported."""
    d = report["depth"]
    m = MAGS - TO_R[d["band"]]
    if d.get("curve"):
        x, y = np.array(sorted(d["curve"]), float).T
        eff = np.interp(m, x, y, right=0.)
    else:
        eff = logistic(m, d["peak"], d["m50"], d["m95"])
    return dict(id=report["id"], name=report["name"], trust=report["trust"], footprint="reported", years=report["years"], url=report.get("evidence_url"),
                note=report.get("method"), need=1, curves=[table(eff, *report["au"])], regions=[dict(shape=s, curve=0, fill=1.) for s in report["regions"]])


def traced():
    """Percent already found once objects are moved back to the date of each search: [with SkyDex or not, distance, magnitude, pixel].

    Made by build/motion.py, because it takes minutes.
    """
    with np.load(DATA / "motion.npz") as f:
        return f["found"]


class Maps:
    """Whole-sky maps for one set of searches. traced: percent already found by the surveys among them, for moving objects."""

    def __init__(self, searches, traced, reports=()):
        self.searches, self.traced, self.reports = searches, traced, list(reports)
        n = len(AU), raster.NPIX
        self.depth = {level: np.full(n, np.nan, np.float32) for level in LEVELS}
        for i in range(len(AU)):
            for s in searches:
                for level in LEVELS:
                    limit, peak = (x[s.row, i] for x in s.limits[level])
                    self.depth[level][i, s.pixel] = np.fmax(self.depth[level][i, s.pixel], np.where(peak >= MIN_PEAK, limit, np.nan))

    def share(self, au_index, mag, motion=True):
        """Share of objects of this brightness already found, per pixel. Without motion, as if objects never left their place.

        Reports by users are recent and are not traced, so their objects count as still being there.
        """
        k = int(np.argmin(np.abs(COARSE - mag)))
        missed = 1 - self.traced[au_index, k] / 100 if motion else np.ones(raster.NPIX)
        for s in self.reports if motion else self.searches:
            if not s.info.get("depth_only"):
                missed[s.pixel] *= 1 - s.cover * s.eff[s.row, au_index, 2 * k]
        return 1 - missed


class Atlas:
    def __init__(self):
        self.surveys, self.coverage, self.missing = load()
        self.traced = traced()
        self.reports = {}
        self.cache = {}

    def set_reports(self, reports):
        """Replace the user reports that count as finished searches."""
        kept = {}
        for r in reports:
            old = self.reports.get(r["id"])
            kept[r["id"]] = old if old and old.info["trust"] == r["trust"] else Search(from_report(r))
        if kept != self.reports:
            self.reports = kept
            self.cache.clear()

    def searches(self, unverified=False):
        return [s for s in self.surveys + list(self.reports.values()) if unverified or s.info["trust"] in COUNTED]

    def maps(self, unverified=False):
        if unverified not in self.cache:
            searches = self.searches(unverified)
            self.cache[unverified] = Maps(searches, self.traced[int(unverified)], [s for s in searches if s.info["id"] in self.reports])
        return self.cache[unverified]

    def point(self, ra, dec, au, unverified=False, motion=True):
        i = nearest(au)
        rows, missed = [], np.ones(len(MAGS))
        if motion:
            missed -= np.interp(MAGS, COARSE, self.traced[int(unverified), i, :, healpix.ang2pix(raster.NSIDE, ra, dec)] / 100)
        for s in self.surveys + list(self.reports.values()):
            eff = s.at(ra, dec)
            if eff is None or not eff[i].any():
                continue
            limits = {level: depth(eff[i], level / 100) for level in LEVELS}
            enabled = unverified or s.info["trust"] in COUNTED
            counted = enabled and not s.info.get("depth_only")
            if counted and not (motion and s.info["id"] not in self.reports):
                missed *= 1 - eff[i]
            rows.append(dict(s.info, r95=round(float(limits[95][0]), 2), r50=round(float(limits[50][0]), 2), peak=round(float(limits[95][1]), 2),
                             r50_lower_bound=bool(limits[50][0] >= MAGS[-1]), counted=counted, sets_depth=bool(enabled and limits[95][1] >= MIN_PEAK)))
        rows.sort(key=lambda r: -r["r95"])
        best = {level: max((r[f"r{level}"] for r in rows if r["sets_depth"]), default=None) for level in LEVELS}
        return dict(ra=ra, dec=dec, au=AU[i], motion=motion, r95=best[95], r50=best[50], searches=rows,
                    coverage_only=[s.info for s in self.coverage if s.contains(ra, dec)],
                    r50_lower_bound=best[50] == float(MAGS[-1]),
                    found=[[float(m), round(float(1 - x), 3)] for m, x in zip(MAGS[::5], missed[::5])],
                    ecliptic_latitude=round(float(shapes.latitude(ra, dec, shapes.ECLIPTIC_POLE)), 1),
                    galactic_latitude=round(float(shapes.latitude(ra, dec, shapes.GALACTIC_POLE)), 1), drift_deg_per_year=round(drift(AU[i]), 2))

    def region(self, regions, mag, au, unverified=False, motion=True):
        """How much of these regions has been searched to this magnitude."""
        i = nearest(au)
        fine = [shapes.pixels(s, raster.FINE) for s in regions]
        fine = [f if len(f) else healpix.ang2pix(raster.FINE, *([x] for x in shapes.around(s)[:2])) for s, f in zip(regions, fine) if len(f) or shapes.around(s)]
        if not fine:
            raise ValueError("these regions contain no sky")
        fine = np.unique(np.concatenate(fine))
        pixel, n = np.unique(healpix.ang2pix(raster.NSIDE, *healpix.pix2ang(raster.FINE, fine)), return_counts=True)
        maps = self.maps(unverified)
        share, limit = maps.share(i, mag, motion)[pixel], maps.depth[95][i, pixel]
        seen = np.isfinite(limit)
        inside = []
        for s in self.surveys + list(self.reports.values()):
            common, a, b = np.intersect1d(s.pixel, pixel, return_indices=True)
            if len(common):
                eff = s.eff[s.row[a], i]
                if eff.any():
                    k = int(np.argmin(np.abs(MAGS - mag)))
                    inside.append(dict(id=s.info["id"], name=s.info["name"], trust=s.info["trust"],
                                       depth_only=bool(s.info.get("depth_only")),
                                       counted=(unverified or s.info["trust"] in COUNTED) and not s.info.get("depth_only"), ref=s.info.get("ref"), url=s.info.get("url"), years=s.info["years"],
                                       area_share=round(float(np.minimum(n[b], 16 * s.cover[a]).sum() / n.sum()), 3),
                                       found_at_mag=None if s.info.get("depth_only") else round(float((eff[:, k] * np.minimum(n[b], 16 * s.cover[a])).sum() / n.sum()), 3)))
        inside.sort(key=lambda s: -(s["found_at_mag"] or 0))
        found = float((share * n).sum() / n.sum())
        return dict(mag=mag, au=AU[i], motion=motion, area_deg2=round(len(fine) * PIXEL_AREA / 16, 3), already_found=round(found, 3), still_to_find=round(1 - found, 3),
                    verdict="searched" if found >= .9 else "partly searched" if found >= .3 else "open",
                    open_area_deg2=round(float(n[share < .5].sum() * PIXEL_AREA / 16), 2),
                    r95_deepest=round(float(limit[seen].max()), 2) if seen.any() else None, r95_median=round(float(np.median(np.repeat(np.where(seen, limit, 0), n))), 2) or None,
                    coverage_only=[s.info for s in self.coverage if np.intersect1d(s.pixel, pixel, assume_unique=True).size],
                    searches=inside, drift_deg_per_year=round(drift(AU[i]), 2))

    def gaps(self, mag, au, dec=(-90, 90), ecl_lat_max=90, gal_lat_min=0, limit=20, unverified=False, motion=True):
        """Blocks of sky, about 7 degrees across, where objects this bright are mostly still unfound. Nearest the ecliptic first."""
        i = nearest(au)
        p = np.arange(raster.NPIX)
        ra, d = healpix.pix2ang(raster.NSIDE, p)
        ecl, gal = shapes.latitude(ra, d, shapes.ECLIPTIC_POLE), shapes.latitude(ra, d, shapes.GALACTIC_POLE)
        share = self.maps(unverified).share(i, mag, motion)
        ok = (share < .5) & (d >= dec[0]) & (d <= dec[1]) & (np.abs(ecl) <= ecl_lat_max) & (np.abs(gal) >= gal_lat_min)
        block = healpix.ang2pix(8, ra, d)
        area = np.bincount(block[ok], minlength=768) * PIXEL_AREA
        out = []
        for b in np.flatnonzero(area >= 5):
            q = ok & (block == b)
            v = shapes.unit(ra[q], d[q]).mean(0)
            out.append(dict(ra=round(float(np.degrees(np.arctan2(v[1], v[0])) % 360), 2), dec=round(float(np.degrees(np.arctan2(v[2], np.hypot(v[0], v[1])))), 2),
                            open_area_deg2=round(float(area[b]), 1), already_found=round(float(share[q].mean()), 3),
                            ecliptic_latitude=round(float(ecl[q].mean()), 1), galactic_latitude=round(float(gal[q].mean()), 1),
                            region=dict(type="healpix", nside=8, pixels=[int(b)])))
        out.sort(key=lambda g: (round(abs(g["ecliptic_latitude"]) / 5), -g["open_area_deg2"]))
        return dict(mag=mag, au=AU[i], motion=motion, total_open_deg2=round(float(area.sum())), blocks=len(out), gaps=out[:limit])


def nearest(au):
    """The map distance closest to this one, compared as a ratio."""
    return int(np.argmin(np.abs(np.log(np.array(AU) / au))))
