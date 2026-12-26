"""Look at the pilot's unreported objects in the Subaru pictures themselves.

    .venv/bin/python -B -m scripts.hsc.object_images

Each object has three pictures from different nights in data/planet_x2/hsc/deep23/images/NAME. For each picture the place is
predicted from the orbit fitted WITHOUT that night. The same patch of sky is then measured in the two other pictures, where
a moving object must be gone. Writes images.json and NAME.png beside the pictures.
"""
import json

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from astropy.io import fits
from astropy.wcs import WCS

from scripts.hsc import deep_search as D
from scripts.hsc.extend_arc import Orbit
from scripts.planet_x2.ssp_bright import observer_xyz

FOLDER = D.OUT / "images"
PIXEL = .168            # arcsec
BLEMISHES = "BAD", "SAT", "CR", "INTRP", "SUSPECT", "EDGE", "NO_DATA", "CROSSTALK"
HALF = 45               # pixels, half width of a cutout
SEARCH = 1.0            # arcsec around the predicted place


class Picture:
    def __init__(self, path):
        visit, self.ccd = map(int, path.stem.split("-")[1:])
        lists = np.load(D.LISTS / f"{visit}.npz")
        k = lists["feet_ccd"].tolist().index(self.ccd)
        self.visit, self.mjd, self.band = visit, float(lists["mjd"]), str(lists["band"])[-1].lower()
        self.zero, self.seeing = float(lists["zeropt"][k]), float(lists["seeing"])
        with fits.open(path) as f:
            planes = f[1:4]
            self.image, self.mask, self.variance = (np.asarray(h.data) for h in planes)
            self.wcs = WCS(planes[0].header)
            self.bits = {b: planes[1].header.get("MP_" + b) for b in BLEMISHES}

    def pixel(self, ra, dec):
        return np.array(self.wcs.all_world2pix(ra, dec, 0), float)

    def matched(self, x, y) -> tuple[float, float]:
        """Flux and error of a point source centred at pixel x, y, weighted by a Gaussian of the picture's seeing."""
        s, h = self.seeing / PIXEL / 2.355, 12
        x0, y0 = int(round(x)), int(round(y))
        cut = np.s_[y0 - h:y0 + h + 1, x0 - h:x0 + h + 1]
        yy, xx = np.mgrid[-h:h + 1, -h:h + 1]
        d, v = self.image[cut].astype(float), self.variance[cut].astype(float)
        w = np.exp(-((xx + x0 - x) ** 2 + (yy + y0 - y) ** 2) / 2 / s ** 2)
        w /= w.sum()
        sky = np.nanmedian(d[np.hypot(xx, yy) > 3.5 * s])
        ok = np.isfinite(d) & np.isfinite(v)
        return float((w * (d - sky))[ok].sum() / (w ** 2)[ok].sum()), float(np.sqrt((w ** 2 * v)[ok].sum()) / (w ** 2)[ok].sum())

    def best_near(self, x, y) -> dict:
        """The strongest point source within SEARCH arcsec: signal to noise, magnitude and place."""
        reach = np.arange(-SEARCH / PIXEL, SEARCH / PIXEL + .01, .5)
        tries = [(f / e, f, x + a, y + b) for a in reach for b in reach if np.hypot(a, b) * PIXEL <= SEARCH
                 for f, e in [self.matched(x + a, y + b)]]
        sn, flux, xb, yb = max(tries)
        return dict(sn=round(sn, 1), mag=round(self.zero - 2.5 * np.log10(flux), 2) if flux > 0 else None,
                    off=round(float(np.hypot(xb - x, yb - y) * PIXEL), 2), x=xb, y=yb)

    def blemishes(self, x, y) -> list[str]:
        cut = self.mask[int(round(y)) - 3:int(round(y)) + 4, int(round(x)) - 3:int(round(x)) + 4]
        return [b for b, bit in self.bits.items() if bit is not None and np.any(cut >> bit & 1)]

    def width(self, x, y) -> float:
        """Full width at half maximum of the source over the picture's seeing: 1 for a point, far less for a cosmic ray."""
        x0, y0, h = int(round(x)), int(round(y)), 8
        yy, xx = np.mgrid[-h:h + 1, -h:h + 1]
        d = self.image[y0 - h:y0 + h + 1, x0 - h:x0 + h + 1].astype(float)
        d = d - np.nanmedian(d[np.hypot(xx, yy) > 6])
        guess, r2 = self.seeing / PIXEL / 2.355, (xx + x0 - x) ** 2 + (yy + y0 - y) ** 2
        def misfit(s):
            g = np.exp(-r2 / 2 / s ** 2)
            return np.nansum((d - np.nansum(d * g) / np.sum(g * g) * g) ** 2)
        sizes = guess * np.arange(.3, 2.5, .05)
        return round(float(sizes[np.argmin([misfit(s) for s in sizes])] / guess), 2)


def predicted(p: dict, picture: Picture) -> tuple[float, float]:
    """RA, Dec at the picture's time from the orbit fitted without that night."""
    rows, error = np.array(p["rows"]), np.array(p["error"])
    k = np.abs(rows[:, 0] - picture.mjd) > .4
    seen = observer_xyz(rows[:, 0])[0]
    orbit = Orbit(rows[k], error[k], seen[k], 38., np.array(p["state"]), (p["ref"], np.array(p["frame"])))
    t = np.array([picture.mjd])
    ray = np.r_[orbit.path(orbit.state, t, observer_xyz(t)[0])[0], 1] @ orbit.frame
    return float(np.degrees(np.arctan2(ray[1], ray[0])) % 360), float(np.degrees(np.arcsin(ray[2] / np.linalg.norm(ray))))


def main():
    out = {}
    for p in json.loads((D.OUT / "pilot_objects.json").read_text()):
        pictures = [Picture(f) for f in sorted((FOLDER / p["name"]).glob("CORR-*.fits"))]
        places = [predicted(p, q) for q in pictures]
        fig, axes = plt.subplots(3, 3, figsize=(8.4, 8.8))
        out[p["name"]] = []
        for i, (home, place) in enumerate(zip(pictures, places)):
            for j, q in enumerate(pictures):
                x, y = q.pixel(*place)
                got = q.best_near(x, y)
                got.update(sky_of=home.visit, picture=q.visit, band=q.band, home=i == j, blemishes=q.blemishes(got["x"], got["y"]), width=q.width(got["x"], got["y"]))
                out[p["name"]].append(got)
                ax, x0, y0 = axes[i, j], int(round(x)), int(round(y))
                cut = q.image[max(0, y0 - HALF):y0 + HALF + 1, max(0, x0 - HALF):x0 + HALF + 1]
                mid, spread = np.nanmedian(cut), 1.48 * np.nanmedian(np.abs(cut - np.nanmedian(cut)))
                ax.imshow(cut, cmap="gray_r", vmin=mid - 2 * spread, vmax=mid + 7 * spread, origin="lower",
                          extent=(max(0, x0 - HALF) - .5, max(0, x0 - HALF) + cut.shape[1] - .5, max(0, y0 - HALF) - .5, max(0, y0 - HALF) + cut.shape[0] - .5))
                ax.add_patch(plt.Circle((x, y), 1.5 / PIXEL, fill=False, color="#d03b3b" if i == j else "#2a78d6", lw=1.3))
                ax.set(xticks=[], yticks=[], title=("object here" if i == j else "same sky") + f": S/N {got['sn']:.0f}")
                ax.title.set_fontsize(9)
                if i == 2:
                    ax.set_xlabel(f"visit {q.visit}, {q.band}, MJD {q.mjd:.1f}", fontsize=8)
            axes[i, 0].set_ylabel(f"place on MJD {home.mjd:.1f}", fontsize=8)
        fig.suptitle(p["name"] + ": red = predicted without that night, blue = same sky on other nights", fontsize=10)
        fig.tight_layout()
        fig.savefig(FOLDER / f"{p['name']}.png", dpi=110)
        plt.close(fig)
    (FOLDER / "images.json").write_text(json.dumps(out, indent=1))
    for name, rows in out.items():
        print(name)
        for r in rows:
            print("  ", "OBJECT  " if r["home"] else "same sky", r["picture"], r["band"], "S/N", r["sn"], "mag", r["mag"], "off", r["off"], "width", r["width"], r["blemishes"])


if __name__ == "__main__":
    main()
