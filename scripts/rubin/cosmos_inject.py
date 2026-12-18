"""Completeness of the COSMOS lead screen: fakes on bound orbits, empirical star shapes, scored by the same screen.

    .venv/bin/python -B -m scripts.rubin.cosmos_inject check     # saved scores reproduced; linear injection = full re-filter
    .venv/bin/python -B -m scripts.rubin.cosmos_inject run       # 600 fakes per lead
    .venv/bin/python -B -m scripts.rubin.cosmos_inject report

Protocol: plans/cosmos_injection.md. The screen (cosmos_recenter, then cosmos_score.analyze(dense=True,
prefix='aligned_')) is linear in the image until scoring, so each fake's filtered stamp is added to the saved aligned
flux banks at every dense path within 50 px, in every exposure and coordinate set. Controls and standardisation
constants are those measured without fakes. Local only; writes data/rubin/cosmos_decam/injection_<lead>.json.
"""
import json
import sys
import warnings

import numpy as np
import pandas as pd
from astropy.io import fits
from astropy.wcs import WCS
from scipy.ndimage import gaussian_filter, map_coordinates, maximum_filter, shift
from scipy.spatial import cKDTree

from scripts.rubin.cosmos_archive import OUT, read
from scripts.rubin.cosmos_fetch import files
from scripts.rubin.cosmos_measure import preflight, verify

LEADS = {315: ("g", 24.25), 245: ("g", 24.64), 231: ("i", 22.82), 185: ("i", 22.32)}
SEED = 20261219
COUNT = 600
SPREAD = 1.0          # mag either side of the lead's Rubin magnitude
H = 60                # half-size of the contribution cutout (px)
REACH = 50.0          # px: covers the 31x31 stamp corners (21 px) plus the broad filter (26 px)
SIGMA, BROAD = 2.65, 7.0
NTRIAL = 65536


# ---------------------------------------------------------------- the screen, as cosmos_score.analyze(dense=True)

def robust(x):
    m = np.nanmedian(x)
    return m, 1.4826 * np.nanmedian(np.abs(x - m))


def banks(lead, rows):
    """Aligned dense bank (j, i, 65536) and displaced controls (j, i, 20, 8192)."""
    dense = np.stack([np.load(OUT / f"aligned_dense_flux_{lead}_{j}.npy")[:, 0] for j in range(len(rows))])
    ctrl = np.stack([np.load(OUT / f"aligned_flux_{lead}_{j}.npy")[:, 1:] for j in range(len(rows))])
    return dense, ctrl


def night_data(flux, dates, variant):
    """Per exposure i: flux on its own epoch, raw or minus the median of other nights (>= 2 finite)."""
    out = []
    for i, day in enumerate(dates):
        if variant == "raw":
            out.append(flux[i, i])
            continue
        other = flux[dates != day, i]
        ref = np.nanmedian(other, axis=0)
        ref[np.isfinite(other).sum(axis=0) < 2] = np.nan
        out.append(flux[i, i] - ref)
    return np.array(out)


def constants(dense, ctrl, dates, variant):
    """Per-night and combined standardisation from the controls, exactly as analyze; also the dense paths' scores."""
    flux = np.concatenate([dense, ctrl.reshape(*ctrl.shape[:2], -1)], axis=-1)
    data = night_data(flux, dates, variant)
    nights, z, keep = list(dict.fromkeys(dates)), [], []
    for day in nights:
        pair = data[dates == day]
        assert len(pair) == 2
        mean = pair.mean(axis=0)
        med, scale = robust(mean[NTRIAL:])
        if not np.isfinite(scale) or scale <= 0:
            continue
        z.append((mean - med) / scale)
        keep.append((day, med, scale))
    z = np.array(z)
    n = np.isfinite(z).sum(axis=0)
    stat = np.nansum(np.clip(z, -5, 5), axis=0) / np.sqrt(np.maximum(1, n))
    stat[n < 3] = np.nan
    smed, sscale = robust(stat[NTRIAL:])
    stat = (stat - smed) / sscale
    good = np.where((z >= 2).sum(axis=0) >= 3, stat, np.nan)
    return dict(nights=keep, stat=(smed, sscale)), dict(stat=stat[:NTRIAL], good=good[:NTRIAL], n=n[:NTRIAL])


def score(flux, dates, const):
    """The screen on a subset of dense paths, with fixed constants. flux: (j, i, paths)."""
    data = night_data(flux, dates, const["variant"])
    z = []
    for day, med, scale in const["nights"]:
        z.append((data[dates == day].mean(axis=0) - med) / scale)
    z = np.array(z)
    n = np.isfinite(z).sum(axis=0)
    stat = np.nansum(np.clip(z, -5, 5), axis=0) / np.sqrt(np.maximum(1, n))
    stat[n < 3] = np.nan
    stat = (stat - const["stat"][0]) / const["stat"][1]
    good = np.where((z >= 2).sum(axis=0) >= 3, stat, np.nan)
    return stat, good, n


# ---------------------------------------------------------------- images

def load(row):
    p = files(row)
    with fits.open(p["img"]) as h:
        img = h[1].data.astype("f8")
        w = WCS(h[1].header)
        zp = float(h[0].header["MAGZERO"])
        sat = min(float(h[1].header["SATURATA"]), float(h[1].header["SATURATB"]))
    with fits.open(p["dqm"]) as h:
        good = h[1].data == 0
    with fits.open(p["wt"]) as h:
        good &= h[1].data > 0
    good &= np.isfinite(img)
    return img, good, w, zp, sat


def norm(zp):
    return 2 * np.pi / (SIGMA ** -2 - BROAD ** -2) * 10 ** (.4 * (25 - zp))


def kernels(row):
    psf = row["seeing"] / 2.35482 / .263
    return np.sqrt(SIGMA ** 2 - psf ** 2), np.sqrt(BROAD ** 2 - psf ** 2)


def filtered(row, img, good, zp, add=None):
    """cosmos_measure.sample's filtered image (25-mag flux units, NaN where it is masked), with an optional addition."""
    med = np.nanmedian(np.where(good[::8, ::8], img[::8, ::8], np.nan))
    image = np.where(good, img - med + (0 if add is None else add), 0.)
    k1, k2 = kernels(row)
    sm = gaussian_filter(image, k1) - gaussian_filter(image, k2)
    cover = gaussian_filter(good.astype("f"), k1)
    bgcover = gaussian_filter(good.astype("f"), k2)
    sm *= norm(zp)
    sm[(cover < .9) | (bgcover < .75) | (~good)] = np.nan
    return sm


def stars(row, img, good, sat):
    """Isolated, unsaturated, fully good star stamps (31x31, centred, unit flux within r < 12 px)."""
    psf = row["seeing"] / 2.35482 / .263
    med = np.nanmedian(np.where(good[::8, ::8], img[::8, ::8], np.nan))
    sm = gaussian_filter(np.where(good, img - med, 0.), psf)
    noise = robust(sm[::4, ::4][good[::4, ::4]])[1]
    snr = sm / noise
    pk = (snr == maximum_filter(snr, size=9)) & (snr >= 5) & good
    y, x = np.nonzero(pk)
    s = snr[y, x]
    tree = cKDTree(np.c_[x, y])
    yy, xx = np.mgrid[-15:16, -15:16]
    r = np.hypot(xx, yy)
    out = []
    for xi, yi, si in zip(x, y, s):
        if not 50 <= si <= 1000 or not (20 <= xi < img.shape[1] - 20 and 20 <= yi < img.shape[0] - 20):
            continue
        if len(tree.query_ball_point([xi, yi], 15)) > 1:
            continue
        cut = img[yi - 15:yi + 16, xi - 15:xi + 16]
        if not good[yi - 15:yi + 16, xi - 15:xi + 16].all() or cut.max() > 0.5 * sat:
            continue
        cut = cut - np.median(cut[(r >= 12) & (r <= 15)])
        core = np.clip(cut, 0, None) * (r < 4)
        cx, cy = (core * xx).sum() / core.sum(), (core * yy).sum() / core.sum()
        if np.hypot(cx, cy) > 1:
            continue
        st = shift(cut, (-cy, -cx), order=3, mode="constant")
        st /= st[r < 12].sum()
        out.append(st)
    if len(out) < 5:
        raise ValueError(f"{row['key']} {row['ext']}: only {len(out)} stars")
    return out


def contribution(row, good, zp, stamp, flux_counts, x, y):
    """The fake's filtered contribution: (cutout, x0, y0) with cutout[iy, ix] at pixel (x0 + ix, y0 + iy)."""
    X0, Y0 = int(round(x)), int(round(y))
    c = np.zeros((2 * H + 1, 2 * H + 1))
    st = shift(stamp, (y - Y0, x - X0), order=3, mode="constant") * flux_counts
    c[H - 15:H + 16, H - 15:H + 16] = st
    g = np.zeros_like(c, bool)
    ys, xs = slice(max(Y0 - H, 0), min(Y0 + H + 1, good.shape[0])), slice(max(X0 - H, 0), min(X0 + H + 1, good.shape[1]))
    g[ys.start - (Y0 - H):ys.stop - (Y0 - H), xs.start - (X0 - H):xs.stop - (X0 - H)] = good[ys, xs]
    c *= g
    k1, k2 = kernels(row)
    con = (gaussian_filter(c, k1, mode="constant") - gaussian_filter(c, k2, mode="constant")) * norm(zp)
    return con, X0 - H, Y0 - H, st * g[H - 15:H + 16, H - 15:H + 16]


# ---------------------------------------------------------------- fakes

def fakes(lead, rows):
    from scripts.common.rubin_orbit import Observation, sample_directions
    from scripts.rubin.prior_refit import cosmos_detections, original, setup

    dets, rep = cosmos_detections(lead)
    frame, obs, model = setup(dets)
    orbit = original(model, obs)
    assert orbit.bound and abs(orbit.residual_chi2 - rep["decam"]["chi2"]) < 1e-5
    eps = [Observation.make(frame, "W84", r["mjd"], 0., 0., .1, "decam") for r in rows]
    rng = np.random.default_rng(np.random.SeedSequence([SEED, lead]))
    sky = []
    for d in sample_directions(model, orbit, eps, rng, count=COUNT):
        xyz = d @ frame
        sky.append((np.degrees(np.arctan2(xyz[:, 1], xyz[:, 0])) % 360, np.degrees(np.arcsin(np.clip(xyz[:, 2], -1, 1)))))
    band, m = LEADS[lead]
    assert all(r["band"] == band for r in rows)
    mags = np.random.default_rng(np.random.SeedSequence([SEED, lead, 1])).uniform(m - SPREAD, m + SPREAD, COUNT)
    pick = np.random.default_rng(np.random.SeedSequence([SEED, lead, 2])).random((COUNT, len(rows)))
    return sky, mags, pick


class Lead:
    def __init__(self, lead):
        self.lead = lead
        self.rows = read(OUT / f"ccds_{lead}.json")
        self.dates = np.array([r["date"] for r in self.rows])
        pos = pd.read_csv(OUT / "positions.csv").set_index(["lead", "exposure"])
        self.shift = [(pos.loc[(lead, r["key"])].dx_px, pos.loc[(lead, r["key"])].dy_px) for r in self.rows]
        self.dense, self.ctrl = banks(lead, self.rows)
        grid = np.load(OUT / f"dense_{lead}.npz")
        self.grid = [grid[r["key"]] for r in self.rows]
        self.const = {}
        for v in ("difference", "raw"):
            c, base = constants(self.dense, self.ctrl, self.dates, v)
            c["variant"] = v
            self.const[v] = c
            self.const[v]["base"] = base

    def images(self):
        self.img = [load(r) for r in self.rows]
        # Dense path pixels of every coordinate set i on every exposure j (WCS + the aligned search's shift).
        self.pix, self.trees = {}, {}
        for j, (r, (_, _, w, _, _)) in enumerate(zip(self.rows, self.img)):
            for i in range(len(self.rows)):
                x, y = w.all_world2pix(self.grid[i][0], self.grid[i][1], 0)
                p = np.c_[x + self.shift[j][0], y + self.shift[j][1]]
                self.pix[j, i] = p
                self.trees[j, i] = cKDTree(p)
        self.stamps = [stars(r, img, good, sat) for r, (img, good, _, _, sat) in zip(self.rows, self.img)]

    def place(self, sky, k):
        """Pixel position (x, y) of fake k on each exposure, or None off the CCD."""
        out = []
        for j, (r, (img, _, w, _, _)) in enumerate(zip(self.rows, self.img)):
            x, y = w.all_world2pix([[sky[j][0][k], sky[j][1][k]]], 0)[0]
            x, y = x + self.shift[j][0], y + self.shift[j][1]
            out.append((x, y) if -20 <= x < img.shape[1] + 20 and -20 <= y < img.shape[0] + 20 else None)
        return out

    def inject(self, sky, mags, pick, k):
        """Affected dense paths and the bank with this fake added: (paths, flux (j, i, paths))."""
        adds = {}
        for j, at in enumerate(self.place(sky, k)):
            if at is None:
                continue
            r = self.rows[j]
            _, good, _, zp, _ = self.img[j]
            stamp = self.stamps[j][int(pick[k, j] * len(self.stamps[j]))]
            con, x0, y0, _ = contribution(r, good, zp, stamp, 10 ** (-.4 * (mags[k] - zp)), *at)
            for i in range(len(self.rows)):
                idx = self.trees[j, i].query_ball_point(at, REACH)
                if not idx:
                    continue
                p = self.pix[j, i][idx]
                v = map_coordinates(con, [p[:, 1] - y0, p[:, 0] - x0], order=1, cval=0.)
                adds[j, i] = (np.array(idx), v)
        paths = np.unique(np.concatenate([a[0] for a in adds.values()])) if adds else np.zeros(0, int)
        flux = self.dense[:, :, paths].copy()
        for (j, i), (idx, v) in adds.items():
            flux[j, i, np.searchsorted(paths, idx)] += v
        return paths, flux


# ---------------------------------------------------------------- check and run

def check():
    for lead in LEADS:
        L = Lead(lead)
        saved = read(OUT / f"aligned_dense_score_{lead}.json")
        for v in ("difference", "raw"):
            if v not in saved:
                continue
            b = L.const[v]["base"]
            got = (float(np.nanmax(b["good"])) if np.isfinite(b["good"]).any() else None, int(np.sum(b["good"] >= 5)),
                   float(np.nanmax(b["stat"])))
            want = (saved[v]["best_consistent"], saved[v]["n_passing"], saved[v]["max_score"])
            ok = (got[0] is None and want[0] is None or abs(got[0] - want[0]) < 1e-4) and got[1] == want[1] and abs(got[2] - want[2]) < 1e-4
            print(lead, v, "reproduced" if ok else "MISMATCH", got, want, flush=True)
            if not ok:
                raise SystemExit(1)
        with preflight(L.rows):
            for r in L.rows:
                verify(r)
            L.images()
            sky, mags, pick = fakes(lead, L.rows)
            for k in (0, 1):
                paths, lin = L.inject(sky, mags, pick, k)
                fake25 = 10 ** (-.4 * (mags[k] - 25))
                worst = 0.
                for j, at in enumerate(L.place(sky, k)):
                    r = L.rows[j]
                    img, good, w, zp, _ = L.img[j]
                    add = np.zeros_like(img)
                    if at is not None:
                        stamp = L.stamps[j][int(pick[k, j] * len(L.stamps[j]))]
                        _, x0, y0, st = contribution(r, good, zp, stamp, 10 ** (-.4 * (mags[k] - zp)), *at)
                        xs, ys = x0 + H - 15, y0 + H - 15
                        a = np.zeros((img.shape[0] + 80, img.shape[1] + 80))
                        a[ys + 40:ys + 71, xs + 40:xs + 71] += st
                        add = a[40:-40, 40:-40]
                    full = filtered(r, img, good, zp, add)
                    base = filtered(r, img, good, zp)
                    for i in range(len(L.rows)):
                        p = L.pix[j, i][paths]
                        f1 = map_coordinates(full, [p[:, 1], p[:, 0]], order=1, cval=np.nan)
                        f0 = map_coordinates(base, [p[:, 1], p[:, 0]], order=1, cval=np.nan)
                        pred = lin[j, i] - L.dense[j, i, paths]
                        d = np.abs((f1 - f0) - pred)
                        d = d[np.isfinite(d)]
                        if len(d):
                            worst = max(worst, float(d.max()) / fake25)
                print(lead, "fake", k, "mag", round(mags[k], 2), "paths", len(paths), "worst linear error",
                      f"{worst:.4%} of the fake's flux", flush=True)
                if worst > 0.01:
                    raise SystemExit("linear injection disagrees with full re-filtering")


def run():
    for lead in LEADS:
        L = Lead(lead)
        with preflight(L.rows):
            for r in L.rows:
                verify(r)
            L.images()
            sky, mags, pick = fakes(lead, L.rows)
            res = []
            for k in range(COUNT):
                paths, flux = L.inject(sky, mags, pick, k)
                row = dict(k=k, mag=float(mags[k]), paths=int(len(paths)),
                           on_ccd=int(sum(a is not None for a in L.place(sky, k))))
                for v in ("difference", "raw"):
                    if not len(paths):
                        row[v] = dict(passed=False, best=None, nights=0)
                        continue
                    stat, good, n = score(flux, L.dates, L.const[v])
                    row[v] = dict(passed=bool(np.any(good >= 5)),
                                  best=float(np.nanmax(good)) if np.isfinite(good).any() else None,
                                  max_stat=float(np.nanmax(stat)) if np.isfinite(stat).any() else None,
                                  nights=int(n.max()))
                res.append(row)
            (OUT / f"injection_{lead}.json").write_text(json.dumps(dict(lead=lead, band=LEADS[lead][0], m=LEADS[lead][1],
                                                                        fakes=res), indent=1))
            d = [r["difference"]["passed"] for r in res]
            print(lead, "difference completeness", round(np.mean(d), 3), flush=True)


def report():
    out = {}
    for lead, (band, m) in LEADS.items():
        f = read(OUT / f"injection_{lead}.json")["fakes"]
        mags = np.array([r["mag"] for r in f])
        s = {}
        for v in ("difference", "raw"):
            ok = np.array([r[v]["passed"] for r in f])
            three = np.array([r[v]["nights"] >= 3 for r in f])
            bins = np.arange(m - SPREAD, m + SPREAD + 1e-9, 0.25)
            s[v] = dict(completeness=float(ok.mean()), three_nights=float(three.mean()),
                        completeness_three_nights=float(ok[three].mean()) if three.any() else None,
                        near_lead=float(ok[np.abs(mags - m) <= .25].mean()),
                        near_lead_n=int((np.abs(mags - m) <= .25).sum()),
                        bins=[dict(lo=float(a), hi=float(b), n=int(((mags >= a) & (mags < b)).sum()),
                                   completeness=float(ok[(mags >= a) & (mags < b)].mean()))
                              for a, b in zip(bins[:-1], bins[1:])])
        out[lead] = dict(band=band, m=m, **s)
        print(lead, band, m, "difference: all", round(s["difference"]["completeness"], 3), "at lead ±0.25",
              round(s["difference"]["near_lead"], 3), f"(n={s['difference']['near_lead_n']})", "≥3 nights",
              round(s["difference"]["three_nights"], 3), "| raw: all", round(s["raw"]["completeness"], 3), "at lead",
              round(s["raw"]["near_lead"], 3))
        print("   bins", [(round(b["lo"], 2), round(b["completeness"], 2)) for b in s["difference"]["bins"]])
    (OUT / "injection_report.json").write_text(json.dumps(out, indent=1))


if __name__ == "__main__":
    with warnings.catch_warnings():
        warnings.filterwarnings("ignore", message="All-NaN slice encountered")
        warnings.filterwarnings("ignore", message="Mean of empty slice")
        {"check": check, "run": run, "report": report}[sys.argv[1]]()
