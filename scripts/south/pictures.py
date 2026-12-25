"""DECam pictures of the western sky: which exist, which show a lead, and what is on them.

    .venv/bin/python -B -m scripts.south.pictures list            # one plain query per quarter to the NOIRLab archive, records only
    .venv/bin/python -B -m scripts.south.pictures seen NAME       # the pictures of a lead's detections, and of the same places on another night
    .venv/bin/python -B -m scripts.south.pictures predict NAME    # writes the places and the rule for pictures of other nights; no pixels
    .venv/bin/python -B -m scripts.south.pictures confirm NAME    # fetches those pictures and applies the rule
    .venv/bin/python -B -m scripts.south.pictures followup AREA   # plans predictions for unknown 5+-night leads (--prior, --confirm)

NAME is AREA:NUMBER, a link in the leads.json of west or milky_way, or AREA:DESIGNATION, a known test body. The list covers the whole search area and all years, so asking
for it says nothing about a lead. Pictures are asked for by file name and chip.
"""
from __future__ import annotations

import json
import re
import subprocess
import sys
import time
import warnings
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from astropy.io import fits
from astropy.wcs import WCS
from scipy.ndimage import maximum_filter
from scipy.signal import fftconvolve

from scripts.precovery.track_images import headers
from scripts.south import coverage as V
from scripts.south.catalogue import JOINED, OUT
from scripts.south.detections import COLOUR
from scripts.south.leads import SAME_OBJECT, Lead
from scripts.south import run as R

import cross_archive
from archive_pool import ArchivePool

API = "https://astroarchive.noirlab.edu/api/adv_search/find/?limit=100000"
FOLDER = OUT / "pictures"
LIST = FOLDER / "exposures.parquet"
SKY = [["ra_center", 172.0, 278.0], ["dec_center", -58.0, -22.0]]      # the area, with room for seven years of motion
PIXEL = 0.263                       # arcsec
MOST_BYTES = 1.0e9                 # one lead, more needs its own approval
MOST_NIGHTS = 8                     # independent nights looked at per lead
WIDEST = 30.0                       # arcsec, half-axis of the largest region searched
DEPTH = dict(g=23.6, r=23.3, i=22.8, z=22.1, VR=23.6)       # about 5 sigma in 90 s
DEEP_ENOUGH = 0.7                   # mag that a picture must reach beyond the lead's brightness
SHIFTS, RING = 2000, (15.0, 90.0)   # displaced searches, and how far away they are (arcsec)
SIGNAL, SAME_MAG = 5.0, 0.8         # a source that may be the lead: least signal to noise, largest difference in mag
SLACK = 1.0                         # arcsec added to the predicted region
PASS_SHARE = 0.001                  # displaced searches that may do as well
FIELDS = ["md5sum", "archive_filename", "filesize", "prod_type", "proposal", "ifilter", "exposure", "dateobs_center", "ra_center", "dec_center", "seeing", "depth", "release_date"]


def quarters() -> list[tuple[str, str]]:
    first = pd.date_range("2012-10-01", "2026-12-31", freq="QS")
    return [(a.date().isoformat(), (a + pd.offsets.QuarterEnd()).date().isoformat()) for a in first]


def ask(first: str, last: str) -> pd.DataFrame:
    query = dict(outfields=FIELDS, search=[["instrument", "decam"], ["proc_type", "instcal"], ["prod_type", "image", "dqmask"],
                                           ["caldat", first, last], ["exposure", 29, 2000], *SKY])
    for attempt in range(5):
        got = subprocess.run(["curl", "-sf", "-m", "300", "-H", "Content-Type: application/json", "-d", json.dumps(query), API], capture_output=True)
        if got.returncode == 0:
            return pd.DataFrame(json.loads(got.stdout)[1:], columns=FIELDS)
        time.sleep(10 * (attempt + 1))
    raise RuntimeError(f"archive query failed for {first}")


def make_list() -> None:
    FOLDER.mkdir(exist_ok=True)
    parts = []
    for first, last in quarters():
        parts.append(ask(first, last))
        print(first, len(parts[-1]), flush=True)
        assert len(parts[-1]) < 100000
    files = pd.concat(parts, ignore_index=True).drop_duplicates("md5sum")
    files["name"] = files.archive_filename.str.rsplit("/", n=1).str[-1].str.replace("_ood_", "_ooi_").str.removesuffix(".fits.fz")
    files["key"] = files.name.str.split("_ooi_").str[0]
    files["mjd"] = pd.to_datetime(files.dateobs_center.str.rstrip("Z"), format="ISO8601").map(lambda t: t.to_julian_date() - 2400000.5)
    files["band"] = files.ifilter.str.split().str[0]
    columns = ["name", "md5sum", "filesize"]
    image, mask = (files[files.prod_type == k] for k in ("image", "dqmask"))
    both = image.drop(columns="prod_type").merge(mask[columns], on="name", suffixes=("", "_mask"))
    both.sort_values("name").drop_duplicates("key", keep="last").to_parquet(LIST)
    print(len(image), "images", len(mask), "masks", both.key.nunique(), "exposures")


def header_cards(h: dict) -> WCS:
    card = fits.Header({k: v for k, v in h.items() if v is not None and re.match(r"(CTYPE|CRVAL|CRPIX|CD\d|PV\d|CUNIT|RADESYS|EQUINOX)", k)})
    return WCS(card)


def chip_at(hdr: list[dict], ra: float, dec: float) -> tuple[int, str] | None:
    """Number and name of the chip that shows a place."""
    for i, h in enumerate(hdr[1:], 1):
        if abs(h["CRVAL2"] - dec) > 3:
            continue
        w = header_cards(h)
        cx, cy = w.wcs_pix2world(1024, 2048, 0)
        if V.apart(ra, dec, cx, cy) < 0.2:
            x, y = w.wcs_world2pix(ra, dec, 0)
            if 20 < x < 2026 and 20 < y < 4074:
                return i, h["EXTNAME"]
    return None


class Picture:
    """One chip, measured like a star at any place."""

    def __init__(self, folder: Path, key: str, chip: str):
        with fits.open(folder / f"{key}_{chip}_img.fits") as f:
            head, self.image = f[1].header, f[1].data.astype("f8")
        with fits.open(folder / f"{key}_{chip}_dqm.fits") as f:
            self.mask = f[1].data.copy()
        hdr = json.loads((folder / f"{key}_hdr.json").read_text())
        self.zero = hdr[0].get("MAGZERO") or head.get("MAGZERO")
        self.width = float(head["FWHM"]) / 2.35482
        self.wcs = WCS(head)

    def pixel(self, ra, dec) -> np.ndarray:
        return np.array(self.wcs.all_world2pix(ra, dec, 0), float)

    def cut(self, x: float, y: float, half: int) -> np.ndarray:
        out = np.full((2 * half + 1, 2 * half + 1), np.nan)
        x0, y0 = int(round(x)) - half, int(round(y)) - half
        ys, xs = np.mgrid[y0:y0 + 2 * half + 1, x0:x0 + 2 * half + 1]
        ok = (xs >= 0) & (ys >= 0) & (xs < self.image.shape[1]) & (ys < self.image.shape[0])
        out[ok] = self.image[ys[ok], xs[ok]]
        return out

    def measure(self, x: float, y: float) -> dict:
        """Signal to noise and magnitude of a point source centred at a pixel, and the share of masked pixels in its core."""
        h = 12
        d = self.cut(x, y, h)
        yy, xx = np.mgrid[-h:h + 1, -h:h + 1]
        r = np.hypot(xx + round(x) - x, yy + round(y) - y)
        ring = d[(r > 4 * self.width) & np.isfinite(d)]
        if len(ring) < 100 or not np.isfinite(d[r < 2 * self.width]).all():
            return dict(snr=np.nan, mag=np.nan, bad=1.0)
        sky = np.median(ring)
        noise = 1.4826 * np.median(np.abs(ring - sky))
        w = np.exp(-r ** 2 / 2 / self.width ** 2) * (r < 4 * self.width)
        flux, error = (w * (d - sky)).sum() * w.sum() / (w ** 2).sum(), noise * w.sum() / np.sqrt((w ** 2).sum())
        m = self.mask[max(0, int(round(y)) - 2):int(round(y)) + 3, max(0, int(round(x)) - 2):int(round(x)) + 3]
        mag = self.zero - 2.5 * np.log10(flux) if self.zero and flux > 0 else np.nan
        return dict(snr=float(flux / error), mag=float(mag), bad=float((m > 0).mean()))

    def best_near(self, ra: float, dec: float, reach: float) -> dict:
        """The strongest point source within `reach` arcsec: its measure and how far off it is (arcsec)."""
        x, y = self.pixel(ra, dec)
        steps = np.arange(-reach / PIXEL, reach / PIXEL + .01, 1.0)
        places = [(x + a, y + b) for a in steps for b in steps if np.hypot(a, b) * PIXEL <= reach]
        got = [self.measure(*p) for p in places]
        k = int(np.nanargmax([g["snr"] if g["bad"] == 0 else -9 for g in got]))
        return dict(got[k], off=float(np.hypot(places[k][0] - x, places[k][1] - y) * PIXEL), x=places[k][0], y=places[k][1])


def fetched(folder: Path, wanted: list[tuple[str, float, float]]) -> list[Picture | None]:
    """The chip of each exposure that shows a place; None if no chip does."""
    raw = folder / "raw"
    raw.mkdir(parents=True, exist_ok=True)
    files = pd.read_parquet(LIST).set_index("key")
    keys = sorted({k for k, _, _ in wanted if k in files.index})
    with ArchivePool(per_host=8) as pool, ThreadPoolExecutor(8) as ex:
        hdrs = dict(zip(keys, ex.map(lambda k: headers(files.md5sum[k], raw / f"{k}_hdr.json", pool), keys)))
    chips = [chip_at(hdrs[k], ra, dec) if hdrs.get(k) else None for k, ra, dec in wanted]
    plan = {}
    for (k, _, _), chip in zip(wanted, chips):
        if chip:
            f = files.loc[k]
            plan.setdefault(k, [k, dict(md5sum=f.md5sum, filesize=int(f.filesize)), dict(md5sum=f.md5sum_mask, filesize=int(f.filesize_mask)), []])
            if list(chip) not in plan[k][3]:
                plan[k][3].append(list(chip))
    cross_archive.ROOT, cross_archive.RAW = folder, raw
    size = cross_archive.archive_bytes(cross_archive.modal_jobs(plan.values(), raw))
    if size > MOST_BYTES:
        raise SystemExit(f"{size / 1e9:.2f} GB needs its own approval")
    cross_archive.fetch(list(plan.values()), total_bytes=size)
    return [Picture(raw, k, chip[1]) if chip else None for (k, _, _), chip in zip(wanted, chips)]


def detections_of(name: str) -> pd.DataFrame:
    place, which = name.split(":")
    area = R.AREAS[place]()
    d = R.cleaned(area)
    rows = json.loads((R.folder(area) / "leads.json").read_text())[int(which)]["rows"] if which.isdigit() else R.detected(which, d, area)
    out = d.iloc[rows].sort_values("tai").reset_index(drop=True)
    if "mjd" not in out.columns:
        out["mjd"] = out["tai"] - 37 / 86400
    return out


def key_of(exposure: str) -> str:
    return exposure.split("_ooi_")[0].split("_opi_")[0]


def comparison(files: pd.DataFrame, r) -> str | None:
    """The deepest-looking exposure of the same band and place, on a night far from the lead's."""
    near = files[(files.band == r.filter) & (V.apart(r.ra, r.dec, files.ra_center.values, files.dec_center.values) < 0.85) & (abs(files.mjd - r.mjd) > 15)
                 & (files.exposure <= 400) & (pd.to_datetime(files.release_date) < pd.Timestamp("2026-12-24"))]
    return near.sort_values("exposure", ascending=False).key.iloc[0] if len(near) else None


def seen(name: str) -> None:
    folder, d = FOLDER / name.replace(" ", "_").replace(":", "_"), detections_of(name)
    files = pd.read_parquet(LIST)
    pairs = [(key_of(r.exposure), comparison(files, r)) for r in d.itertuples()]
    wanted = [(k, r.ra, r.dec) for (own, other), r in zip(pairs, d.itertuples()) for k in (own, other or own)]
    got = fetched(folder, wanted)
    figure, axes = plt.subplots(2, len(d), figsize=(2.2 * len(d), 4.8), squeeze=False)
    out = []
    for n, r in enumerate(d.itertuples()):
        row = dict(exposure=r.exposure, band=r.filter, mag=round(r.mag_auto, 2), night=int(r.night))
        for line, (what, picture) in enumerate(zip(("here", "other_night"), got[2 * n:2 * n + 2])):
            ax = axes[line, n]
            ax.set_xticks([]), ax.set_yticks([])
            if picture is None or (line == 1 and pairs[n][1] is None):
                row[what] = None
                continue
            m = picture.best_near(r.ra, r.dec, 1.0)
            row[what] = {k: round(m[k], 2) for k in ("snr", "mag", "bad", "off")}
            x, y = picture.pixel(r.ra, r.dec)
            c = picture.cut(x, y, 38)
            low, high = np.nanpercentile(c, [5, 99.3])
            ax.imshow(c, origin="lower", cmap="gray", vmin=low, vmax=high)
            ax.add_patch(plt.Circle((38, 38), 8, fill=False, color="r", lw=.8))
            ax.set_title(f"{pd.Timestamp('1858-11-17') + pd.Timedelta(days=r.mjd):%Y-%m-%d} {r.filter}\n{m['snr']:.0f} sigma" if line == 0 else f"other night\n{m['snr']:.0f} sigma", fontsize=7)
        out.append(row)
        print(row, flush=True)
    figure.tight_layout()
    figure.savefig(folder / "seen.png", dpi=110)
    (folder / "seen.json").write_text(json.dumps(out))


def other_nights(name: str) -> pd.DataFrame:
    """The deepest picture of each night without a linked detection that should show the lead, with its predicted place
    and magnitude. The nights with the smallest regions."""
    d, files = detections_of(name), pd.read_parquet(LIST)
    lead = Lead.of(d)
    v = float(np.mean(d.mag_auto - d["filter"].map(COLOUR).astype(float)))
    f = files[(files.mjd < 61390) & ~np.floor(files.mjd - .5).isin(d.night) & files.band.isin(list(DEPTH)) & (pd.to_datetime(files.release_date) < pd.Timestamp("2026-12-24"))]
    days = np.arange(f.mjd.min() - 10, f.mjd.max() + 20, 10.0)
    path = lead.at(days)
    f = f[V.apart(np.interp(f.mjd, days, np.unwrap(path.ra, period=360)), np.interp(f.mjd, days, path.dec), f.ra_center.values, f.dec_center.values) < 1.2]
    f = f.reset_index(drop=True)
    if not len(f):
        return f
    f = pd.concat([f, lead.at(f.mjd.values + 37 / 86400)[["ra", "dec", "major"]]], axis=1)
    f["expected"] = v + f.band.map(COLOUR).astype(float)
    f["spare"] = f.band.map(DEPTH) + 1.25 * np.log10(f.exposure / 90) - f.expected
    f["night"] = np.floor(f.mjd - .5).astype(int)
    on = V.on_layout(V.layout(JOINED[0]), f.ra_center.values, f.dec_center.values, f.ra.values, f.dec.values)
    f = f[on & (f.major < WIDEST) & (f.spare > DEEP_ENOUGH)]
    return f.sort_values("spare", ascending=False).drop_duplicates("night").sort_values("major").head(MOST_NIGHTS).sort_values("mjd").reset_index(drop=True)


def predict(name: str) -> None:
    folder = FOLDER / name.replace(" ", "_").replace(":", "_")
    folder.mkdir(parents=True, exist_ok=True)
    f = other_nights(name)
    f.to_parquet(folder / "predicted.parquet")
    rule = dict(signal=SIGNAL, same_mag=SAME_MAG, slack_arcsec=SLACK, shifts=SHIFTS, ring_arcsec=RING, pass_share=PASS_SHARE, least_nights=2)
    (folder / "rule.json").write_text(json.dumps(dict(rule, written=time.strftime("%Y-%m-%d %H:%M:%S"))))
    print(f[["key", "band", "exposure", "ra", "dec", "major", "expected", "spare"]].round(4).to_string() if len(f) else "no picture")


def sources(picture: Picture, ra: float, dec: float, half: float) -> np.ndarray:
    """Point sources of SIGNAL or more around a place: arcsec east and north of it, signal to noise, magnitude."""
    x, y = picture.pixel(ra, dec)
    n = int(half / PIXEL)
    c = picture.cut(x, y, n)
    good = np.isfinite(c)
    c = np.where(good, c - np.nanmedian(c), 0)
    size = int(4 * picture.width) + 1
    yy, xx = np.mgrid[-size:size + 1, -size:size + 1]
    w = np.exp(-(xx ** 2 + yy ** 2) / 2 / picture.width ** 2)
    signal = fftconvolve(c, w, "same")
    peak = (signal == maximum_filter(signal, 5)) & good
    noise = 1.4826 * np.median(np.abs(signal[good] - np.median(signal[good])))
    rows, cols = np.nonzero(peak & (signal > .5 * SIGNAL * noise))
    out = []
    for r, q in zip(rows, cols):
        px, py = int(round(x)) - n + q, int(round(y)) - n + r
        m = picture.measure(px, py)
        if m["snr"] >= SIGNAL and m["bad"] < 0.3:
            a, b = picture.wcs.all_pix2world(px, py, 0)
            out.append([(a - ra) * np.cos(np.radians(dec)) * 3600, (b - dec) * 3600, m["snr"], m["mag"]])
    return np.array(out).reshape(-1, 4)


def matches(around: list[np.ndarray], expected: np.ndarray, region: np.ndarray) -> np.ndarray:
    """Whether each picture has a source of the expected brightness in the predicted region (first column) and in the
    same region moved elsewhere (the others). Every picture is moved alike."""
    rng = np.random.default_rng(20261225)
    r, a = rng.uniform(*RING, SHIFTS), rng.uniform(0, 2 * np.pi, SHIFTS)
    shifts = np.r_[[[0, 0]], np.c_[r * np.cos(a), r * np.sin(a)]]
    out = np.zeros((len(around), len(shifts)), bool)
    for n, s in enumerate(around):
        alike = s[np.isnan(s[:, 3]) | (np.abs(s[:, 3] - expected[n]) < SAME_MAG)]
        out[n] = (np.hypot(alike[:, 0, None] - shifts[:, 0], alike[:, 1, None] - shifts[:, 1]) < region[n] + SLACK).any(0)
    return out


def verdict(match: np.ndarray) -> dict:
    nights, others = int(match[:, 0].sum()), match[:, 1:].sum(0)
    share = float((others >= nights).mean())
    return dict(pictures=len(match), nights=nights, displaced_share=share, confirmed=bool(nights >= 2 and share <= PASS_SHARE))


def confirm(name: str) -> None:
    folder = FOLDER / name.replace(" ", "_").replace(":", "_")
    assert (folder / "rule.json").is_file(), "write the prediction first"
    f = pd.read_parquet(folder / "predicted.parquet")
    if not len(f):
        return print("no picture")
    got = fetched(folder, list(zip(f.key, f.ra, f.dec)))
    f = f[[g is not None for g in got]].reset_index(drop=True)
    got = [g for g in got if g is not None]
    around = [sources(picture, row.ra, row.dec, RING[1] + WIDEST + 5) for row, picture in zip(f.itertuples(), got)]
    match = matches(around, f.expected.values, f.major.values)
    figure, axes = plt.subplots(1, len(f), figsize=(2.4 * len(f), 2.9), squeeze=False)
    for n, (row, picture) in enumerate(zip(f.itertuples(), got)):
        s = around[n]
        x, y = picture.pixel(row.ra, row.dec)
        c = picture.cut(x, y, 57)
        axes[0, n].imshow(c, origin="lower", cmap="gray", vmin=np.nanpercentile(c, 5), vmax=np.nanpercentile(c, 99.3))
        axes[0, n].add_patch(plt.Circle((57, 57), (row.major + SLACK) / PIXEL, fill=False, color="r", lw=.8))
        axes[0, n].set_title(f"{row.dateobs_center[:10]} {row.band}\n{'source' if match[n, 0] else 'nothing'}", fontsize=7)
        axes[0, n].set_xticks([]), axes[0, n].set_yticks([])
        nearest = s[np.argsort(np.hypot(s[:, 0], s[:, 1]))[:2]].round(2).tolist()
        print(row.key, row.band, f"expected {row.expected:.1f}, region {row.major:.1f} arcsec,", "match" if match[n, 0] else "no match", nearest, f"chance {match[n, 1:].mean():.3f}", flush=True)
    figure.tight_layout()
    figure.savefig(folder / "confirm.png", dpi=110)
    result = verdict(match)
    (folder / "confirm.json").write_text(json.dumps(result))
    print(result)


def why_known(lead: dict) -> str:
    """The object a lead already is, or nothing. A similar orbit alone is no reason."""
    same = [f"{x['name']} on Skydex" for x in lead.get("look_alikes", []) if x["verdict"] == SAME_OBJECT]
    return ", ".join([f"{m['name']} in the MPC's catalogue" for m in lead.get("known") or []] + [f"{n} on Skydex, {k} positions on the path" for n, k in (lead.get("skydex") or {}).items()] + same)


def followup_candidates(leads: list[dict], min_nights: int = 5, max_nights: int | None = None, prior: bool = False) -> list[int]:
    """Indices of unknown, bound leads meeting the night count and optional TNO orbit prior (q > 25 AU, i < 45 deg)."""
    out = []
    for i, x in enumerate(leads):
        if why_known(x) or not x.get("bound"):
            continue
        n = int(x.get("nights", 0))
        if n < min_nights or (max_nights is not None and n > max_nights):
            continue
        if prior:
            el = x.get("elements") or {}
            if not (el.get("q", 0.0) > 25.0 and el.get("i", 999.0) < 45.0):
                continue
        out.append(i)
    return out


def followup(area_name: str, *flags: str) -> None:
    """Predict (and optionally confirm with --confirm) independent archive pictures for unknown 5+-night leads."""
    do_confirm = "--confirm" in flags
    use_prior = "--prior" in flags
    min_nights = 5
    max_nights = None
    for f in flags:
        if f.startswith("--min="):
            min_nights = int(f.split("=", 1)[1])
        elif f.startswith("--max="):
            max_nights = int(f.split("=", 1)[1])
    area = R.AREAS[area_name]()
    leads = json.loads((R.folder(area) / "leads.json").read_text())
    picked = followup_candidates(leads, min_nights=min_nights, max_nights=max_nights, prior=use_prior)
    print(f"{area_name}: {len(picked)} unknown bound lead(s) (min_nights={min_nights}, prior={use_prior})")
    for i, x in enumerate(leads):
        if why_known(x):
            print(f"skipped {area_name}:{i}, already {why_known(x)}")
        for y in x.get("look_alikes", []):
            print(f"{area_name}:{i} has an orbit like {y['name']}: {y['verdict']}")
    chips = 0
    for i in picked:
        name = f"{area_name}:{i}"
        print(f"--- {name} ({leads[i]['nights']} nights, {leads[i].get('au')} AU, V={leads[i].get('V')}) ---", flush=True)
        predict(name)
        pred_path = FOLDER / name.replace(" ", "_").replace(":", "_") / "predicted.parquet"
        if pred_path.is_file():
            chips += len(pd.read_parquet(pred_path))
        if do_confirm:
            confirm(name)
    print(f"Total predicted chips: {chips} (~{chips * 6} MB estimate)")


if __name__ == "__main__":
    dict(list=make_list, seen=seen, predict=predict, confirm=confirm, followup=followup)[sys.argv[1]](*sys.argv[2:])
