"""Alert-stamp vetting of the non-COSMOS three-night links and the four COSMOS leads (exploratory).

    .venv/bin/python -B -m scripts.rubin.link_stamps fetch --fetch   # Fink REST cutouts, 200 MB cap
    .venv/bin/python -B -m scripts.rubin.link_stamps measure

Stamps: Fink's public /api/v1/cutouts (Science, Template, Difference as FITS: image, UNCERT = variance, PSFIMAGE), in
data/rubin/survey_link/retired_348_dev/stamps/. Approved 18 Dec 2026, about 430 alerts, cap 200 MB.

Rules, version 2, set on 18 Dec 2026 after viewing version 1's stamp sheets (so exploratory), applied identically to
positive and negative links. Version 1 fitted no background; bright halos then counted as sources everywhere, and it
had no test for trails.
- Signed difference D (negated for negative-flux alerts). Weighted fit within 2 PSF FWHM of the alert position:
  PSFIMAGE at the sub-pixel position, no background term, with the UNCERT variance. Difference images are
  sky-subtracted, and a constant absorbs the PSF wings (fluxes 10% low against Rubin's). Gives flux, S/N and the
  residual chi2/dof within 1 FWHM.
- Artefact test: the same fit with a trailed PSF (1-6 FWHM long) or a sigma = 1 px point or line (0-6 FWHM long),
  every 10 degrees. An artefact if the best one lowers chi2 by >= 25. A body beyond 30 AU moves far less than a
  pixel in one visit, and nothing on the sky is sharper than the seeing. The rate at nearby positions is reported.
- Reference: the template for positive alerts, the science image for negative ones, fitted with a background
  plane. Its S/N is divided by the robust sigma of the same fit at nearby positions, because coadded templates
  carry correlated noise that UNCERT understates.
- Calibration positions: four stamp corners, 9-10 px from every alert, independent of which link an alert is in.
- A member is clean if difference S/N >= 4, chi2/dof <= 2, no artefact, and calibrated reference |z| < 3.
- A link is clean if all its members are clean.
Writes stamps.json (version 2; version 1 kept as stamps_v1.json) next to followup.json.
"""
import concurrent.futures as cf
import fcntl
import json
import sys
import time
import warnings

import numpy as np

from scripts.rubin import known_decam as K

DIR = K.ROOT / "data" / "rubin" / "survey_link" / "retired_348_dev"
STAMPS = DIR / "stamps"
API = "https://api.lsst.fink-portal.org/api/v1/cutouts"
CAP = 200_000_000
KINDS = ("Science", "Template", "Difference")
SNR_MIN, CHI_MAX, REF_MAX, TRAIL_GAIN = 4.0, 2.0, 3.0, 25.0


def alerts():
    """{diaSourceId: (group, link index)} for every link member and COSMOS lead detection."""
    out = {}
    for i, l in enumerate(K.read(DIR / "followup.json")):
        for s in l["ids"]:
            out[int(s)] = l["kind"]
    for r in K.read(DIR / "late_fourth_diagnostics.json")["reports"]:
        if r["decam"].get("bound"):
            for s in r["link"]["ids"]:
                out[int(s)] = "cosmos"
    return out


def charge(n, note):
    log, lock = STAMPS / "bytes.jsonl", STAMPS / "bytes.lock"
    with lock.open("a") as guard:
        fcntl.flock(guard, fcntl.LOCK_EX)
        total = sum(json.loads(l)[0] for l in log.read_text().splitlines()) if log.exists() else 0
        if total + n > CAP:
            raise RuntimeError(f"stamp budget: {total} bytes used")
        with log.open("a") as f:
            print(json.dumps([n, note]), file=f)
        return total + n


def pull(item):
    import requests

    sid, kind = item
    path = STAMPS / f"{sid}_{kind}.fits"
    if path.exists():
        return 0
    for attempt in range(3):
        try:
            charge(200_000, path.name)
            size = 0
            try:
                r = requests.get(API, params={"diaSourceId": str(sid), "kind": kind, "output-format": "FITS"},
                                 timeout=(12, 60))
                size = len(r.content)
                if r.status_code != 200 or r.content[:6] != b"SIMPLE":
                    raise ValueError(f"HTTP {r.status_code}: {r.content[:120]!r}")
                tmp = path.with_suffix(".part")
                tmp.write_bytes(r.content)
                tmp.rename(path)
                return size
            finally:
                charge(size - 200_000, path.name)
        except (requests.RequestException, ValueError) as e:
            if attempt == 2:
                print("FAILED", path.name, e, flush=True)
                return 0
            time.sleep(3 * (attempt + 1))
        finally:
            time.sleep(0.2)


def fetch():
    STAMPS.mkdir(parents=True, exist_ok=True)
    ids = alerts()
    items = [(s, k) for s in sorted(ids) for k in KINDS]
    print(len(ids), "alerts,", len(items), "stamps", flush=True)
    with cf.ThreadPoolExecutor(4) as pool:
        list(pool.map(pull, items))
    print("have", sum((STAMPS / f"{s}_{k}.fits").exists() for s, k in items), "of", len(items), "; bytes", charge(0, "end"))


def place(psf, x, y, shape):
    """The PSF image centred at sub-pixel (x, y) on an array of `shape`."""
    from scipy.ndimage import shift

    psf = psf / psf.sum()
    cy, cx = np.array(psf.shape) // 2
    xi, yi = int(round(x)), int(round(y))
    moved = shift(psf, (y - yi, x - xi), order=1, mode="constant")
    out = np.zeros(shape)
    for yy in range(shape[0]):
        py = yy - yi + cy
        if 0 <= py < psf.shape[0]:
            lo, hi = max(0, xi - cx), min(shape[1], xi - cx + psf.shape[1])
            out[yy, lo:hi] = moved[py, lo - xi + cx:hi - xi + cx]
    return out


def trailed(psf, length, angle):
    """The PSF averaged along a centred line of `length` pixels at `angle` degrees."""
    from scipy.ndimage import shift

    steps = np.linspace(-length / 2, length / 2, max(3, int(np.ceil(length)) * 2 + 1))
    a = np.radians(angle)
    out = sum(shift(psf, (t * np.sin(a), t * np.cos(a)), order=1, mode="constant") for t in steps)
    return out / out.sum()


def narrow(shape, length, angle, sigma=1.0):
    """A sigma = 1 px Gaussian point (length 0) or line: sharper than any seeing, so an artefact if it fits better."""
    cy, cx = np.array(shape) // 2
    gy, gx = np.indices(shape)
    a = np.radians(angle)
    u = (gx - cx) * np.cos(a) + (gy - cy) * np.sin(a)
    v = -(gx - cx) * np.sin(a) + (gy - cy) * np.cos(a)
    along = np.clip(np.abs(u) - length / 2, 0, None)
    out = np.exp(-0.5 * (along ** 2 + v ** 2) / sigma ** 2)
    return out / out.sum()


def fwhm_of(psf):
    pos = np.clip(psf, 0, None)  # PSF images carry small negative wings; width from the positive part
    cy = psf.shape[0] // 2
    f = 2.3548 * np.sqrt((pos * ((np.indices(psf.shape)[0] - cy) ** 2)).sum() / pos.sum())
    return f if np.isfinite(f) and f > 0 else None


def solve(img, var, win, model, x, y, bg="plane"):
    """Weighted fit of amplitude x model plus a background (plane or constant) over the window; (amp, err, chi2, resid)."""
    gy, gx = np.indices(img.shape)
    parts = [model[win]] + ([np.ones(win.sum())] if bg != "none" else []) + ([(gx - x)[win], (gy - y)[win]] if bg == "plane" else [])
    cols = np.stack(parts, axis=1)
    wt = 1 / var[win]
    a = cols.T @ (cols * wt[:, None])
    try:
        cov = np.linalg.inv(a)
    except np.linalg.LinAlgError:
        return None
    coef = cov @ (cols.T @ (img[win] * wt))
    resid = np.full(img.shape, np.nan)
    resid[win] = img[win] - cols @ coef
    return float(coef[0]), float(np.sqrt(cov[0, 0])), float(np.nansum(resid[win] ** 2 * wt)), resid


def psf_fit(img, unc, psf, x, y, trail=False, bg="plane"):
    """PSF amplitude (plus background) within 2 FWHM of (x, y): S/N, flux, core chi2/dof (1 FWHM), and, with
    trail=True, the chi2 gained by the best artefact model: trailed PSF (1-6 FWHM long), or a sigma = 1 px point
    or line (0-6 FWHM long), every 10 degrees."""
    fwhm = fwhm_of(psf)
    if fwhm is None:
        return None
    var = unc.astype("f8")  # the UNCERT plane holds the variance (its root matches the pixel scatter)
    ok = np.isfinite(img) & np.isfinite(var) & (var > 0)
    gy, gx = np.indices(img.shape)
    r = np.hypot(gx - x, gy - y)
    win = ok & (r <= 2 * fwhm)
    if win.sum() < 10:
        return None
    got = solve(img, var, win, place(psf, x, y, img.shape), x, y, bg)
    if got is None:
        return None
    amp, err, chi2, resid = got
    core = win & (r <= fwhm)
    out = dict(snr=amp / err, flux=amp, chi2_dof=float(np.nansum(resid[core] ** 2 / var[core]) / max(core.sum() - {"none": 1, "const": 2, "plane": 4}[bg], 1)),
               fwhm_px=float(fwhm))
    if trail:
        best = (0.0, 0.0, 0.0)
        models = [(trailed(psf, length * fwhm, angle), length, angle) for length in (1, 2, 3, 4, 6)
                  for angle in range(0, 180, 10)]
        models += [(narrow(psf.shape, length * fwhm, angle), -length, angle) for length in (0, 1, 2, 3, 4, 6)
                   for angle in (range(0, 180, 10) if length else (0,))]
        for m, length, angle in models:
            g = solve(img, var, win, place(m, x, y, img.shape), x, y, bg)
            if g and g[0] > 0 and chi2 - g[2] > best[0]:
                best = (chi2 - g[2], float(length), float(angle))
        out.update(trail_gain=float(best[0]), trail_fwhm=best[1], trail_angle=best[2])
    return out


def measure_one(sid, kind_of, row):
    from astropy.io import fits
    from astropy.wcs import WCS

    st = {}
    for k in KINDS:
        p = STAMPS / f"{sid}_{k}.fits"
        if not p.exists():
            return dict(id=sid, ok=False, reason="missing " + k)
        with fits.open(p) as h:
            st[k] = (h[0].data.astype("f8"), h["UNCERT"].data.astype("f8"), h["PSFIMAGE"].data.astype("f8"), WCS(h[0].header))
    negative = bool(row["isNegative"])
    d, du, dp, w = st["Difference"]
    x, y = w.all_world2pix([[row["ra"], row["dec"]]], 0)[0]
    if not (0 <= x < d.shape[1] and 0 <= y < d.shape[0]):
        return dict(id=sid, ok=False, reason="position off stamp")
    diff = psf_fit(-d if negative else d, du, dp, x, y, trail=True, bg="none")
    ref_img = st["Science" if negative else "Template"]
    ref = psf_fit(ref_img[0], ref_img[1], ref_img[2], x, y)
    if diff is None or ref is None:
        return dict(id=sid, ok=False, reason="no usable pixels")
    return dict(id=sid, ok=True, negative=negative, diff=diff, ref=ref, ref_kind="Science" if negative else "Template")


def judge(m, cal):
    """Clean/fail labels with the calibrated reference noise scale and trail threshold."""
    if not m["ok"]:
        return m
    ref_z = m["ref"]["snr"] / cal["ref_scale"][m["ref_kind"]]
    fails = [n for n, bad in (("faint", m["diff"]["snr"] < SNR_MIN), ("shape", m["diff"]["chi2_dof"] > CHI_MAX),
                              ("artefact", m["diff"]["trail_gain"] >= cal["trail_gain"]),
                              ("static source", abs(ref_z) >= REF_MAX)) if bad]
    return dict(m, ref_z=float(ref_z), clean=not fails, fails=fails)


def random_positions():
    """Calibration: the same tests at four stamp positions 9-10 px from each alert (corners), on every alert."""
    from astropy.io import fits

    raw = dict(Template=[], Science=[], trail=[])
    for p in sorted(STAMPS.glob("*_Difference.fits")):
        sid = p.name.split("_")[0]
        planes = {}
        for k in KINDS:
            with fits.open(STAMPS / f"{sid}_{k}.fits") as h:
                planes[k] = (h[0].data.astype("f8"), h["UNCERT"].data.astype("f8"), h["PSFIMAGE"].data.astype("f8"))
        for (x, y) in ((6, 6), (23, 6), (6, 23), (23, 23)):
            for k in ("Template", "Science"):
                r = psf_fit(*planes[k], x, y)
                if r:
                    raw[k].append(r["snr"])
            r = psf_fit(*planes["Difference"], x, y, trail=True, bg="none")
            if r:
                raw["trail"].append(r["trail_gain"])
    mad = lambda v: float(1.4826 * np.median(np.abs(np.array(v) - np.median(v))))  # noqa: E731
    return dict(raw=raw, ref_scale=dict(Template=mad(raw["Template"]), Science=mad(raw["Science"])),
                trail_gain=TRAIL_GAIN, trail_rate_nearby=float(np.mean(np.array(raw["trail"]) >= TRAIL_GAIN)))


def measure():
    import pyarrow.parquet as pq

    ids = alerts()
    t = pq.read_table(K.ROOT / "data/rubin/survey_link/input.parquet",
                      columns=["diaSourceId", "ra", "dec", "isNegative"]).to_pandas()
    rows = t[t.diaSourceId.isin(list(ids))].set_index("diaSourceId")
    cal = random_positions()
    print("calibration: reference noise scale", {k: round(v, 2) for k, v in cal["ref_scale"].items()},
          "; artefact-model gain >= 25 at nearby positions", f"{cal['trail_rate_nearby']:.1%}", flush=True)
    per = {sid: judge(measure_one(sid, ids[sid], rows.loc[sid]), cal) for sid in sorted(ids)}
    links = []
    for l in K.read(DIR / "followup.json"):
        m = [per[int(s)] for s in l["ids"]]
        links.append(dict(ids=l["ids"], kind=l["kind"], patch=l["patch"], bound=l.get("bound"),
                          deep_nights=l.get("deep_nights"), r_mag=l.get("r_mag"),
                          measured=all(x["ok"] for x in m), clean=all(x["ok"] and x["clean"] for x in m),
                          fails=sorted({f for x in m if x["ok"] for f in x["fails"]})))
    cosmos = []
    for r in K.read(DIR / "late_fourth_diagnostics.json")["reports"]:
        if r["decam"].get("bound"):
            m = [per[int(s)] for s in r["link"]["ids"]]
            cosmos.append(dict(distance_au=r["link"]["distance_au"], bands=r["link"]["bands"],
                               members=[dict(id=x["id"], clean=x.get("clean"), fails=x.get("fails"),
                                             diff_snr=x.get("diff", {}).get("snr"), ref_snr=x.get("ref", {}).get("snr"), ref_z=x.get("ref_z"),
                                             chi2_dof=x.get("diff", {}).get("chi2_dof")) for x in m]))
    v1, v2 = DIR / "stamps_v1.json", DIR / "stamps.json"
    if v2.exists() and not v1.exists() and "trail_gain" not in v2.read_text()[:20000]:
        v2.rename(v1)
    K.write(v2, dict(members=list(per.values()), links=links, cosmos=cosmos, calibration=cal))
    for k in ("Template", "Science"):
        z = np.array(cal["raw"][k]) / cal["ref_scale"][k]
        print(f"check: {k} |z| >= {REF_MAX} at nearby positions: {np.mean(np.abs(z) >= REF_MAX):.1%}")
    for kind in ("pos", "neg"):
        s = [l for l in links if l["kind"] == kind]
        meas = [l for l in s if l["measured"]]
        surv = [l for l in meas if l["bound"] and (l["deep_nights"] or 0) >= 3]
        print(f"{kind}: links {len(s)}, measured {len(meas)}, clean {sum(l['clean'] for l in meas)}; "
              f"triage survivors {len(surv)}, clean {sum(l['clean'] for l in surv)}")
        mem = [per[int(i)] for l in meas for i in l["ids"]]
        print("   member fails:", {f: sum(f in x["fails"] for x in mem) for f in ("faint", "shape", "artefact", "static source")},
              "clean members", sum(x["clean"] for x in mem), "/", len(mem))
    for c in cosmos:
        print("COSMOS %.0f AU %s:" % (c["distance_au"], c["bands"]),
              [(round(m["diff_snr"] or 0, 1), round(m["chi2_dof"] or 0, 2), round(m["ref_z"] or 0, 1), m["fails"])
               for m in c["members"]])
    for kind in ("pos", "neg"):
        for l in [l for l in links if l["kind"] == kind and l["clean"]]:
            print("clean", kind, "patch", l["patch"], "bound", l["bound"], "deep nights", l["deep_nights"],
                  "r %.2f" % (l["r_mag"] or 0), l["ids"])


if __name__ == "__main__":
    warnings.filterwarnings("ignore")
    if sys.argv[1] == "fetch":
        if "--fetch" not in sys.argv:
            sys.exit("transfers need --fetch")
        fetch()
    else:
        measure()
