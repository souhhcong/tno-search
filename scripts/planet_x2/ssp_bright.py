"""Bright-mode search of HSC-SSP PDR3 for Planet X2 and other bodies at 180-2000 AU (docs/hsc-deep-plan.md).

Planet X2 (Lykawka, Bernardinelli & Horner 2026) would be V ~ 18-26, so most of the time it is a plain source in
each single visit. This search uses the pipeline's per-CCD source catalogues (SRC files) instead of images:

1. fetch:   for each visit, download only the source table of every CCD's SRC file (HTTP range requests, about
            a quarter of the file) and keep sources at S/N >= 5 -> data/planet_x2/hsc/ssp/bright/visits/<visit>.npz
2. search:  per sky cell, (a) drop sources seen again within 1" on a night >= 20 days away (static),
            (b) build same-night tracklets (>= 2 visits, slow), (c) link tracklets on >= 3 nights with the
            heliocentric transform on a grid of distances, (d) refit, (e) the same with mirrored parallax
            (a control that real objects cannot pass), (f) the same with injected objects (gravity orbits,
            KBO colours, catalogue-level) to measure what the search finds.

    python3 -B scripts/planet_x2/ssp_bright.py plan              # pick cells and visit order from the inventory
    python3 -B scripts/planet_x2/ssp_bright.py fetch [--max-hours H]
    python3 -B scripts/planet_x2/ssp_bright.py search CELL [--fakes N] [--seed S]
    python3 -B scripts/planet_x2/ssp_bright.py selftest

Signs in with the macOS Keychain item "hsc-ssp" (ssp_query.credential); the password stays in memory.
"""
from __future__ import annotations

import argparse
import base64
import http.client
import json
import shutil
import sys
import time
from pathlib import Path

import numpy as np
sys.path.insert(0, str(next(p for p in Path(__file__).resolve().parents if p.name == "scripts")))
import codepaths  # noqa: E402

codepaths.add()

HOME = Path(__file__).resolve().parents[2] / "data" / "planet_x2" / "hsc" / "ssp" / "bright"
VISITS = HOME / "visits"
HOST = "hsc-release.mtk.nao.ac.jp"
RESERVE = 20e9
ARC = 206264.80624709636

# ---- frozen settings (copied into freeze.json before any real link is looked at) ----
SN_KEEP = 5.0          # sources kept from the catalogues (static veto uses all of them)
SN_USE = 8.0           # sources that may belong to a candidate
STATIC_R = 1.0         # arcsec: a source again within this on another night is static
STATIC_DAYS = 20.0     # ... if that night is at least this far away
TRK_RATE = 1.3         # arcsec/hour: fastest same-night motion (0.8"/hr at 180 AU near opposition)
TRK_SLACK = 0.35       # arcsec added to the same-night match radius
TRK_MIN_DT = 0.0       # hours
MIN_NIGHTS = 3
MIN_MOVE = 3.0         # arcsec: the linked positions must spread at least this far (static sources do not)
D_MIN, D_MAX = 180.0, 2000.0
G_STEP = 2.0e-5        # 1/AU grid step for the heliocentric transform (<= 4" parallax mismatch)
LINK_TOL = 6.0         # arcsec, first match around the predicted position (grid step + orbit curvature)
FIT_RMS = 0.6          # arcsec, rms of the refit (loose; the chi2 below is the real test)
SIG_SYS = 0.05         # arcsec, per-detection astrometric error added to the centroid error
CHI2_MAX = 1.5         # chi2 per degree of freedom of the refit (synthetic: true bodies <= 0.7, mixed >= 1.9)
EPOCH_GAP = 7.0        # days: nights closer than this form one epoch
MIN_EPOCHS = 3         # a linkage needs this many epochs (two nights a day apart only fix a rate)
CELL_DEG = 1.0
BAD_FLAGS = ("base_PixelFlags_flag_edge", "base_PixelFlags_flag_saturatedCenter", "base_PixelFlags_flag_crCenter",
             "base_PixelFlags_flag_suspectCenter", "base_PixelFlags_flag_interpolatedCenter", "base_PixelFlags_flag_bad",
             "base_SdssCentroid_flag", "base_PsfFlux_flag")
WANT = ("coord_ra", "coord_dec", "parent", "deblend_nChild", "base_SdssCentroid_x", "base_SdssCentroid_y",
        "base_PsfFlux_instFlux", "base_PsfFlux_instFluxErr")
MAUNAKEA = (-155.4761, 19.8256, 4139.0)


# ------------------------------------------------------------------------------------------------ inventory
def inventory(name="inband_frames.csv"):
    """Per-CCD rows of the in-band frames: inv/*.csv (inv/make.py writes the RA-split queries), or one named file."""
    import pandas as pd
    if name == "inband_frames.csv":
        parts = sorted((HOME / "inv").glob("*.csv"))
        parts = [q for q in parts if "truncated" not in q.name]
        df = pd.concat([pd.read_csv(q) for q in parts if q.stat().st_size > 200], ignore_index=True)
    else:
        df = pd.read_csv(HOME / name)
    df.columns = [c.strip("# ") for c in df.columns]
    df = df.dropna(subset=["ra2000", "dec2000", "mjd", "zeropt"])
    df = df[df.band.isin(["HSC-G", "HSC-R", "HSC-I", "HSC-Z", "HSC-Y"])]
    # a visit can sit in both layers; keep the Deep/UltraDeep row
    df = df.sort_values("rerun").drop_duplicates(["visit", "ccd"], keep="first")
    return df


def night_of(mjd):
    """HST night label: MJD at local noon before the night (Hawaii is UTC-10)."""
    return np.floor(np.asarray(mjd) - 10 / 24 - 0.5).astype(int)


def plan(args):
    """Sky cells and their visits, best Planet X2 odds and night coverage first -> plan.json."""
    df = inventory()
    vis = df.groupby("visit").agg(rerun=("rerun", "first"), band=("band", "first"), mjd=("mjd", "min"),
                                  ra=("ra2000", "mean"), dec=("dec2000", "mean"), nccd=("ccd", "size"),
                                  exptime=("exptime", "first")).reset_index()
    vis["night"] = night_of(vis.mjd)
    # each CCD belongs to the cell of its centre; a visit is needed by every cell any of its CCDs falls in
    df["cell"] = cell_name(df.ra2000.values, df.dec2000.values)
    cells = []
    for c, g in df.groupby("cell"):
        nights = np.unique(night_of(g.mjd.values))
        ne = n_epochs(np.unique(g.mjd.values))
        ra, dec = cell_centre(c)
        b = ecl_lat(ra, dec)
        cells.append(dict(cell=c, ra=ra, dec=dec, ecl_lat=round(float(b), 2), visits=sorted(map(int, g.visit.unique())), epochs=ne,
                          nights=int(len(nights)), ccds=int(len(g)), layer=str(g.rerun.iloc[0]),
                          x2_per_deg2=float(x2_density(b))))
    # useful cells need >= MIN_NIGHTS nights; order by Planet X2 chance per downloaded CCD, using the area
    # actually covered in >= MIN_EPOCHS epochs (grid of 0.05 deg; a CCD covers ~0.09 deg around its centre)
    good = [c for c in cells if c["nights"] >= MIN_NIGHTS and c["epochs"] >= MIN_EPOCHS]
    by_cell = dict(tuple(df.groupby("cell")))
    gx = np.arange(-0.475, 0.5, 0.05)
    for c in good:
        g = by_cell[c["cell"]]
        ex = ((g.ra2000.values - c["ra"] + 180) % 360 - 180) * np.cos(np.radians(c["dec"]))
        ey = g.dec2000.values - c["dec"]
        ep = np.floor(g.mjd.values / EPOCH_GAP).astype(int)
        X, Y = np.meshgrid(gx, gx)
        X, Y = X.ravel(), Y.ravel()
        near = np.hypot(X[:, None] - ex[None], Y[:, None] - ey[None]) < 0.09
        n_ep = np.array([n_epochs(np.unique(ep[row]) * EPOCH_GAP) if row.any() else 0 for row in near])
        c["area3"] = round(float(np.mean(n_ep >= MIN_EPOCHS)) * CELL_DEG ** 2 * 1.0, 3)
        c["x2_chance"] = c["x2_per_deg2"] * c["area3"]
        c["score"] = c["x2_chance"] / max(c["ccds"], 1)
    good.sort(key=lambda c: -c["score"])
    order, seen = [], set()
    for c in good:
        for v in c["visits"]:
            if v not in seen:
                seen.add(v)
                order.append(v)
    out = dict(written=time.strftime("%Y-%m-%d %H:%M"), cells=good, n_cells_all=len(cells), visit_order=order,
               ccds_total=int(len(df)), visits_total=int(df.visit.nunique()))
    (HOME / "plan.json").write_text(json.dumps(out, indent=1))
    area = len(good) * CELL_DEG ** 2
    print(f"{len(df)} CCD frames in {df.visit.nunique()} visits; {len(cells)} cells, {len(good)} with >= {MIN_NIGHTS} nights in >= {MIN_EPOCHS} epochs; "
          f"area seen in >= {MIN_EPOCHS} epochs ~{sum(c['area3'] for c in good):.0f} deg2; chance Planet X2 is there ~{sum(c['x2_chance'] for c in good) * 100:.2f}%")


def cell_name(ra, dec):
    ra = np.asarray(ra) % 360
    dec = np.asarray(dec)
    i = np.floor(dec / CELL_DEG).astype(int)
    decc = (i + 0.5) * CELL_DEG
    w = CELL_DEG / np.cos(np.radians(decc))
    j = np.floor(ra / w).astype(int)
    return np.char.add(np.char.add(i.astype(str), "_"), j.astype(str))


def cell_centre(name):
    i, j = map(int, name.split("_"))
    decc = (i + 0.5) * CELL_DEG
    w = CELL_DEG / np.cos(np.radians(decc))
    return float((j + 0.5) * w), float(decc)


def ecl_lat(ra, dec):
    from astropy.coordinates import SkyCoord, GeocentricTrueEcliptic
    import astropy.units as u
    return SkyCoord(np.atleast_1d(ra) * u.deg, np.atleast_1d(dec) * u.deg).transform_to(GeocentricTrueEcliptic()).lat.deg[0]


def x2_density(b_deg):
    """Chance per deg2 that Planet X2 is there, our model as in site/build.py (tilt 1-15 deg, uniform)."""
    tilt = np.radians(np.linspace(1, 15, 2801))
    b = np.radians(np.clip(b_deg, -89.9, 89.9))
    h = np.radians(0.05)
    cdf = lambda x: np.mean(.5 + np.arcsin(np.clip(np.sin(x) / np.sin(tilt), -1, 1)) / np.pi)
    return (cdf(b + h) - cdf(b - h)) / (2 * np.pi * (np.sin(b + h) - np.sin(b - h)) * (180 / np.pi) ** 2)


# ------------------------------------------------------------------------------------------------ fetching
class Archive:
    """One persistent HTTPS connection to the file tree; Basic auth from the Keychain, kept in memory."""

    def __init__(self):
        import contextlib
        import io
        from ssp_query import credential
        with contextlib.redirect_stdout(io.StringIO()):
            c = credential("hsc-ssp")
        self.auth = "Basic " + base64.b64encode(f"{c['account_name']}:{c['password']}".encode()).decode()
        self.conn = None
        self.bytes = 0

    def head_bytes(self, path, need):
        """The first bytes of a file, read from the stream until need(bytes) says how many are enough; then the
        connection is dropped (the archive ignores Range headers and would send the whole file). None on 404."""
        for attempt in range(5):
            conn = None
            try:
                conn = http.client.HTTPSConnection(HOST, timeout=300)
                conn.request("GET", "/archive/filetree/" + path, headers={"Authorization": self.auth})
                r = conn.getresponse()
                if r.status == 404:
                    r.read()
                    return None
                if r.status != 200:
                    raise IOError(f"HTTP {r.status} for {path}")
                buf = bytearray()
                want = 2880 * 30
                while len(buf) < want:
                    chunk = r.read(min(1 << 18, want - len(buf)))
                    if not chunk:
                        break
                    buf += chunk
                    n = need(bytes(buf))
                    if n is not None:
                        want = n
                self.bytes += len(buf)
                return bytes(buf[:want])
            except (OSError, http.client.HTTPException) as e:
                if isinstance(e, IOError) and "HTTP 4" in str(e):
                    raise
                time.sleep(5 * (attempt + 1))
            finally:
                if conn is not None:
                    conn.close()
        raise IOError(f"failed 5 times: {path}")

    def get(self, path, start=None, end=None):
        """Bytes of path (optionally a range); None on 404."""
        hdr = {"Authorization": self.auth}
        if start is not None:
            hdr["Range"] = f"bytes={start}-{end}"
        for attempt in range(5):
            try:
                if self.conn is None:
                    self.conn = http.client.HTTPSConnection(HOST, timeout=300)
                self.conn.request("GET", "/archive/filetree/" + path, headers=hdr)
                r = self.conn.getresponse()
                body = r.read()
                if r.status == 404:
                    return None
                if r.status not in (200, 206):
                    raise IOError(f"HTTP {r.status} for {path}")
                if start is not None and r.status == 200:
                    body = body[start:end + 1]
                self.bytes += len(body)
                return body
            except (OSError, http.client.HTTPException) as e:
                if isinstance(e, IOError) and "HTTP 4" in str(e):
                    raise
                self.conn = None
                time.sleep(5 * (attempt + 1))
        raise IOError(f"failed 5 times: {path}")


def parse_header(raw, start):
    """FITS header starting at byte `start`: (cards dict, list of (TTYPE, TFORM), data offset)."""
    cards, cols, pos = {}, {}, start
    while True:
        block = raw[pos:pos + 2880]
        if len(block) < 2880:
            return None
        pos += 2880
        done = False
        for k in range(36):
            card = block[80 * k:80 * k + 80].decode("ascii", "replace")
            key = card[:8].strip()
            if key == "END":
                done = True
                break
            if card[8:10] == "= ":
                val = card[10:].split("/")[0].strip().strip("'").strip()
                cards[key] = val
        if done:
            break
    n = int(cards.get("TFIELDS", 0))
    cols = [(cards[f"TTYPE{i}"], cards[f"TFORM{i}"]) for i in range(1, n + 1)]
    return cards, cols, pos


FORM = {"K": (">i8", 8), "J": (">i4", 4), "D": (">f8", 8), "E": (">f4", 4), "I": (">i2", 2)}


def src_table(arch, path):
    """The pipeline's source table of one SRC file, fetched by range: dict of the columns we use."""
    def need(buf):
        p0 = parse_header(buf, 0)
        if p0 is None:
            return None
        p1 = parse_header(buf, p0[2])
        if p1 is None:
            return None
        return p1[2] + int(p1[0]["NAXIS1"]) * int(p1[0]["NAXIS2"])
    head = arch.head_bytes(path, need)
    if head is None:
        return None
    p0 = parse_header(head, 0)
    if p0 is None:
        raise IOError(f"{path}: primary header longer than expected")
    p1 = parse_header(head, p0[2])
    if p1 is None:
        raise IOError(f"{path}: table header longer than expected")
    cards, cols, off = p1
    rowb, nrow = int(cards["NAXIS1"]), int(cards["NAXIS2"])
    data = head[off:off + rowb * nrow]
    if len(data) < rowb * nrow:
        raise IOError(f"{path}: file ended inside the table")
    names, formats, offsets, pos = [], [], [], 0
    flags_off = flags_bits = None
    for name, form in cols:
        if form.endswith("X"):
            nb = int(form[:-1])
            if name == "flags":
                flags_off, flags_bits = pos, nb
            pos += (nb + 7) // 8
            continue
        rep = int(form[:-1]) if form[:-1] else 1
        code = form[-1]
        if code not in FORM or rep != 1:
            raise IOError(f"{path}: unexpected column {name} {form}")
        if name in WANT:
            names.append(name)
            formats.append(FORM[code][0])
            offsets.append(pos)
        pos += FORM[code][1]
    if pos != rowb:
        raise IOError(f"{path}: row size {pos} != {rowb}")
    arr = np.frombuffer(data, dtype=np.dtype(dict(names=names, formats=formats, offsets=offsets, itemsize=rowb)), count=nrow)
    out = {n: arr[n].astype(np.float64 if arr[n].dtype.kind == "f" else np.int64) for n in names}
    fl = np.frombuffer(data, dtype=np.uint8).reshape(nrow, rowb)[:, flags_off:flags_off + (flags_bits + 7) // 8]
    bits = np.unpackbits(fl, axis=1)[:, :flags_bits].astype(bool)
    flag_names = [cards[f"TFLAG{i}"] for i in range(1, flags_bits + 1)]
    bad = np.zeros(nrow, bool)
    for f in BAD_FLAGS:
        if f in flag_names:
            bad |= bits[:, flag_names.index(f)]
    out["bad"] = bad
    return out


def visit_paths(rows):
    """Archive paths of one visit's SRC files (band folder HSC-R2/HSC-I2 tried when HSC-R/HSC-I is missing)."""
    return [(int(r.ccd), f"{r.rerun}/{int(r.pointing):05d}/{r.band}/output/SRC-{int(r.visit):07d}-{int(r.ccd):03d}.fits")
            for r in rows.itertuples()]


def fetch_visit(arch, rows, blank=None):
    """Download one visit's source tables; keep S/N >= SN_KEEP sources and each CCD's footprint and depth."""
    ra, dec, flux, err, ccd, bad, parent = [], [], [], [], [], [], []
    feet, depth = {}, {}
    swap = None
    for c, path in visit_paths(rows):
        band = path.split("/")[2]
        # from 2016 the r and i filters were replaced; their files sit under HSC-R2 / HSC-I2
        t = src_table(arch, path.replace(f"/{band}/", f"/{band}2/")) if swap else src_table(arch, path)
        if t is None and swap is None:
            t = src_table(arch, path.replace(f"/{band}/", f"/{band}2/"))
            swap = t is not None
        if t is None:
            continue
        if blank is not None:
            t = blank(t)
        r = np.degrees(t["coord_ra"]) % 360
        d = np.degrees(t["coord_dec"])
        f, e = t["base_PsfFlux_instFlux"], t["base_PsfFlux_instFluxErr"]
        ok = np.isfinite(r) & np.isfinite(d) & np.isfinite(f) & np.isfinite(e) & (e > 0)
        sn = np.where(ok, f / np.where(e > 0, e, 1), 0)
        # footprint: affine fit pixel -> sky on all sources, evaluated at the CCD corners
        x, y = t["base_SdssCentroid_x"], t["base_SdssCentroid_y"]
        g = ok & np.isfinite(x) & np.isfinite(y)
        if g.sum() < 20:
            continue
        A = np.c_[x[g], y[g], np.ones(g.sum())]
        r0 = float(np.median(r[g]))
        rr = ((r[g] - r0 + 180) % 360 - 180)
        cr, *_ = np.linalg.lstsq(A, rr, rcond=None)
        cd, *_ = np.linalg.lstsq(A, d[g], rcond=None)
        cx = np.array([0, 2047, 2047, 0], float)
        cy = np.array([0, 0, 4175, 4175], float)
        C = np.c_[cx, cy, np.ones(4)]
        feet[c] = np.c_[(C @ cr + r0) % 360, C @ cd]
        # depth: flux error of faint sources (sky-limited), as the 1-sigma flux of a point source
        faint = ok & (sn > 4) & (sn < 12)
        depth[c] = float(np.median(e[faint])) if faint.sum() >= 5 else float(np.median(e[ok]))
        k = ok & (sn >= SN_KEEP)
        ra.append(r[k]); dec.append(d[k]); flux.append(f[k]); err.append(e[k])
        ccd.append(np.full(k.sum(), c, np.int16)); bad.append(t["bad"][k]); parent.append(t["deblend_nChild"][k] > 0)
    if not ra:
        return None
    cat = lambda xs, dt: np.concatenate(xs).astype(dt)
    return dict(ra=cat(ra, np.float64), dec=cat(dec, np.float64), flux=cat(flux, np.float32), err=cat(err, np.float32),
                ccd=cat(ccd, np.int16), bad=cat(bad, bool), parent=cat(parent, bool),
                feet_ccd=np.array(sorted(feet), np.int16), feet=np.array([feet[k] for k in sorted(feet)]),
                depth=np.array([depth[k] for k in sorted(feet)], np.float32))


def x_blanker(mjd):
    """Drop catalogue sources within 60" of where the four X-tile detections are predicted at this time, so the
    pilot never sees the pixels the frozen SSP test (data/planet_x2/hsc/ssp/freeze.json) is about."""
    import ssp_test as T
    rep_, tiles = T.detections()
    pts = []
    for k in (2, 6, 8, 10):
        c = rep_[k]
        ra, dec = T.track_radec(c, tiles[(c["field"], c["tile"])], [mjd])
        pts.append((float(np.atleast_1d(ra)[0]), float(np.atleast_1d(dec)[0])))
    P = unit(*np.array(pts).T)

    def blank(t):
        v = unit(np.degrees(t["coord_ra"]), np.degrees(t["coord_dec"]))
        near = (v @ P.T).max(1) > np.cos(np.radians(60 / 3600))
        return {k: a[~near] for k, a in t.items()}
    return blank


def save_visit(folder, v, g, out):
    meta = g.iloc[0]
    np.savez_compressed(folder / f"{v}.part.npz", **out, mjd=float(g.mjd.min()), band=str(meta.band),
                        zeropt=g.set_index("ccd").zeropt.reindex(out["feet_ccd"]).values.astype(np.float32),
                        seeing=float(g.seeing.median()), exptime=float(meta.exptime), rerun=str(meta.rerun))
    (folder / f"{v}.part.npz").rename(folder / f"{v}.npz")


def fetch(args):
    global VISITS
    df = inventory(args.inventory)
    P = json.loads((HOME / args.plan).read_text())
    if args.cells:
        # in-band search: cell by cell in plan order, only the CCDs whose centre is in the cell or 0.12 deg around it
        arch = Archive()
        t0 = time.time()
        for c in P["cells"][:args.cells][args.part::args.parts]:
            VISITS = HOME / args.dir / c["cell"]
            VISITS.mkdir(parents=True, exist_ok=True)
            half = CELL_DEG / 2 + 0.12
            g_all = df[(np.abs(((df.ra2000 - c["ra"] + 180) % 360 - 180) * np.cos(np.radians(c["dec"]))) < half)
                       & (np.abs(df.dec2000 - c["dec"]) < half)]
            todo = [v for v in sorted(g_all.visit.unique()) if not (VISITS / f"{v}.npz").exists()]
            print(f"cell {c['cell']}: {len(g_all)} CCDs in {g_all.visit.nunique()} visits, {len(todo)} visits to fetch", flush=True)
            for v, g in g_all[g_all.visit.isin(todo)].groupby("visit"):
                if args.max_hours and time.time() - t0 > args.max_hours * 3600:
                    print("time limit reached", flush=True)
                    return
                if shutil.disk_usage(HOME).free < RESERVE + 2e9:
                    print("stopping: disk reserve", flush=True)
                    return
                b0, tv = arch.bytes, time.time()
                try:
                    out = fetch_visit(arch, g)
                except IOError as e:
                    print(f"visit {v}: {e}", flush=True)
                    continue
                if out is None:
                    print(f"visit {v}: no catalogues", flush=True)
                    continue
                save_visit(VISITS, v, g, out)
                print(f"  cell {c['cell']} visit {v} {g.band.iloc[0]}: {len(out['ra'])} sources from {len(out['feet_ccd'])} CCDs in "
                      f"{time.time() - tv:.0f} s; total {arch.bytes / 1e9:.2f} GB in {(time.time() - t0) / 3600:.2f} h", flush=True)
            print(f"cell {c['cell']} complete", flush=True)
        return
    order = P["visit_order"]
    VISITS = HOME / args.dir
    VISITS.mkdir(parents=True, exist_ok=True)
    arch = Archive()
    t0 = time.time()
    by_visit = {v: g for v, g in df.groupby("visit")}
    todo = [v for v in order if not (VISITS / f"{v}.npz").exists()]
    print(f"{len(order)} visits in plan, {len(todo)} to fetch", flush=True)
    for i, v in enumerate(todo, 1):
        if args.max_hours and time.time() - t0 > args.max_hours * 3600:
            print("time limit reached", flush=True)
            break
        free = shutil.disk_usage(HOME).free
        if free < RESERVE + 2e9:
            print(f"stopping: {free / 1e9:.1f} GB free", flush=True)
            break
        g = by_visit[v]
        b0, tv = arch.bytes, time.time()
        try:
            out = fetch_visit(arch, g, x_blanker(float(g.mjd.min())) if args.blank_x else None)
        except IOError as e:
            print(f"visit {v}: {e}", flush=True)
            continue
        if out is None:
            print(f"visit {v}: no catalogues", flush=True)
            continue
        meta = g.iloc[0]
        save_visit(VISITS, v, g, out)
        mb = (arch.bytes - b0) / 1e6
        el = time.time() - t0
        print(f"[{i}/{len(todo)}] visit {v} {meta.band} {len(out['ra'])} sources from {len(out['feet_ccd'])} CCDs, "
              f"{mb:.0f} MB in {time.time() - tv:.0f} s ({mb / max(time.time() - tv, 1e-3):.2f} MB/s); "
              f"total {arch.bytes / 1e9:.2f} GB in {el / 3600:.2f} h", flush=True)


# ------------------------------------------------------------------------------------------------ geometry
_EPH = {}


def observer_xyz(mjd):
    """Barycentric position (AU, ICRS) of Maunakea and of the Sun at the given UTC MJDs."""
    from astropy.coordinates import EarthLocation, get_body_barycentric
    from astropy.time import Time
    import astropy.units as u
    mjd = np.atleast_1d(np.asarray(mjd, float))
    key = mjd.tobytes()
    if key not in _EPH:
        loc = EarthLocation.from_geodetic(MAUNAKEA[0] * u.deg, MAUNAKEA[1] * u.deg, MAUNAKEA[2] * u.m)
        t = Time(mjd, format="mjd", scale="utc")
        gc = loc.get_gcrs_posvel(t)[0].xyz.to_value(u.au).T
        earth = get_body_barycentric("earth", t).xyz.to_value(u.au).T
        sun = get_body_barycentric("sun", t).xyz.to_value(u.au).T
        _EPH[key] = (earth + gc, sun)
    return _EPH[key]


def unit(ra, dec):
    a, d = np.radians(ra), np.radians(dec)
    return np.c_[np.cos(d) * np.cos(a), np.cos(d) * np.sin(a), np.sin(d)]


def tangent_basis(ra0, dec0):
    a, d = np.radians(ra0), np.radians(dec0)
    u0 = np.array([np.cos(d) * np.cos(a), np.cos(d) * np.sin(a), np.sin(d)])
    e = np.array([-np.sin(a), np.cos(a), 0.0])
    return e, np.cross(u0, e), u0


def helio_xy(dirs, obs, sun, gamma, basis):
    """Barycentric direction of each detection if the body is 1/gamma AU from the barycentre, in a tangent plane (arcsec)."""
    d = 1.0 / gamma
    # distant bodies orbit the barycentre of the Sun and planets, not the Sun (which wobbles ~0.01 AU)
    s = obs                                         # observer relative to the barycentre
    b = np.einsum("ij,ij->i", s, dirs)
    rho = -b + np.sqrt(np.maximum(b * b - (np.einsum("ij,ij->i", s, s) - d * d), 0))
    w = s + rho[:, None] * dirs                     # body relative to the Sun
    w /= np.linalg.norm(w, axis=1)[:, None]
    e, n, u0 = basis
    z = w @ u0
    return np.c_[(w @ e) / z, (w @ n) / z] * ARC


def to_xy(ra, dec, basis):
    e, n, u0 = basis
    v = unit(ra, dec)
    z = v @ u0
    return np.c_[(v @ e) / z, (v @ n) / z] * ARC


def inside(poly_xy, pts):
    """Points inside a convex quadrilateral (either orientation)."""
    s = None
    ok = np.ones(len(pts), bool)
    for k in range(4):
        a, b = poly_xy[k], poly_xy[(k + 1) % 4]
        cr = (b[0] - a[0]) * (pts[:, 1] - a[1]) - (b[1] - a[1]) * (pts[:, 0] - a[0])
        if s is None:
            s = np.sign(np.median(cr)) or 1.0
        ok &= cr * s >= 0
    return ok


# ------------------------------------------------------------------------------------------------ search
def load_cell(cell, plan_cells):
    """All kept sources from the cell's visits, inside the cell plus a margin, in the cell's tangent plane."""
    c = next(x for x in plan_cells if x["cell"] == cell)
    basis = tangent_basis(c["ra"], c["dec"])
    half = c.get("half_deg", CELL_DEG / 2) * 3600 + 120
    rows, feet = [], []
    for v in c["visits"]:
        p = VISITS / f"{v}.npz"
        if not p.exists():
            continue
        z = np.load(p)
        xy = to_xy(z["ra"], z["dec"], basis)
        k = (np.abs(xy[:, 0]) < half) & (np.abs(xy[:, 1]) < half)
        zp = dict(zip(z["feet_ccd"].tolist(), z["zeropt"].tolist()))
        for j, cc in enumerate(z["feet_ccd"].tolist()):
            fx = to_xy(z["feet"][j][:, 0], z["feet"][j][:, 1], basis)
            if (np.abs(fx) < half + 800).all(axis=1).any():
                feet.append(dict(visit=v, ccd=cc, xy=fx, depth=float(z["depth"][j]), zp=zp[cc], mjd=float(z["mjd"]),
                                 band=str(z["band"]), seeing=float(z["seeing"])))
        n = int(k.sum())
        rows.append(dict(visit=np.full(n, v), mjd=np.full(n, float(z["mjd"])), x=xy[k, 0], y=xy[k, 1],
                         ra=z["ra"][k], dec=z["dec"][k], flux=z["flux"][k].astype(float), err=z["err"][k].astype(float),
                         bad=z["bad"][k], parent=z["parent"][k], fake=np.full(n, -1),
                         seeing=np.full(n, float(z["seeing"])),
                         zp=np.array([zp.get(int(cc), np.nan) for cc in z["ccd"][k]], float)))
    det = {k: np.concatenate([r[k] for r in rows]) for k in rows[0]} if rows else None
    return c, basis, det, feet


DEPTH_SLACK = 0.5      # mag: another epoch counts as able to see a source if its 5-sigma limit is this much fainter


def seen_elsewhere(det, feet, idx):
    """For each detection in idx: how many other epochs (>= EPOCH_GAP away) had a CCD over it deep enough to detect
    it (5-sigma limit at least DEPTH_SLACK fainter than the detection, colour ignored)."""
    from matplotlib.path import Path as MPath
    mag = np.full(len(idx), np.inf)
    f, zp_of = det["flux"][idx], det.get("zp")
    zp = zp_of[idx] if zp_of is not None else np.full(len(idx), 27.0)
    mag = zp - 2.5 * np.log10(np.maximum(f, 1e-9))
    pts = np.c_[det["x"][idx], det["y"][idx]]
    t = det["mjd"][idx]
    epochs_ok = [set() for _ in idx]
    for ft in feet:
        m5 = ft["zp"] - 2.5 * np.log10(5 * ft["depth"])
        cand = (np.abs(t - ft["mjd"]) >= EPOCH_GAP) & (m5 >= mag + DEPTH_SLACK)
        if not cand.any():
            continue
        k = np.flatnonzero(cand)
        inside_ = MPath(ft["xy"]).contains_points(pts[k])
        ep = int(np.floor(ft["mjd"] / EPOCH_GAP))
        for j in k[inside_]:
            epochs_ok[j].add(ep)
    # epochs closer than EPOCH_GAP may share a bin edge; merge neighbouring bins
    out = np.zeros(len(idx), int)
    for j, e in enumerate(epochs_ok):
        e = sorted(e)
        out[j] = int(len(e) and 1 + np.sum(np.diff(e) > 1))
    return out


def candidates_static(det, feet=None):
    """Detections usable for a candidate: S/N >= SN_USE, clean, not a deblend parent, not seen again >= 20 days away."""
    from scipy.spatial import cKDTree
    sn = det["flux"] / det["err"]
    use = (sn >= SN_USE) & ~det["bad"] & ~det["parent"]
    night = night_of(det["mjd"])
    tree = cKDTree(np.c_[det["x"], det["y"]])
    idx = np.flatnonzero(use)
    keep = np.zeros(len(sn), bool)
    near = tree.query_ball_point(np.c_[det["x"][idx], det["y"][idx]], STATIC_R)
    for i, nb in zip(idx, near):
        nb = np.asarray(nb)
        far = np.abs(det["mjd"][nb] - det["mjd"][i]) >= STATIC_DAYS
        keep[i] = not far.any()
    if feet is not None:
        # a source no other epoch could have seen is neither checkable as static nor linkable: drop it
        k = np.flatnonzero(keep)
        keep[k[seen_elsewhere(det, feet, k) < MIN_EPOCHS - 1]] = False
    return keep, night


def astrom_scatter(det):
    """Per-detection astrometric error from bright static sources seen on different nights (arcsec, robust)."""
    from scipy.spatial import cKDTree
    sn = det["flux"] / det["err"]
    k = np.flatnonzero((sn > 50) & ~det["bad"] & ~det["parent"] & (det["fake"] < 0))
    if len(k) < 100:
        return None
    nt = night_of(det["mjd"][k])
    first = nt == np.unique(nt)[0]
    a, b = k[first], k[~first]
    if not len(a) or not len(b):
        return None
    d, j = cKDTree(np.c_[det["x"][a], det["y"][a]]).query(np.c_[det["x"][b], det["y"][b]], distance_upper_bound=0.5)
    ok = np.isfinite(d)
    dx = det["x"][b][ok] - det["x"][a][j[ok]]
    dy = det["y"][b][ok] - det["y"][a][j[ok]]
    mad = lambda v: 1.4826 * np.median(np.abs(v - np.median(v)))
    return dict(n=int(ok.sum()), sigma_x=round(float(mad(dx) / np.sqrt(2)), 4), sigma_y=round(float(mad(dy) / np.sqrt(2)), 4))


def tracklets(det, keep, night):
    """Same-night groups: >= 2 visits, positions consistent with <= TRK_RATE motion. Returns list of index arrays."""
    from scipy.spatial import cKDTree
    out = []
    idx = np.flatnonzero(keep)
    for nt in np.unique(night[idx]):
        k = idx[night[idx] == nt]
        if len(np.unique(det["visit"][k])) < 2:
            continue
        span_h = (det["mjd"][k].max() - det["mjd"][k].min()) * 24
        r = TRK_RATE * span_h + TRK_SLACK
        tree = cKDTree(np.c_[det["x"][k], det["y"][k]])
        used = np.zeros(len(k), bool)
        for a in range(len(k)):
            if used[a]:
                continue
            nb = [b for b in tree.query_ball_point([det["x"][k[a]], det["y"][k[a]]], r) if not used[b]]
            nb = [b for b in nb if b == a or (abs(det["mjd"][k[b]] - det["mjd"][k[a]]) * 24 * TRK_RATE + TRK_SLACK
                                              >= np.hypot(det["x"][k[b]] - det["x"][k[a]], det["y"][k[b]] - det["y"][k[a]])
                                              and det["visit"][k[b]] != det["visit"][k[a]])]
            vis = det["visit"][k[nb]]
            if len(np.unique(vis)) >= 2:
                # one source per visit: the closest to the seed
                grp = {}
                for b in nb:
                    dd = np.hypot(det["x"][k[b]] - det["x"][k[a]], det["y"][k[b]] - det["y"][k[a]])
                    if det["visit"][k[b]] not in grp or dd < grp[det["visit"][k[b]]][0]:
                        grp[det["visit"][k[b]]] = (dd, b)
                members = [b for _, b in grp.values()]
                used[members] = True
                out.append(k[members])
    return out


def link(det, trk, basis, mirror=False):
    """Link tracklets on >= MIN_NIGHTS nights under the heliocentric transform; returns refit linkages."""
    from scipy.spatial import cKDTree
    if len(trk) < MIN_NIGHTS:
        return []
    t_mjd = np.array([det["mjd"][g].mean() for g in trk])
    nights = night_of(t_mjd)
    if len(np.unique(nights)) < MIN_NIGHTS:
        return []
    # each tracklet's mean direction and time
    dirs = np.array([unit(det["ra"][g], det["dec"][g]).mean(0) for g in trk])
    dirs /= np.linalg.norm(dirs, axis=1)[:, None]
    obs, sun = observer_xyz(t_mjd)
    if mirror:
        obs = -obs
    found = {}
    un = np.unique(nights)
    night_t = {n: float(t_mjd[nights == n].mean()) for n in un}
    for gamma in np.arange(1 / D_MAX, 1 / D_MIN + G_STEP, G_STEP):
        xy = helio_xy(dirs, obs, sun, gamma, basis)
        vmax = np.sqrt(2 * 2.959122e-4 * gamma) * gamma * ARC     # escape speed / distance, arcsec/day
        ids = {n: np.flatnonzero(nights == n) for n in un}
        trees = {n: cKDTree(xy[ids[n]]) for n in un}
        for ia, na in enumerate(un):
            for nb in un[ia + 1:]:
                dt_ab = night_t[nb] - night_t[na]
                hits = trees[na].query_ball_tree(trees[nb], vmax * dt_ab + LINK_TOL)
                pa = np.array([ids[na][i] for i, h in enumerate(hits) for _ in h], int)
                pb = np.array([ids[nb][j] for h in hits for j in h], int)
                if not len(pa):
                    continue
                dt = t_mjd[pb] - t_mjd[pa]
                w = (xy[pb] - xy[pa]) / dt[:, None]
                ok = np.hypot(w[:, 0], w[:, 1]) <= vmax * 1.05 + LINK_TOL / dt
                pa, pb, w = pa[ok], pb[ok], w[ok]
                if not len(pa):
                    continue
                members = [pa, pb]
                for n in un:
                    if n in (na, nb):
                        continue
                    pred = xy[pa] + w * (night_t[n] - t_mjd[pa])[:, None]
                    d, j = trees[n].query(pred, distance_upper_bound=LINK_TOL)
                    members.append(np.where(np.isfinite(d), ids[n][np.minimum(j, len(ids[n]) - 1)], -1))
                M = np.stack(members, 1)
                good = (M >= 0).sum(1) >= MIN_NIGHTS
                for row in M[good]:
                    mem = row[row >= 0]
                    if n_epochs(t_mjd[mem]) < MIN_EPOCHS:
                        continue
                    key = tuple(sorted(int(m) for m in mem))
                    lo, hi = found.get(key, (gamma, gamma))
                    found[key] = (min(lo, gamma), max(hi, gamma))
    out = []
    for key, (g_lo, g_hi) in found.items():
        fit = refit(det, [trk[k] for k in key], basis, (g_lo, g_hi), mirror)
        if fit is not None:
            out.append(dict(tracklets=list(key), **fit))
    # keep the best fit per set of detections, drop subsets of larger linkages
    out.sort(key=lambda r: (-r["n_nights"], r["chi2_dof"]))
    final, taken = [], []
    for r in out:
        s = set(r["tracklets"])
        if any(s <= t for t in taken):
            continue
        taken.append(s)
        final.append(r)
    return final


def orbit_fit(ra, dec, mjd, sig, obs, basis, t0, d0, vr0, c0):
    """Least-squares orbit: barycentric r(t) = r0 + v dt + a0 dt^2 / 2 (a0 = the Sun's pull at r0), seen from obs with
    light-time. Starts from the linear barycentric fit (c0: position and rate in the tangent plane at t0)."""
    from scipy.optimize import least_squares
    e, n, u0 = basis
    w0 = (c0[0, 0] / ARC) * e + (c0[0, 1] / ARC) * n + u0
    w0 /= np.linalg.norm(w0)
    r0 = d0 * w0
    v0 = (c0[1, 0] / ARC * d0) * e + (c0[1, 1] / ARC * d0) * n + vr0 * w0
    seen = to_xy(ra, dec, basis)
    GM, CL = 2.959122e-4, 173.1446

    def model(p):
        r0_, v_ = p[:3] * 1.0, p[3:] * 1e-3
        a0 = -GM * r0_ / np.linalg.norm(r0_) ** 3
        dt = mjd - t0
        pos = r0_ + v_ * dt[:, None] + 0.5 * a0 * dt[:, None] ** 2
        for _ in range(2):
            rho = np.linalg.norm(pos - obs, axis=1)
            te = dt - rho / CL
            pos = r0_ + v_ * te[:, None] + 0.5 * a0 * te[:, None] ** 2
        q = pos - obs
        z = q @ u0
        return np.c_[(q @ e) / z, (q @ n) / z] * ARC

    def res(p):
        return ((model(p) - seen) / sig[:, None]).ravel()
    p0 = np.r_[r0, v0 * 1e3]
    try:
        out = least_squares(res, p0, method="lm", x_scale=np.r_[np.full(3, d0 * 1e-3), np.full(3, 1.0)], max_nfev=400)
    except Exception:
        return None
    rr = np.hypot(*(model(out.x) - seen).T)
    return float(np.sum(out.fun ** 2)), rr


def n_epochs(mjd):
    t = np.sort(np.asarray(mjd))
    return int(1 + np.sum(np.diff(t) >= EPOCH_GAP)) if len(t) else 0


def refit(det, groups, basis, g_range, mirror):
    """Fit distance and linear heliocentric motion to every detection of the linked tracklets."""
    from scipy.optimize import minimize_scalar
    idx = np.concatenate(groups)
    mjd = det["mjd"][idx]
    dirs = unit(det["ra"][idx], det["dec"][idx])
    obs, sun = observer_xyz(mjd)
    if mirror:
        obs = -obs
    t0 = float(mjd.mean())
    sig = np.hypot(0.6 * det["seeing"][idx] / (det["flux"][idx] / det["err"][idx]), SIG_SYS)
    A = np.c_[np.ones(len(idx)), mjd - t0]

    def resid(g, vr=0.0):
        # distance drifts linearly with time (vr AU/day): matters below ~300 AU over years
        xy = helio_xy(dirs, obs, sun, 1.0 / (1.0 / g + vr * (mjd - t0)), basis)
        res = []
        for k in range(2):
            c, *_ = np.linalg.lstsq(A / sig[:, None], xy[:, k] / sig, rcond=None)
            res.append(xy[:, k] - A @ c)
        return np.hypot(*res), xy

    g_lo, g_hi = max(1 / D_MAX * 0.8, g_range[0] - 3 * G_STEP), min(1 / D_MIN * 1.2, g_range[1] + 3 * G_STEP)
    chi = lambda g: float(np.sum((resid(g)[0] / sig) ** 2))
    grid = np.linspace(g_lo, g_hi, 41)
    j = int(np.argmin([chi(g) for g in grid]))
    a, b = grid[max(j - 1, 0)], grid[min(j + 1, 40)]
    g = float(minimize_scalar(chi, bounds=(a, b), method="bounded", options=dict(xatol=1e-11)).x)
    chi2_lin = chi(g)                     # 5 parameters: distance, position, rate
    # then let the distance drift, at most at escape speed
    from scipy.optimize import minimize
    vesc = float(np.sqrt(2 * 2.959122e-4 * g))
    chi2v = lambda p: float(np.sum((resid(p[0] * g, p[1] * vesc)[0] / sig) ** 2)) if 0.5 < p[0] < 2 and abs(p[1]) <= 1 else 1e30
    starts = [(1.0, v) for v in (-0.6, -0.2, 0.0, 0.2, 0.6)]
    best = min((minimize(chi2v, x0, method="Nelder-Mead", options=dict(xatol=1e-6, fatol=1e-3, maxiter=400)) for x0 in starts),
               key=lambda o: o.fun)
    g, vr = float(best.x[0] * g), float(best.x[1] * vesc)
    chi2 = float(best.fun)
    r, xy = resid(g, vr)
    # last: a full orbit (straight line plus the Sun's pull, light-time) through every detection
    c0 = np.linalg.lstsq(A, xy, rcond=None)[0]
    orb = orbit_fit(det["ra"][idx], det["dec"][idx], mjd, sig, obs, basis, t0, 1 / g, vr, c0)
    if orb is not None and orb[0] < chi2:
        chi2, r = orb[0], orb[1]
    ne = n_epochs(mjd)
    # three epochs give six mean positions: a six-parameter orbit fits almost anything, so judge them on 5 parameters
    chi2_judge = chi2_lin / max(2 * len(idx) - 5, 1) if ne <= 3 else chi2 / max(2 * len(idx) - 6, 1)
    raw = to_xy(det["ra"][idx], det["dec"][idx], basis)
    move = float(np.hypot(*(raw.max(0) - raw.min(0))))
    rms = float(np.sqrt(np.mean(r ** 2)))
    if not (1 / D_MAX * 0.95 <= g <= 1 / D_MIN * 1.05):
        return None
    c = np.linalg.lstsq(A, xy, rcond=None)[0]
    rate = float(np.hypot(*c[1]))
    vmax = np.sqrt(2 * 2.959122e-4 * g) * g * ARC
    dof = max(2 * len(idx) - 6, 1)
    return dict(dist_au=round(1 / g, 1), vr_kms=round(vr * 1731.46, 2), rms=round(rms, 3), chi2_dof=round(chi2_judge, 2),
                chi2_orbit_dof=round(chi2 / dof, 2), chi2_lin_dof=round(chi2_lin / max(2 * len(idx) - 5, 1), 2), n_epochs=ne, max_resid=round(float(r.max()), 3), n_det=int(len(idx)),
                n_nights=int(len(np.unique(night_of(mjd)))), move=round(move, 1), rate=round(rate, 3),
                bound=bool(rate <= vmax * 1.05), span_days=round(float(mjd.max() - mjd.min()), 1),
                ra=round(float(det["ra"][idx].mean()), 5), dec=round(float(det["dec"][idx].mean()), 5),
                mag_sn=round(float(np.median(det["flux"][idx] / det["err"][idx])), 1),
                fakes=sorted(set(int(f) for f in det["fake"][idx] if f >= 0)), det=idx.tolist())


def passes(r):
    return (r["chi2_dof"] <= CHI2_MAX and r["rms"] <= FIT_RMS and r["move"] >= MIN_MOVE and r["bound"]
            and r["n_nights"] >= MIN_NIGHTS and r["n_epochs"] >= MIN_EPOCHS)


# ------------------------------------------------------------------------------------------------ fakes
GR_SLOPE, GR_OFF = 2.0, 0.1      # g - r = 2 (r - i) + 0.1: KBO-like (r-i 0.35 -> g-r 0.8), solar (0.12 -> 0.34)


def band_mag(r, ri, iz, band):
    b = band.replace("HSC-", "")[0].lower()
    if band.startswith("NB"):
        return None
    return {"g": r + GR_SLOPE * ri + GR_OFF, "r": r, "i": r - ri, "z": r - ri - iz, "y": r - ri - iz - 0.05}.get(b)


def inject(det, feet, basis, cell_ra, cell_dec, n, seed, mag_range=(20.0, 25.5), half_deg=None):
    """Add catalogue-level detections of n bodies on gravity orbits (orbits.integrate_gravity), KBO colours.

    A body is detected in a visit if it falls on a CCD, its measured flux has S/N >= 5, it is not within 1.5" of
    a real source of that visit, and it survives a 3% random loss (masks, cosmic-ray hits). Positions get the
    centroid error 0.6 x seeing / (S/N)."""
    from orbits import integrate_gravity, kbo_colors, MU, KBO_BRIGHTER, sun_posvel
    from scipy.spatial import cKDTree
    rng = np.random.default_rng(seed)
    pairs = kbo_colors()
    vis_mjd = {}
    for f in feet:
        vis_mjd.setdefault(f["visit"], f["mjd"])
    vlist = sorted(vis_mjd)
    mjds = np.array([vis_mjd[v] for v in vlist])
    obs, sun = observer_xyz(mjds)
    ref = float(np.median(mjds))
    obs_ref, sun_ref = observer_xyz(np.array([ref]))
    sv = sun_posvel(ref)[1]
    feet_by_visit = {}
    for f in feet:
        feet_by_visit.setdefault(f["visit"], []).append(f)
    real_trees = {}
    vis_arr = det["visit"]
    for v in vlist:
        k = vis_arr == v
        real_trees[v] = cKDTree(np.c_[det["x"][k], det["y"][k]]) if k.any() else None
    e, nb, u0 = basis
    half = (half_deg if half_deg else CELL_DEG / 2) * 3600
    add = {k: [] for k in det}
    truth = []
    for i in range(n):
        x0, y0 = rng.uniform(-half, half, 2)
        dist = float(np.exp(rng.uniform(np.log(D_MIN), np.log(D_MAX))))
        line = (x0 / ARC) * e + (y0 / ARC) * nb + u0
        line /= np.linalg.norm(line)
        r0 = obs_ref[0] + dist * line
        rh = float(np.linalg.norm(r0 - sun_ref[0]))
        vd = rng.normal(size=3)
        vd /= np.linalg.norm(vd)
        v0 = vd * np.sqrt(2 * MU / rh) * rng.uniform() ** (1 / 3) * 0.999
        ra_t, dec_t = integrate_gravity(r0, v0 + sv, ref, mjds, obs)
        mag_r = float(rng.uniform(*mag_range))
        ri, iz = pairs[int(rng.uniform() * len(pairs))]
        xy = to_xy(ra_t, dec_t, basis)
        truth.append(dict(id=i, dist=dist, mag_r=mag_r, ri=ri, iz=iz, x0=x0, y0=y0))
        for j, v in enumerate(vlist):
            for f in feet_by_visit[v]:
                if not inside(f["xy"], xy[j:j + 1])[0]:
                    continue
                m = band_mag(mag_r, ri, iz, f["band"])
                if m is None:
                    break
                flux = 10 ** (-0.4 * (m - KBO_BRIGHTER - f["zp"]))
                sig = f["depth"]          # sky-limited; bright bodies are found whatever their noise
                fm = flux + rng.normal() * sig
                sn = fm / sig
                if sn < SN_KEEP or rng.uniform() < 0.03:
                    break
                tr = real_trees[v]
                if tr is not None and tr.query_ball_point(xy[j], 1.5):
                    break
                pe = 0.6 * f["seeing"] / sn
                px, py = xy[j] + rng.normal(size=2) * pe
                # back to ra/dec (small offsets in the tangent plane)
                w = (px / ARC) * e + (py / ARC) * nb + u0
                w /= np.linalg.norm(w)
                for k, val in (("visit", v), ("mjd", mjds[j]), ("x", px), ("y", py),
                               ("ra", np.degrees(np.arctan2(w[1], w[0])) % 360), ("dec", np.degrees(np.arcsin(w[2]))),
                               ("flux", fm), ("err", sig), ("bad", False), ("parent", False), ("fake", i),
                               ("seeing", f["seeing"]), ("zp", f["zp"])):
                    add[k].append(val)
                break
    out = {k: np.concatenate([det[k], np.asarray(add[k], dtype=det[k].dtype)]) for k in det}
    return out, truth


def search(args):
    global VISITS
    VISITS = HOME / args.dir
    if (VISITS / args.cell).is_dir():
        VISITS = VISITS / args.cell
    plan_ = json.loads((HOME / args.plan).read_text())
    c, basis, det, feet = load_cell(args.cell, plan_["cells"])
    if det is None:
        raise SystemExit("no visits of this cell downloaded")
    res = dict(cell=args.cell, ra=c["ra"], dec=c["dec"], visits_used=int(len(np.unique(det["visit"]))),
               visits_planned=len(c["visits"]), settings=settings())
    t0 = time.time()
    if args.fakes:
        det, truth = inject(det, feet, basis, c["ra"], c["dec"], args.fakes, args.seed, half_deg=c.get("half_deg"))
        res["truth"] = truth
    keep, night = candidates_static(det, feet)
    res["astrom_sys"] = astrom_scatter(det)
    trk = tracklets(det, keep, night)
    res["n_det"] = int(len(det["x"]))
    res["n_usable"] = int(keep.sum())
    res["n_tracklets"] = len(trk)
    res["nights"] = int(len(np.unique(night)))
    for mode in ("real", "mirror"):
        links = link(det, trk, basis, mirror=(mode == "mirror"))
        if args.blind and mode == "real":
            links = [r for r in links if r["fakes"]]          # links without any injected body stay unseen
        res[mode] = [r for r in links]
        res[mode + "_passing"] = sum(passes(r) for r in links)
    if args.fakes:
        # which fakes could have been found (>= 3 nights with a tracklet) and which were
        fk = {}
        for g in trk:
            f = det["fake"][g]
            if (f >= 0).all() and len(set(f)) == 1:
                fk.setdefault(int(f[0]), set()).add(int(night_of(det["mjd"][g].mean())))
        findable = {f for f, ns in fk.items() if len(ns) >= MIN_NIGHTS and n_epochs(sorted(ns)) >= MIN_EPOCHS}
        found = set()
        for r in res["real"]:
            if passes(r) and len(r["fakes"]) == 1:
                found.add(r["fakes"][0])
        res["fakes_findable"] = sorted(findable)
        res["fakes_found"] = sorted(found)
    res["seconds"] = round(time.time() - t0, 1)
    tag = f"{args.cell}" + (f"_fakes{args.fakes}_s{args.seed}" if args.fakes else "") + ("_blind" if args.blind else "")
    out = HOME / "results" / f"{tag}.json"
    out.parent.mkdir(exist_ok=True)
    out.write_text(json.dumps(res, default=lambda o: o.tolist() if hasattr(o, "tolist") else str(o)))
    res["candidates"] = sum(passes(r) and not r["fakes"] for r in res["real"])
    real_txt = ("withheld (blind)" if args.blind else
                f"{len(res['real'])} (passing {res['real_passing']}, of them without injected bodies: {res['candidates']})")
    summary = (f"cell {args.cell}: {res['visits_used']}/{res['visits_planned']} visits, {res['nights']} nights, "
               f"{res['n_usable']} usable, {res['n_tracklets']} tracklets; links real {real_txt}, "
               f"mirror {len(res['mirror'])} (passing {res['mirror_passing']})")
    if args.fakes:
        summary += f"; fakes findable {len(res['fakes_findable'])}, found {len(res['fakes_found'])}"
    print(summary + f" [{res['seconds']} s]", flush=True)
    return res


def settings():
    return {k: globals()[k] for k in ("SN_KEEP", "SN_USE", "STATIC_R", "STATIC_DAYS", "TRK_RATE", "TRK_SLACK",
                                      "MIN_NIGHTS", "MIN_MOVE", "D_MIN", "D_MAX", "G_STEP", "LINK_TOL", "FIT_RMS",
                                      "SIG_SYS", "CHI2_MAX", "EPOCH_GAP", "MIN_EPOCHS",
                                      "CELL_DEG", "GR_SLOPE", "GR_OFF")}


def main():
    p = argparse.ArgumentParser()
    sub = p.add_subparsers(dest="cmd", required=True)
    sub.add_parser("plan")
    t = sub.add_parser("selftest")
    t.add_argument("--fakes", type=int, default=200)
    f = sub.add_parser("fetch")
    f.add_argument("--max-hours", type=float, default=0)
    f.add_argument("--inventory", default="inband_frames.csv")
    f.add_argument("--plan", default="plan.json")
    f.add_argument("--dir", default="visits")
    f.add_argument("--blank-x", action="store_true")
    f.add_argument("--cells", type=int, default=0, help="fetch the first N cells of the plan, only their CCDs")
    f.add_argument("--part", type=int, default=0, help="with --parts: take every parts-th cell starting at this one")
    f.add_argument("--parts", type=int, default=1)
    pp = sub.add_parser("pilot")
    pp.add_argument("--half", type=float, default=0)
    s = sub.add_parser("search")
    s.add_argument("cell")
    s.add_argument("--fakes", type=int, default=0)
    s.add_argument("--seed", type=int, default=20261216)
    s.add_argument("--plan", default="plan.json")
    s.add_argument("--dir", default="visits")
    s.add_argument("--blind", action="store_true", help="tuning: keep links that touch no injected body out of the output")
    a = p.parse_args()
    {"plan": plan, "fetch": fetch, "search": search, "selftest": selftest, "pilot": pilot}[a.cmd](a)



# ------------------------------------------------------------------------------------------------ self-test
def synthetic_cell(seed=7, nights=(57000.3, 57001.3, 57030.4, 57330.3, 57390.4, 57720.3), per_night=3,
                   n_static=4000, n_junk=150, ra0=180.0, dec0=0.5):
    """A 1-deg cell observed on Wide-like nights: static sources seen in every visit, single-visit junk, no movers."""
    rng = np.random.default_rng(seed)
    basis = tangent_basis(ra0, dec0)
    half = CELL_DEG * 1800 + 100
    stat = rng.uniform(-half, half, (n_static, 2))
    stat_sn = 10 ** rng.uniform(np.log10(5), 3, n_static)
    rows, feet = {k: [] for k in ("visit", "mjd", "x", "y", "ra", "dec", "flux", "err", "bad", "parent", "fake", "seeing", "zp")}, []
    e, n, u0 = basis
    v = 0
    for nt in nights:
        for k in range(per_night):
            v += 1
            mjd = nt + k * 0.02
            band = ("HSC-G", "HSC-R", "HSC-I", "HSC-Z")[v % 4]
            big = np.array([[-half - 50, -half - 50], [half + 50, -half - 50], [half + 50, half + 50], [-half - 50, half + 50]])
            feet.append(dict(visit=v, ccd=0, xy=big, depth=100.0, zp=27.0 + 0.3 * (band == "HSC-G"), mjd=mjd, band=band, seeing=0.7))
            seen = rng.uniform(size=n_static) < 0.9 + 0.1 * (stat_sn > 8)
            junk = rng.uniform(-half, half, (n_junk, 2))
            xy = np.r_[stat[seen] + rng.normal(size=(seen.sum(), 2)) * 0.05, junk]
            sn = np.r_[stat_sn[seen] * np.exp(rng.normal(size=seen.sum()) * 0.2), rng.uniform(8, 12, n_junk)]
            w = (xy[:, :1] / ARC) * e + (xy[:, 1:] / ARC) * n + u0
            w /= np.linalg.norm(w, axis=1)[:, None]
            m = len(xy)
            for key, val in (("visit", np.full(m, v)), ("mjd", np.full(m, mjd)), ("x", xy[:, 0]), ("y", xy[:, 1]),
                             ("ra", np.degrees(np.arctan2(w[:, 1], w[:, 0])) % 360), ("dec", np.degrees(np.arcsin(w[:, 2]))),
                             ("flux", sn * 100.0), ("err", np.full(m, 100.0)), ("bad", np.zeros(m, bool)),
                             ("parent", np.zeros(m, bool)), ("fake", np.full(m, -1)), ("seeing", np.full(m, 0.7)),
                             ("zp", np.full(m, 27.0 + 0.3 * (band == "HSC-G")))):
                rows[key].append(val)
    det = {k: np.concatenate(v) for k, v in rows.items()}
    return basis, det, feet


def selftest(args):
    basis, det, feet = synthetic_cell()
    t0 = time.time()
    det, truth = inject(det, feet, basis, 180.0, 0.5, args.fakes or 200, 99, mag_range=(19.0, 24.0))
    keep, night = candidates_static(det, feet)
    trk = tracklets(det, keep, night)
    real = link(det, trk, basis)
    mirror = link(det, trk, basis, mirror=True)
    fk = {}
    for g in trk:
        f = det["fake"][g]
        if (f >= 0).all() and len(set(f)) == 1:
            fk.setdefault(int(f[0]), set()).add(int(night_of(det["mjd"][g].mean())))
    findable = {f for f, ns in fk.items() if len(ns) >= MIN_NIGHTS and n_epochs(sorted(ns)) >= MIN_EPOCHS}
    found = {r["fakes"][0] for r in real if passes(r) and len(r["fakes"]) == 1}
    impure = [r for r in real if passes(r) and (len(r["fakes"]) != 1 or (det["fake"][r["det"]] < 0).any())]
    rms = sorted(r["chi2_dof"] for r in real if len(r["fakes"]) == 1 and (det["fake"][r["det"]] >= 0).all())
    junk_trk = sum((det["fake"][g] < 0).any() for g in trk)
    print(f"{len(truth)} bodies; usable {keep.sum()}, tracklets {len(trk)} ({junk_trk} not from bodies); findable {len(findable)}, "
          f"found {len(found & findable)} (+{len(found - findable)}); passing links with real junk {len(impure)}; "
          f"mirror links {len(mirror)}, passing {sum(passes(r) for r in mirror)}; [{time.time() - t0:.0f} s]")
    if rms:
        print("chi2/dof of pure body links: median %.2f, 95%% %.2f, max %.2f" % (np.median(rms), np.percentile(rms, 95), max(rms)))
    dist_found = [t["dist"] for t in truth if t["id"] in found]
    dist_missed = [t["dist"] for t in truth if t["id"] in findable - found]
    print("missed findable at distances:", sorted(round(d) for d in dist_missed)[:20])
    assert len(found & findable) >= 0.9 * len(findable), "linker misses findable bodies"
    assert sum(passes(r) for r in mirror) <= 2, "mirror control passes"
    print("selftest passed")


def pilot(args):
    """Tuning set outside Planet X2's band: the north X-region CCDs of the 38 visits whose archive paths we know.

    Sources within 60" of the four X-tile detections' predicted positions are dropped at download (x_blanker)."""
    import pandas as pd
    x = pd.read_csv(HOME.parent / "x_frames.csv")
    x.columns = [c.strip("# ") for c in x.columns]
    p = pd.read_csv(HOME.parent / "test_files.csv")
    p.columns = [c.strip("# ") for c in p.columns]
    pv = p.drop_duplicates("visit")[["visit", "pointing", "rerun"]]
    m = x.merge(pv, on="visit")
    m = m[m.dec2000 > -5]
    if args.half:
        # a smaller square around the centre: the archive serves about one CCD table per 15-20 s
        ra0, dec0 = float(m.ra2000.mean()), float(m.dec2000.mean())
        m = m[(np.abs((m.ra2000 - ra0) * np.cos(np.radians(dec0))) < args.half) & (np.abs(m.dec2000 - dec0) < args.half)]
    m = m[["rerun", "visit", "ccd", "pointing", "band", "mjd", "exptime", "seeing", "zeropt", "sigma_sky",
           "llcra", "llcdec", "ulcra", "ulcdec", "urcra", "urcdec", "lrcra", "lrcdec", "ra2000", "dec2000"]]
    m.to_csv(HOME / "pilot_frames.csv", index=False)
    ra0, dec0 = float(m.ra2000.mean()), float(m.dec2000.mean())
    half = args.half or float(max((m.ra2000.max() - m.ra2000.min()) * np.cos(np.radians(dec0)), m.dec2000.max() - m.dec2000.min()) / 2 + 0.1)
    vis = m.groupby("visit").size().sort_values(ascending=False).index.tolist()
    cell = dict(cell="pilot_north", ra=ra0, dec=dec0, half_deg=half, visits=[int(v) for v in vis],
                nights=int(len(np.unique(night_of(m.mjd.values)))), ccds=int(len(m)), layer="mixed", ecl_lat=float(ecl_lat(ra0, dec0)))
    (HOME / "plan_pilot.json").write_text(json.dumps(dict(cells=[cell], visit_order=cell["visits"]), indent=1))
    print(f"pilot: {len(m)} CCDs in {len(vis)} visits, {cell['nights']} nights, centre {ra0:.3f} {dec0:.3f}, half size {half:.2f} deg")


if __name__ == "__main__":
    main()
