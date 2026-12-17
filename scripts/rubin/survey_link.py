"""Link the whole-survey Fink export into distant movers (docs/rubin.md, "Whole-survey linking protocol").

    .venv/bin/python -B -m scripts.rubin.survey_link prepare                  # export -> input table, about 1 min
    .venv/bin/python -B -m scripts.rubin.survey_link patches --split development
    .venv/bin/python -B -m scripts.rubin.survey_link run --split development --device metal [--patch N ...] [--workers N]

    .venv/bin/python -B -m scripts.rubin.survey_link verdict --split development   # dry run of the five criteria
    .venv/bin/python -B -m scripts.rubin.survey_link freeze [--name survey_1]
    .venv/bin/python -B -m scripts.rubin.survey_link verify --plan scripts/rubin/plans/survey_1.json
    .venv/bin/python -B -m scripts.rubin.survey_link run --plan scripts/rubin/plans/survey_1.json --split validation [--workers N]

Validation and evaluation sky run only through a frozen plan, whose hashes `run --plan` checks first. There,
links made only of real detections are written to <split>/sealed/ and nothing else reports them.
"""
from __future__ import annotations

import argparse
import json
import math
import time
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
EXPORT = ROOT / "data" / "rubin" / "fink_transfer"
OUT = ROOT / "data" / "rubin" / "survey_link"
JOBS = ("wide_a", "wide_b", "wide_c")
SEED = 20261217
EPS = math.radians(23.4393)
QUALITY = ("pixelFlags_crCenter", "pixelFlags_saturatedCenter", "pixelFlags_streakCenter", "pixelFlags_suspectCenter",
           "centroid_flag", "psfFlux_flag", "glint_trail")
COLUMNS = ("diaSourceId", "diaObjectId", "ssObjectId", "visit", "midpointMjdTai", "ra", "dec", "raErr", "decErr", "band",
           "psfFlux", "psfFluxErr", "snr", "isNegative", "reliability", "extendedness", "trailLength") + QUALITY
PATCH = 4.0     # deg, side of a patch
STEP = 3.5      # deg between patch centres, so patches overlap by 0.5 deg
SPLITS = ("development", "validation", "evaluation")


# ---------------------------------------------------------------- sky split (fixed in the protocol)

def cell_of(ra, dec):
    """One-degree cell id from integer RA and Dec."""
    return ((np.floor(dec).astype(np.int64) + 90) * 360 + np.floor(np.asarray(ra) % 360).astype(np.int64) % 360)


def cell_centre(cell):
    cell = np.asarray(cell)
    return cell % 360 + 0.5, cell // 360 - 90 + 0.5


def separation(ra1, dec1, ra2, dec2):
    a1, d1, a2, d2 = map(np.radians, (ra1, dec1, ra2, dec2))
    c = np.sin(d1) * np.sin(d2) + np.cos(d1) * np.cos(d2) * np.cos(a1 - a2)
    return np.degrees(np.arccos(np.clip(c, -1, 1)))


def validation_strips() -> set[int]:
    return set(np.random.default_rng(SEED).permutation(36)[:18].tolist())


def split_of(cell) -> np.ndarray:
    """0 development, 1 validation, 2 evaluation, per one-degree cell (protocol of 17 December 2026)."""
    from scripts.rubin.fink_fields import fields

    ra, dec = cell_centre(cell)
    dev = np.zeros(np.shape(ra), bool)
    for _, r, d in fields():
        dev |= separation(ra, dec, r, d) < 2.5
    dev |= separation(ra, dec, 330.0, -12.4) < 1.5
    dev |= separation(ra, dec, 338.15, -10.0) < 1.5
    val = np.isin((ra // 10).astype(int), sorted(validation_strips()))
    return np.where(dev, 0, np.where(val, 1, 2))


# ---------------------------------------------------------------- input table

def prepare() -> None:
    """Deduplicated export with the per-row facts the linker needs. Writes OUT/input.parquet and OUT/visits.json."""
    import pyarrow as pa
    import pyarrow.compute as pc
    import pyarrow.dataset as ds
    import pyarrow.parquet as pq

    t0 = time.time()
    t = pa.concat_tables([ds.dataset(EXPORT / j / "parquet", format="parquet").to_table(columns=list(COLUMNS)) for j in JOBS])
    sid = t["diaSourceId"].to_numpy()
    _, first = np.unique(sid, return_index=True)
    t = t.take(np.sort(first))
    n = t.num_rows
    mjd = t["midpointMjdTai"].to_numpy()
    obj = t["diaObjectId"].to_numpy()
    day = np.floor(mjd - 0.5).astype(np.int64)  # Rubin dayObs (UTC-12 h)
    # A diaObjectId seen on one night only: what a mover beyond about 25 AU leaves behind.
    one = np.zeros(n, bool)
    m = obj != 0
    u, inv = np.unique(obj[m], return_inverse=True)
    lo = np.full(len(u), np.iinfo(np.int64).max)
    hi = np.full(len(u), np.iinfo(np.int64).min)
    np.minimum.at(lo, inv, day[m])
    np.maximum.at(hi, inv, day[m])
    one[np.flatnonzero(m)] = (lo == hi)[inv]
    flagged = np.zeros(n, bool)
    for q in QUALITY:
        flagged |= pc.fill_null(t[q], False).to_numpy(zero_copy_only=False)
    cell = cell_of(t["ra"].to_numpy(), t["dec"].to_numpy())
    ucell, cinv = np.unique(cell, return_inverse=True)
    split = split_of(ucell)[cinv].astype(np.int8)
    keep = [c for c in COLUMNS if c not in QUALITY]
    out = t.select(keep).append_column("day", pa.array(day)).append_column("one_night", pa.array(one)) \
        .append_column("flagged", pa.array(flagged)).append_column("cell", pa.array(cell)) \
        .append_column("split", pa.array(split))
    OUT.mkdir(parents=True, exist_ok=True)
    pq.write_table(out, OUT / "input.parquet", row_group_size=1_000_000)
    # Visit footprints for injections: the cells in which each visit has any detection.
    visit = t["visit"].to_numpy()
    uv, vfirst = np.unique(visit, return_index=True)
    vt = {int(v): float(mjd[i]) for v, i in zip(uv, vfirst)}
    key = np.unique(visit * 100000 + cell)
    foot: dict[int, list[int]] = {}
    for v, c in zip((key // 100000).tolist(), (key % 100000).tolist()):
        foot.setdefault(v, []).append(c)
    (OUT / "visits.json").write_text(json.dumps({str(v): dict(mjd=vt[v], cells=foot[v]) for v in sorted(foot)}))
    cand = one & ~flagged & (t["ssObjectId"].to_numpy() == 0)
    neg = t["isNegative"].to_numpy(zero_copy_only=False)
    summary = dict(rows=n, one_night=int(one.sum()), flagged=int(flagged.sum()), positive_candidates=int((cand & ~neg).sum()),
                   negative_candidates=int((cand & neg).sum()), visits=len(foot),
                   by_split={s: dict(positive=int((cand & ~neg & (split == i)).sum()), negative=int((cand & neg & (split == i)).sum()))
                             for i, s in enumerate(SPLITS)}, seconds=round(time.time() - t0))
    (OUT / "input_summary.json").write_text(json.dumps(summary, indent=1))
    print(json.dumps(summary, indent=1))


# ---------------------------------------------------------------- patches

def patch_centres() -> list[tuple[float, float]]:
    """Centres every STEP deg in Dec and every STEP/cos(dec) deg in RA."""
    out = []
    for dec in np.arange(-90 + STEP / 2, 90, STEP):
        k = max(1, int(math.ceil(360 * math.cos(math.radians(dec)) / STEP)))
        out += [(float(i * 360 / k), float(dec)) for i in range(k)]
    return out


def gnomonic(ra, dec, ra0, dec0):
    """Degrees east and north of (ra0, dec0) on the tangent plane, and whether the point is on the near side."""
    a, d, a0, d0 = map(np.radians, (ra, dec, ra0, dec0))
    c = np.sin(d0) * np.sin(d) + np.cos(d0) * np.cos(d) * np.cos(a - a0)
    x = np.cos(d) * np.sin(a - a0) / c
    y = (np.cos(d0) * np.sin(d) - np.sin(d0) * np.cos(d) * np.cos(a - a0)) / c
    return np.degrees(x), np.degrees(y), c > 0


def load_input(split: int):
    import pyarrow.parquet as pq

    return pq.read_table(OUT / "input.parquet", filters=[("split", "==", split)])


def patches_for(split: int) -> list[dict]:
    """Patches holding at least one positive candidate of the split. Index is stable for a given input table."""
    t = load_input(split)
    cand = t["one_night"].to_numpy(zero_copy_only=False) & ~t["flagged"].to_numpy(zero_copy_only=False) & \
        (t["ssObjectId"].to_numpy() == 0) & ~t["isNegative"].to_numpy(zero_copy_only=False)
    col = {"ra": t["ra"].to_numpy()[cand], "dec": t["dec"].to_numpy()[cand]}
    out = []
    for i, (r0, d0) in enumerate(patch_centres()):
        n = len(patch_rows(col, r0, d0))
        if n:
            out.append(dict(index=i, ra=r0, dec=d0, candidates=int(n)))
    return out


def searched_area(split: int) -> float:
    """Searched sky of a split, deg^2: its one-degree cells, weighted by cos(Dec), where the visit footprints
    (cells holding at least one detection of the visit) give at least four nights inside one 20-day window."""
    from collections import defaultdict

    days = defaultdict(set)
    for v in json.loads((OUT / "visits.json").read_text()).values():
        d = int(np.floor(v["mjd"] - 0.5))
        for c in v["cells"]:
            days[c].add(d)
    cells = np.array(sorted(days))
    ok = np.array([best_window(sorted(days[c])) >= 4 for c in cells]) & (split_of(cells) == split)
    return float(np.sum(np.cos(np.radians(cell_centre(cells[ok])[1]))))


# ---------------------------------------------------------------- brightness rule

COLOUR = dict(g=0.70, r=0.0, i=-0.30, z=-0.40, y=-0.45)  # band minus r for a typical TNO (g-r .70, r-i .30, i-z .10, z-y .05)
SPREAD = 0.15  # mag added in quadrature: colour spread and rotation


def r_equivalent(flux, flux_err, band):
    """r-equivalent magnitude and its error, or NaN for u or non-positive flux."""
    flux, flux_err = np.abs(np.asarray(flux, float)), np.asarray(flux_err, float)
    off = np.array([COLOUR.get(b, np.nan) for b in band])
    mag = 31.4 - 2.5 * np.log10(np.where(flux > 0, flux, np.nan)) - off
    err = np.hypot(1.0857 * flux_err / np.where(flux > 0, flux, np.nan), SPREAD)
    return mag, err


def brightness_p(flux, flux_err, band) -> float:
    """Probability of the magnitudes' scatter about their weighted mean, if all come from one constant object."""
    from scipy.stats import chi2

    mag, err = r_equivalent(flux, flux_err, band)
    ok = np.isfinite(mag) & np.isfinite(err)
    if ok.sum() < 2:
        return 1.0
    w = 1 / err[ok] ** 2
    mean = np.sum(w * mag[ok]) / np.sum(w)
    return float(chi2.sf(np.sum(w * (mag[ok] - mean) ** 2), ok.sum() - 1))


# ---------------------------------------------------------------- injections

DISTANCES = (180.0, 250.0, 500.0, 1000.0, 2000.0)
KEEP = 0.7          # chance that a covering visit keeps the object
SNR_MIN = 5.0       # Rubin issues alerts from 5 sigma
MAG_RANGE = (22.5, 24.5)
COLOUR_SPREAD = 0.1


def visit_table(t) -> dict:
    """Per visit: time, band, footprint cells, X05 barycentric position, median flux error and sigma*S/N.
    Cached in OUT/visit_stats.json. Uses all detections of the input for the footprint, candidates for the noise."""
    path = OUT / "visit_stats.json"
    if path.is_file():
        return {int(k): v for k, v in json.loads(path.read_text()).items()}
    import pyarrow.parquet as pq
    from scripts.common.rubin_orbit import site_position

    foot = json.loads((OUT / "visits.json").read_text())
    a = pq.read_table(OUT / "input.parquet", columns=["visit", "band", "psfFluxErr", "raErr", "decErr", "snr", "one_night",
                                                     "flagged", "isNegative"])
    v = a["visit"].to_numpy()
    good = a["one_night"].to_numpy(zero_copy_only=False) & ~a["flagged"].to_numpy(zero_copy_only=False) & \
        ~a["isNegative"].to_numpy(zero_copy_only=False)
    band = a["band"].to_numpy(zero_copy_only=False)
    ferr = a["psfFluxErr"].to_numpy()
    pos = np.hypot(a["raErr"].to_numpy(), a["decErr"].to_numpy()) / np.sqrt(2) * 3600 * a["snr"].to_numpy()  # arcsec x S/N
    order = np.argsort(v, kind="stable")
    v, good, band, ferr, pos = v[order], good[order], band[order], ferr[order], pos[order]
    cuts = np.flatnonzero(np.diff(v)) + 1
    out = {}
    for lo, hi in zip(np.r_[0, cuts], np.r_[cuts, len(v)]):
        k = int(v[lo])
        g = good[lo:hi]
        f = foot[str(k)]
        tdb, xyz = site_position("X05", float(f["mjd"]))
        out[k] = dict(mjd=f["mjd"], tdb=tdb, xyz=[float(x) for x in xyz], cells=f["cells"], band=str(band[lo]),
                      flux_err=float(np.nanmedian(ferr[lo:hi][g])) if g.any() else float(np.nanmedian(ferr[lo:hi])),
                      sigma_snr=float(np.nanmedian(pos[lo:hi][g])) if g.any() else float(np.nanmedian(pos[lo:hi])))
    path.write_text(json.dumps({str(k): x for k, x in out.items()}))
    return out


def make_fakes(split: int, count: int) -> tuple[dict, list[dict]]:
    """Bound objects at each distance, seen at the real visits that cover them. Returns (columns, truth)."""
    from scripts.common.orbits import MU, PULLS, integrate_gravity

    t = load_input(split)
    visits = visit_table(t)
    vk = np.array(sorted(visits))
    vmjd = np.array([visits[k]["mjd"] for k in vk])
    vday = np.floor(vmjd - 0.5).astype(np.int64)
    vcells = [set(visits[k]["cells"]) for k in vk]
    vra, vdec = np.empty(len(vk)), np.empty(len(vk))
    for i, k in enumerate(vk):
        r, d = cell_centre(np.array(visits[k]["cells"]))
        a, b = np.radians(r), np.radians(d)
        m = np.array([np.cos(b) * np.cos(a), np.cos(b) * np.sin(a), np.sin(b)]).mean(axis=1)
        vra[i], vdec[i] = np.degrees(np.arctan2(m[1], m[0])) % 360, np.degrees(np.arcsin(m[2] / np.linalg.norm(m)))
    cells = np.unique(t["cell"].to_numpy())
    own = set(cells.tolist())  # the split's cells: injected detections elsewhere are dropped, like real ones
    cra, cdec = cell_centre(cells)
    weight = np.cos(np.radians(cdec))
    weight /= weight.sum()
    gm = MU * sum(PULLS.values())
    rows: dict[str, list] = {k: [] for k in ("diaSourceId", "ra", "dec", "midpointMjdTai", "day", "psfFlux", "psfFluxErr",
                                             "band", "snr", "reliability", "fake")}
    truth = []
    for di, dist in enumerate(DISTANCES):
        rng = np.random.default_rng(np.random.SeedSequence([SEED, split, int(dist)]))
        for j in range(count):
            obj = di * 100000 + j
            c = rng.choice(len(cells), p=weight)
            ra0 = cra[c] - 0.5 + rng.random()
            dec0 = math.degrees(math.asin(math.sin(math.radians(cdec[c] - 0.5)) + rng.random() *
                                          (math.sin(math.radians(cdec[c] + 0.5)) - math.sin(math.radians(cdec[c] - 0.5)))))
            seen = [i for i in range(len(vk)) if cells[c] in vcells[i]]
            ref = vk[seen[rng.integers(len(seen))]]
            u0 = np.array([math.cos(math.radians(dec0)) * math.cos(math.radians(ra0)),
                           math.cos(math.radians(dec0)) * math.sin(math.radians(ra0)), math.sin(math.radians(dec0))])
            r0 = np.array(visits[ref]["xyz"]) + dist * u0
            vesc = math.sqrt(2 * gm / np.linalg.norm(r0))
            vdir = rng.normal(size=3)
            v0 = vdir / np.linalg.norm(vdir) * vesc * rng.uniform(0, 0.95) ** (1 / 3)  # uniform in the bound velocity ball
            mag_r = rng.uniform(*MAG_RANGE)
            colour = {b: COLOUR[b] + rng.normal(0, COLOUR_SPREAD) for b in COLOUR}
            # Visits within 160 days whose footprint centre is within 5 deg (a visit spans about 3.5 deg).
            near = np.flatnonzero((np.abs(vmjd - visits[ref]["mjd"]) <= 160) & (separation(vra, vdec, ra0, dec0) < 5))
            if not len(near):
                continue
            ra, dec = integrate_gravity(r0, v0, visits[ref]["tdb"], np.array([visits[vk[i]]["tdb"] for i in near]),
                                        np.array([visits[vk[i]]["xyz"] for i in near]))
            cell = cell_of(ra, dec)
            kept = []
            for i, r, d, cc in zip(near, ra, dec, cell):
                vis = visits[vk[i]]
                if cc not in vcells[i] or rng.random() >= KEEP or vis["band"] not in COLOUR or cc not in own:
                    continue
                flux = 10 ** (-0.4 * (mag_r + colour[vis["band"]] - 31.4))
                snr = flux / vis["flux_err"]
                if snr < SNR_MIN:
                    continue
                sig = vis["sigma_snr"] / snr / 3600
                rows["diaSourceId"].append(-(obj * 10000 + len(kept) + 1))
                rows["ra"].append(float(r + rng.normal(0, sig) / math.cos(math.radians(d))))
                rows["dec"].append(float(d + rng.normal(0, sig)))
                rows["midpointMjdTai"].append(vis["mjd"])
                rows["day"].append(int(vday[i]))
                rows["psfFlux"].append(float(flux + rng.normal(0, vis["flux_err"])))
                rows["psfFluxErr"].append(vis["flux_err"])
                rows["band"].append(vis["band"])
                rows["snr"].append(float(snr))
                rows["reliability"].append(np.nan)
                rows["fake"].append(obj)
                kept.append(int(vday[i]))
            truth.append(dict(obj=obj, distance=dist, ra=ra0, dec=dec0, ref_visit=int(ref), mag_r=mag_r,
                              nights=sorted(set(kept)), best_window=best_window(sorted(set(kept)))))
    return rows, truth


def best_window(days: list[int], span: int = 20) -> int:
    """Most distinct nights inside any `span`-day window."""
    return max((sum(1 for x in days if d <= x <= d + span) for d in days), default=0)


# ---------------------------------------------------------------- known TNOs

RECALL = ROOT / "data" / "surveys" / "decam-tno-candidates" / "known_bodies_recall.csv"


def pack(designation: str) -> str | None:
    """MPC packed provisional designation: '2007 OR10' -> 'K07O10R'. None if it is not of that form."""
    import re

    m = re.fullmatch(r"(1[89]|20)(\d\d) ([A-Z])([A-Z])(\d*)", designation.strip())
    if not m:
        return None
    cent, yy, half, second, n = m.groups()
    n = int(n or 0)
    if n >= 620:
        return None
    cyc = f"{n:02d}" if n < 100 else (chr(ord("A") + n // 10 - 10) if n // 10 < 36 else chr(ord("a") + n // 10 - 36)) + str(n % 10)
    return dict(zip(("18", "19", "20"), "IJK"))[cent] + yy + half + cyc + second


def unpack_id(ss: int) -> str:
    return int(ss).to_bytes(8, "big").lstrip(b"\0").decode("ascii", "replace")


def known_tnos(split: int) -> tuple[dict, list[dict]]:
    """Rubin detections of listed objects with a > 30 AU, as injected rows (fake = list index). Labels removed."""
    import csv

    listed = {}
    for r in csv.DictReader(open(RECALL)):
        d = r["designation"]
        prov = d[d.index("(") + 1:d.index(")")] if "(" in d else d
        key = pack(prov)
        if key and float(r["a_au"]) > 30:
            listed[key] = (d, float(r["a_au"]))
    t = load_input(split)
    ss = t["ssObjectId"].to_numpy()
    pos = (ss != 0) & ~t["isNegative"].to_numpy(zero_copy_only=False) & ~t["flagged"].to_numpy(zero_copy_only=False)
    keys = np.array([unpack_id(x) for x in ss[pos]])
    hit = np.isin(keys, list(listed))
    idx = np.flatnonzero(pos)[hit]
    names = sorted(set(keys[hit]))
    num = {k: i for i, k in enumerate(names)}
    rows = {k: t[k].to_numpy(zero_copy_only=False)[idx].tolist() for k in LINK_COLUMNS}
    rows["fake"] = [num[k] for k in keys[hit]]
    day = np.array(rows["day"])
    truth = []
    for k in names:
        nights = sorted({int(x) for x in day[np.array(rows["fake"]) == num[k]]})
        truth.append(dict(obj=num[k], packed=k, designation=listed[k][0], a_au=listed[k][1], nights=nights,
                          best_window=best_window(nights)))
    return rows, truth


# ---------------------------------------------------------------- linking

LINK_COLUMNS = ("diaSourceId", "ra", "dec", "midpointMjdTai", "day", "psfFlux", "psfFluxErr", "band", "snr", "reliability")
P_MIN = 1e-3  # brightness rule: reject a link whose magnitudes are this unlikely for one object


def candidates(split: int, *, negative: bool, fakes: dict | None = None) -> dict:
    """Candidate detections of the split as numpy columns, with injected rows appended (fake = object id, else -1)."""
    t = load_input(split)
    cand = t["one_night"].to_numpy(zero_copy_only=False) & ~t["flagged"].to_numpy(zero_copy_only=False) & \
        (t["ssObjectId"].to_numpy() == 0) & (t["isNegative"].to_numpy(zero_copy_only=False) == negative)
    col = {k: t[k].to_numpy(zero_copy_only=False)[cand] for k in LINK_COLUMNS}
    col["fake"] = np.full(int(cand.sum()), -1, np.int64)
    if fakes:
        for k in col:
            col[k] = np.concatenate([col[k], np.asarray(fakes[k], dtype=col[k].dtype)])
    return col


_CELLS: dict = {}


def _cell_index(ra, dec):
    """Rows grouped by one-degree cell (CSR over 180 x 360 cells), cached for the arrays last asked about."""
    got = _CELLS.get("arrays")
    if got is None or got[0] is not ra or got[1] is not dec:
        cell = (np.clip(np.floor(dec).astype(np.int64) + 90, 0, 179)) * 360 + np.floor(ra).astype(np.int64) % 360
        order = np.argsort(cell, kind="stable")
        start = np.r_[0, np.cumsum(np.bincount(cell, minlength=180 * 360))]
        got = _CELLS["arrays"] = (ra, dec, order, start)
    return got[2], got[3]


def patch_rows(col: dict, r0: float, d0: float):
    """Indices of detections inside the patch square, ascending."""
    ra, dec = col["ra"], col["dec"]
    # Only one-degree cells that can hold a row within PATCH degrees of the centre are read; the exact test below
    # then runs on their rows. Declination is padded by 0.01 degrees. In right ascension, haversine gives
    # sin(dRA/2) <= sin(PATCH/2) / sqrt(cos d0 cos d) for such rows, taken at the largest |d| and padded likewise.
    order, start = _cell_index(ra, dec)
    lo, hi = d0 - PATCH - 0.01, d0 + PATCH + 0.01
    rows = np.arange(max(int(np.floor(lo)), -90), min(int(np.floor(hi)), 89) + 1) + 90
    edge = min(max(abs(lo), abs(hi)), 90.0)
    bound = np.sin(np.radians(PATCH / 2)) / np.sqrt(max(np.cos(np.radians(d0)) * np.cos(np.radians(edge)), 0.0) or 1e-300)
    if bound >= 1 or edge >= 89.99:
        cols = np.arange(360)
    else:
        half = np.degrees(2 * np.arcsin(bound)) + 0.01
        cols = np.arange(int(np.floor(r0 - half)), int(np.floor(r0 + half)) + 1) % 360
        cols = np.unique(cols)
    cells = (rows[:, None] * 360 + cols[None, :]).ravel()
    near = np.sort(np.concatenate([order[start[c]:start[c + 1]] for c in cells]))
    idx = near[separation(ra[near], dec[near], r0, d0) < PATCH]
    x, y, front = gnomonic(ra[idx], dec[idx], r0, d0)
    return idx[front & (np.abs(x) <= PATCH / 2) & (np.abs(y) <= PATCH / 2)]


def build_nights(ra, dec, mjd, day, ids, r0: float, d0: float):
    """Night objects in time order on the patch's tangent plane (as fink_fields.build), with t0."""
    from scripts.rubin.rubin_link import Night, basis, observer, project

    frame = basis(r0, d0)
    t0 = float(mjd.min())
    a, d = np.radians(ra), np.radians(dec)
    unit = np.c_[np.cos(d) * np.cos(a), np.cos(d) * np.sin(a), np.sin(d)]
    xy = project(unit @ frame.T)
    nights = []
    for k in np.unique(day):
        m = day == k
        u, ix = np.unique(mjd[m], return_inverse=True)
        nights.append(Night(xy[m], mjd[m] - t0, observer(u, frame)[ix], ids[m]))
    return nights, t0


def search(nights, device: str, min_nights: int, near: bool = False):
    """fink_fields.search with the band selectable: near=True links 25-180 AU (known-object comparison only)."""
    from scripts.rubin.fink_fields import windows

    if device == "metal":
        from scripts.rubin.rubin_link_gpu import link
    else:
        from scripts.rubin.rubin_link import link

    found = {}
    for early, late in windows(nights):
        if len(early) < min_nights:
            continue
        try:
            for _, best in link(early, late or [], device=device, min_nights=min_nights, near=near):
                key = tuple(sorted(best.ids))
                if key not in found or len(best.ids) > len(found[key].ids):
                    found[key] = best
        except ValueError:
            continue
    out, used = [], set()
    for f in sorted(found.values(), key=lambda f: (-len(f.ids), f.chi)):
        if used.intersection(f.ids):
            continue
        used.update(f.ids)
        out.append(f)
    return out


def run_patch(col: dict, patch: dict, device: str, *, shuffles: int = 0, min_nights=(3, 4), near: bool = False,
              split: int = 0) -> dict:
    from scripts.rubin.fink_fields import shuffled

    idx = patch_rows(col, patch["ra"], patch["dec"])
    c = {k: v[idx] for k, v in col.items()}
    res = dict(patch=patch["index"], ra=patch["ra"], dec=patch["dec"], detections=len(idx),
               injected=int((c["fake"] >= 0).sum()))
    if len(idx) < 10:
        return res
    nights, _ = build_nights(c["ra"], c["dec"], c["midpointMjdTai"], c["day"], c["diaSourceId"], patch["ra"], patch["dec"])
    res["nights"] = len(nights)
    pos = {int(s): k for k, s in enumerate(c["diaSourceId"])}

    def describe(f):
        k = [pos[i] for i in f.ids]
        return dict(ids=[str(i) for i in f.ids], nights=len(f.ids), distance_au=round(f.distance, 1), chi=round(f.chi, 2),
                    brightness_p=brightness_p(c["psfFlux"][k], c["psfFluxErr"][k], c["band"][k]),
                    bands="".join(c["band"][k]), snr=[round(float(s), 1) for s in c["snr"][k]],
                    fakes=sorted({int(x) for x in c["fake"][k]}))

    for m in min_nights:
        start = time.time()
        res[f"min{m}"] = dict(links=[describe(f) for f in search(nights, device, m, near)])
        res[f"min{m}"]["seconds"] = round(time.time() - start, 1)
        if shuffles:
            rng = np.random.default_rng(np.random.SeedSequence([SEED, split, 99, patch["index"], m]))
            ctrl = []
            for _ in range(shuffles):
                got = [describe(f) for f in search(shuffled(nights, rng), device, m)]
                ctrl.append(dict(links=len(got), kept=sum(x["brightness_p"] >= P_MIN for x in got)))
            res[f"min{m}"]["controls"] = ctrl
    return res


def run(split: str, device: str, patches: list[int] | None, shuffles: int, negative: bool, inject: int,
        known: bool = False, workers: int = 1, _plan: dict | None = None) -> None:
    if split != "development" and _plan is None:
        raise SystemExit("validation and evaluation sky run only through a frozen plan: run --plan PLAN")
    if device not in ("cpu", "metal"):
        raise SystemExit("pass --device metal (GPU pair search) or --device cpu (rubin_link as it is)")
    s = SPLITS.index(split)
    out = OUT / split
    out.mkdir(parents=True, exist_ok=True)
    fakes = None
    tag = "neg" if negative else "pos"
    if inject:
        if negative:
            raise SystemExit("injections go into the positive detections")
        tag = f"inj{inject}"
        path = out / f"fakes{inject}.json"
        if not path.is_file():
            start = time.time()
            rows, truth = make_fakes(s, inject)
            path.write_text(json.dumps(dict(rows=rows, truth=truth)))
            print(f"{len(truth)} objects, {len(rows['ra'])} detections injected, {time.time() - start:.0f} s", flush=True)
        fakes = json.loads(path.read_text())["rows"]
    if known:
        if negative or inject:
            raise SystemExit("--known runs alone")
        tag = "known"
        path = out / "known.json"
        if not path.is_file():
            rows, truth = known_tnos(s)
            path.write_text(json.dumps(dict(rows=rows, truth=truth)))
            print(f"{len(truth)} known TNOs, {len(rows['ra'])} detections put back", flush=True)
        fakes = json.loads(path.read_text())["rows"]
    col = candidates(s, negative=negative, fakes=fakes)
    plist = step_patches(split, tag, col)
    if patches is not None:
        plist = [p for p in plist if p["index"] in patches]
    todo = [p for p in plist if not (out / f"patch{p['index']:05d}_{tag}.json").is_file()]
    seal = split != "development" and tag != "neg"
    jobs = [(p, out / f"patch{p['index']:05d}_{tag}.json", tag, device, shuffles, known, s, seal) for p in todo]
    if workers > 1:
        from concurrent.futures import ProcessPoolExecutor

        # Largest patches first so the slowest ones do not finish last.
        jobs.sort(key=lambda j: -j[0].get("candidates", 0))
        with ProcessPoolExecutor(workers, initializer=_init_worker, initargs=(col,)) as pool:
            for line in pool.map(_patch_job, jobs):
                print(line, flush=True)
    else:
        _init_worker(col)
        for j in jobs:
            print(_patch_job(j), flush=True)


_COL: dict = {}


def _init_worker(col: dict) -> None:
    _COL.clear()
    _COL.update(col)


def _patch_job(job) -> str:
    p, path, tag, device, shuffles, known, split, seal = job
    start = time.time()
    res = run_patch(_COL, p, device, shuffles=shuffles, near=known, split=split)
    res["seconds"] = round(time.time() - start, 1)
    if seal:
        # Links made only of real detections go to the sealed folder; the patch file and the console keep only
        # the rest (injected, mixed and known-object links) and the shuffle counts.
        hidden = {}
        for m in ("min3", "min4"):
            if m in res:
                hidden[m] = [x for x in res[m]["links"] if x["fakes"] == [-1]]
                res[m]["links"] = [x for x in res[m]["links"] if x["fakes"] != [-1]]
        sealed = path.parent / "sealed"
        sealed.mkdir(exist_ok=True)
        (sealed / path.name).write_text(json.dumps(hidden))
    path.write_text(json.dumps(res, indent=1))
    n3 = len(res.get("min3", {}).get("links", []))
    n4 = len(res.get("min4", {}).get("links", []))
    what = "unsealed links" if seal else "links"
    return (f"patch {p['index']} ({p['ra']:.1f}, {p['dec']:+.1f}) {tag}: {res['detections']} detections on "
            f"{res.get('nights', 0)} nights, {what} {n3}/{n4} (3/4 nights), {res['seconds']} s")


def merged(split: str, tag: str, m: int) -> list[dict]:
    """Links of all patches, overlaps resolved: longer first, then lower chi; a detection is used once. Sealed
    links take part, since they compete for detections, but callers must report nothing about them but counts
    that the protocol allows (none, on validation and evaluation sky)."""
    links = []
    for path in sorted((OUT / split).glob(f"patch*_{tag}.json")):
        links += json.loads(path.read_text()).get(f"min{m}", {}).get("links", [])
        sealed = OUT / split / "sealed" / path.name
        if sealed.is_file():
            links += json.loads(sealed.read_text()).get(f"min{m}", [])
    out, used = [], set()
    for x in sorted(links, key=lambda x: (-x["nights"], x["chi"])):
        if used.intersection(x["ids"]):
            continue
        used.update(x["ids"])
        out.append(x)
    return out


def score(split: str, inject: int, known: bool = False) -> dict:
    """Recovery of injected (or known) objects, and what else was linked."""
    tag = "known" if known else f"inj{inject}"
    truth = json.loads((OUT / split / ("known.json" if known else f"fakes{inject}.json")).read_text())["truth"]
    rep = dict(split=split, objects=len(truth))
    for m in (3, 4):
        links = merged(split, tag, m)
        clean = {}
        mixed = real = 0
        for x in links:
            f = x["fakes"]
            if f == [-1]:
                real += 1
            elif len(f) == 1:
                clean.setdefault(f[0], x)
            else:
                mixed += 1
        by = {}
        for d in (("known",) if known else DISTANCES):
            elig = [o for o in truth if (known or o["distance"] == d) and o["best_window"] >= m]
            got = [o for o in elig if o["obj"] in clean and clean[o["obj"]]["nights"] >= m]
            kept = [o for o in got if clean[o["obj"]]["brightness_p"] >= P_MIN]
            by[str(d) if known else str(int(d))] = dict(eligible=len(elig), recovered=len(got), kept_by_brightness=len(kept),
                                   fraction=round(len(got) / max(1, len(elig)), 3))
        rep[f"min{m}"] = dict(by_distance=by, clean_links=len(clean), mixed_links=mixed)
        if split == "development":
            rep[f"min{m}"]["real_only_links"] = real
    (OUT / split / f"score_{tag}.json").write_text(json.dumps(rep, indent=1))
    return rep


# ---------------------------------------------------------------- freeze, sealed runs, verdict

PLANS = ROOT / "scripts" / "rubin" / "plans"
FROZEN_CODE = ("scripts/rubin/survey_link.py", "scripts/rubin/rubin_link.py", "scripts/rubin/rubin_link_gpu.py",
               "scripts/rubin/rubin_link_metal.metal", "scripts/rubin/rubin_link_metal.m", "scripts/rubin/fink_fields.py",
               "scripts/rubin/rubin_link_gpu_parity.py", "scripts/rubin/test_rubin_link_gpu.py",
               "scripts/common/orbits.py", "scripts/common/rubin_orbit.py")
PARITY_CASES = 28  # rubin_link_gpu_parity.py: 14 cases (8 + 4 development patches, a synthetic patch in two bands) x 3 and 4 nights
STEPS = (("pos", dict(shuffles=20)), ("neg", dict(negative=True)), ("inj600", dict(inject=600)), ("known", dict(known=True)))
CRITERIA = dict(
    recovery="at every distance, at least 90% of injected objects with four nights in one 20-day window are clean "
             "four-night links; mixed links are at most 2% of clean plus mixed four-night links",
    brightness="the brightness rule keeps at least 95% of clean injected and 90% of clean known-TNO four-night links",
    chance="mean over the 20 shuffles of four-night links kept by the brightness rule, summed over patches, at most 0.5 "
           "per 1,000 deg^2 of searched sky; four-night links of the negative run kept by the brightness rule, at most 0.5 "
           "per 1,000 deg^2",
    known="at least 80% of known TNOs with four nights in one 20-day window are clean four-night links",
    complete="every patch of every step has its output file",
)


def step_patches(split: str, tag: str, col: dict) -> list[dict]:
    """Patches a step runs: all of the split's patches; for known TNOs only those holding their detections."""
    plist = json.loads((OUT / f"patches_{split}.json").read_text())
    if tag != "known":
        return plist
    k = col["fake"] >= 0
    sub = {"ra": col["ra"][k], "dec": col["dec"][k]}
    return [p for p in plist if len(patch_rows(sub, p["ra"], p["dec"]))]


def _sha(path: Path) -> str:
    import hashlib

    h = hashlib.sha256()
    with open(path, "rb") as f:
        for block in iter(lambda: f.read(1 << 22), b""):
            h.update(block)
    return h.hexdigest()


def _export_manifest() -> str:
    """SHA-256 over the relative path and size of every file of the three wide exports."""
    import hashlib

    h = hashlib.sha256()
    for job in JOBS:
        for f in sorted((EXPORT / job / "parquet").rglob("*")):
            if f.is_file():
                h.update(f"{f.relative_to(EXPORT)}\t{f.stat().st_size}\n".encode())
    return h.hexdigest()


def _protocol_text() -> str:
    doc = (ROOT / "docs" / "rubin.md").read_text()
    start = doc.index("### Whole-survey linking protocol")
    return doc[start:doc.index("\n### ", start + 1)]


def fingerprint() -> dict:
    import hashlib

    return dict(
        code={f: _sha(ROOT / f) for f in FROZEN_CODE},
        inputs={f: _sha(OUT / f) for f in ("input.parquet", "visits.json", "visit_stats.json",
                                           "patches_validation.json", "patches_evaluation.json")} |
               {"known_bodies_recall.csv": _sha(RECALL)},
        export_manifest=_export_manifest(),
        protocol=hashlib.sha256(_protocol_text().encode()).hexdigest(),
    )


def freeze(name: str) -> Path:
    """Write the frozen plan. Lists the validation and evaluation patches first (metadata, no linking)."""
    path = PLANS / f"{name}.json"
    if path.exists():
        raise SystemExit(f"{path} exists; a frozen plan is never rewritten")
    if "(frozen" not in _protocol_text().splitlines()[0]:
        raise SystemExit("mark the protocol heading in docs/rubin.md as frozen before freezing")
    for split in ("validation", "evaluation"):
        f = OUT / f"patches_{split}.json"
        if not f.is_file():
            f.write_text(json.dumps(patches_for(SPLITS.index(split)), indent=1))
    plan = dict(
        name=name, frozen=time.strftime("%Y-%m-%dT%H:%M:%S%z"), splits=["validation", "evaluation"], device="metal",
        seed=SEED, distances_au=list(DISTANCES), injections_per_distance=600, shuffles=20, primary_min_nights=4,
        steps=[t for t, _ in STEPS], criteria=CRITERIA,
        searched_area_deg2={sp: round(searched_area(SPLITS.index(sp)), 1) for sp in ("validation", "evaluation")},
        patches={sp: len(json.loads((OUT / f"patches_{sp}.json").read_text())) for sp in ("validation", "evaluation")},
        rules=["Validation runs once, then evaluation runs once, and only if validation passed.",
               "Before the first step of a split, rubin_link_gpu_parity.py must report all 28 cases identical and "
               "test_rubin_link_gpu.py must pass.",
               "Links made only of real detections (all steps but the negative run) are sealed until evaluation "
               "has passed or the attempt has failed and been reported.",
               "A crash or a missing patch is a failure, not a retry with new settings; an interrupted run resumes "
               "with the same command.",
               "If validation fails, the attempt stops and is reported (decided 17 December 2026)."],
        hashes=fingerprint(),
    )
    PLANS.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(plan, indent=1))
    return path


def verify(plan: dict) -> None:
    """Stop unless every frozen hash still matches."""
    now = fingerprint()
    bad = [f"{k}: {f}" for k in ("code", "inputs") for f, h in plan["hashes"][k].items() if now[k].get(f) != h]
    bad += [k for k in ("export_manifest", "protocol") if now[k] != plan["hashes"][k]]
    if bad:
        raise SystemExit("frozen plan does not match:\n  " + "\n  ".join(bad))


def parity_gate() -> None:
    """The Metal linker must still give exactly rubin_link's links, and the GPU tests must pass."""
    import unittest

    from scripts.rubin import rubin_link_gpu_parity

    rubin_link_gpu_parity.main()
    rows = json.loads((OUT / "gpu_parity.json").read_text())
    if len(rows) != PARITY_CASES or not all(r["identical"] for r in rows):
        raise SystemExit("parity gate failed: the Metal linker differs from rubin_link")
    got = unittest.TextTestRunner(verbosity=1).run(
        unittest.defaultTestLoader.loadTestsFromName("scripts.rubin.test_rubin_link_gpu"))
    if not got.wasSuccessful():
        raise SystemExit("parity gate failed: test_rubin_link_gpu")


def run_plan(path: Path, split: str, workers: int) -> dict:
    plan = json.loads(Path(path).read_text())
    if split not in plan["splits"]:
        raise SystemExit(f"the plan covers {plan['splits']}")
    verify(plan)
    out = OUT / split
    if (out / "verdict.json").is_file():
        raise SystemExit(f"{split} is finished and locked")
    if split == "evaluation":
        v = OUT / "validation" / "verdict.json"
        if not v.is_file() or not json.loads(v.read_text())["pass"]:
            raise SystemExit("evaluation runs only after validation has passed")
    parity_gate()
    out.mkdir(parents=True, exist_ok=True)
    for tag, kw in STEPS:
        if (out / f"done_{tag}.json").is_file():
            continue
        run(split, plan["device"], None, kw.get("shuffles", 0), kw.get("negative", False), kw.get("inject", 0),
            kw.get("known", False), workers, _plan=plan)
        (out / f"done_{tag}.json").write_text(json.dumps(dict(finished=time.strftime("%Y-%m-%dT%H:%M:%S%z"))))
    rep = verdict(split, plan)
    (out / "verdict.json").write_text(json.dumps(rep, indent=1))
    return rep


def verdict(split: str, plan: dict | None = None) -> dict:
    """The five pass criteria. On development sky this is a dry run of the scorer (plan constants from this file)."""
    s = SPLITS.index(split)
    area = plan["searched_area_deg2"][split] if plan else searched_area(s)
    rep = dict(split=split, searched_area_deg2=round(area, 1), criteria={})
    # 5. every patch of every step has its output
    missing = {}
    for tag, kw in STEPS:
        fk = None
        if kw.get("inject"):
            fk = json.loads((OUT / split / "fakes600.json").read_text())["rows"]
        if kw.get("known"):
            fk = json.loads((OUT / split / "known.json").read_text())["rows"]
        col = candidates(s, negative=kw.get("negative", False), fakes=fk)
        want = step_patches(split, tag, col)
        miss = [p["index"] for p in want if not (OUT / split / f"patch{p['index']:05d}_{tag}.json").is_file()]
        if miss:
            missing[tag] = miss
    rep["criteria"]["complete"] = dict(missing=missing, pass_=not missing)
    if missing:
        rep["pass"] = False
        return rep
    inj, kn = score(split, 600)["min4"], score(split, 0, known=True)["min4"]
    # 1. recovery and mixed links
    frac = {d: x["fraction"] for d, x in inj["by_distance"].items()}
    mixed = inj["mixed_links"] / max(1, inj["clean_links"] + inj["mixed_links"])
    rep["criteria"]["recovery"] = dict(by_distance=inj["by_distance"], mixed_fraction=round(mixed, 4),
                                       pass_=all(f >= 0.90 for f in frac.values()) and mixed <= 0.02)
    # 2. brightness rule
    got = sum(x["recovered"] for x in inj["by_distance"].values())
    kept = sum(x["kept_by_brightness"] for x in inj["by_distance"].values())
    k = kn["by_distance"]["known"]
    bi, bk = kept / max(1, got), k["kept_by_brightness"] / max(1, k["recovered"])
    rep["criteria"]["brightness"] = dict(injected=round(bi, 4), known=round(bk, 4), pass_=bi >= 0.95 and bk >= 0.90)
    # 3. chance links: shuffles and negatives, per 1,000 deg2 of searched sky
    per = np.zeros(20)
    for f in sorted((OUT / split).glob("patch*_pos.json")):
        ctrl = json.loads(f.read_text()).get("min4", {}).get("controls")
        if ctrl:
            per += np.array([c["kept"] for c in ctrl])
    shuffle_rate = per.mean() / area * 1000
    neg = [x for x in merged(split, "neg", 4) if x["brightness_p"] >= P_MIN]
    neg_rate = len(neg) / area * 1000
    rep["criteria"]["chance"] = dict(shuffle_links_per_run=round(float(per.mean()), 3),
                                     shuffle_per_1000_deg2=round(float(shuffle_rate), 3),
                                     negative_links=len(neg), negative_per_1000_deg2=round(neg_rate, 3),
                                     pass_=shuffle_rate <= 0.5 and neg_rate <= 0.5)
    # 4. known TNOs
    rep["criteria"]["known"] = dict(eligible=k["eligible"], recovered=k["recovered"], fraction=k["fraction"],
                                    pass_=k["fraction"] >= 0.80)
    rep["pass"] = all(c["pass_"] for c in rep["criteria"].values())
    return rep


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("what", choices=("prepare", "patches", "run", "score", "verdict", "freeze", "verify"))
    ap.add_argument("--plan", type=Path, help="frozen plan (validation and evaluation sky)")
    ap.add_argument("--name", default="survey_1", help="name of the plan to freeze")
    ap.add_argument("--split", choices=SPLITS, default="development")
    ap.add_argument("--device", choices=["cpu", "metal"])
    ap.add_argument("--patch", type=int, nargs="*")
    ap.add_argument("--shuffles", type=int, default=0)
    ap.add_argument("--negative", action="store_true")
    ap.add_argument("--inject", type=int, default=0, help="objects per distance")
    ap.add_argument("--known", action="store_true", help="known TNOs put back, linked at 25-180 AU")
    ap.add_argument("--workers", type=int, default=1, help="patches linked in parallel")
    a = ap.parse_args()
    if a.what == "prepare":
        prepare()
    elif a.what == "patches":
        if a.split != "development":
            raise SystemExit("the protocol is not frozen: only the development split may be listed")
        p = patches_for(SPLITS.index(a.split))
        (OUT / f"patches_{a.split}.json").write_text(json.dumps(p, indent=1))
        print(f"{len(p)} patches, {sum(x['candidates'] for x in p)} candidate detections (overlaps counted twice)")
    elif a.what == "score":
        print(json.dumps(score(a.split, a.inject, a.known), indent=1))
    elif a.what == "verdict":
        if a.split != "development":
            raise SystemExit("validation and evaluation verdicts come from run --plan")
        rep = verdict("development")
        (OUT / "development" / "verdict_dry_run.json").write_text(json.dumps(rep, indent=1))
        print(json.dumps(rep, indent=1))
    elif a.what == "freeze":
        print(f"frozen: {freeze(a.name)}")
    elif a.what == "verify":
        verify(json.loads(a.plan.read_text()))
        print("all frozen hashes match")
    elif a.plan:
        if a.patch or a.shuffles or a.negative or a.inject or a.known or (a.device and a.device != "metal"):
            raise SystemExit("with --plan, the plan sets every setting; give only --split and --workers")
        print(json.dumps(run_plan(a.plan, a.split, a.workers), indent=1))
    else:
        run(a.split, a.device, a.patch, a.shuffles, a.negative, a.inject, a.known, a.workers)


if __name__ == "__main__":
    main()
