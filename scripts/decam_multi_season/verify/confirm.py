"""Stage-2 unused-epoch pixel verification for DECam Planet X2 leads.

    .venv/bin/python -B scripts/decam_multi_season/verify/confirm.py plan SEARCH_DIR [SEARCH_DIR ...] --out OUT_DIR
    .venv/bin/python -B scripts/decam_multi_season/verify/confirm.py masks OUT_DIR
    .venv/bin/python -B scripts/decam_multi_season/verify/confirm.py fetch OUT_DIR --max-gb 10.0
    .venv/bin/python -B scripts/decam_multi_season/verify/confirm.py test OUT_DIR

Privacy & hard boundaries:
  - Sealed field E2 is strictly rejected.
  - External NOIRLab mask queries send ONLY the public field bounding box and date range.
  - Modal downloads use scripts/common/modal_ccds.py and send ONLY public exposure MD5s and HDU indices.
  - Lead coordinates, cutouts, and reports stay local under OUT_DIR.
"""

from __future__ import annotations

import argparse
from collections import Counter, OrderedDict, defaultdict
import csv
import hashlib
import io
import json
import math
from pathlib import Path
import re
import shutil
import sys
import time
from typing import Any
import warnings

import numpy as np
from scipy import ndimage as ndi

REPO_ROOT = Path(__file__).resolve().parents[3]
SCRIPTS = REPO_ROOT / "scripts"
if str(SCRIPTS) not in sys.path:
    sys.path.insert(0, str(SCRIPTS))
import codepaths  # noqa: E402

codepaths.add()

import kbo_sanity as ks  # noqa: E402
import search_tile as ms17  # noqa: E402
import triage as vl  # noqa: E402
import zero_points  # noqa: E402
from season_layers import CAP, PIX, _offsets_custom  # noqa: E402
import s2_common  # noqa: E402

LOCAL_ARCHIVE_CSV = REPO_ROOT / "data" / "planet_x2" / "band_coverage" / "decam_2012_2023.csv"
NOIRLAB_FIND_URL = "https://astroarchive.noirlab.edu/api/adv_search/find/?limit=5000"
C4D_OOI_RE = re.compile(r"^(c4d_\d{6}_\d{6})_ooi_([grizYV])_")
C4D_OOD_RE = re.compile(r"^(c4d_\d{6}_\d{6})_ood_([grizYV])_")
APPROVED_WINDOWS = {
    (2013, "r"),
    (2014, "r"),
    (2015, "r"),
    (2015, "i"),
    (2015, "g"),
    (2016, "r"),
    (2016, "i"),
    (2016, "g"),
    (2018, "i"),
}
COLOR_VS_VR = {"r": 0.0, "i": -0.35, "g": 0.65, "z": -0.60, "V": 0.0}  # calibrated VR magnitudes equal r (zero_points.py)
MIN_FREE_DISK = 20_500_000_000
MAX_CCD_RADIUS_DEG = 1.05


def _check_not_e2(text: str) -> None:
    if re.search(r"(?i)(?:^|[/_])e2(?:$|[/_])", str(text)):
        raise SystemExit(f"sealed field E2 is forbidden: {text}")


def _save_json(path: Path, obj: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".part")
    tmp.write_text(json.dumps(obj, indent=2) + "\n")
    tmp.replace(path)


def _lead_id(lead: dict[str, Any]) -> str:
    idx = int(lead.get("index", 0))
    return f"{lead['field']}_{lead['tile']}_{lead['tier'][:3]}_{idx:02d}"


def _night_id(mjd: float) -> int:
    return int(math.floor(float(mjd) - 0.625))


def _season_year(mjd: float) -> int:
    return 2014 + int(math.floor((float(mjd) - 56597.0) / 365.25))


def propagate_lead(
    lead: dict[str, Any],
    ref_mjd: float,
    mjds: np.ndarray,
) -> tuple[np.ndarray, np.ndarray]:
    """Propagate a lead's parallax + linear-velocity orbit to MJD array -> (ra_deg, dec_deg)."""
    tile_ra = float(lead.get("tile_ra", lead["ra"]))
    tile_dec = float(lead.get("tile_dec", lead["dec"]))
    e0 = float(lead.get("e0", 0.0))
    n0 = float(lead.get("n0", 0.0))
    dist_au = max(float(lead["dist_au"]), 1.0)
    ve = float(lead.get("ve", 0.0))
    vn = float(lead.get("vn", 0.0))
    mjds_arr = np.asarray(mjds, dtype=np.float64)
    move = _offsets_custom(
        mjds_arr,
        float(ref_mjd),
        1.0 / dist_au,
        (ve, vn),
        False,
        tile_ra=tile_ra,
        tile_dec=tile_dec,
        ref_mjd=float(ref_mjd),
    )
    e = move[:, 0] + e0
    n = move[:, 1] + n0
    ras, decs = s2_common.tangent_sky(tile_ra, tile_dec, e, n)
    return np.asarray(ras, dtype=np.float64), np.asarray(decs, dtype=np.float64)


def _load_archive_candidates(
    csv_path: Path,
    ra_min: float,
    ra_max: float,
    dec_min: float,
    dec_max: float,
) -> dict[str, dict[str, Any]]:
    """Read unique latest-version c4d _ooi_ exposures in the approved windows."""
    by_key: dict[str, dict[str, Any]] = {}
    with csv_path.open(newline="") as f:
        for row in csv.DictReader(f):
            try:
                ra = float(row["ra_center"])
                dec = float(row["dec_center"])
            except (ValueError, TypeError):
                continue
            if not (dec_min <= dec <= dec_max and ra_min <= ra <= ra_max):
                continue
            bn = Path(row["archive_filename"]).name
            m = C4D_OOI_RE.match(bn)
            if not m:
                continue
            key, band = m.groups()
            dateobs = (row.get("dateobs_center") or "").strip()
            if len(dateobs) < 10:
                continue
            try:
                yr = int(dateobs[:4])
            except ValueError:
                continue
            if (yr, band) not in APPROVED_WINDOWS:
                continue
            try:
                exptime = float(row.get("exposure") or 0.0)
            except (ValueError, TypeError):
                exptime = 0.0
            if exptime < 30.0:
                continue
            md5 = (row.get("md5sum") or "").strip().lower()
            if not re.fullmatch(r"[a-f0-9]{32}", md5):
                continue
            mjd = vl._iso_to_mjd(dateobs)
            if mjd is None:
                continue
            prev = by_key.get(key)
            if prev is None or row["archive_filename"] > prev["archive_filename"]:
                by_key[key] = {
                    "key": key,
                    "band": band,
                    "year": yr,
                    "mjd": float(mjd),
                    "night": _night_id(mjd),
                    "season": _season_year(mjd),
                    "dateobs_center": dateobs,
                    "exptime": exptime,
                    "ra_center": ra,
                    "dec_center": dec,
                    "md5sum": md5,
                    "archive_filename": row["archive_filename"],
                    "proposal": (row.get("proposal") or "").strip(),
                }
    return by_key


def cmd_plan(search_dirs: list[Path], out_dir: Path, csv_path: Path = LOCAL_ARCHIVE_CSV) -> dict[str, Any]:
    """Offline: propagate all priority+secondary leads across unused approved DECam exposures."""
    _check_not_e2(str(out_dir))
    leads_all: list[dict[str, Any]] = []
    used_by_field: dict[str, set[str]] = {}
    ref_by_field: dict[str, float] = {}
    field_centres: list[tuple[float, float]] = []

    for sdir in search_dirs:
        _check_not_e2(str(sdir))
        rep = json.loads((sdir / "verify_report.json").read_text())
        field = str(rep["meta"]["field"])
        _check_not_e2(field)
        ref_mjd = float(rep["meta"]["ref_mjd"])
        ref_by_field[field] = ref_mjd
        field_centres.append((float(rep["meta"]["ra"]), float(rep["meta"]["dec"])))
        inv_path = sdir.parent / "inventory.json"
        if inv_path.is_file():
            used_by_field[field] = {r["key"] for r in json.loads(inv_path.read_text())}
        else:
            used_by_field[field] = set()
        for idx, l in enumerate(rep["leads"]):
            if l.get("tier") not in ("priority", "secondary"):
                continue
            lead_rec = dict(l)
            lead_rec["field"] = field
            lead_rec["ref_mjd"] = ref_mjd
            lead_rec["lead_id"] = _lead_id({**lead_rec, "index": idx})
            leads_all.append(lead_rec)

    if not leads_all:
        raise SystemExit("no priority or secondary leads found")

    ras_c = [c[0] for c in field_centres]
    decs_c = [c[1] for c in field_centres]
    mid_dec = 0.5 * (min(decs_c) + max(decs_c))
    pad_ra = 2.0 / max(math.cos(math.radians(mid_dec)), 0.2)
    exps_map = _load_archive_candidates(
        csv_path,
        min(ras_c) - pad_ra,
        max(ras_c) + pad_ra,
        min(decs_c) - 2.0,
        max(decs_c) + 2.0,
    )
    exp_keys = sorted(exps_map)
    mjds = np.array([exps_map[k]["mjd"] for k in exp_keys], dtype=np.float64)
    ex_ra = np.array([exps_map[k]["ra_center"] for k in exp_keys], dtype=np.float64)
    ex_dec = np.array([exps_map[k]["dec_center"] for k in exp_keys], dtype=np.float64)

    targets_by_exp: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for l in leads_all:
        field = l["field"]
        used = used_by_field.get(field, set())
        l_ra, l_dec = propagate_lead(l, float(l["ref_mjd"]), mjds)
        cos_d = np.cos(np.radians(0.5 * (l_dec + ex_dec)))
        sep_deg = np.hypot((l_ra - ex_ra) * cos_d, l_dec - ex_dec)
        for i, key in enumerate(exp_keys):
            if key in used or float(sep_deg[i]) > MAX_CCD_RADIUS_DEG:
                continue
            targets_by_exp[key].append(
                {
                    "lead_id": l["lead_id"],
                    "field": field,
                    "tile": l["tile"],
                    "ra": float(l_ra[i]),
                    "dec": float(l_dec[i]),
                }
            )

    planned_exps = {k: exps_map[k] for k in sorted(targets_by_exp)}
    by_yb = Counter((e["year"], e["band"]) for e in planned_exps.values())
    plan = {
        "search_dirs": [str(p) for p in search_dirs],
        "fields": sorted(ref_by_field),
        "leads": leads_all,
        "exposures": planned_exps,
        "targets_by_exp": {k: targets_by_exp[k] for k in sorted(targets_by_exp)},
        "summary": {
            "n_leads": len(leads_all),
            "n_priority": sum(1 for l in leads_all if l["tier"] == "priority"),
            "n_secondary": sum(1 for l in leads_all if l["tier"] == "secondary"),
            "n_exposures": len(planned_exps),
            "lead_exp_pairs": sum(len(v) for v in targets_by_exp.values()),
            "by_year_band": {f"{y}_{b}": n for (y, b), n in sorted(by_yb.items())},
        },
    }
    _save_json(out_dir / "stage2_plan.json", plan)
    print(json.dumps(plan["summary"], indent=2))
    return plan


def cmd_masks(out_dir: Path) -> dict[str, Any]:
    """Query NOIRLab adv_search/find for matching _ood_ masks using ONLY public field box + dates."""
    import requests

    plan = json.loads((out_dir / "stage2_plan.json").read_text())
    exps = plan["exposures"]
    ras = [e["ra_center"] for e in exps.values()]
    decs = [e["dec_center"] for e in exps.values()]
    ra_lo, ra_hi = min(ras) - 0.1, max(ras) + 0.1
    dec_lo, dec_hi = min(decs) - 0.1, max(decs) + 0.1

    mask_by_ooi_name: dict[str, dict[str, Any]] = {}
    mask_by_key_band: dict[str, dict[str, Any]] = {}
    windows = [
        ("2013-01-01", "2013-12-31"),
        ("2014-01-01", "2016-12-31"),
        ("2018-01-01", "2018-12-31"),
    ]
    for d0, d1 in windows:
        body = {
            "outfields": ["md5sum", "archive_filename", "ifilter", "exposure", "dateobs_center", "filesize"],
            "search": [
                ["instrument", "decam"],
                ["proc_type", "instcal"],
                ["prod_type", "dqmask"],
                ["ra_center", round(ra_lo, 4), round(ra_hi, 4)],
                ["dec_center", round(dec_lo, 4), round(dec_hi, 4)],
                ["caldat", d0, d1],
                ["exposure", 29, 1000],
            ],
        }
        rows = []
        for attempt in range(1, 5):
            try:
                r = requests.post(NOIRLAB_FIND_URL, json=body, timeout=90)
                r.raise_for_status()
                rows = r.json()[1:]
                break
            except Exception as exc:
                print(f"masks {d0}..{d1} attempt {attempt} failed: {exc}", flush=True)
                time.sleep(5 * attempt)
        print(f"masks {d0}..{d1}: {len(rows)} dqmask records", flush=True)
        for row in rows:
            bn = Path(row["archive_filename"]).name
            m = C4D_OOD_RE.match(bn)
            if not m:
                continue
            key, band = m.groups()
            rec = {
                "md5sum": row["md5sum"].lower(),
                "filesize": int(row["filesize"]) if row.get("filesize") else None,
                "archive_filename": row["archive_filename"],
            }
            mask_by_ooi_name[bn.replace("_ood_", "_ooi_")] = rec
            kb = f"{key}_{band}"
            if kb not in mask_by_key_band or row["archive_filename"] > mask_by_key_band[kb]["archive_filename"]:
                mask_by_key_band[kb] = rec

    matched: dict[str, dict[str, Any]] = {}
    for key, e in exps.items():
        ooi_name = Path(e["archive_filename"]).name
        rec = mask_by_ooi_name.get(ooi_name) or mask_by_key_band.get(f"{key}_{e['band']}")
        if rec is not None:
            matched[key] = rec

    out = {"matched": len(matched), "total": len(exps), "masks": matched}
    _save_json(out_dir / "masks.json", out)
    print(f"Matched {len(matched)} / {len(exps)} _ood_ masks", flush=True)
    return out


def _read_ledger(path: Path) -> int:
    if not path.is_file():
        return 0
    return int(json.loads(path.read_text()).get("archive_bytes", 0))


def _add_ledger(path: Path, nbytes: int, note: str) -> int:
    doc = json.loads(path.read_text()) if path.is_file() else {"archive_bytes": 0, "events": []}
    doc["archive_bytes"] = int(doc.get("archive_bytes", 0)) + int(nbytes)
    doc.setdefault("events", []).append({"bytes": int(nbytes), "note": note, "ts": round(time.time(), 1)})
    _save_json(path, doc)
    return doc["archive_bytes"]


def _select_ccds_for_exp(hdr_path: Path, exp_targets: list[dict[str, Any]]) -> list[dict[str, Any]]:
    from astropy.io import fits
    from astropy.utils.exceptions import AstropyWarning
    from astropy.wcs import WCS

    hs = json.loads(hdr_path.read_text())
    out: list[dict[str, Any]] = []
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", AstropyWarning)
        ccds = []
        for hdu_idx, h in enumerate(hs[1:], 1):
            if not h.get("NAXIS1") or "CRVAL2" not in h or not h.get("EXTNAME"):
                continue
            dx = h["NAXIS1"] / 2.0 - h["CRPIX1"]
            dy = h["NAXIS2"] / 2.0 - h["CRPIX2"]
            wh = fits.Header(
                {k: v for k, v in h.items() if k.startswith(("CTYPE", "CRPIX", "CRVAL", "CD1_", "CD2_", "PV1_", "PV2_", "CUNIT"))}
            )
            ccds.append((hdu_idx, h["EXTNAME"], h["NAXIS1"], h["NAXIS2"], h["CRVAL1"], h["CRVAL2"], dx, dy, h["CD1_1"], h["CD1_2"], h["CD2_1"], h["CD2_2"], WCS(wh)))
        for t in exp_targets:
            ra, dec = float(t["ra"]), float(t["dec"])
            for hdu_idx, ext, nx, ny, crv1, crv2, dx, dy, cd11, cd12, cd21, cd22, w in ccds:
                dist = math.hypot(
                    ((ra - crv1 + 180.0) % 360.0 - 180.0) * math.cos(math.radians(crv2)) - cd11 * dx - cd12 * dy,
                    dec - crv2 - cd21 * dx - cd22 * dy,
                )
                if dist > 0.28:
                    continue
                px, py = w.all_world2pix([[ra, dec]], 0)[0]
                if -0.5 <= px < nx - 0.5 and -0.5 <= py < ny - 0.5:
                    out.append({**t, "hdu": int(hdu_idx), "ccd": str(ext), "x_pred": float(px), "y_pred": float(py)})
                    break
    return out


def _cutout_header(ph: Any, image: Path, band: str, field: str) -> dict[str, Any] | None:
    """Header values kept with a cutout. MAGZERO is measured from stars on the same CCD where the field's star list has the
    band. None means too few stars, and the cutout is left out."""
    kept = {k: ph[k] for k in ("EXPNUM", "FILTER", "MAGZERO", "MAGZPT", "EXPTIME", "MJD-OBS", "DIMMSEE", "G-SEEING") if k in ph}
    if field not in zero_points.fields() or band not in zero_points.bands_of(field):
        return kept
    zero, n_stars = zero_points.measure_chip(image, band, field)
    if zero is None:
        print(f"  left out {image.name}: only {n_stars} stars to calibrate it", flush=True)
        return None
    return kept | {"MAGZERO": zero, "ZEROFROM": "catalogue stars"}


def _extract_exp_cutouts(
    key: str,
    exp_info: dict[str, Any],
    selected: list[dict[str, Any]],
    raw_dir: Path,
    cuts_dir: Path,
    done_dir: Path,
    has_mask: bool,
) -> int:
    from astropy.io import fits
    from astropy.utils.exceptions import AstropyWarning
    from astropy.wcs import WCS

    warnings.simplefilter("ignore", AstropyWarning)
    need_ccds = sorted({r["ccd"] for r in selected})
    img_paths = {ccd: raw_dir / f"{key}_{ccd}_img.fits" for ccd in need_ccds}
    dqm_paths = {ccd: raw_dir / f"{key}_{ccd}_dqm.fits" for ccd in need_ccds}
    if not all(p.is_file() for p in img_paths.values()):
        return 0

    saved = 0
    cuts_info = []
    for r in selected:
        ccd = r["ccd"]
        im_p = img_paths[ccd]
        dq_p = dqm_paths[ccd]
        with fits.open(im_p, memmap=False) as im_h:
            ph = im_h[0].header
            ih = im_h[1].header
            data = np.asarray(im_h[1].data, dtype=np.float32)
            w = WCS(ih)
            x, y = w.all_world2pix([[float(r["ra"]), float(r["dec"])]], 0)[0]
            ny, nx = data.shape
            x0, y0 = max(0, int(round(x)) - 64), max(0, int(round(y)) - 64)
            x1, y1 = min(nx, int(round(x)) + 65), min(ny, int(round(y)) + 65)
            cut = data[y0:y1, x0:x1].copy()
            if has_mask and dq_p.is_file():
                with fits.open(dq_p, memmap=False) as dq_h:
                    dq_cut = np.asarray(dq_h[1].data[y0:y1, x0:x1], dtype=np.int32).copy()
                mask_src = "ood"
            else:
                try:
                    import artifacts
                    imp = artifacts.mask_impulses(cut)
                    dq_cut = imp.astype(np.int32)
                except Exception:
                    dq_cut = np.zeros_like(cut, dtype=np.int32)
                mask_src = "impulse"
            if min(cut.shape) < 32:
                continue
            p_keep = _cutout_header(ph, im_p, exp_info["band"], str(r["field"]))
            if p_keep is None:
                continue
            meta = {
                **r,
                "key": key,
                "band": exp_info["band"],
                "mjd": exp_info["mjd"],
                "night": exp_info["night"],
                "season": exp_info["season"],
                "year": exp_info["year"],
                "exptime": exp_info["exptime"],
                "mask_src": mask_src,
            }
            dst = cuts_dir / r["lead_id"] / f"{key}.npz"
            dst.parent.mkdir(parents=True, exist_ok=True)
            buf = io.BytesIO()
            np.savez_compressed(
                buf,
                image=cut,
                mask=dq_cut,
                x=float(x - x0),
                y=float(y - y0),
                x0=int(x0),
                y0=int(y0),
                metadata=json.dumps(meta),
                header=ih.tostring(),
                primary_header=json.dumps(p_keep),
            )
            dst.write_bytes(buf.getvalue())
            cuts_info.append({"lead_id": r["lead_id"], "path": str(dst.relative_to(cuts_dir.parent))})
            saved += 1

    if saved:
        _save_json(done_dir / f"{key}.json", {"key": key, "cuts": cuts_info, "ccds": need_ccds})
        for ccd in need_ccds:
            img_paths[ccd].unlink(missing_ok=True)
            dqm_paths[ccd].unlink(missing_ok=True)
    return saved


def cmd_fetch(out_dir: Path, max_gb: float = 10.0, chunk_size: int = 60, retry_rounds: int = 1) -> None:
    """Fetch headers and single CCDs via scripts/common/modal_ccds.py within max_gb budget."""
    import cross_archive
    import modal_ccds

    plan = json.loads((out_dir / "stage2_plan.json").read_text())
    masks_doc = json.loads((out_dir / "masks.json").read_text()) if (out_dir / "masks.json").is_file() else {"masks": {}}
    masks = masks_doc["masks"]
    exps = plan["exposures"]
    targets_by_exp = plan["targets_by_exp"]

    raw_dir = out_dir / "raw"
    hdr_dir = out_dir / "hdr"
    cuts_dir = out_dir / "cuts"
    done_dir = out_dir / "done"
    plan_ccd_dir = out_dir / "ccd_plans"
    for d in (raw_dir, hdr_dir, cuts_dir, done_dir, plan_ccd_dir):
        d.mkdir(parents=True, exist_ok=True)

    ledger = out_dir / "ledger.json"
    max_bytes = int(max_gb * 1e9)

    # Pass 1: headers via modal_ccds.py
    hdr_jobs = [
        [key, "hdr", e["md5sum"], None, []]
        for key, e in sorted(exps.items())
        if not (hdr_dir / f"{key}_hdr.json").is_file()
    ]
    if hdr_jobs:
        est = len(hdr_jobs) * 250_000
        spent = _read_ledger(ledger)
        if spent + est > max_bytes:
            raise SystemExit(f"header estimate exceeds budget: {(spent + est)/1e9:.2f} > {max_gb:.2f} GB")
        print(f"Fetching {len(hdr_jobs)} headers via Modal (~{est/1e6:.1f} MB)...", flush=True)
        for i in range(0, len(hdr_jobs), 120):
            batch = hdr_jobs[i : i + 120]
            try:
                cross_archive.modal_fetch(batch, hdr_dir)
            except Exception as exc:
                print(f"header batch {i} partial error: {exc}", flush=True)
            _add_ledger(ledger, len(batch) * 250_000, f"hdr_batch_{i}")

    # Local WCS CCD selection
    ccd_jobs_by_exp: dict[str, list[dict[str, Any]]] = {}
    empty_exps = 0
    for key in sorted(exps):
        hp = hdr_dir / f"{key}_hdr.json"
        if not hp.is_file():
            continue
        cp = plan_ccd_dir / f"{key}.json"
        if cp.is_file():
            sel = json.loads(cp.read_text())
        else:
            sel = _select_ccds_for_exp(hp, targets_by_exp[key])
            _save_json(cp, sel)
        if sel:
            ccd_jobs_by_exp[key] = sel
        else:
            empty_exps += 1
    print(f"WCS selected CCDs for {len(ccd_jobs_by_exp)} exposures ({empty_exps} missed all chips)", flush=True)

    # Pass 2: chunked single-CCD fetch + immediate cutout extraction & raw cleanup
    for rnd in range(retry_rounds + 1):
        todo = [k for k in sorted(ccd_jobs_by_exp) if not (done_dir / f"{k}.json").is_file()]
        if not todo:
            print("All planned exposures extracted.", flush=True)
            break
        print(f"Round {rnd}: {len(todo)} exposures remaining", flush=True)
        for i in range(0, len(todo), chunk_size):
            chunk_keys = todo[i : i + chunk_size]
            jobs = []
            for key in chunk_keys:
                sel = ccd_jobs_by_exp[key]
                want = sorted({(int(r["hdu"]), str(r["ccd"])) for r in sel})
                want_list = [[h, c] for h, c in want]
                if not all((raw_dir / f"{key}_{c}_img.fits").is_file() for _, c in want):
                    jobs.append([key, "img", exps[key]["md5sum"], None, want_list])
                mk = masks.get(key)
                if mk and not all((raw_dir / f"{key}_{c}_dqm.fits").is_file() for _, c in want):
                    jobs.append([key, "dqm", mk["md5sum"], mk.get("filesize"), want_list])

            if jobs:
                est = cross_archive.archive_bytes(jobs)
                spent = _read_ledger(ledger)
                free = shutil.disk_usage(out_dir).free
                if spent + est > max_bytes:
                    print(f"STOP budget: spent={spent/1e9:.2f} + est={est/1e9:.2f} > {max_gb:.2f} GB", flush=True)
                    return
                if free < MIN_FREE_DISK:
                    print(f"STOP disk: {free/1e9:.2f} GB < {MIN_FREE_DISK/1e9:.2f} GB", flush=True)
                    return
                print(f"Chunk {i//chunk_size + 1}: {len(chunk_keys)} exps, {len(jobs)} files, est {est/1e9:.3f} GB (budget used {spent/1e9:.2f}/{max_gb:.2f} GB)", flush=True)
                try:
                    cross_archive.modal_fetch(jobs, raw_dir)
                except Exception as exc:
                    print(f"chunk fetch warning: {exc}", flush=True)
                _add_ledger(ledger, est, f"rnd{rnd}_chunk{i//chunk_size + 1}")

            extracted = 0
            for key in chunk_keys:
                if (done_dir / f"{key}.json").is_file():
                    continue
                extracted += _extract_exp_cutouts(
                    key,
                    exps[key],
                    ccd_jobs_by_exp[key],
                    raw_dir,
                    cuts_dir,
                    done_dir,
                    has_mask=(key in masks),
                )
            print(f"  extracted {extracted} lead-exposure cutouts; raw cleaned.", flush=True)


def _build_local_vr_index(fields: list[str]) -> dict[str, dict[str, list[dict[str, Any]]]]:
    """Map field -> year_str -> list of inventory CCD records (for fast static-star lookup)."""
    out: dict[str, dict[str, list[dict[str, Any]]]] = {}
    for field in fields:
        _check_not_e2(field)
        inv_p = REPO_ROOT / "data" / "planet_x2" / "three" / field / "inventory.json"
        by_y: dict[str, list[dict[str, Any]]] = defaultdict(list)
        if inv_p.is_file():
            for r in json.loads(inv_p.read_text()):
                yr = str(2014 + int(math.floor((float(r["mjd"]) - 56597.0) / 365.25)))
                by_y[yr].append(r)
        out[field] = by_y
    return out


def _static_star_map_49(
    field: str,
    ra: float,
    dec: float,
    exclude_season: int,
    vr_index: dict[str, dict[str, list[dict[str, Any]]]],
    jac: np.ndarray,
    max_frames: int = 8,
    ccd_cache: OrderedDict[str, tuple[np.ndarray, Any] | None] | None = None,
    max_cache: int = 24,
) -> tuple[np.ndarray, float]:
    """Build 49x49 (0.5''/px) median z-score static-sky reference from off-season local VR CCDs."""
    from astropy.io import fits
    from astropy.utils.exceptions import AstropyWarning
    from astropy.wcs import WCS

    by_y = vr_index.get(field, {})
    cos_d = max(math.cos(math.radians(dec)), 1e-6)
    cands = []
    for yr_s, rows in by_y.items():
        if abs(int(yr_s) - int(exclude_season)) < 1:
            continue
        for r in rows:
            de = (ra - float(r["ra"])) * cos_d * 3600.0
            dn = (dec - float(r["dec"])) * 3600.0
            if abs(de) < 520.0 and abs(dn) < 250.0:
                cands.append(r)
    if not cands:
        return np.zeros((49, 49), dtype=np.float32), 0.0

    # Spread across nights
    seen_nights = set()
    picked = []
    for r in cands:
        nt = _night_id(float(r["mjd"]))
        if nt in seen_nights:
            continue
        seen_nights.add(nt)
        picked.append(r)
        if len(picked) >= max_frames:
            break

    dy, dx = np.mgrid[-24:25, -24:25]
    stacks = []
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", AstropyWarning)
        for r in picked:
            p = REPO_ROOT / r["path"]
            k = str(p)
            cached: tuple[np.ndarray, Any] | None
            if ccd_cache is not None and k in ccd_cache:
                ccd_cache.move_to_end(k)
                cached = ccd_cache[k]
            else:
                if not p.is_file():
                    cached = None
                else:
                    try:
                        with fits.open(p, memmap=False) as h:
                            im = np.asarray(h[1].data, dtype=np.float32)
                            w = WCS(h[1].header)
                        cached = (im, w)
                    except Exception:
                        cached = None
                if ccd_cache is not None:
                    ccd_cache[k] = cached
                    if len(ccd_cache) > max_cache:
                        ccd_cache.popitem(last=False)
            if cached is None:
                continue
            try:
                im, w = cached
                x, y = w.all_world2pix([[ra, dec]], 0)[0]
                ny, nx = im.shape
                if not (10 <= x < nx - 10 and 10 <= y < ny - 10):
                    continue
                x0, y0 = max(0, int(round(x)) - 48), max(0, int(round(y)) - 48)
                x1, y1 = min(nx, int(round(x)) + 49), min(ny, int(round(y)) + 49)
                sub = im[y0:y1, x0:x1]
                med = float(np.nanmedian(sub))
                mad = float(1.4826 * np.nanmedian(np.abs(sub - med)))
                if mad <= 0.0:
                    continue
                z_sub = (sub - med) / mad
                px = (x - x0) + dx * jac[0, 0] + dy * jac[1, 0]
                py = (y - y0) + dx * jac[0, 1] + dy * jac[1, 1]
                samp = ndi.map_coordinates(z_sub, [py, px], order=1, mode="constant", cval=np.nan)
                stacks.append(samp)
            except Exception:
                continue

    if len(stacks) < 2:
        return np.zeros((49, 49), dtype=np.float32), 0.0
    med_map = np.nanmedian(np.stack(stacks, axis=0), axis=0).astype(np.float32)
    med_map = np.where(np.isfinite(med_map), med_map, 0.0)
    yy, xx = np.mgrid[-24:25, -24:25]
    core = np.hypot(xx, yy) * PIX <= 2.0
    return med_map, float(np.max(med_map[core]))


def _stack_capped_z(stamps_psi: list[np.ndarray], stamps_phi: list[np.ndarray], cap: float = CAP) -> np.ndarray:
    if not stamps_psi:
        return np.zeros((49, 49), dtype=np.float32)
    sp = np.sum(ks._cap_stamps(stamps_psi, stamps_phi, cap=cap), axis=0, dtype=np.float64)
    sf = np.sum(stamps_phi, axis=0, dtype=np.float64)
    return np.where(sf > 0.0, sp / np.sqrt(np.maximum(sf, 1e-30)), 0.0).astype(np.float32)


def _peak_in_radius(z_map: np.ndarray, phi_sum: np.ndarray, radius_arcsec: float) -> float:
    yy, xx = np.mgrid[-24:25, -24:25]
    m = (np.hypot(xx, yy) * PIX <= radius_arcsec) & (phi_sum > 0.0)
    return float(np.max(z_map[m])) if np.any(m) else 0.0


def _grid_coherent_score(
    night_psi: list[np.ndarray],
    night_phi: list[np.ndarray],
    night_mjds: list[float],
    ref_mjd: float,
    *,
    de_grid: tuple[float, ...] = (-1.5, -1.0, -0.5, 0.0, 0.5, 1.0, 1.5),
    dv_grid: tuple[float, ...] = (-2.0, -1.5, -1.0, -0.5, 0.0, 0.5, 1.0, 1.5, 2.0),
    _capped: np.ndarray | None = None,
    _phis: np.ndarray | None = None,
) -> tuple[float, dict[str, float]]:
    """Search small linear offset/velocity tweaks around the predicted path on 49x49 stamps."""
    if _capped is not None and _phis is not None:
        capped = _capped
        phis = _phis
    elif night_psi:
        capped = np.stack(ks._cap_stamps(night_psi, night_phi), axis=0)
        phis = np.stack(night_phi, axis=0)
    else:
        return 0.0, {"de0": 0.0, "dn0": 0.0, "dve": 0.0, "dvn": 0.0}
    if capped.shape[0] == 0:
        return 0.0, {"de0": 0.0, "dn0": 0.0, "dve": 0.0, "dvn": 0.0}

    dt_yr = (np.asarray(night_mjds, dtype=np.float64) - float(ref_mjd)) / 365.25
    h, w = capped.shape[1], capped.shape[2]
    cx, cy = w // 2, h // 2
    n_de = len(de_grid)
    # Shift integer pixels on 0.5'' grid (East is left -> -de/PIX, North is up -> +dn/PIX)
    de_px = np.array([int(round(-d / PIX)) for d in de_grid], dtype=int)
    dn_px = np.array([int(round(d / PIX)) for d in de_grid], dtype=int)
    n_idx = np.arange(len(dt_yr), dtype=int)[:, None, None]

    best_s = -1e9
    best_p = {"de0": 0.0, "dn0": 0.0, "dve": 0.0, "dvn": 0.0}
    for dve in dv_grid:
        dx_v = np.rint(-dve * dt_yr / PIX).astype(int)
        xs = cx + dx_v[:, None, None] + de_px[None, None, :]
        ok_x = (xs >= 0) & (xs < w)
        xs_c = np.clip(xs, 0, w - 1)
        for dvn in dv_grid:
            dy_v = np.rint(dvn * dt_yr / PIX).astype(int)
            ys = cy + dy_v[:, None, None] + dn_px[None, :, None]
            ok = ok_x & (ys >= 0) & (ys < h)
            ys_c = np.clip(ys, 0, h - 1)
            sp_grid = np.sum(np.where(ok, capped[n_idx, ys_c, xs_c], 0.0), axis=0)
            sf_grid = np.sum(np.where(ok, phis[n_idx, ys_c, xs_c], 0.0), axis=0)
            scores = np.where(sf_grid > 0.0, sp_grid / np.sqrt(np.maximum(sf_grid, 1e-30)), -1e9)
            flat = int(np.argmax(scores))
            i_dn, i_de = divmod(flat, n_de)
            s = float(scores[i_dn, i_de])
            if s > best_s:
                best_s = s
                best_p = {
                    "de0": de_grid[i_de],
                    "dn0": de_grid[i_dn],
                    "dve": dve,
                    "dvn": dvn,
                }
    return (best_s if best_s > -1e8 else 0.0), best_p


def _grid_blank_scores(
    capped: np.ndarray,
    phis: np.ndarray,
    night_mjds: list[float],
    ref_mjd: float,
    best_tweak: dict[str, float],
    seed: int,
    n_trials: int = 12,
) -> list[float]:
    """Compute apples-to-apples null distribution over the same drift grid on randomized stamps."""
    if capped.shape[0] == 0 or n_trials <= 0:
        return []
    n, h, w = capped.shape
    cx, cy = w // 2, h // 2
    dt_yr = (np.asarray(night_mjds, dtype=np.float64) - float(ref_mjd)) / 365.25
    yy, xx = np.mgrid[0:h, 0:w]
    cm = capped.copy()
    fm = phis.copy()
    r_center = np.hypot(xx - cx, yy - cy) * PIX <= 2.5
    for i in range(n):
        tx = cx + int(round(-best_tweak["de0"] / PIX)) + int(round(-best_tweak["dve"] * dt_yr[i] / PIX))
        ty = cy + int(round(best_tweak["dn0"] / PIX)) + int(round(best_tweak["dvn"] * dt_yr[i] / PIX))
        r_track = np.hypot(xx - tx, yy - ty) * PIX <= 3.0
        bad = r_center | r_track
        cm[i, bad] = 0.0
        fm[i, bad] = 0.0

    rng = np.random.default_rng(seed)
    null_scores: list[float] = []
    for _ in range(n_trials):
        null_cap = np.empty_like(cm)
        null_phi = np.empty_like(fm)
        for i in range(n):
            k = int(rng.integers(0, 4))
            flip = bool(rng.integers(0, 2))
            sy = int(rng.integers(0, h))
            sx = int(rng.integers(0, w))
            ac = np.rot90(cm[i], k)
            af = np.rot90(fm[i], k)
            if flip:
                ac = np.fliplr(ac)
                af = np.fliplr(af)
            null_cap[i] = np.roll(ac, (sy, sx), axis=(0, 1))
            null_phi[i] = np.roll(af, (sy, sx), axis=(0, 1))
        sc, _ = _grid_coherent_score([], [], night_mjds, ref_mjd, _capped=null_cap, _phis=null_phi)
        null_scores.append(sc)
    return null_scores


def _shift_zero_pad(arr: np.ndarray, dx_from_center: int, dy_from_center: int) -> np.ndarray:
    """Shift array so pixel (cx + dx_from_center, cy + dy_from_center) lands at (cx, cy), zero-padded."""
    h, w = arr.shape
    out = np.zeros_like(arr)
    sy0 = max(0, dy_from_center)
    sy1 = min(h, h + dy_from_center)
    sx0 = max(0, dx_from_center)
    sx1 = min(w, w + dx_from_center)
    if sy1 <= sy0 or sx1 <= sx0:
        return out
    dy0 = sy0 - dy_from_center
    dx0 = sx0 - dx_from_center
    out[dy0 : dy0 + (sy1 - sy0), dx0 : dx0 + (sx1 - sx0)] = arr[sy0:sy1, sx0:sx1]
    return out


def _shift_stamps_to_tweak(
    capped: np.ndarray,
    phis: np.ndarray,
    night_mjds: list[float],
    ref_mjd: float,
    tweak: dict[str, float],
) -> tuple[list[np.ndarray], list[np.ndarray]]:
    """Align per-night capped/phi stamps so the tweaked track lands at (24, 24) with zero padding."""
    dt_yr = (np.asarray(night_mjds, dtype=np.float64) - float(ref_mjd)) / 365.25
    out_c: list[np.ndarray] = []
    out_f: list[np.ndarray] = []
    for i in range(capped.shape[0]):
        dx = int(round(-tweak["de0"] / PIX)) + int(round(-tweak["dve"] * dt_yr[i] / PIX))
        dy = int(round(tweak["dn0"] / PIX)) + int(round(tweak["dvn"] * dt_yr[i] / PIX))
        out_c.append(_shift_zero_pad(capped[i], dx, dy))
        out_f.append(_shift_zero_pad(phis[i], dx, dy))
    return out_c, out_f


def _is_clean_physics(phys: dict[str, Any]) -> bool:
    return (
        1.2 <= float(phys["psf_sigma"]) <= 4.5
        and not (float(phys["dipole_ratio"]) > 0.55 and float(phys["stamp_min_z"]) < -4.0)
    )


def _same_blank_scores(
    capped_same: np.ndarray,
    phis_same: np.ndarray,
    seed: int,
    n_trials: int = 100,
    radius_arcsec: float = 1.5,
    exclude_xy: tuple[int, int] | None = None,
) -> list[float]:
    """Compute null peak distribution within radius_arcsec for same-season stacks on randomized stamps."""
    if capped_same.shape[0] == 0 or n_trials <= 0:
        return []
    n, h, w = capped_same.shape
    cx, cy = w // 2, h // 2
    yy, xx = np.mgrid[0:h, 0:w]
    rc = np.hypot(xx - cx, yy - cy) * PIX <= 3.0
    if exclude_xy is not None:
        ex, ey = exclude_xy
        rc = rc | (np.hypot(xx - ex, yy - ey) * PIX <= 3.0)
    cm = capped_same.copy()
    fm = phis_same.copy()
    cm[:, rc] = 0.0
    fm[:, rc] = 0.0

    rng = np.random.default_rng(seed)
    nulls: list[float] = []
    for _ in range(n_trials):
        nc = np.empty_like(cm)
        nf = np.empty_like(fm)
        for i in range(n):
            k = int(rng.integers(0, 4))
            fl = bool(rng.integers(0, 2))
            sy = int(rng.integers(0, h))
            sx = int(rng.integers(0, w))
            ac = np.rot90(cm[i], k)
            af = np.rot90(fm[i], k)
            if fl:
                ac = np.fliplr(ac)
                af = np.fliplr(af)
            nc[i] = np.roll(ac, (sy, sx), axis=(0, 1))
            nf[i] = np.roll(af, (sy, sx), axis=(0, 1))
        sp = np.sum(nc, axis=0)
        sf = np.sum(nf, axis=0)
        zs = np.where(sf > 0.0, sp / np.sqrt(np.maximum(sf, 1e-30)), 0.0)
        nulls.append(_peak_in_radius(zs, sf, radius_arcsec))
    return nulls


def decide_verdict(
    same_score: float,
    combined_score: float,
    season_peaks: dict[int, float],
    static_core_z: float,
    blank_max_all: float,
    fake_p_ge4_all: float,
    clean_physics: bool,
    clean_physics_same: bool | None = None,
    blank_same_max: float = 0.0,
) -> str:
    """Honest Stage-2 verdict rule combining signal, independent seasons, static veto, grid/same nulls, and fake power."""
    phys_same = clean_physics if clean_physics_same is None else clean_physics_same
    n_indep_ge3 = sum(1 for v in season_peaks.values() if v >= 3.0)
    if static_core_z < 5.0:
        if phys_same and same_score >= 4.5 and same_score >= blank_same_max + 0.5 and combined_score > blank_max_all:
            return "confirmed"
        if clean_physics and combined_score >= 5.5 and n_indep_ge3 >= 2 and combined_score >= blank_max_all + 0.5:
            return "confirmed"
        if phys_same and same_score >= 3.5 and same_score >= blank_same_max + 0.5:
            return "marginal"
        if clean_physics and combined_score >= 5.0 and combined_score > blank_max_all:
            return "marginal"
    if fake_p_ge4_all >= 0.80:
        return "refuted"
    return "inconclusive"


def _evaluate_lead_cutouts(
    lead: dict[str, Any],
    cut_paths: list[Path],
    vr_index: dict[str, dict[str, list[dict[str, Any]]]],
    *,
    n_fakes: int = 8,
    band_med_zp: dict[str, float] | None = None,
    use_static_check: bool = True,
) -> dict[str, Any]:
    band_med_zp = band_med_zp or {"g": 29.75, "r": 30.15, "i": 30.16, "z": 29.82}
    flux_vr = max(float(lead.get("flux", 0.5)), 1e-6)
    mag_vr = 25.0 - 2.5 * math.log10(flux_vr)
    ref_mjd = float(lead["ref_mjd"])
    field = str(lead["field"])

    night_psi: dict[int, np.ndarray] = defaultdict(lambda: np.zeros((49, 49), dtype=np.float32))
    night_phi: dict[int, np.ndarray] = defaultdict(lambda: np.zeros((49, 49), dtype=np.float32))
    night_mjd: dict[int, list[float]] = defaultdict(list)
    night_season: dict[int, int] = {}
    static_core_zs: list[float] = []

    blank_pts: list[list[tuple[int, float, float]]] = [[] for _ in range(n_fakes)]
    fake_pts: list[list[tuple[int, float, float]]] = [[] for _ in range(n_fakes)]
    blank_pts_same: list[list[tuple[int, float, float]]] = [[] for _ in range(n_fakes)]
    fake_pts_same: list[list[tuple[int, float, float]]] = [[] for _ in range(n_fakes)]

    used_cuts = 0
    vr_ccd_cache: OrderedDict[str, tuple[np.ndarray, Any] | None] = OrderedDict()
    for p in cut_paths:
        with np.load(p, allow_pickle=False) as z:
            meta = json.loads(str(z["metadata"]))
            im = np.asarray(z["image"], dtype=np.float32)
            dq = np.asarray(z["mask"])
            x = float(z["x"])
            y = float(z["y"])
            hs = str(z["header"])
            ph = json.loads(str(z["primary_header"])) if "primary_header" in z else {}

        from astropy.io import fits
        hdr = fits.Header.fromstring(hs)
        fwhm = float(hdr.get("FWHM", 0.0) or 0.0)
        if fwhm <= 0.0:
            continue
        valid = (dq == 0) & np.isfinite(im)
        sky, mad = ks._robust_sky_mad(im, valid, x, y)
        if mad <= 0.0:
            continue

        band = str(meta["band"])
        zp = float(ph["MAGZERO"]) if ph.get("MAGZERO") is not None else band_med_zp.get(band, 30.0)
        mag_b = mag_vr + COLOR_VS_VR.get(band, 0.0)
        flux_adu = float(10.0 ** (-0.4 * (mag_b - zp)))

        pn, fn, ok, sky, mad = ks.cutout_to_psi_phi(im, dq, fwhm, flux_adu, x, y, sky=sky, mad=mad)
        jac = ks.wcs_jacobian_0p5(hs, float(meta["ra"]), float(meta["dec"]), x, y)
        p49, f49 = ks.resample_stamp_0p5(pn, fn, ok, x, y, jac)

        season = int(meta["season"])
        if use_static_check:
            smap, scz = _static_star_map_49(
                field,
                float(meta["ra"]),
                float(meta["dec"]),
                season,
                vr_index,
                jac,
                ccd_cache=vr_ccd_cache,
            )
            static_core_zs.append(scz)
            star_mask = smap >= 3.5
            if np.any(star_mask):
                p49 = np.where(star_mask, 0.0, p49)
                f49 = np.where(star_mask, 0.0, f49)

        nt = int(meta["night"])
        night_psi[nt] += p49
        night_phi[nt] += f49
        night_mjd[nt].append(float(meta["mjd"]))
        night_season[nt] = season
        used_cuts += 1

        # Blank controls & synthetic fakes at expected flux
        seed = int.from_bytes(hashlib.sha256(f"s2-{lead['lead_id']}-{meta['key']}".encode()).digest()[:8], "little")
        rng = np.random.default_rng(seed)
        img_z = np.where(valid, (im - sky) / mad, 0.0)
        spots = ks._pick_blank_spots(valid, img_z, x, y, n_fakes, rng)
        gain = float(hdr.get("GAINA") or hdr.get("GAINB") or 4.0)
        is_same = 2014 <= season <= 2016
        for j, (bx, by) in enumerate(spots):
            bp, bf = float(pn[by, bx]), float(fn[by, bx])
            blank_pts[j].append((nt, bp, bf))
            if is_same:
                blank_pts_same[j].append((nt, bp, bf))
            im_c = im.copy()
            ks._inject_gaussian(im_c, float(bx), float(by), fwhm, flux_adu, gain, rng)
            fpn, ffn, _, _, _ = ks.cutout_to_psi_phi(im_c, dq, fwhm, flux_adu, float(bx), float(by), sky=sky, mad=mad)
            fp, ff = float(fpn[by, bx]), float(ffn[by, bx])
            fake_pts[j].append((nt, fp, ff))
            if is_same:
                fake_pts_same[j].append((nt, fp, ff))

    nts = sorted(night_psi)
    if not nts:
        return {
            "lead_id": lead["lead_id"],
            "field": field,
            "tile": lead["tile"],
            "tier": lead["tier"],
            "search_score": lead["score"],
            "search_cutoff": lead["cutoff"],
            "dist_au": lead["dist_au"],
            "mag_vr": round(mag_vr, 2),
            "n_cuts": 0,
            "n_nights": 0,
            "verdict": "inconclusive",
            "reason": "no valid unused cutouts",
        }

    sp_list = [night_psi[nt] for nt in nts]
    sf_list = [night_phi[nt] for nt in nts]
    mjd_list = [float(np.mean(night_mjd[nt])) for nt in nts]
    seas_list = [night_season[nt] for nt in nts]

    # Per-season stacks
    by_seas: dict[int, list[int]] = defaultdict(list)
    for i, s in enumerate(seas_list):
        by_seas[s].append(i)

    season_peaks: dict[int, float] = {}
    for s, idxs in sorted(by_seas.items()):
        zs = _stack_capped_z([sp_list[i] for i in idxs], [sf_list[i] for i in idxs])
        fs = np.sum([sf_list[i] for i in idxs], axis=0)
        rad = 1.5 if 2014 <= s <= 2016 else 5.0
        season_peaks[s] = round(_peak_in_radius(zs, fs, rad), 2)

    capped_list = ks._cap_stamps(sp_list, sf_list)
    capped_arr = np.stack(capped_list, axis=0)
    phis_arr = np.stack(sf_list, axis=0)

    same_idxs = [i for i, s in enumerate(seas_list) if 2014 <= s <= 2016]
    if same_idxs:
        z_same = _stack_capped_z([sp_list[i] for i in same_idxs], [sf_list[i] for i in same_idxs])
        f_same = np.sum([sf_list[i] for i in same_idxs], axis=0)
        same_score = _peak_in_radius(z_same, f_same, 1.5)
        yy, xx = np.mgrid[-24:25, -24:25]
        m_same = (np.hypot(xx, yy) * PIX <= 1.5) & (f_same > 0.0)
        if np.any(m_same):
            z_masked = np.where(m_same, z_same, -1e9)
            sy, sx = np.unravel_index(int(np.argmax(z_masked)), z_masked.shape)
            sc_list = [_shift_zero_pad(capped_arr[i], int(sx) - 24, int(sy) - 24) for i in same_idxs]
            sf_s_list = [_shift_zero_pad(phis_arr[i], int(sx) - 24, int(sy) - 24) for i in same_idxs]
            ns_same = [
                (float(sc_list[k][24, 24] / math.sqrt(sf_s_list[k][24, 24])) if sf_s_list[k][24, 24] > 0 else None)
                for k in range(len(same_idxs))
            ]
            phys_same = ms17.stamp_physics(sc_list, sf_s_list, ns_same)
            clean_phys_same = _is_clean_physics(phys_same)
        else:
            clean_phys_same = False
        same_seed = int.from_bytes(hashlib.sha256(f"s2-samenull-{lead['lead_id']}".encode()).digest()[:8], "little")
        blank_same_scores = _same_blank_scores(capped_arr[same_idxs], phis_arr[same_idxs], seed=same_seed, n_trials=100)
        blank_same_max = float(max(blank_same_scores)) if blank_same_scores else 0.0
    else:
        same_score = 0.0
        clean_phys_same = False
        blank_same_max = 0.0

    # Combined grid search over small orbit tweaks (vectorized)
    combined_score, best_tweak = _grid_coherent_score([], [], mjd_list, ref_mjd, _capped=capped_arr, _phis=phis_arr)

    # Apples-to-apples null distribution over the same drift grid
    lead_seed = int.from_bytes(hashlib.sha256(f"s2-gridnull-{lead['lead_id']}".encode()).digest()[:8], "little")
    blank_grid_scores = _grid_blank_scores(capped_arr, phis_arr, mjd_list, ref_mjd, best_tweak, seed=lead_seed, n_trials=12)

    # Stamp physics on capped per-night stamps shifted to the best tweak peak
    shifted_c, shifted_f = _shift_stamps_to_tweak(capped_arr, phis_arr, mjd_list, ref_mjd, best_tweak)
    ns_snrs = [
        (float(shifted_c[i][24, 24] / math.sqrt(shifted_f[i][24, 24])) if shifted_f[i][24, 24] > 0 else None)
        for i in range(len(nts))
    ]
    phys = ms17.stamp_physics(shifted_c, shifted_f, ns_snrs)
    clean_phys = _is_clean_physics(phys)

    blank_scores = [v for pts in blank_pts if (v := ks._stack_point_scores(pts)) is not None]
    fake_scores = [v for pts in fake_pts if (v := ks._stack_point_scores(pts)) is not None]
    fake_same_scores = [v for pts in fake_pts_same if (v := ks._stack_point_scores(pts)) is not None]

    blank_point_max = float(max(blank_scores)) if blank_scores else 0.0
    blank_max_all = float(max(blank_grid_scores)) if blank_grid_scores else blank_point_max
    blank_med_all = float(np.median(blank_grid_scores)) if blank_grid_scores else blank_point_max
    fake_med_all = float(np.median(fake_scores)) if fake_scores else 0.0
    fake_p_ge4_all = float(np.mean([v >= 4.0 for v in fake_scores])) if fake_scores else 0.0
    fake_med_same = float(np.median(fake_same_scores)) if fake_same_scores else 0.0
    static_core_z = float(max(static_core_zs)) if static_core_zs else 0.0

    verdict = decide_verdict(
        same_score=same_score,
        combined_score=combined_score,
        season_peaks=season_peaks,
        static_core_z=static_core_z,
        blank_max_all=blank_max_all,
        fake_p_ge4_all=fake_p_ge4_all,
        clean_physics=clean_phys,
        clean_physics_same=clean_phys_same,
        blank_same_max=blank_same_max,
    )

    return {
        "lead_id": lead["lead_id"],
        "field": field,
        "tile": lead["tile"],
        "tier": lead["tier"],
        "branch": lead.get("branch", ""),
        "search_score": round(float(lead["score"]), 2),
        "search_cutoff": round(float(lead["cutoff"]), 2),
        "dist_au": round(float(lead["dist_au"]), 0),
        "mag_vr": round(mag_vr, 2),
        "n_cuts": used_cuts,
        "n_nights": len(nts),
        "same_score": round(same_score, 2),
        "combined_score": round(combined_score, 2),
        "best_tweak": best_tweak,
        "season_peaks": season_peaks,
        "static_core_z": round(static_core_z, 2),
        "fake_med_same": round(fake_med_same, 2),
        "fake_med_all": round(fake_med_all, 2),
        "fake_p_ge4_all": round(fake_p_ge4_all, 2),
        "blank_max_all": round(blank_max_all, 2),
        "blank_med_all": round(blank_med_all, 2),
        "blank_same_max": round(blank_same_max, 2),
        "blank_point_max": round(blank_point_max, 2),
        "clean_physics": clean_phys,
        "clean_physics_same": clean_phys_same,
        "physics": phys,
        "verdict": verdict,
    }


def _phys_label(r: dict[str, Any]) -> str:
    if r.get("static_core_z", 0.0) >= 5.0:
        return "star"
    if r.get("clean_physics", False):
        return "ok"
    p = r.get("physics") or {}
    if float(p.get("dipole_ratio", 0.0)) > 0.55 and float(p.get("stamp_min_z", 0.0)) < -4.0:
        return "dip"
    return "psf"


def _format_report(results: list[dict[str, Any]]) -> str:
    vc = Counter(r["verdict"] for r in results)
    lines = [
        "# Stage-2 Unused-Epoch Pixel Verification",
        "",
        f"- **Leads tested:** {len(results)} (`confirmed`: **{vc['confirmed']}**, `marginal`: **{vc['marginal']}**, `inconclusive`: **{vc['inconclusive']}**, `refuted`: **{vc['refuted']}**)",
        "",
        "| Field | Tile | Tier | Search SNR | `d` (AU) | `VR` mag | Cuts/Nights | Same (14–16) | Comb (13–18) | BlankMax | Season peaks | Fake med (all) | Static z | Phys | Verdict |",
        "|---|---|---|---:|---:|---:|---:|---:|---:|---:|---|---:|---:|---|---|",
    ]
    for r in results:
        sp = ", ".join(f"{s}:{v:.1f}" for s, v in sorted(r.get("season_peaks", {}).items())) or "—"
        lines.append(
            f"| `{r['field']}` | `{r['tile']}` | `{r['tier']}` | {r['search_score']:.2f}/{r['search_cutoff']:.2f} "
            f"| {r['dist_au']:.0f} | {r['mag_vr']:.2f} | {r['n_cuts']}/{r['n_nights']} "
            f"| {r.get('same_score', 0):.2f} | {r.get('combined_score', 0):.2f} | {r.get('blank_max_all', 0):.2f} | {sp} "
            f"| {r.get('fake_med_all', 0):.2f} | {r.get('static_core_z', 0):.1f} | `{_phys_label(r)}` | **{r['verdict']}** |"
        )
    return "\n".join(lines) + "\n"


def cmd_test(out_dir: Path, n_fakes: int = 8) -> dict[str, Any]:
    """Offline: run calibrated matched-filter + static-star + fake-power checks on all extracted cutouts."""
    plan = json.loads((out_dir / "stage2_plan.json").read_text())
    cuts_root = out_dir / "cuts"
    vr_index = _build_local_vr_index(plan["fields"])

    # Compute band-median MAGZERO from downloaded cutouts if available
    zps_by_b: dict[str, list[float]] = defaultdict(list)
    for npz in list(cuts_root.rglob("*.npz"))[:400]:
        with np.load(npz, allow_pickle=False) as z:
            if "primary_header" in z:
                ph = json.loads(str(z["primary_header"]))
                meta = json.loads(str(z["metadata"]))
                if ph.get("MAGZERO") is not None:
                    zps_by_b[str(meta["band"])].append(float(ph["MAGZERO"]))
    band_med_zp = {b: float(np.median(v)) for b, v in zps_by_b.items() if v}

    results = []
    for lead in plan["leads"]:
        ldir = cuts_root / lead["lead_id"]
        cpaths = sorted(ldir.glob("*.npz")) if ldir.is_dir() else []
        res = _evaluate_lead_cutouts(lead, cpaths, vr_index, n_fakes=n_fakes, band_med_zp=band_med_zp or None)
        results.append(res)

    order = {"confirmed": 0, "marginal": 1, "inconclusive": 2, "refuted": 3}
    results.sort(key=lambda r: (order.get(r["verdict"], 9), -r.get("combined_score", 0.0), -r["search_score"]))
    report_md = _format_report(results)
    _save_json(out_dir / "stage2_report.json", {"results": results, "band_med_zp": band_med_zp})
    (out_dir / "stage2_report.md").write_text(report_md)
    print(report_md)
    return {"results": results}


def decide_verdict_2d(
    score_2d: float,
    without_best_night: float,
    blank_max_2d: float,
    fake_p_ge5: float,
    clean_physics: bool,
    static_peak_z: float,
) -> str:
    """Honest 2D single-season burst verdict rule (e.g. 2021 VR ~30-day burst)."""
    if clean_physics and static_peak_z < 3.5:
        if score_2d >= 5.5 and score_2d >= blank_max_2d + 0.5 and without_best_night >= 3.5:
            return "confirmed"
        if score_2d >= 4.5 and score_2d > blank_max_2d and without_best_night >= 2.5:
            return "marginal"
    if fake_p_ge5 >= 0.80:
        return "refuted"
    return "inconclusive"


def _stack_unit_point_scores(pts: list[tuple[int, float, float]], cap: float = CAP) -> float | None:
    """Capped matched-filter stack SNR over pre-grouped (unit_id, psi, phi) tuples."""
    if not pts:
        return None
    by_u: dict[int, list[float]] = defaultdict(lambda: [0.0, 0.0])
    for uid, bp, bf in pts:
        by_u[uid][0] += float(bp)
        by_u[uid][1] += float(bf)
    sp = 0.0
    sf = 0.0
    for up, uf in by_u.values():
        if uf <= 0.0:
            continue
        lim = cap * math.sqrt(uf)
        sp += max(-lim, min(lim, up))
        sf += uf
    return (sp / math.sqrt(sf)) if sf > 0.0 else None


def _index_local_raw_dir(raw_dir: Path) -> list[dict[str, Any]]:
    """Header-only parallel index of local DECam _img/_dqm CCD pairs under raw_dir."""
    from concurrent.futures import ThreadPoolExecutor
    from astropy.io import fits
    from astropy.utils.exceptions import AstropyWarning
    from astropy.wcs import WCS

    _check_not_e2(str(raw_dir))
    files = sorted(raw_dir.rglob("c4d_*_img.fits"))
    pat = re.compile(r"^(c4d_\d{6}_\d{6})_([NS]\d+)_img\.fits$")

    def _one(p: Path) -> dict[str, Any] | None:
        m = pat.match(p.name)
        if not m:
            return None
        dq = p.with_name(p.name.replace("_img.fits", "_dqm.fits"))
        if not dq.exists():
            return None
        key, ccd = m.groups()
        try:
            with warnings.catch_warnings():
                warnings.simplefilter("ignore", AstropyWarning)
                with fits.open(p, memmap=False) as h:
                    ph, ih = h[0].header, h[1].header
                    nx, ny = int(ih["NAXIS1"]), int(ih["NAXIS2"])
                    ra, dec = WCS(ih).all_pix2world([[nx / 2.0 - 0.5, ny / 2.0 - 0.5]], 0)[0]
                    exptime = float(ph.get("EXPTIME", 0.0) or 0.0)
                    mjd = float(ph["MJD-OBS"]) + exptime / 172800.0
                    band = str(ph.get("FILTER", "V")).strip()[:1] or "V"
                    if band == "V" and "VR" in str(ph.get("FILTER", "")):
                        band = "V"
                    return {
                        "key": key,
                        "ccd": ccd,
                        "path": str(p),
                        "dqm_path": str(dq),
                        "ra": float(ra),
                        "dec": float(dec),
                        "mjd": float(mjd),
                        "night": _night_id(mjd),
                        "season": _season_year(mjd),
                        "year": _season_year(mjd),
                        "band": band,
                        "exptime": exptime,
                        "magzero": float(ph["MAGZERO"]) if ph.get("MAGZERO") is not None else None,
                        "nx": nx,
                        "ny": ny,
                    }
        except Exception:
            return None

    with ThreadPoolExecutor(8) as pool:
        return [r for r in pool.map(_one, files) if r is not None]


def _extract_local_lead_cutouts(
    lead: dict[str, Any],
    raw_rows: list[dict[str, Any]],
    cuts_dir: Path,
) -> list[Path]:
    """Extract 129x129 cutouts around a lead's propagated positions from local raw CCDs."""
    from astropy.io import fits
    from astropy.utils.exceptions import AstropyWarning
    from astropy.wcs import WCS

    if not raw_rows:
        return []
    mjds = np.array([r["mjd"] for r in raw_rows], dtype=np.float64)
    l_ra, l_dec = propagate_lead(lead, float(lead["ref_mjd"]), mjds)
    c_ra = np.array([r["ra"] for r in raw_rows], dtype=np.float64)
    c_dec = np.array([r["dec"] for r in raw_rows], dtype=np.float64)
    cos_d = np.cos(np.radians(0.5 * (l_dec + c_dec)))
    de = np.abs((l_ra - c_ra) * cos_d) * 3600.0
    dn = np.abs(l_dec - c_dec) * 3600.0
    hit_idxs = np.flatnonzero((de < 560.0) & (dn < 290.0))

    ldir = cuts_dir / lead["lead_id"]
    ldir.mkdir(parents=True, exist_ok=True)
    saved: list[Path] = []
    seen_keys: set[str] = set()
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", AstropyWarning)
        for idx in hit_idxs:
            r = raw_rows[int(idx)]
            key = r["key"]
            if key in seen_keys:
                continue
            dst = ldir / f"{key}.npz"
            if dst.is_file():
                saved.append(dst)
                seen_keys.add(key)
                continue
            ra_p, dec_p = float(l_ra[int(idx)]), float(l_dec[int(idx)])
            try:
                with fits.open(r["path"], memmap=False) as im_h:
                    ph = im_h[0].header
                    ih = im_h[1].header
                    w = WCS(ih)
                    x, y = w.all_world2pix([[ra_p, dec_p]], 0)[0]
                    nx, ny = int(ih["NAXIS1"]), int(ih["NAXIS2"])
                    if not (16 <= x < nx - 16 and 16 <= y < ny - 16):
                        continue
                    data = np.asarray(im_h[1].data, dtype=np.float32)
                x0, y0 = max(0, int(round(x)) - 64), max(0, int(round(y)) - 64)
                x1, y1 = min(nx, int(round(x)) + 65), min(ny, int(round(y)) + 65)
                cut = data[y0:y1, x0:x1].copy()
                if min(cut.shape) < 32:
                    continue
                with fits.open(r["dqm_path"], memmap=False) as dq_h:
                    dq_cut = np.asarray(dq_h[1].data[y0:y1, x0:x1], dtype=np.int32).copy()
            except Exception as exc:
                print(f"  skip corrupt/unreadable {r['key']} {r['ccd']}: {exc}", flush=True)
                continue
            p_keep = _cutout_header(ph, Path(r["path"]), r["band"], str(lead["field"]))
            if p_keep is None:
                continue
            meta = {
                "lead_id": lead["lead_id"],
                "field": lead["field"],
                "tile": lead["tile"],
                "ra": ra_p,
                "dec": dec_p,
                "ccd": r["ccd"],
                "key": key,
                "band": r["band"],
                "mjd": r["mjd"],
                "night": r["night"],
                "season": r["season"],
                "year": r["year"],
                "exptime": r["exptime"],
                "mask_src": "ood",
            }
            buf = io.BytesIO()
            np.savez_compressed(
                buf,
                image=cut,
                mask=dq_cut,
                x=float(x - x0),
                y=float(y - y0),
                x0=int(x0),
                y0=int(y0),
                metadata=json.dumps(meta),
                header=ih.tostring(),
                primary_header=json.dumps(p_keep),
            )
            dst.write_bytes(buf.getvalue())
            saved.append(dst)
            seen_keys.add(key)
    return sorted(saved)


def _evaluate_lead_local_2d(
    lead: dict[str, Any],
    cut_paths: list[Path],
    vr_index: dict[str, dict[str, list[dict[str, Any]]]],
    *,
    radius_arcsec: float = 7.0,
    n_fakes: int = 8,
    band_med_zp: dict[str, float] | None = None,
    use_static_check: bool = True,
) -> dict[str, Any]:
    """2D coherent stack verification for a short single-season burst (e.g. 2021 VR)."""
    from astropy.io import fits

    band_med_zp = band_med_zp or {"V": 29.9, "g": 29.75, "r": 30.15, "i": 30.16, "z": 29.82}
    flux_vr = max(float(lead.get("flux", 0.5)), 1e-6)
    mag_vr = 25.0 - 2.5 * math.log10(flux_vr)
    field = str(lead["field"])

    exp_records: list[tuple[int, int, np.ndarray, np.ndarray]] = []
    smaps: list[np.ndarray] = []
    fake_pts: list[list[tuple[int, int, float, float]]] = [[] for _ in range(n_fakes)]

    used_cuts = 0
    vr_ccd_cache: OrderedDict[str, tuple[np.ndarray, Any] | None] = OrderedDict()
    for exp_idx, p in enumerate(cut_paths):
        with np.load(p, allow_pickle=False) as z:
            meta = json.loads(str(z["metadata"]))
            im = np.asarray(z["image"], dtype=np.float32)
            dq = np.asarray(z["mask"])
            x = float(z["x"])
            y = float(z["y"])
            hs = str(z["header"])
            ph = json.loads(str(z["primary_header"])) if "primary_header" in z else {}

        hdr = fits.Header.fromstring(hs)
        fwhm = float(hdr.get("FWHM", 0.0) or 0.0)
        if fwhm <= 0.0:
            continue
        valid = (dq == 0) & np.isfinite(im)
        sky, mad = ks._robust_sky_mad(im, valid, x, y)
        if mad <= 0.0:
            continue

        band = str(meta["band"])
        zp = float(ph["MAGZERO"]) if ph.get("MAGZERO") is not None else band_med_zp.get(band, 29.9)
        mag_b = mag_vr + COLOR_VS_VR.get(band, 0.0)
        flux_adu = float(10.0 ** (-0.4 * (mag_b - zp)))

        pn, fn, ok, sky, mad = ks.cutout_to_psi_phi(im, dq, fwhm, flux_adu, x, y, sky=sky, mad=mad)
        jac = ks.wcs_jacobian_0p5(hs, float(meta["ra"]), float(meta["dec"]), x, y)
        p49, f49 = ks.resample_stamp_0p5(pn, fn, ok, x, y, jac)

        season = int(meta["season"])
        if use_static_check:
            smap, _ = _static_star_map_49(
                field,
                float(meta["ra"]),
                float(meta["dec"]),
                season,
                vr_index,
                jac,
                ccd_cache=vr_ccd_cache,
            )
            smaps.append(smap)
            star_mask = ndi.binary_dilation(smap >= 3.5, iterations=1)
            if np.any(star_mask):
                p49 = np.where(star_mask, 0.0, p49)
                f49 = np.where(star_mask, 0.0, f49)

        nt = int(meta["night"])
        exp_records.append((exp_idx, nt, p49, f49))
        used_cuts += 1

        # Synthetic same-brightness fakes at blank positions
        seed = int.from_bytes(hashlib.sha256(f"s2l-{lead['lead_id']}-{meta['key']}".encode()).digest()[:8], "little")
        rng = np.random.default_rng(seed)
        img_z = np.where(valid, (im - sky) / mad, 0.0)
        spots = ks._pick_blank_spots(valid, img_z, x, y, n_fakes, rng)
        gain = float(hdr.get("GAINA") or hdr.get("GAINB") or 4.0)
        for j, (bx, by) in enumerate(spots):
            im_c = im.copy()
            ks._inject_gaussian(im_c, float(bx), float(by), fwhm, flux_adu, gain, rng)
            fpn, ffn, _, _, _ = ks.cutout_to_psi_phi(im_c, dq, fwhm, flux_adu, float(bx), float(by), sky=sky, mad=mad)
            fake_pts[j].append((exp_idx, nt, float(fpn[by, bx]), float(ffn[by, bx])))

    unique_nights = sorted({r[1] for r in exp_records})
    if not exp_records:
        return {
            "lead_id": lead["lead_id"],
            "field": field,
            "tile": lead["tile"],
            "tier": lead["tier"],
            "search_score": round(float(lead["score"]), 2),
            "search_cutoff": round(float(lead["cutoff"]), 2),
            "dist_au": round(float(lead["dist_au"]), 0),
            "mag_vr": round(mag_vr, 2),
            "n_cuts": 0,
            "n_nights": 0,
            "score_2d": 0.0,
            "without_best_night": 0.0,
            "n_nights_pos": 0,
            "de_peak": 0.0,
            "dn_peak": 0.0,
            "r_peak": 0.0,
            "blank_max_2d": 0.0,
            "blank_med_2d": 0.0,
            "fake_med_2d": 0.0,
            "fake_p_ge5": 0.0,
            "static_peak_z": 0.0,
            "clean_physics": False,
            "physics": {},
            "verdict": "inconclusive",
            "reason": "no valid 2021 cutouts",
        }

    # Stack by night when >= 3 nights; otherwise keep per-exposure units with scaled cap
    use_nights = len(unique_nights) >= 3
    unit_psi: dict[int, np.ndarray] = defaultdict(lambda: np.zeros((49, 49), dtype=np.float32))
    unit_phi: dict[int, np.ndarray] = defaultdict(lambda: np.zeros((49, 49), dtype=np.float32))
    for exp_idx, nt, p49, f49 in exp_records:
        uid = nt if use_nights else exp_idx
        unit_psi[uid] += p49
        unit_phi[uid] += f49
    uids = sorted(unit_psi)
    unit_cap = CAP if use_nights else max(CAP, 8.0 / math.sqrt(len(uids)))
    sp_list = [unit_psi[u] for u in uids]
    sf_list = [unit_phi[u] for u in uids]
    capped_arr = np.stack(ks._cap_stamps(sp_list, sf_list, cap=unit_cap), axis=0)
    phis_arr = np.stack(sf_list, axis=0)

    sp_sum = np.sum(capped_arr, axis=0, dtype=np.float64)
    sf_sum = np.sum(phis_arr, axis=0, dtype=np.float64)
    z_2d = np.where(sf_sum > 0.0, sp_sum / np.sqrt(np.maximum(sf_sum, 1e-30)), 0.0).astype(np.float32)

    yy, xx = np.mgrid[-24:25, -24:25]
    m_rad = (np.hypot(xx, yy) * PIX <= radius_arcsec) & (sf_sum > 0.0)
    if np.any(m_rad):
        z_masked = np.where(m_rad, z_2d, -1e9)
        sy, sx = np.unravel_index(int(np.argmax(z_masked)), z_masked.shape)
        score_2d = float(z_2d[sy, sx])
    else:
        sy, sx = 24, 24
        score_2d = 0.0

    de_peak = -(int(sx) - 24) * PIX
    dn_peak = (int(sy) - 24) * PIX
    r_peak = math.hypot(de_peak, dn_peak)

    # Leave-one-unit-out (night if >=3 nights, else exposure) at peak (sy, sx)
    nt_p = capped_arr[:, sy, sx].astype(np.float64)
    nt_f = phis_arr[:, sy, sx].astype(np.float64)
    n_nights_pos = int(np.sum(nt_p > 0.0))
    if len(uids) >= 2:
        drop_i = int(np.argmax(nt_p))
        rem_p = float(np.sum(nt_p) - nt_p[drop_i])
        rem_f = float(np.sum(nt_f) - nt_f[drop_i])
        without_best_night = float(rem_p / math.sqrt(rem_f)) if rem_f > 0.0 else 0.0
    else:
        without_best_night = 0.0

    # Static-star check at peak (median across cutouts of 3x3 max around (sx, sy))
    if use_static_check and smaps:
        y0s, y1s = max(0, int(sy) - 1), min(49, int(sy) + 2)
        x0s, x1s = max(0, int(sx) - 1), min(49, int(sx) + 2)
        static_peak_z = float(np.median([float(np.max(sm[y0s:y1s, x0s:x1s])) for sm in smaps]))
    else:
        static_peak_z = 0.0

    # Stamp physics centered on peak (sx, sy)
    shifted_c = [_shift_zero_pad(capped_arr[i], int(sx) - 24, int(sy) - 24) for i in range(len(uids))]
    shifted_f = [_shift_zero_pad(phis_arr[i], int(sx) - 24, int(sy) - 24) for i in range(len(uids))]
    ns_snrs = [
        (float(shifted_c[i][24, 24] / math.sqrt(shifted_f[i][24, 24])) if shifted_f[i][24, 24] > 0 else None)
        for i in range(len(uids))
    ]
    phys = ms17.stamp_physics(shifted_c, shifted_f, ns_snrs)
    clean_phys = _is_clean_physics(phys)

    # 2D blank null over the same r <= radius_arcsec box
    null_seed = int.from_bytes(hashlib.sha256(f"s2l-null-{lead['lead_id']}".encode()).digest()[:8], "little")
    blank_2d = _same_blank_scores(
        capped_arr,
        phis_arr,
        seed=null_seed,
        n_trials=100,
        radius_arcsec=radius_arcsec,
        exclude_xy=(int(sx), int(sy)),
    )
    blank_max_2d = float(max(blank_2d)) if blank_2d else 0.0
    blank_med_2d = float(np.median(blank_2d)) if blank_2d else 0.0

    fake_scores = [
        v
        for pts in fake_pts
        if (v := _stack_unit_point_scores([((nt if use_nights else ei), fp, ff) for ei, nt, fp, ff in pts], cap=unit_cap)) is not None
    ]
    fake_med_2d = float(np.median(fake_scores)) if fake_scores else 0.0
    fake_p_ge5 = float(np.mean([v >= 5.0 for v in fake_scores])) if fake_scores else 0.0

    verdict = decide_verdict_2d(
        score_2d=score_2d,
        without_best_night=without_best_night,
        blank_max_2d=blank_max_2d,
        fake_p_ge5=fake_p_ge5,
        clean_physics=clean_phys,
        static_peak_z=static_peak_z,
    )

    return {
        "lead_id": lead["lead_id"],
        "field": field,
        "tile": lead["tile"],
        "tier": lead["tier"],
        "branch": lead.get("branch", ""),
        "search_score": round(float(lead["score"]), 2),
        "search_cutoff": round(float(lead["cutoff"]), 2),
        "dist_au": round(float(lead["dist_au"]), 0),
        "mag_vr": round(mag_vr, 2),
        "n_cuts": used_cuts,
        "n_nights": len(unique_nights),
        "n_units": len(uids),
        "unit_cap": round(unit_cap, 2),
        "n_nights_pos": n_nights_pos,
        "score_2d": round(score_2d, 2),
        "without_best_night": round(without_best_night, 2),
        "de_peak": round(de_peak, 2),
        "dn_peak": round(dn_peak, 2),
        "r_peak": round(r_peak, 2),
        "blank_max_2d": round(blank_max_2d, 2),
        "blank_med_2d": round(blank_med_2d, 2),
        "fake_med_2d": round(fake_med_2d, 2),
        "fake_p_ge5": round(fake_p_ge5, 2),
        "static_peak_z": round(static_peak_z, 2),
        "clean_physics": clean_phys,
        "physics": phys,
        "verdict": verdict,
    }


def _format_local_report(results: list[dict[str, Any]], raw_dir: Path, radius_arcsec: float) -> str:
    vc = Counter(r["verdict"] for r in results)
    lines = [
        f"# Stage-2 Local 2D Burst Verification (`{raw_dir.name}`, `r <= {radius_arcsec:.1f}''`)",
        "",
        f"- **Leads tested:** {len(results)} (`confirmed`: **{vc['confirmed']}**, `marginal`: **{vc['marginal']}**, `inconclusive`: **{vc['inconclusive']}**, `refuted`: **{vc['refuted']}**)",
        "",
        "| Field | Tile | Tier | Search SNR | `d` (AU) | `VR` mag | Cuts/Nights | Peak 2D | DropBest | Offset (Δe, Δn) | BlankMax | Fake med | P(≥5σ) | Static z | Phys | Verdict |",
        "|---|---|---|---:|---:|---:|---:|---:|---:|---|---:|---:|---:|---:|---|---|",
    ]
    for r in results:
        if r.get("static_peak_z", 0.0) >= 3.5:
            pl = "star"
        elif r.get("clean_physics", False):
            pl = "ok"
        else:
            p = r.get("physics") or {}
            pl = "dip" if float(p.get("dipole_ratio", 0.0)) > 0.55 and float(p.get("stamp_min_z", 0.0)) < -4.0 else "psf"
        lines.append(
            f"| `{r['field']}` | `{r['tile']}` | `{r['tier']}` | {r['search_score']:.2f}/{r['search_cutoff']:.2f} "
            f"| {r['dist_au']:.0f} | {r['mag_vr']:.2f} | {r['n_cuts']}/{r['n_nights']} "
            f"| {r['score_2d']:.2f} | {r['without_best_night']:.2f} | ({r['de_peak']:+.1f}\", {r['dn_peak']:+.1f}\") "
            f"| {r['blank_max_2d']:.2f} | {r['fake_med_2d']:.2f} | {r['fake_p_ge5']:.2f} "
            f"| {r['static_peak_z']:.1f} | `{pl}` | **{r['verdict']}** |"
        )
    return "\n".join(lines) + "\n"


def cmd_local(
    search_dir: Path,
    raw_dir: Path,
    out_dir: Path,
    radius_arcsec: float = 7.0,
    n_fakes: int = 8,
) -> dict[str, Any]:
    """Offline 2D coherent stack verification of priority+secondary leads on a local burst folder."""
    _check_not_e2(str(search_dir))
    _check_not_e2(str(raw_dir))
    _check_not_e2(str(out_dir))
    rep = json.loads((search_dir / "verify_report.json").read_text())
    field = str(rep["meta"]["field"])
    _check_not_e2(field)
    ref_mjd = float(rep["meta"]["ref_mjd"])

    leads = []
    for idx, l in enumerate(rep["leads"]):
        if l.get("tier") not in ("priority", "secondary"):
            continue
        lr = dict(l)
        lr["field"] = field
        lr["ref_mjd"] = ref_mjd
        lr["lead_id"] = _lead_id({**lr, "index": idx})
        leads.append(lr)

    raw_rows = _index_local_raw_dir(raw_dir)
    zps = [r["magzero"] for r in raw_rows if r.get("magzero") is not None]
    band_med_zp = {"V": float(np.median(zps))} if zps else {"V": 29.9}
    vr_index = _build_local_vr_index([field])
    cuts_dir = out_dir / "cuts"
    cuts_dir.mkdir(parents=True, exist_ok=True)
    print(f"Indexed {len(raw_rows)} local CCDs from {raw_dir} ({len(leads)} leads to test)", flush=True)

    results = []
    for lead in leads:
        cpaths = _extract_local_lead_cutouts(lead, raw_rows, cuts_dir)
        res = _evaluate_lead_local_2d(
            lead,
            cpaths,
            vr_index,
            radius_arcsec=radius_arcsec,
            n_fakes=n_fakes,
            band_med_zp=band_med_zp,
        )
        results.append(res)

    order = {"confirmed": 0, "marginal": 1, "inconclusive": 2, "refuted": 3}
    results.sort(key=lambda r: (order.get(r["verdict"], 9), -r.get("score_2d", 0.0), -r["search_score"]))
    report_md = _format_local_report(results, raw_dir, radius_arcsec)
    out_dir.mkdir(parents=True, exist_ok=True)
    _save_json(out_dir / "stage2_local_report.json", {"results": results, "band_med_zp": band_med_zp, "raw_dir": str(raw_dir), "radius_arcsec": radius_arcsec})
    (out_dir / "stage2_local_report.md").write_text(report_md)
    print(report_md)
    return {"results": results}


def main(argv: list[str] | None = None) -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)

    p_plan = sub.add_parser("plan", help="offline exposure planning for priority+secondary leads")
    p_plan.add_argument("search_dirs", nargs="+", type=Path)
    p_plan.add_argument("--out", type=Path, required=True)
    p_plan.add_argument("--csv", type=Path, default=LOCAL_ARCHIVE_CSV)

    p_mk = sub.add_parser("masks", help="query NOIRLab for matching _ood_ masks (field box only)")
    p_mk.add_argument("out", type=Path)

    p_fe = sub.add_parser("fetch", help="fetch headers and single CCDs via modal_ccds.py")
    p_fe.add_argument("out", type=Path)
    p_fe.add_argument("--max-gb", type=float, default=10.0)
    p_fe.add_argument("--chunk", type=int, default=60)
    p_fe.add_argument("--retries", type=int, default=1)

    p_te = sub.add_parser("test", help="offline pixel verification, static-star veto, and fake power check")
    p_te.add_argument("out", type=Path)
    p_te.add_argument("--fakes", type=int, default=8)

    p_lo = sub.add_parser("local", help="offline 2D coherent stack check on a local single-season burst (e.g. s2021V_1)")
    p_lo.add_argument("search_dir", type=Path)
    p_lo.add_argument("--raw-dir", type=Path, required=True)
    p_lo.add_argument("--out", type=Path, required=True)
    p_lo.add_argument("--radius", type=float, default=7.0)
    p_lo.add_argument("--fakes", type=int, default=8)

    args = ap.parse_args(argv)
    if args.cmd == "plan":
        cmd_plan(args.search_dirs, args.out, args.csv)
    elif args.cmd == "masks":
        cmd_masks(args.out)
    elif args.cmd == "fetch":
        cmd_fetch(args.out, max_gb=args.max_gb, chunk_size=args.chunk, retry_rounds=args.retries)
    elif args.cmd == "test":
        cmd_test(args.out, n_fakes=args.fakes)
    elif args.cmd == "local":
        cmd_local(args.search_dir, args.raw_dir, args.out, radius_arcsec=args.radius, n_fakes=args.fakes)


if __name__ == "__main__":
    main()
