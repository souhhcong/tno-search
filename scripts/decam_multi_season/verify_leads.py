"""Reusable lead triage, SkyBoT known-object crossmatch, and unused-epoch coverage check for DECam searches.

    .venv/bin/python -B scripts/decam_multi_season/verify_leads.py data/planet_x2/three/f209-01/search
    .venv/bin/python -B scripts/decam_multi_season/verify_leads.py data/planet_x2/three/f209-01/search --skip-archive

Works on any search folder containing */result.json (x2_three, multiseason_search_v27, v17, v18).
Uses the local DECam archive catalog (data/planet_x2/band_coverage/decam_2012_2023.csv) by default
to propagate each lead's predicted path and count covering unused exposures (same-season vs extrapolated).
Privacy: SkyBoT and online NOIRLab queries send ONLY the field centre, search radius, and epoch —
never candidate positions. All outputs stay local under SEARCH_DIR.
"""

from __future__ import annotations

import argparse
from collections import Counter
import csv
from datetime import datetime, timezone
import json
import math
from pathlib import Path
import re
import sys
from typing import Any
import urllib.parse
import urllib.request

import numpy as np

REPO_ROOT = Path(__file__).resolve().parents[2]
SCRIPTS = REPO_ROOT / "scripts"
if str(SCRIPTS) not in sys.path:
    sys.path.insert(0, str(SCRIPTS))
import codepaths  # noqa: E402

codepaths.add()

SKYBOT_URL = "https://ssp.imcce.fr/webservices/skybot/api/conesearch.php"
NOIRLAB_FIND_URL = "https://astroarchive.noirlab.edu/api/adv_search/find/?limit=5000"
LOCAL_ARCHIVE_CSV = REPO_ROOT / "data" / "planet_x2" / "band_coverage" / "decam_2012_2023.csv"
DEFAULT_REF_MJD = 57702.0


def _check_not_e2(name: str) -> None:
    if re.search(r"(?i)(?:^|[/_])e2(?:$|[/_])", name):
        raise SystemExit(f"sealed field E2 is forbidden: {name}")


def sky_sep_arcsec(ra1: float, dec1: float, ra2: float, dec2: float) -> float:
    mid_dec = math.radians(0.5 * (dec1 + dec2))
    dra = (ra1 - ra2) * math.cos(mid_dec)
    ddec = dec1 - dec2
    return math.hypot(dra, ddec) * 3600.0


def _hms_to_deg(text: str) -> float:
    parts = text.strip().split()
    h, m, s = float(parts[0]), float(parts[1]), float(parts[2])
    return 15.0 * (h + m / 60.0 + s / 3600.0)


def _dms_to_deg(text: str) -> float:
    t = text.strip()
    sign = -1.0 if t.startswith("-") else 1.0
    parts = t.lstrip("+-").split()
    d, m, s = float(parts[0]), float(parts[1]), float(parts[2])
    return sign * (d + m / 60.0 + s / 3600.0)


def _iso_to_mjd(dateobs: str) -> float | None:
    s = dateobs.strip()
    if not s:
        return None
    if s.endswith("Z"):
        s = s[:-1] + "+00:00"
    try:
        dt = datetime.fromisoformat(s)
        if dt.tzinfo is None:
            dt = dt.replace(tzinfo=timezone.utc)
        # Unix epoch (1970-01-01T00:00:00Z) is MJD 40587.0
        return 40587.0 + dt.timestamp() / 86400.0
    except ValueError:
        return None


def _exposure_key(filename: str) -> str:
    return "_".join(Path(filename).name.split("_")[:3])


def parse_skybot_text(text: str) -> list[dict[str, Any]]:
    """Parse pipe-delimited SkyBoT conesearch text output into object dicts."""
    objects: list[dict[str, Any]] = []
    for raw in text.splitlines():
        line = raw.strip()
        if not line or line.startswith("#") or "|" not in line:
            continue
        cols = [c.strip() for c in line.split("|")]
        if len(cols) < 6 or cols[0].lower() in ("num", "name"):
            continue
        try:
            ra_deg = _hms_to_deg(cols[2])
            dec_deg = _dms_to_deg(cols[3])
        except (ValueError, IndexError):
            continue
        mag = None
        try:
            mag = float(cols[5])
        except (ValueError, IndexError):
            pass
        objects.append(
            {
                "num": cols[0],
                "name": cols[1],
                "ra": ra_deg,
                "dec": dec_deg,
                "class": cols[4] if len(cols) > 4 else "",
                "mag": mag,
            }
        )
    return objects


def query_skybot(ra: float, dec: float, ref_mjd: float, radius_deg: float, cache_path: Path) -> list[dict[str, Any]]:
    """Query SkyBoT using ONLY field centre, radius, and reference epoch."""
    if cache_path.is_file():
        text = cache_path.read_text()
    else:
        params = {
            "-ep": f"{ref_mjd + 2400000.5:.6f}",
            "-ra": f"{ra:.5f}",
            "-dec": f"{dec:.5f}",
            "-rd": f"{radius_deg:.3f}",
            "-mime": "text",
            "-output": "all",
            "-loc": "807",
            "-filter": "0",
            "-objFilter": "111",
        }
        url = f"{SKYBOT_URL}?{urllib.parse.urlencode(params)}"
        with urllib.request.urlopen(url, timeout=120) as resp:
            text = resp.read().decode("utf-8", errors="replace")
        cache_path.write_text(text)
    return parse_skybot_text(text)


def load_detections(search_dir: Path) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    """Load all tile results and raw detections from SEARCH_DIR/*/result.json."""
    tiles: list[dict[str, Any]] = []
    dets: list[dict[str, Any]] = []
    cutout_dir = search_dir / "cutouts"
    for p in sorted(search_dir.glob("*/result.json")):
        tile_res = json.loads(p.read_text())
        field = str(tile_res.get("field", ""))
        _check_not_e2(field)
        tile = str(tile_res.get("tile", ""))
        cutoff = tile_res.get("cutoff")
        tile_ra = float(tile_res.get("ra", 0.0))
        tile_dec = float(tile_res.get("dec", 0.0))
        tiles.append(tile_res)
        for i, cand in enumerate(tile_res.get("found", [])):
            score = float(cand["score"])
            cut_f = float(cutoff) if cutoff is not None else 0.0
            cutout = cutout_dir / f"{field}_{tile}_{i}.png"
            dets.append(
                {
                    **cand,
                    "field": field,
                    "tile": tile,
                    "tile_ra": tile_ra,
                    "tile_dec": tile_dec,
                    "index": i,
                    "cutoff": cut_f,
                    "margin": round(score - cut_f, 4),
                    "cutout": str(cutout) if cutout.is_file() else None,
                }
            )
    return tiles, dets


def deduplicate_leads(dets: list[dict[str, Any]], dedup_arcsec: float = 5.0) -> list[dict[str, Any]]:
    """Cluster detections within dedup_arcsec, keeping the highest-margin lead per cluster."""
    ordered = sorted(dets, key=lambda d: (-d["margin"], -float(d["score"])))
    clusters: list[dict[str, Any]] = []
    for det in ordered:
        ra, dec = float(det["ra"]), float(det["dec"])
        matched = None
        for lead in clusters:
            if sky_sep_arcsec(ra, dec, float(lead["ra"]), float(lead["dec"])) <= dedup_arcsec:
                matched = lead
                break
        if matched is not None:
            matched["duplicates"].append(
                {
                    "tile": det["tile"],
                    "score": round(float(det["score"]), 3),
                    "cutoff": round(float(det["cutoff"]), 3),
                    "margin": det["margin"],
                    "sep_arcsec": round(sky_sep_arcsec(ra, dec, float(matched["ra"]), float(matched["dec"])), 2),
                }
            )
        else:
            clusters.append({**det, "duplicates": []})
    return clusters


def triage_leads(
    leads: list[dict[str, Any]],
    known_objects: list[dict[str, Any]] | None = None,
    *,
    match_arcsec: float = 30.0,
    use_physics: bool = True,
) -> list[dict[str, Any]]:
    """Assign quality flags, nearest known object, and priority tier to each deduplicated lead."""
    known_objects = known_objects or []
    out: list[dict[str, Any]] = []
    for lead in leads:
        flags: list[str] = []
        n_seasons = int(lead.get("n_seasons", 0))
        branch = str(lead.get("branch", ""))
        steady = bool(lead.get("steady", False))
        ring_med = lead.get("ring_med")
        ring_mad = lead.get("ring_mad")
        wo_best = lead.get("without_best_night")
        cutoff = float(lead.get("cutoff", 0.0))
        margin = float(lead.get("margin", 0.0))

        if n_seasons < 2 or branch == "1s":
            flags.append("single_season")
        if not steady:
            flags.append("unsteady")
        if ring_med is not None and abs(float(ring_med)) > 0.6:
            flags.append("high_ring_med")
        if ring_mad is not None and float(ring_mad) > 1.35:
            flags.append("noisy_ring")
        if wo_best is not None and float(wo_best) < max(5.0, cutoff - 1.5):
            flags.append("single_night_spike")
        if margin < 0.15:
            flags.append("low_margin")

        if use_physics:
            emf = lead.get("edge_mask_frac")
            if emf is not None and float(emf) > 0.02:
                flags.append("edge_masked")
            dr = lead.get("dipole_ratio")
            smz = lead.get("stamp_min_z")
            if dr is not None and smz is not None and float(dr) > 0.55 and float(smz) < -4.0:
                flags.append("dipole")
            psig = lead.get("psf_sigma")
            pbg = lead.get("psf_bg_med")
            bg_lim = max(1.8, 0.15 * float(lead.get("score", 0.0)))
            if (
                (psig is not None and (float(psig) < 1.2 or float(psig) > 4.5))
                or (pbg is not None and abs(float(pbg)) > bg_lim)
            ):
                flags.append("bad_psf")

        nearest = None
        if known_objects:
            ra, dec = float(lead["ra"]), float(lead["dec"])
            best_obj = min(
                known_objects,
                key=lambda o: sky_sep_arcsec(ra, dec, float(o["ra"]), float(o["dec"])),
            )
            sep = sky_sep_arcsec(ra, dec, float(best_obj["ra"]), float(best_obj["dec"]))
            nearest = {
                "name": best_obj["name"],
                "class": best_obj["class"],
                "mag": best_obj["mag"],
                "sep_arcsec": round(sep, 1),
            }

        flag_set = set(flags)
        if nearest is not None and nearest["sep_arcsec"] <= match_arcsec:
            tier = "known_object"
        elif use_physics:
            physical_artifacts = {"edge_masked", "dipole", "bad_psf"}
            if physical_artifacts & flag_set:
                tier = "likely_noise"
            elif "single_season" not in flag_set and steady:
                tier = "priority"
            else:
                tier = "secondary"
        else:
            artifact_flags = {"high_ring_med", "noisy_ring", "single_night_spike"}
            secondary_block = {"high_ring_med", "single_night_spike"}
            if "single_season" not in flag_set and steady and not (artifact_flags & flag_set):
                tier = "priority"
            elif "single_season" not in flag_set and not (secondary_block & flag_set):
                tier = "secondary"
            else:
                tier = "likely_noise"

        out.append({**lead, "flags": flags, "tier": tier, "nearest_known": nearest})

    tier_order = {"priority": 0, "secondary": 1, "known_object": 2, "likely_noise": 3}
    out.sort(key=lambda d: (tier_order.get(d["tier"], 9), -d["margin"], -float(d["score"])))
    return out


def _detect_field_meta(search_dir: Path, tiles: list[dict[str, Any]], ref_mjd_override: float | None) -> dict[str, Any]:
    layout_path = search_dir.parent / "layout.json"
    if layout_path.is_file():
        doc = json.loads(layout_path.read_text())
        field = str(doc.get("field", ""))
        _check_not_e2(field)
        return {
            "field": field,
            "ra": float(doc["ra"]),
            "dec": float(doc["dec"]),
            "ref_mjd": float(ref_mjd_override if ref_mjd_override is not None else doc.get("ref", DEFAULT_REF_MJD)),
            "source": str(layout_path),
        }
    ras = sorted(float(t["ra"]) for t in tiles)
    decs = sorted(float(t["dec"]) for t in tiles)
    mid = len(tiles) // 2
    field = str(tiles[0].get("field", "unknown")) if tiles else "unknown"
    _check_not_e2(field)
    return {
        "field": field,
        "ra": ras[mid] if ras else 0.0,
        "dec": decs[mid] if decs else 0.0,
        "ref_mjd": float(ref_mjd_override if ref_mjd_override is not None else DEFAULT_REF_MJD),
        "source": "median_tile_centre",
    }


def _used_exposure_keys(search_dir: Path) -> set[str]:
    inv_path = search_dir.parent / "inventory.json"
    if inv_path.is_file():
        rows = json.loads(inv_path.read_text())
        return {str(r["key"]) for r in rows if "key" in r}
    used: set[str] = set()
    for p in (search_dir.parent / "tiles").glob("*/raw/plan.json"):
        for entry in json.loads(p.read_text()):
            if entry:
                used.add(str(entry[0]))
    return used


def load_local_archive_cone(
    ra: float,
    dec: float,
    radius_deg: float,
    csv_path: Path = LOCAL_ARCHIVE_CSV,
) -> list[dict[str, Any]]:
    """Stream local DECam archive CSV for unique exposures within radius_deg of (ra, dec)."""
    cosd = max(0.1, math.cos(math.radians(dec)))
    dra_max = radius_deg / cosd + 0.05
    ddec_max = radius_deg + 0.05
    best: dict[str, dict[str, Any]] = {}
    with csv_path.open(newline="") as f:
        for r in csv.DictReader(f):
            try:
                r_ra = float(r["ra_center"])
                r_dec = float(r["dec_center"])
            except (KeyError, TypeError, ValueError):
                continue
            if abs(r_dec - dec) > ddec_max or abs(r_ra - ra) > dra_max:
                continue
            if sky_sep_arcsec(ra, dec, r_ra, r_dec) > radius_deg * 3600.0:
                continue
            fname = str(r.get("archive_filename", ""))
            key = _exposure_key(fname)
            if not key:
                continue
            if key not in best or fname > best[key]["archive_filename"]:
                best[key] = {
                    "key": key,
                    "ra_center": r_ra,
                    "dec_center": r_dec,
                    "dateobs_center": str(r.get("dateobs_center", "")),
                    "caldat": str(r.get("caldat", "")),
                    "ifilter": str(r.get("ifilter", "")),
                    "exposure": r.get("exposure", ""),
                    "depth": r.get("depth", ""),
                    "seeing": r.get("seeing", ""),
                    "proposal": r.get("proposal", ""),
                    "md5sum": r.get("md5sum", ""),
                    "archive_filename": fname,
                }
    return list(best.values())


def _query_noirlab_archive(ra: float, dec: float, radius_deg: float, cache_path: Path) -> list[dict[str, Any]]:
    if cache_path.is_file():
        rows = json.loads(cache_path.read_text())
    else:
        cosd = max(0.1, math.cos(math.radians(dec)))
        payload = {
            "outfields": [
                "archive_filename",
                "dateobs_center",
                "ifilter",
                "exposure",
                "depth",
                "ra_center",
                "dec_center",
                "release_date",
                "caldat",
                "seeing",
                "proposal",
                "md5sum",
            ],
            "search": [
                ["instrument", "decam"],
                ["proc_type", "instcal"],
                ["prod_type", "image"],
                ["ra_center", ra - radius_deg / cosd, ra + radius_deg / cosd],
                ["dec_center", dec - radius_deg, dec + radius_deg],
            ],
        }
        req = urllib.request.Request(
            NOIRLAB_FIND_URL,
            data=json.dumps(payload).encode(),
            headers={"Content-Type": "application/json"},
            method="POST",
        )
        with urllib.request.urlopen(req, timeout=120) as resp:
            doc = json.loads(resp.read().decode("utf-8", errors="replace"))
        rows = doc[1:] if isinstance(doc, list) and len(doc) > 1 else []
        cache_path.write_text(json.dumps(rows))

    seen: set[str] = set()
    out: list[dict[str, Any]] = []
    for r in rows:
        fname = str(r.get("archive_filename", ""))
        key = _exposure_key(fname)
        r_ra, r_dec = r.get("ra_center"), r.get("dec_center")
        if not key or key in seen or r_ra is None or r_dec is None:
            continue
        if sky_sep_arcsec(ra, dec, float(r_ra), float(r_dec)) > radius_deg * 3600.0:
            continue
        seen.add(key)
        out.append(
            {
                "key": key,
                "ra_center": float(r_ra),
                "dec_center": float(r_dec),
                "dateobs_center": str(r.get("dateobs_center", "")),
                "caldat": str(r.get("caldat", "")),
                "ifilter": str(r.get("ifilter", "")),
                "exposure": r.get("exposure", ""),
                "depth": r.get("depth", ""),
                "seeing": r.get("seeing", ""),
                "proposal": r.get("proposal", ""),
                "md5sum": r.get("md5sum", ""),
                "archive_filename": fname,
            }
        )
    return out


def check_archive_unused_epochs(
    ra: float,
    dec: float,
    radius_deg: float,
    used_keys: set[str],
    cache_path: Path,
    *,
    online: bool = False,
    csv_path: Path = LOCAL_ARCHIVE_CSV,
) -> tuple[dict[str, Any], list[dict[str, Any]]]:
    """Summarize unused public DECam epochs in the field cone (local CSV by default)."""
    if not online and csv_path.is_file():
        rows = load_local_archive_cone(ra, dec, radius_deg, csv_path=csv_path)
        source = str(csv_path)
    else:
        rows = _query_noirlab_archive(ra, dec, radius_deg, cache_path)
        source = "noirlab_api"

    unused_by_year_band: Counter[str] = Counter()
    unused_exposures: list[dict[str, Any]] = []
    for r in rows:
        if r["key"] in used_keys:
            continue
        dateobs = r["dateobs_center"]
        year = dateobs[:4] if len(dateobs) >= 4 else "?"
        filt = r["ifilter"]
        band = filt[0] if filt else "?"
        mjd = _iso_to_mjd(dateobs)
        unused_by_year_band[f"{year} {band}"] += 1
        unused_exposures.append({**r, "year": year, "band": band, "mjd": mjd})

    summary = {
        "source": source,
        "total_public_exposures": len(rows),
        "used_exposures_known": len(used_keys),
        "unused_total": len(unused_exposures),
        "unused_by_year_band": dict(sorted(unused_by_year_band.items())),
    }
    return summary, unused_exposures


def attach_unused_epoch_coverage(
    leads: list[dict[str, Any]],
    unused_exposures: list[dict[str, Any]],
    ref_mjd: float,
    *,
    fov_deg: float = 1.05,
) -> list[dict[str, Any]]:
    """Propagate each lead's predicted track to unused exposures and count those covering it."""
    from decam_multi_season.v13_multiseason import _offsets_custom

    valid = [e for e in unused_exposures if e.get("mjd") is not None]
    if not valid:
        for lead in leads:
            lead["unused_exposures_total"] = 0
            lead["unused_nights_total"] = 0
            lead["unused_same_season"] = 0
            lead["unused_extrapolated"] = 0
            lead["unused_by_year_band"] = {}
        return leads

    mjds = np.array([float(e["mjd"]) for e in valid], dtype=float)
    exp_ra = np.array([float(e["ra_center"]) for e in valid], dtype=float)
    exp_dec = np.array([float(e["dec_center"]) for e in valid], dtype=float)
    fov_arcsec = fov_deg * 3600.0

    for lead in leads:
        required = ("dist_au", "e0", "n0", "ve", "vn", "tile_ra", "tile_dec")
        if not all(lead.get(k) is not None for k in required) or float(lead["dist_au"]) <= 0:
            lead["unused_exposures_total"] = 0
            lead["unused_nights_total"] = 0
            lead["unused_same_season"] = 0
            lead["unused_extrapolated"] = 0
            lead["unused_by_year_band"] = {}
            continue

        tile_ra = float(lead["tile_ra"])
        tile_dec = float(lead["tile_dec"])
        move = _offsets_custom(
            mjds,
            ref_mjd,
            1.0 / float(lead["dist_au"]),
            (float(lead["ve"]), float(lead["vn"])),
            False,
            tile_ra=tile_ra,
            tile_dec=tile_dec,
            ref_mjd=ref_mjd,
        )
        east = move[:, 0] + float(lead["e0"])
        north = move[:, 1] + float(lead["n0"])
        pred_ra = tile_ra + east / (3600.0 * max(0.1, math.cos(math.radians(tile_dec))))
        pred_dec = tile_dec + north / 3600.0

        mid_dec = np.radians(0.5 * (pred_dec + exp_dec))
        sep_arcsec = np.hypot((pred_ra - exp_ra) * np.cos(mid_dec), pred_dec - exp_dec) * 3600.0
        hits = [valid[i] for i in np.flatnonzero(sep_arcsec <= fov_arcsec)]

        season_years = set(str(y) for y in (lead.get("season_scores") or {}).keys())
        by_yb: Counter[str] = Counter()
        nights: set[str] = set()
        same_season = 0
        for h in hits:
            by_yb[f"{h['year']} {h['band']}"] += 1
            nights.add(h.get("caldat") or h.get("dateobs_center", "")[:10])
            if h["year"] in season_years:
                same_season += 1

        lead["unused_exposures_total"] = len(hits)
        lead["unused_nights_total"] = len(nights)
        lead["unused_same_season"] = same_season
        lead["unused_extrapolated"] = len(hits) - same_season
        lead["unused_by_year_band"] = dict(sorted(by_yb.items()))
    return leads


def _format_unused_cell(lead: dict[str, Any]) -> str:
    total = lead.get("unused_exposures_total")
    if total is None:
        return "—"
    if total == 0:
        return "0"
    by_yb = lead.get("unused_by_year_band") or {}
    top = sorted(by_yb.items(), key=lambda kv: (-kv[1], kv[0]))[:4]
    top_str = ", ".join(f"{k}:{v}" for k, v in top)
    return f"{lead.get('unused_same_season', 0)} same / {lead.get('unused_extrapolated', 0)} other ({top_str})"


ANCHOR_MASK_WARN = 0.05
PATCH_MASK_WARN = 0.05
MAX_NIGHT_HI_WARN = 0.03
LEGACY_MASK_WARN = 0.025
COVERED_WARN = 0.60


def summarize_field_health(tiles: list[dict[str, Any]]) -> dict[str, Any]:
    """Summarize masking and coverage health across tile result.json dicts."""
    covs: list[float] = []
    mfs: list[float] = []
    amfs: list[float] = []
    pmfs: list[float] = []
    mnhs: list[float] = []
    flagged: list[dict[str, Any]] = []

    for t in tiles:
        tile_name = str(t.get("tile", "?"))
        cov = t.get("covered")
        ms = t.get("mask_stats") or {}
        mf = ms.get("masked_frac")
        amf = ms.get("anchor_masked_frac")
        pmf = ms.get("patch_masked_frac")
        mnh = ms.get("max_night_hi_frac")
        if cov is not None:
            covs.append(float(cov))
        if mf is not None:
            mfs.append(float(mf))
        if amf is not None:
            amfs.append(float(amf))
        if pmf is not None:
            pmfs.append(float(pmf))
        if mnh is not None:
            mnhs.append(float(mnh))

        reasons: list[str] = []
        if amf is not None and float(amf) > ANCHOR_MASK_WARN:
            reasons.append(f"anchor_mask={float(amf):.1%}")
        elif amf is None and mf is not None and float(mf) > LEGACY_MASK_WARN:
            reasons.append(f"masked_frac={float(mf):.1%}")
        if pmf is not None and float(pmf) > PATCH_MASK_WARN:
            reasons.append(f"patch_mask={float(pmf):.1%}")
        if mnh is not None and float(mnh) > MAX_NIGHT_HI_WARN:
            reasons.append(f"night_hi={float(mnh):.1%}")
        if cov is not None and float(cov) < COVERED_WARN:
            reasons.append(f"covered={float(cov):.2f}")

        if reasons:
            flagged.append(
                {
                    "tile": tile_name,
                    "reasons": reasons,
                    "covered": cov,
                    "anchor_masked_frac": amf,
                    "patch_masked_frac": pmf,
                    "max_night_hi_frac": mnh,
                    "masked_frac": mf,
                }
            )

    def _med_max(vals: list[float]) -> dict[str, float] | None:
        if not vals:
            return None
        return {"median": round(float(np.median(vals)), 4), "max": round(float(np.max(vals)), 4)}

    flagged.sort(key=lambda r: (-len(r["reasons"]), -(r["anchor_masked_frac"] or r["masked_frac"] or 0.0), r["tile"]))
    return {
        "tiles_checked": len(tiles),
        "covered": _med_max(covs),
        "masked_frac": _med_max(mfs),
        "anchor_masked_frac": _med_max(amfs),
        "patch_masked_frac": _med_max(pmfs),
        "max_night_hi_frac": _med_max(mnhs),
        "flagged_count": len(flagged),
        "flagged_tiles": flagged,
    }


def format_markdown(report: dict[str, Any]) -> str:
    meta = report["meta"]
    summary = report["summary"]
    lines = [
        f"# Lead triage: `{meta['field']}`",
        "",
        f"- **Field centre:** RA {meta['ra']:.4f}°, Dec {meta['dec']:.4f}°, ref MJD {meta['ref_mjd']:.2f} (radius {report['radius_deg']:.2f}°)",
        f"- **Raw detections:** {summary['raw_detections']} across {summary['tiles_with_detections']} / {summary['tiles_total']} tiles",
        f"- **Deduplicated leads:** {summary['deduplicated_leads']} (priority: {summary['tiers'].get('priority', 0)}, secondary: {summary['tiers'].get('secondary', 0)}, known: {summary['tiers'].get('known_object', 0)}, likely_noise: {summary['tiers'].get('likely_noise', 0)})",
        f"- **SkyBoT objects in cone:** {summary['skybot_objects']}",
    ]
    health = report.get("health")
    if health:
        parts = []
        if health.get("covered"):
            c = health["covered"]
            parts.append(f"covered med {c['median']:.3f} (max {c['max']:.3f})")
        if health.get("anchor_masked_frac"):
            a = health["anchor_masked_frac"]
            parts.append(f"anchor_mask med {a['median']:.2%} (max {a['max']:.2%})")
        elif health.get("masked_frac"):
            m = health["masked_frac"]
            parts.append(f"masked_frac med {m['median']:.2%} (max {m['max']:.2%})")
        if health.get("patch_masked_frac"):
            p = health["patch_masked_frac"]
            parts.append(f"patch_mask med {p['median']:.2%} (max {p['max']:.2%})")
        if health.get("max_night_hi_frac"):
            n = health["max_night_hi_frac"]
            parts.append(f"night_hi med {n['median']:.2%} (max {n['max']:.2%})")
        if parts:
            lines.append(f"- **Field health ({health['tiles_checked']} tiles):** " + ", ".join(parts))
        if health.get("flagged_count", 0) > 0:
            shown = health["flagged_tiles"][:8]
            desc = ", ".join(f"`{r['tile']}` ({', '.join(r['reasons'])})" for r in shown)
            extra = f" (+{health['flagged_count'] - len(shown)} more)" if health["flagged_count"] > len(shown) else ""
            lines.append(f"- **Health warnings ({health['flagged_count']} tiles):** {desc}{extra}")
    if report.get("archive"):
        arch = report["archive"]
        top = ", ".join(f"{k}: {v}" for k, v in arch["unused_by_year_band"].items()) or "none"
        lines.append(f"- **Unused public DECam exposures ({Path(arch.get('source', 'archive')).name}):** {arch['unused_total']} / {arch['total_public_exposures']} ({top})")

    lines += [
        "",
        "| Tile | Tier | Score / Cut | Margin | Dist | Seasons | Steady | Flags | Nearest known | Unused epochs |",
        "|---|---|---:|---:|---:|---|---|---|---|---|",
    ]
    for lead in report["leads"]:
        seasons = lead.get("season_scores") or {}
        s_str = ", ".join(f"{k}:{v}" for k, v in seasons.items())
        flags = ", ".join(lead["flags"]) or "—"
        nk = lead.get("nearest_known")
        nk_str = f"{nk['name']} ({nk['sep_arcsec']:.0f}\")" if nk else "—"
        lines.append(
            f"| `{lead['tile']}` | **{lead['tier']}** | {lead['score']:.2f} / {lead['cutoff']:.2f} | "
            f"+{lead['margin']:.2f} | {lead.get('dist_au', 0):.0f} AU | {s_str} | "
            f"{lead.get('steady', False)} | {flags} | {nk_str} | {_format_unused_cell(lead)} |"
        )
    return "\n".join(lines) + "\n"


def main(argv: list[str] | None = None) -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("search_dir", type=Path)
    ap.add_argument("--ref-mjd", type=float, default=None)
    ap.add_argument("--radius-deg", type=float, default=1.15)
    ap.add_argument("--match-arcsec", type=float, default=30.0)
    ap.add_argument("--dedup-arcsec", type=float, default=5.0)
    ap.add_argument("--skip-skybot", action="store_true")
    ap.add_argument("--skip-archive", action="store_true")
    ap.add_argument("--online-archive", action="store_true", help="query NOIRLab API instead of local CSV")
    ap.add_argument("--no-physics", action="store_true", help="disable the three stamp physics flags (edge_masked, dipole, bad_psf)")
    ap.add_argument("--check-archive", action="store_true", help="explicitly enable archive check (default when local CSV exists)")
    args = ap.parse_args(argv)

    search_dir = args.search_dir.resolve()
    _check_not_e2(str(search_dir))
    if not search_dir.is_dir():
        raise SystemExit(f"not a directory: {search_dir}")

    tiles, raw_dets = load_detections(search_dir)
    if not tiles:
        raise SystemExit(f"no */result.json files found under {search_dir}")

    meta = _detect_field_meta(search_dir, tiles, args.ref_mjd)
    dedup = deduplicate_leads(raw_dets, dedup_arcsec=args.dedup_arcsec)

    known_objects: list[dict[str, Any]] = []
    if not args.skip_skybot:
        known_objects = query_skybot(
            meta["ra"],
            meta["dec"],
            meta["ref_mjd"],
            args.radius_deg,
            search_dir / "verify_skybot.txt",
        )

    triaged = triage_leads(dedup, known_objects, match_arcsec=args.match_arcsec, use_physics=not args.no_physics)

    archive_summary = None
    run_archive = not args.skip_archive and (args.check_archive or args.online_archive or LOCAL_ARCHIVE_CSV.is_file())
    if run_archive:
        used_keys = _used_exposure_keys(search_dir)
        archive_summary, unused_exposures = check_archive_unused_epochs(
            meta["ra"],
            meta["dec"],
            args.radius_deg,
            used_keys,
            search_dir / "verify_archive.json",
            online=args.online_archive,
        )
        attach_unused_epoch_coverage(triaged, unused_exposures, meta["ref_mjd"])

    health = summarize_field_health(tiles)
    tier_counts = dict(Counter(lead["tier"] for lead in triaged))
    report = {
        "meta": meta,
        "radius_deg": args.radius_deg,
        "match_arcsec": args.match_arcsec,
        "dedup_arcsec": args.dedup_arcsec,
        "summary": {
            "tiles_total": len(tiles),
            "tiles_with_detections": sum(bool(t.get("found")) for t in tiles),
            "raw_detections": len(raw_dets),
            "deduplicated_leads": len(triaged),
            "tiers": tier_counts,
            "skybot_objects": len(known_objects),
        },
        "health": health,
        "archive": archive_summary,
        "leads": triaged,
    }
    (search_dir / "verify_report.json").write_text(json.dumps(report, indent=2) + "\n")
    md = format_markdown(report)
    (search_dir / "verify_report.md").write_text(md)
    print(md)


if __name__ == "__main__":
    main()
