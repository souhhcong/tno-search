"""Fetch the proposed Planet X2 fields from the NOIRLab archive into Google Drive with Google Colab, not via this Mac.

    .venv/bin/python -B scripts/planet_x2/colab_fetch.py plan                 # exposures per field, chunks, sizes
    .venv/bin/python -B scripts/planet_x2/colab_fetch.py plan --fields f222-01 --bands V --out plan_vr.json   # VR only
    .venv/bin/python -B scripts/planet_x2/colab_fetch.py notebook             # -> data/planet_x2/colab/fetch_fields.ipynb
    .venv/bin/python -B scripts/planet_x2/colab_fetch.py import [--dry-run]   # Colab manifests -> data/common/drive_manifest

plan: for each field of next_fields.csv, the public instcal exposures (grizY and VR, >= 30 s) whose centre lies within
KEEP_DEG + 1.1 deg, in seasons of >= 3 nights (gaps > 120 days split seasons), grouped into chunks of <= CHUNK_GB in order of
exposure time. KEEP_DEG is the field's 0.98 deg radius plus a 0.3 deg margin, half the width of the yearly parallax
loop of an object at 200 AU (Planet X2's closest), so its path stays on the stored images. A CCD is stored when its
centre is within KEEP_DEG + half a CCD diagonal. Sizes are estimates from disc overlaps.
notebook: the Colab notebook, with colab_worker.py, common/fits_stream.py and the plan inside it. Open it in Colab
while signed in to the Google account that holds tno-search (the 5 TB one). It only adds files to Drive.
import: reads Drive through the read-only rclone remote tnodrive_ro (Colab's files are invisible to tnodrive, whose
login only sees files rclone made) and writes a local manifest only when Drive reports the manifest's size and MD5.
It refuses to run until image_cache.py reads Drive through the same remote, so the cache can restore these bundles.
"""
import argparse
import base64
import gzip
import json
import re
import subprocess
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.spatial import cKDTree
sys.path.insert(0, str(next(p for p in Path(__file__).resolve().parents if p.name == "scripts")))
import codepaths  # noqa: E402

codepaths.add()
import band_map as B  # noqa: E402
import decam_stack_depth as DS  # noqa: E402
from colab_worker import CCD_HALF_DIAG, MANIFESTS, NAME, separation  # noqa: E402

OUT = B.ROOT / "data/planet_x2/colab"
KEEP_DEG = DS.RADIUS + 0.3
EXP_RADIUS = 1.1                  # deg, DECam's outer edge from its centre
MIN_EXPOSURE = 30                 # s
SEASON_GAP, MIN_SEASON_NIGHTS = 120, 3
CHUNK_GB = 20
CCD_BYTES = 5.5e6                 # img + dqm per CCD as stored (data/common/field_runs)
READ_REMOTE = "tnodrive_ro:tno-search"
NOTEBOOK_SOURCES = [B.ROOT / "scripts/common/fits_stream.py", B.ROOT / "scripts/planet_x2/colab_worker.py"]


def overlap(d, r, R):
    """Share of a disc of radius r inside a disc of radius R whose centre is d away (flat sky)."""
    d = np.asarray(d, float)
    out = np.where(d >= r + R, 0.0, np.where(d <= abs(R - r), min(1.0, (R / r) ** 2), 0.0))
    m = (d < r + R) & (d > abs(R - r))
    dm = d[m]
    a = (r ** 2 * np.arccos((dm ** 2 + r ** 2 - R ** 2) / (2 * dm * r)) + R ** 2 * np.arccos((dm ** 2 + R ** 2 - r ** 2) / (2 * dm * R))
         - 0.5 * np.sqrt((-dm + r + R) * (dm + r - R) * (dm - r + R) * (dm + r + R)))
    out[m] = a / (np.pi * r ** 2)
    return out


def seasons(days):
    """Season index of each (sorted) night: a new season starts after a gap of more than SEASON_GAP days."""
    return np.r_[0, np.cumsum(np.diff(days) > SEASON_GAP)]


def chunk_items(items, sizes, limit):
    """Split items (in order) into consecutive groups of total size <= limit (one item may exceed it alone)."""
    groups, cur, tot = [], [], 0.0
    for n, s in zip(items, sizes):
        if cur and tot + s > limit:
            groups.append(cur)
            cur, tot = [], 0.0
        cur.append(n)
        tot += s
    return groups + ([cur] if cur else [])


def number_chunks(chunks):
    """Name chunk folders <prefix>_<n>, counting in plan order per prefix (s2025_1, s2025_2, ...). Two seasons can
    start in the same calendar year (May and December 2025); they share the prefix and continue its count, so no two
    chunks of a field share a folder. A folder already numbered keeps its prefix and is renumbered the same way, so
    the first season of each year keeps the names it had."""
    count = {}
    for c in chunks:
        prefix = re.sub(r"_\d+$", "", c["folder"])
        count[prefix] = count.get(prefix, 0) + 1
        c["folder"] = f"{prefix}_{count[prefix]}"
    return chunks


def build_plan(names=None, bands="grizYV"):
    """bands other than grizYV name their chunk folders s<year><bands>_<n> (s2019V_1), so a later all-band fetch of the
    same season does not take a one-band folder's _done.json as its own."""
    fl = pd.read_csv(B.OUT / "next_fields.csv")
    if names:
        fl = fl[fl.name.isin(names)]
    ex, _ = DS.exposures(bands)
    ex = ex[ex.exposure >= MIN_EXPOSURE].reset_index(drop=True)
    ex["day"] = (pd.to_datetime(ex.night, errors="coerce") - pd.Timestamp("2012-01-01")).dt.days
    ex = ex[ex.day.notna()].reset_index(drop=True)
    tree = cKDTree(B.unit(ex.ra_center.values, ex.dec_center.values))
    chord = 2 * np.sin(np.radians(KEEP_DEG + EXP_RADIUS) / 2)
    per_exposure = 62 * CCD_BYTES / 1e9
    fields = []
    for r in fl.itertuples():
        s = ex.iloc[tree.query_ball_point(B.unit([r.ra], [r.dec])[0], chord)].copy()
        s["sep"] = [separation(r.ra, r.dec, a, d) for a, d in zip(s.ra_center, s.dec_center)]
        s["gb"] = overlap(s.sep.values, DS.RADIUS, KEEP_DEG + CCD_HALF_DIAG) * per_exposure
        s = s[s.gb > 0]
        nights = np.sort(s.day.unique().astype(int))
        sid = seasons(nights)
        size = np.bincount(sid)
        chunks = []
        for k in np.flatnonzero(size >= MIN_SEASON_NIGHTS):
            ns = nights[sid == k]
            e = s[s.day.isin(ns)].sort_values(["day", "key"])
            year = pd.Timestamp("2012-01-01") + pd.Timedelta(days=int(ns[0]))
            for grp in chunk_items(list(e.key), e.gb.values, CHUNK_GB):
                c = e[e.key.isin(grp)]
                tag = "" if bands == "grizYV" else bands
                chunks.append(dict(folder=f"s{year.year}{tag}", keys=sorted(c.key), nights=int(c.day.nunique()),
                                   est_gb=round(float(c.gb.sum()), 2)))
        number_chunks(chunks)
        fields.append(dict(name=r.name, rank=int(r.rank), ra=float(r.ra), dec=float(r.dec), keep_deg=KEEP_DEG,
                           est_gb=round(sum(c["est_gb"] for c in chunks), 1), chunks=chunks))
    return dict(made=pd.Timestamp.now().isoformat(timespec="seconds"), keep_deg=KEEP_DEG, chunk_gb=CHUNK_GB,
                min_exposure_s=MIN_EXPOSURE, bands=bands, fields=fields)


def cell(kind, src):
    return dict(cell_type=kind, metadata={}, source=src.splitlines(keepends=True),
                **(dict(outputs=[], execution_count=None) if kind == "code" else {}))


def notebook(plan, first="f217-01"):
    packed = base64.b64encode(gzip.compress(json.dumps(plan).encode(), 9)).decode()
    if first not in {f["name"] for f in plan["fields"]}:
        first = plan["fields"][0]["name"]
    cells = [cell("markdown", f"""# Fetch DECam fields for the Planet X2 search into Google Drive

Made by `scripts/planet_x2/colab_fetch.py notebook` on {plan['made']}. It downloads public NOIRLab DECam images for the
fields in `docs/hsc-deep-plan.md` and stores them in Drive folder **tno-search**, in the bundle format the Mac's image
cache uses. It never deletes anything on Drive.

1. Open this in Colab while signed in to the Google account that holds **tno-search** (the 5 TB one).
2. Set the fields and limits below. Run all cells. The first run asks you to allow access to Google Drive.
3. With `DRY_RUN` on, it only lists what it would fetch. Turn it off to fetch.
4. If Colab stops, run all cells again: finished chunks are skipped, a cut-off chunk is redone.

Google allows about 750 GB of uploads a day per account; `MAX_GB` is the limit for one run.
"""),
             cell("code", f"""FIELDS = "{first}"  # @param {{type:"string"}}
MAX_GB = 100  # @param {{type:"number"}}
WORKERS = 12  # @param {{type:"integer"}}
SEASONS = ""  # @param {{type:"string"}}
DRY_RUN = True  # @param {{type:"boolean"}}
# SEASONS: empty for every season, or e.g. "f217-01:s2014_1" to fetch only the season holding a search window.
"""),
             *[cell("code", f"%%writefile /content/tno_fetch/{p.name}\n" + p.read_text()) for p in NOTEBOOK_SOURCES]]
    cells.insert(2, cell("code", "!mkdir -p /content/tno_fetch /content/work\n"))
    cells.append(cell("code", f"""import base64, gzip, json, sys
sys.path.insert(0, "/content/tno_fetch")
PLAN = json.loads(gzip.decompress(base64.b64decode("{packed}")))
import colab_worker as W
names = [n.strip() for n in FIELDS.split(",") if n.strip()]
folders = None
if SEASONS.strip():
    folders = {{}}
    for item in SEASONS.split(","):
        fld, _, folder = item.strip().partition(":")
        folders.setdefault(fld, []).append(folder)
known = {{f["name"] for f in PLAN["fields"]}}
assert set(names) <= known, f"unknown fields: {{set(names) - known}}"
W.summary(PLAN, names)
print("seasons:", folders or "all")
"""))
    cells.append(cell("code", """from google.colab import auth
from googleapiclient.discovery import build
import requests
auth.authenticate_user()
service = build("drive", "v3")
about = service.about().get(fields="user(emailAddress),storageQuota").execute()
quota = about["storageQuota"]
print("Drive account:", about["user"]["emailAddress"])
print("free: %.2f TB" % ((int(quota.get("limit", 0)) - int(quota["usage"])) / 1e12))
assert int(quota.get("limit", 0)) > 1e12, "this account has under 1 TB of Drive: sign in to the 5 TB account"
drive = W.Drive(service)
"""))
    cells.append(cell("code", """if DRY_RUN:
    print("DRY_RUN is on: nothing fetched. Turn it off above and run this cell again.")
else:
    session = requests.Session()
    W.run(PLAN, names, drive, session, max_gb=MAX_GB, workers=WORKERS, folders=folders)
"""))
    return dict(nbformat=4, nbformat_minor=5, cells=cells,
                metadata=dict(colab=dict(provenance=[]), kernelspec=dict(name="python3", display_name="Python 3"),
                              language_info=dict(name="python")))


# import ------------------------------------------------------------------------------------------------------

def accept(bundle, manifest, on_drive):
    """True when a Colab manifest describes this bundle and Drive reports the same size and MD5."""
    folder, _, tar = bundle.rpartition("/")
    if not (bundle.startswith("planet_x2/fields/") and tar.endswith(".tar")) or on_drive is None:
        return False
    if set(manifest) != {"bytes", "md5", "files"} or on_drive != (manifest["bytes"], manifest["md5"]):
        return False
    ccd = tar[:-4]
    for rel in manifest["files"]:
        d, _, name = rel.rpartition("/")
        m = NAME.match(name)
        if d != f"data/{folder}" or not m or (m.group(1) or "all") != ccd:
            return False
    return bool(manifest["files"])


# Many tiny files: 371 manifests took 62 s with rclone's defaults, 30 s with 16-64 transfers (its Drive pacer
# caps about 10 requests a second) and 8.8 s with 32 transfers and a 10 ms pacer, with no rate-limit errors
# (16 December 2026).
FAST_COPY = ("--transfers", "32", "--drive-pacer-min-sleep", "10ms", "--drive-pacer-burst", "200")


def rclone(*args):
    """Read-only: lsjson of Drive, or copy from Drive into a local folder."""
    remote = READ_REMOTE.split(":")[0] + ":"
    ok = (args[0] == "lsjson" and args[1].startswith(remote)) or \
         (args[0] == "copy" and args[1].startswith(remote) and not args[2].startswith(remote))
    if not ok:
        raise SystemExit("refused: import only reads Drive")
    out = subprocess.run(["rclone", *args], capture_output=True, text=True)
    if out.returncode:
        raise SystemExit(f"rclone {args[0]} failed: {out.stderr.strip()[-300:]}")
    return out.stdout


def to_fetch(manifests, listing, local):
    """The Drive manifests (paths below the fields' manifest folder) that this Mac lacks, or whose local copy records a
    size or MD5 that its bundle on Drive no longer has. A chunk cut off with its Colab machine is fetched again into
    the same folder, and its new bundles carry other MD5s: on 17 December an import mid-run had taken 54 manifests of
    f217-01 s2024_1 from the cut-off run. listing maps each bundle on Drive to (size, MD5)."""
    wanted = []
    for rel in manifests:
        if not rel.endswith(".tar.json"):
            continue
        path = local / "planet_x2/fields" / rel
        if path.is_file():
            man = json.loads(path.read_text())
            if (man.get("bytes"), man.get("md5")) == listing.get(f"planet_x2/fields/{rel[:-5]}"):
                continue
        wanted.append(rel)
    return sorted(wanted)


def import_manifests(dry_run=False):
    """Lists only the Planet X2 folders and fetches every new or changed manifest (to_fetch) in one rclone copy
    (one rclone call per manifest took over 14 minutes for about 130 on 16 December)."""
    import tempfile
    import image_cache
    if getattr(image_cache, "READ_REMOTE", None) != READ_REMOTE:
        raise SystemExit(f"image_cache.py does not read Drive through {READ_REMOTE} yet, so it could not restore "
                         "these bundles. Make that change first (docs/data.md).")
    local = B.ROOT / "data/common/drive_manifest"
    fields, mans = "planet_x2/fields", f"{MANIFESTS}/planet_x2/fields"
    listing = {f"{fields}/{x['Path']}": (x["Size"], x.get("Hashes", {}).get("md5", ""))
               for x in json.loads(rclone("lsjson", f"{READ_REMOTE}/{fields}", "-R", "--files-only", "--hash",
                                          "--fast-list"))}
    wanted = to_fetch((x["Path"] for x in json.loads(rclone("lsjson", f"{READ_REMOTE}/{mans}", "-R", "--files-only",
                                                             "--fast-list"))), listing, local)
    new = replaced = bad = 0
    with tempfile.TemporaryDirectory() as tmp:
        if wanted:
            (Path(tmp) / "list.txt").write_text("\n".join(wanted) + "\n")
            rclone("copy", f"{READ_REMOTE}/{mans}", f"{tmp}/m", "--files-from", f"{tmp}/list.txt", "--fast-list",
                   *FAST_COPY)
        for rel in wanted:
            bundle = f"{fields}/{rel[:-5]}"
            man = json.loads((Path(tmp) / "m" / rel).read_text())
            if not accept(bundle, man, listing.get(bundle)):
                bad += 1
                print("  rejected:", bundle)
                continue
            out = local / f"{bundle}.json"
            if out.is_file():
                replaced += 1
            else:
                new += 1
            if not dry_run:
                out.parent.mkdir(parents=True, exist_ok=True)
                out.write_text(json.dumps(man, indent=1))
    print(f"{new} new and {replaced} replaced manifests{' (dry run)' if dry_run else ''}, {bad} rejected")


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("action", choices=("plan", "notebook", "import"))
    ap.add_argument("--fields", help="comma-separated field names (default: all of next_fields.csv)")
    ap.add_argument("--bands", default="grizYV", help="bands to fetch, e.g. V for VR only (default grizYV)")
    ap.add_argument("--out", default="plan.json", help="plan file name in data/planet_x2/colab (default plan.json)")
    ap.add_argument("--dry-run", action="store_true")
    a = ap.parse_args()
    if a.action == "import":
        return import_manifests(a.dry_run)
    plan = build_plan(a.fields.split(",") if a.fields else None, a.bands)
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / a.out).write_text(json.dumps(plan, indent=1))
    tot = sum(f["est_gb"] for f in plan["fields"])
    print(f"{len(plan['fields'])} fields, {sum(len(f['chunks']) for f in plan['fields'])} chunks, "
          f"{sum(len(c['keys']) for f in plan['fields'] for c in f['chunks'])} exposures, ~{tot / 1e3:.2f} TB")
    for f in plan["fields"][:10]:
        print(f"  {f['rank']:3d} {f['name']}: {len(f['chunks'])} chunks, "
              f"{sum(len(c['keys']) for c in f['chunks'])} exposures, ~{f['est_gb']:.0f} GB")
    if a.action == "notebook":
        nb = OUT / "fetch_fields.ipynb"
        nb.write_text(json.dumps(notebook(plan), indent=1))
        print("wrote", nb.relative_to(B.ROOT), f"({nb.stat().st_size / 1e6:.1f} MB)")


if __name__ == "__main__":
    main()
