"""Download HSC-SSP PDR3 CORR (calibrated single-CCD) files listed in a frames CSV.

    python3 -I scripts/planet_x2/ssp_fetch.py FRAMES.csv PATHS.csv OUTDIR

FRAMES.csv needs visit and ccd columns; PATHS.csv is the answer to a query giving rerun, visit, ccd, pointing
and band (see data/planet_x2/hsc/ssp/test_files.sql). Signs in with the macOS Keychain item "hsc-ssp", like ssp_query.py.
Skips files already present, writes sha256 sums to OUTDIR/sha256.json, and stops before the disk falls under
the project's 20 GB reserve. Standard library only.
"""
import base64
import csv
import hashlib
import json
import shutil
import sys
import urllib.error
import urllib.request
from pathlib import Path
sys.path.insert(0, str(next(p for p in Path(__file__).resolve().parents if p.name == "scripts")))
import codepaths  # noqa: E402

codepaths.add()
from ssp_query import credential  # noqa: E402

ROOT = "https://hsc-release.mtk.nao.ac.jp/archive/filetree"
RESERVE = 20e9
PREFER = ("pdr3_dud", "pdr3_wide")


def rows(path):
    with open(path) as f:
        lines = [ln[2:] if ln.startswith("# ") else ln for ln in f]
    return list(csv.DictReader(lines))


def main():
    frames, paths, out = sys.argv[1], sys.argv[2], Path(sys.argv[3])
    out.mkdir(parents=True, exist_ok=True)
    want = sorted({(int(r["visit"]), int(r["ccd"])) for r in rows(frames)})
    where = {}
    for r in rows(paths):
        key = (int(r["visit"]), int(r["ccd"]))
        old = where.get(key)
        if old is None or PREFER.index(r["rerun"]) < PREFER.index(old["rerun"]):
            where[key] = r
    missing = [k for k in want if k not in where]
    if missing:
        raise SystemExit(f"no archive path for {missing}")
    cred = credential("hsc-ssp")
    auth = "Basic " + base64.b64encode(f"{cred['account_name']}:{cred['password']}".encode()).decode()
    sums_path = out / "sha256.json"
    sums = json.loads(sums_path.read_text()) if sums_path.exists() else {}
    for i, (visit, ccd) in enumerate(want, 1):
        r = where[(visit, ccd)]
        name = f"CORR-{visit:07d}-{ccd:03d}.fits"
        dest = out / name
        if dest.exists() and name in sums:
            print(f"[{i}/{len(want)}] {name} already here")
            continue
        free = shutil.disk_usage(out).free
        if free < RESERVE + 70e6:
            raise SystemExit(f"stopping: {free / 1e9:.1f} GB free, reserve is {RESERVE / 1e9:.0f} GB")
        # from 2016 the r and i filters were replaced; their files sit under HSC-R2 / HSC-I2 although the frame table says HSC-R / HSC-I
        for band in (r["band"], r["band"] + "2"):
            url = f"{ROOT}/{r['rerun']}/{int(r['pointing']):05d}/{band}/corr/{name}"
            try:
                resp = urllib.request.urlopen(urllib.request.Request(url, headers={"Authorization": auth}), timeout=600)
                break
            except urllib.error.HTTPError as e:
                if e.code != 404 or band.endswith("2"):
                    raise SystemExit(f"{name}: HTTP {e.code} at {url}")
        tmp = dest.with_suffix(".part")
        h = hashlib.sha256()
        with resp, open(tmp, "wb") as f:
            while chunk := resp.read(1 << 20):
                f.write(chunk)
                h.update(chunk)
        with open(tmp, "rb") as f:
            if not f.read(6) == b"SIMPLE":
                tmp.unlink()
                raise SystemExit(f"{name}: not a FITS file ({url})")
        tmp.rename(dest)
        sums[name] = h.hexdigest()
        sums_path.write_text(json.dumps(sums, indent=1, sort_keys=True))
        print(f"[{i}/{len(want)}] {name} {dest.stat().st_size / 1e6:.0f} MB from {r['rerun']}", flush=True)
    print(f"done: {len(want)} files in {out}")


if __name__ == "__main__":
    main()
