"""Fetch the 2015/2017 CCDs a fresh overnight field needs for a v17 night search. Resumes.

    python -B scripts/decam_multi_season/fresh_field.py plan FIELD     the CCD list and its size, no download
    python -B scripts/decam_multi_season/fresh_field.py fetch FIELD    download what is missing, then check every file

Uses the exposures already chosen for the field (seasons/FIELD/chosen.json: the seven sharpest r/i/z nights of
2015 and 2017, picked on seeing alone before any search). A CCD is kept when its centre reaches the 15_17 map of
some tile of the field, with the same rule tile5.raw_dir applies when it links CCDs into a tile's map.
"""

from __future__ import annotations

import json
import os
import sys
import time
from pathlib import Path

import numpy as np

sys.path.insert(0, str(next(p for p in Path(__file__).resolve().parents if p.name == "scripts")))
import codepaths  # noqa: E402

os.environ.setdefault("ARCHIVE_WORKERS", "12")  # gentle on the archive, as wide_batch.py
codepaths.add()

import cross_archive as ca  # noqa: E402
from decam_multi_season import tile5 as t5  # noqa: E402

SEASONS = Path("data/decam_single_season/overnight/seasons")
EXT = t5.layer_extent("15_17", 180.0)
HALF_CCD = (537, 269)  # arcsec, as in tile5.raw_dir


def tiles(field: str) -> list[tuple[float, float]]:
    out = []
    for code in sorted(Path(f"data/decam_single_season/overnight/{field}/field/tiles").glob("*/code/fields.py")):
        ns: dict = {}
        exec(code.read_text(), ns)
        out.append((ns["RA"], ns["DEC"]))
    return out


def plan(field: str) -> Path:
    if field == "e2":
        raise SystemExit("field E2 is sealed")
    raw = SEASONS / field / "raw"
    centres = np.array(tiles(field))
    rows, size = [], 0
    for key, im, mk, _ in json.loads((SEASONS / field / "chosen.json").read_text()):
        want = []
        for i, h in enumerate(json.loads((raw / f"{key}_hdr.json").read_text())[1:], 1):
            if "CENRA1" not in h:
                continue
            e = (h["CENRA1"] - centres[:, 0]) * np.cos(np.radians(centres[:, 1])) * 3600
            n = (h["CENDEC1"] - centres[:, 1]) * 3600
            if ((abs(e) <= EXT[0] + HALF_CCD[0]) & (abs(n) <= EXT[1] + HALF_CCD[1])).any():
                want.append([i, h["EXTNAME"]])
        if want:
            rows.append([key, im, mk, want])
            size += im["filesize"] * len(want) / 60
    out = SEASONS / f"wide_{field}_field" / "adjacent.json"
    out.parent.mkdir(parents=True, exist_ok=True)
    ca.save(out, dict(origin=[0, 0], extent=list(EXT), plan=rows))
    n = sum(len(r[3]) for r in rows)
    print(f"{field}: {len(centres)} tiles, {len(rows)} exposures, {n} CCDs, about {size / 1e9:.1f} GB of images plus masks")
    return out


def fetch(field: str) -> None:
    from astropy.io import fits

    path = plan(field)
    rows = ca.read(path)["plan"]
    ca.RAW, ca.ROOT = SEASONS / field / "raw", path.parent
    t0 = time.time()
    for k in range(3):
        try:
            ca.fetch(rows)
            break
        except Exception as ex:  # noqa: BLE001
            print(field, "download attempt", k + 1, repr(ex)[:160], flush=True)
            time.sleep(30)
    files = [ca.RAW / f"{key}_{w[1]}_{s}.fits" for key, _, _, want in rows for w in want for s in ("img", "dqm")]
    missing = [p for p in files if not p.exists()]
    gb = sum(p.stat().st_size for p in files if p.exists()) / 1e9
    print(f"{len(files) - len(missing)} of {len(files)} files, {gb:.1f} GB in {(time.time() - t0) / 60:.1f} min", flush=True)
    bad = []
    for p in files:
        if p.exists():
            try:
                with fits.open(p) as h:
                    h[-1].data.sum()
            except Exception as ex:  # noqa: BLE001
                bad.append((p.name, repr(ex)[:80]))
    if bad:
        print(len(bad), "unreadable:", bad[:5], flush=True)
    if missing or bad:
        lost = {(p.name.split("_")[1] + "_" + p.name.split("_")[2], p.name.split("_")[3]) for p in missing}
        lost |= {("_".join(b[0].split("_")[1:3]), b[0].split("_")[3]) for b in bad}
        for p in [ca.RAW / f"c4d_{k}_{e}_{s}.fits" for k, e in lost for s in ("img", "dqm")]:
            p.unlink(missing_ok=True)  # a CCD is used only with both its image and its mask
        print(f"left out {len(lost)} CCDs: {sorted(lost)[:10]}", flush=True)
    print("ready", flush=True)


if __name__ == "__main__":
    step, field = sys.argv[1], sys.argv[2]
    dict(plan=plan, fetch=fetch)[step](field)
