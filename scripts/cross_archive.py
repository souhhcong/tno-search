"""Cache the E1 public exposure inventory, headers, and selected HDUs locally."""

import concurrent.futures as cf
import json
from pathlib import Path

import numpy as np
import validation_data as vd
from field_search import Field

ROOT = Path("data/cross_season")
RAW = ROOT / "raw"
CACHE = Path("data/candidate_a")
# The archive refuses more than 8 connections per server. It has 3 servers, but
# all requests can land on one of them, so 22 in total led to failed downloads.
WORKERS = 8
CHUNK = 3


def read(path):
    return json.loads(path.read_text())


def save(path, obj):
    part = path.with_suffix(".part")
    part.write_text(json.dumps(obj, indent=1, allow_nan=False))
    part.replace(path)


def inventory():
    RAW.mkdir(exist_ok=True, parents=True)
    vd.RAW = RAW
    rows = []
    for folder in ["seasons", "august"]:
        for row in read(CACHE / folder / "plan.json"):
            key = row[0]
            for src in (CACHE / folder).glob(key + "_*"):
                dst = RAW / src.name
                if not dst.exists() and src.suffix in (".fits", ".json"):
                    dst.symlink_to(src.resolve())
            rows.append(row)
    masks = {
        Path(r["archive_filename"]).name.replace("_ood_", "_ooi_"): r
        for r in read(CACHE / "dqmask.json")
    }
    extra = {}
    for im in sorted(read(CACHE / "image.json"), key=lambda i: i["archive_filename"]):
        name = Path(im["archive_filename"]).name
        day = name[4:10]
        if name not in masks or im["ifilter"][0] not in "riz":
            continue
        if day not in [
            "141004",
            "141013",
            "141019",
            "141027",
            "141112",
            "141119",
            "141201",
            "141211",
            "180911",
            "181010",
            "181109",
            "181128",
        ]:
            continue
        key = name.split("_ooi_")[0]
        extra[key] = (key, im, masks[name])
    with cf.ThreadPoolExecutor(6) as pool:
        for r in pool.map(vd.header, extra.values()):
            if r:
                rows.append(r)
    assert len(set(r[0] for r in rows)) == len(rows)
    good = []
    for key, im, mk, _ in rows:
        hdr = read(RAW / f"{key}_hdr.json")
        if np.median([h["FWHM"] for h in hdr[1:] if h.get("FWHM")]) * 0.263 <= 1.6:
            good.append([key, im, mk, []])
    save(ROOT / "inventory.json", sorted(good))
    print(len(good), "exposures", flush=True)


def fetch(plan):
    field = Field.__new__(Field)
    field.root, field.raw = ROOT, RAW
    jobs = []
    for key, im, mk, want in plan:
        for kind, meta in [("img", im), ("dqm", mk)]:
            need = [w for w in want if not field.path(key, w[1], kind).exists()]
            size = CHUNK if kind == "img" else len(want)
            for i in range(0, len(need), size):
                jobs.append((key, kind, meta["md5sum"], need[i : i + size]))
    print(len(jobs), "archive requests", flush=True)
    with cf.ThreadPoolExecutor(WORKERS) as pool:
        for i, _ in enumerate(pool.map(lambda j: field.retrieve(*j), jobs), 1):
            if i % 8 == 0:
                print(i, "complete", flush=True)


if __name__ == "__main__":
    inventory()
