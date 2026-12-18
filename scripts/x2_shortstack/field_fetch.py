"""Fetch one search window of a Planet X2 field straight from the NOIRLab archive to this Mac, kept CCDs only.

    .venv/bin/python -B scripts/x2_shortstack/field_fetch.py f199-02 2015-04-17 2015-04-21 [--workers 12]

Takes the field's exposures (bands r, i, z, VR) whose local night lies in [first, last] from the fetch plan and
the public inventory, then for each exposure reads every CCD header from the archive's header service, keeps the
CCDs near the field (colab_worker.near, as the Colab fetch does), and fetches only those with ?hdus=, image and
mask, each checked against its DATASUM (colab_worker.retrieve_ccds). Files go to
data/planet_x2/fields/FIELD/raw/x2w_FIRST/ in the stored format, with _done.json listing what was kept, dropped
and unreachable. Resumable: an exposure listed in _progress.jsonl is skipped. Needs a download approval.
"""
import argparse
import concurrent.futures as cf
import json
import sys
import threading
import time
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(1, str(HERE.parent))
import codepaths; codepaths.add(len(sys.path))  # noqa: E401,E402
import requests  # noqa: E402
import colab_worker as W  # noqa: E402
import next_fields as nf  # noqa: E402

ROOT = HERE.parents[1]
BANDS = ("r", "i", "z", "V")


def window_keys(field, first, last):
    ex = nf.load("grizYV").set_index("key")
    keys = [k for c in field["chunks"] for k in c["keys"] if k in ex.index]
    e = ex.loc[keys]
    e = e[(e.night >= first) & (e.night <= last) & e.band.isin(BANDS)]
    return sorted(e.index)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("field")
    ap.add_argument("first")
    ap.add_argument("last")
    ap.add_argument("--workers", type=int, default=12)
    a = ap.parse_args()
    plan = json.loads((ROOT/"data/planet_x2/colab/plan.json").read_text())
    f = next(x for x in plan["fields"] if x["name"] == a.field)
    keys = window_keys(f, a.first, a.last)
    out = ROOT/f"data/planet_x2/fields/{a.field}/raw/x2w_{a.first.replace('-', '')}"
    out.mkdir(parents=True, exist_ok=True)
    prog = out/"_progress.jsonl"
    done = {json.loads(line)["key"] for line in prog.read_text().splitlines()} if prog.exists() else set()
    s = requests.Session()
    found = [W.find(s, p, f["ra"], f["dec"], f["keep_deg"] + 1.2) for p in ("image", "dqmask")]
    pairs, gone, nomask = W.choose(*found, keys)
    todo = sorted((k, v) for k, v in pairs.items() if k not in done)
    print(f"{a.field} {a.first}..{a.last}: {len(keys)} exposures, {len(done)} already here, {len(todo)} to fetch, "
          f"{len(gone)} gone, {len(nomask)} without mask", flush=True)
    keep = W.near(f["ra"], f["dec"], f["keep_deg"])
    local, lock = threading.local(), threading.Lock()

    def sess():
        if not hasattr(local, "s"):
            local.s = requests.Session()
        return local.s

    def one(item):
        key, (img, dqm) = item
        try:
            names, rep_i = W.retrieve_ccds(sess(), img["md5sum"], keep, lambda e: out/f"{key}_{e}_img.fits")
            rep_m = None
            if names:
                masked, rep_m = W.retrieve_ccds(sess(), dqm["md5sum"], lambda e, h, s=set(names): e in s,
                                                lambda e: out/f"{key}_{e}_dqm.fits")
                for e in set(names) - set(masked):
                    (out/f"{key}_{e}_img.fits").unlink()
                names = [e for e in names if e in set(masked)]
            return dict(key=key, ccds=names, drops={k: v for k, v in (("img", rep_i), ("dqm", rep_m)) if v} or None)
        except W.Unreachable as bad:
            for p in out.glob(f"{key}_*"):
                p.unlink()
            return dict(key=key, ccds=[], unreachable=str(bad))

    t0 = time.time()
    with cf.ThreadPoolExecutor(a.workers) as ex:
        for n, r in enumerate(ex.map(one, todo), 1):
            with lock, prog.open("a") as fh:
                fh.write(json.dumps(r) + "\n")
            if n % 10 == 0 or n == len(todo):
                gb = sum(p.stat().st_size for p in out.glob("c4d_*.fits"))/1e9
                print(f"  {n}/{len(todo)} exposures, {gb:.2f} GB, {(time.time()-t0)/60:.1f} min", flush=True)
    rows = [json.loads(line) for line in prog.read_text().splitlines()]
    summary = dict(field=a.field, first=a.first, last=a.last, bands=BANDS, keys=keys, gone=gone, no_mask=nomask,
                   exposures=sorted(r["key"] for r in rows if r["ccds"]),
                   no_ccd_in_field=sorted(r["key"] for r in rows if not r["ccds"] and "unreachable" not in r),
                   unreachable=sorted(r["key"] for r in rows if "unreachable" in r),
                   checksum_drops={r["key"]: r["drops"] for r in rows if r.get("drops")},
                   ccds=sum(len(r["ccds"]) for r in rows), retries=len(W.RETRIES),
                   bytes=sum(p.stat().st_size for p in out.glob("c4d_*.fits")),
                   finished=time.strftime("%Y-%m-%d %H:%M:%S"))
    (out/"_done.json").write_text(json.dumps(summary, indent=1))
    print(f"done: {len(summary['exposures'])} exposures, {summary['ccds']} CCDs, {summary['bytes']/1e9:.2f} GB, "
          f"{len(summary['unreachable'])} unreachable, {len(summary['checksum_drops'])} with CCDs dropped, "
          f"{summary['retries']} retries, {(time.time()-t0)/60:.1f} min", flush=True)


if __name__ == "__main__":
    main()
