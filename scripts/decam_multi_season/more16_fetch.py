"""Fetch unused 2016-window exposures of the tuning tile (E1 t-04+02) and write a 2016 layer with them added.

    more16_fetch.py fetch    download CCDs S14, S15, S8 and S9 (image and mask) of the 14 exposures below
    more16_fetch.py layer    write data/decam_multi_season/bench/more16/raw: links to the 30 searched exposures plus the 14 new ones, and plan.json

Only exposures with a mask in the archive list are used. Images go to data/decam_multi_season/bench/more16/raw.
"""
import json, sys, time
from pathlib import Path
sys.path.insert(0, str(next(p for p in Path(__file__).resolve().parents if p.name == "scripts")))
import codepaths  # noqa: E402

ROOT = Path(__file__).resolve().parents[2]
codepaths.add()
codepaths.add()
import unused_images as u  # noqa: E402

HOME = ROOT / "data" / "decam_multi_season" / "bench" / "more16"
RAW = HOME / "raw"
OLD = ROOT / "data" / "common" / "field_runs" / "e1" / "tiles" / "t-04+02" / "raw"
KEYS = ["c4d_161019_001053", "c4d_161019_001441", "c4d_161019_001830", "c4d_161019_002219", "c4d_161020_000843", "c4d_161020_001229",
        "c4d_161020_001617", "c4d_161020_002004", "c4d_161025_001644", "c4d_161122_010921", "c4d_161126_004730", "c4d_161126_005115",
        "c4d_161126_005505", "c4d_161126_005855"]
WANT = [[12, "S14"], [13, "S15"], [18, "S8"], [19, "S9"]]  # same HDU order as the 30 searched exposures and the saved headers


def plan():
    tab = {r["key"]: r for r in u.table("e1")}
    masks = {u.key(m["archive_filename"]): m for m in json.loads((ROOT / "data/decam_multi_season/multiseason/archive/e1_masks_2016.json").read_text())}
    out = []
    for k in KEYS:
        r = tab[k]
        im = {kk: r[kk] for kk in ("md5sum", "archive_filename", "ifilter", "exposure", "dateobs_center", "ra_center", "dec_center", "filesize")}
        im["mjd_obs"], im["seeing"] = r["mjd"], None
        out.append([k, im, masks[k], WANT])
    return out


def fetch():
    import cross_archive as ca

    RAW.mkdir(parents=True, exist_ok=True)
    ca.RAW, ca.ROOT, ca.WORKERS, ca.PER_HOST = RAW, HOME, 8, 3
    p = plan()
    for attempt in range(6):
        try:
            ca.fetch(p)
            break
        except Exception as ex:
            print("attempt", attempt + 1, repr(ex)[:150], flush=True)
            time.sleep(30)
    want = [RAW / f"{k}_{w[1]}_{s}.fits" for k, *_ in p for w in WANT for s in ("img", "dqm")]
    have = [f for f in want if f.exists()]
    print(f"{len(have)} of {len(want)} files, {sum(f.stat().st_size for f in have) / 1e9:.2f} GB", flush=True)


def layer():
    old = json.loads((OLD / "plan.json").read_text())
    for key, _, _, want in old:
        for _, ext in want:
            for s in ("img", "dqm"):
                link = RAW / f"{key}_{ext}_{s}.fits"
                if not link.exists():
                    link.symlink_to((OLD / link.name).resolve())
    new = [r for r in plan() if all((RAW / f"{r[0]}_{w[1]}_{s}.fits").exists() for w in WANT for s in ("img", "dqm"))]
    (RAW / "plan.json").write_text(json.dumps(sorted(old + new, key=lambda r: r[0])))
    nights = {int(r[1]["mjd_obs"] - .625) for r in old + new}
    print(f"{len(old)} searched + {len(new)} new exposures on {len(nights)} nights")


if __name__ == "__main__":
    globals()[sys.argv[1]]()
