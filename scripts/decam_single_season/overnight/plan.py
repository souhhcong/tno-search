"""Exposure lists and headers for the overnight fields. Same selection as scripts/decam_single_season/v2/acquire.py."""
import concurrent.futures as cf, json, sys, time
from pathlib import Path
import numpy as np
from astropy.time import Time
sys.path.insert(0, str(next(p for p in Path(__file__).resolve().parents if p.name == "scripts")))
import codepaths  # noqa: E402
codepaths.add()
import validation_data as vd

LO = 57680.0
HIGH = dict(s1=57732.0)  # as in scripts/decam_single_season/v2/fields.py, 57724 elsewhere
OLD = [Path(d) for d in ("data/decam_single_season/validation_s1/raw", "data/common/s2_raw", "data/decam_single_season/v2/x1/raw", "data/decam_single_season/v2/x2/raw", "data/decam_single_season/v3/c1/raw", "data/decam_single_season/v4/c2/long/raw")]
# Official DES supernova field centres. E2 is reserved and deliberately absent.
CENTRES = dict(s1=(42.82, 0.0), s2=(41.1944, -0.9884), x1=(34.4757, -4.9295), x2=(35.6645, -6.4121),
               c1=(54.2743, -27.1116), c2=(54.2743, -29.0884), c3=(52.6484, -28.1), x3=(36.45, -4.6))

def rows(name):
    HI = HIGH.get(name, 57724.0)
    raw = Path("data/decam_single_season/overnight")/name/"plan"; raw.mkdir(parents=True, exist_ok=True)
    vd.RAW = raw; vd.RA, vd.DEC = CENTRES[name]
    for k in range(6):
        try:
            images, masks = vd.query("image"), vd.query("dqmask"); break
        except Exception as e:
            print(name, repr(e)[:150], flush=True); time.sleep(20)
    masks = {Path(m["archive_filename"]).name.replace("_ood_", "_ooi_"): m for m in masks}
    out = {}
    for im in sorted(images, key=lambda i: i["archive_filename"]):
        n = Path(im["archive_filename"]).name
        if im["ifilter"][0] in "riz" and n in masks and LO <= Time(im["dateobs_center"].rstrip("Z")).mjd <= HI:
            out[n.split("_ooi_")[0]] = (n.split("_ooi_")[0], im, masks[n])
    return raw, list(out.values())

if __name__ == "__main__":
    for name in sys.argv[1:] or CENTRES:
        raw, todo = rows(name)
        HI = HIGH.get(name, 57724.0)
        for e in todo:
            for d in OLD:
                h = d/f"{e[0]}_hdr.json"
                if h.exists() and not (raw/h.name).exists():
                    (raw/h.name).write_bytes(h.read_bytes())

        def header(e):
            for k in range(8):
                try:
                    return vd.header(e)
                except Exception:
                    time.sleep(10*(k+1))
            raise RuntimeError(e[0])

        with cf.ThreadPoolExecutor(5) as pool:
            good = [e for e in pool.map(header, todo) if e]
        good = [e for e in good if LO <= e[1]["mjd_obs"] <= HI]
        (raw/"plan.json").write_text(json.dumps(good, indent=1))
        m = np.array([e[1]["mjd_obs"] for e in good])
        nights = {}
        for e in good: nights.setdefault(int(e[1]["mjd_obs"]-.625), []).append(e[1]["ifilter"][0])
        print(name, "paired riz", len(todo), "good seeing", len(good), "nights", len(nights), "GB %.1f" % (sum(e[1]["filesize"]+e[2]["filesize"] for e in good)/1e9), "exptime", sorted({round(e[1]["exposure"]) for e in good}), {k: "".join(sorted(v)) for k, v in nights.items()}, flush=True)
