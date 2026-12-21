"""C3 and X3 are deep fields with ~20 exposures a night. Keep the tested nightly mix of one r, one i
and two z, choosing the sharpest, so size, memory and map statistics resemble the other fields."""
import json, sys
from pathlib import Path
import numpy as np
for n in sys.argv[1:]:
    d = Path("data/decam_single_season/overnight")/n/"plan"
    full = d/"plan_full.json"
    if not full.exists():
        (d/"plan.json").rename(full)
    groups = {}
    for e in json.loads(full.read_text()):
        h = json.loads((d/f"{e[0]}_hdr.json").read_text())
        fwhm = float(np.median([x["FWHM"] for x in h[1:] if x.get("FWHM")]))*.263
        groups.setdefault((int(e[1]["mjd_obs"]-.625), e[1]["ifilter"][0]), []).append((fwhm, e[0], e))
    keep = [r[2] for (_, b), v in groups.items() for r in sorted(v, key=lambda r: r[:2])[:2 if b == "z" else 1]]
    keep.sort(key=lambda e: e[0])
    (d/"plan.json").write_text(json.dumps(keep, indent=1))
    print(n, "kept", len(keep), "of", sum(map(len, groups.values())), "nights", len({k[0] for k in groups}), "GB %.1f" % (sum(e[1]["filesize"] for e in keep)/1e9))
