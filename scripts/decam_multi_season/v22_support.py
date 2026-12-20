"""Where do independent and strip-built maps disagree on coverage? Exploratory, reads kept v22_field maps.

    .venv/bin/python -B scripts/decam_multi_season/v22_support.py KEEP_DIR LAYER TILE...
"""
import json
from pathlib import Path
import sys

import numpy as np

from v21_grid import DIMS, PIX, grid, layout, window


def main():
    from v19_bench_maps import night
    from v17_maps import read_npz

    keep, name, names = Path(sys.argv[1]), sys.argv[2], sys.argv[3:]
    tiles = {r["tile"]: r for r in json.loads((night.HOME / "tiles.json").read_text()) if r["field"] == "c2"}
    centre, pad = layout([(r["ra"], r["dec"]) for r in tiles.values()])
    w, h = DIMS[name]
    dims = tuple(int(n) for n in np.array((w, h)) + 2 * pad)
    field = grid(centre, dims)
    for tile in names:
        row = tiles[tile]
        (ys, xs), _ = window(centre, dims, (row["ra"], row["dec"]), (w, h))
        ref = read_npz(next((keep / "independent" / tile).glob(f"round_0/{name}/seed_0/nightly.npz")))
        new = np.load(keep / "tiles" / f"{tile}_{name}.npz")
        # Nearest shared pixel of every 4th reference pixel.
        y, x = np.mgrid[0:h:4, 0:w:4]
        bx, by = field.all_world2pix(*grid((row["ra"], row["dec"]), (w, h)).all_pix2world(x.ravel(), y.ravel(), 0), 0)
        bx = np.rint(bx).astype(int) - xs.start
        by = np.rint(by).astype(int) - ys.start
        ok = (bx >= 0) & (bx < w) & (by >= 0) & (by < h)
        ids_r = np.floor(ref["mjd"] - 0.625).astype(int)
        ids_n = np.floor(new["mjd"] - 0.625).astype(int)
        print(tile, name, "nights", list(ids_r), "same" if list(ids_r) == list(ids_n) else list(ids_n))
        e = (x.ravel() - (w / 2 - .5)) * -PIX
        n = (y.ravel() - (h / 2 - .5)) * PIX
        for i, night_id in enumerate(ids_r):
            j = list(ids_n).index(night_id)
            a = ref["phi"][i][y.ravel(), x.ravel()] > 0
            b = np.zeros_like(a)
            b[ok] = new["phi"][j][by[ok], bx[ok]] > 0
            only_ref, only_new = a & ~b, b & ~a
            box = (abs(e) <= 300) & (abs(n) <= 300)
            line = f"  night {night_id}: in box ref {a[box].mean():.3f} new {b[box].mean():.3f}; ref {a.mean():.3f} new {b.mean():.3f} only_ref {only_ref.mean():.3f} only_new {only_new.mean():.3f}"
            for label, m in (("only_ref", only_ref), ("only_new", only_new)):
                if m.sum() > 50:
                    line += f" | {label} east [{np.percentile(e[m], 5):.0f},{np.percentile(e[m], 95):.0f}]" \
                            f" north [{np.percentile(n[m], 5):.0f},{np.percentile(n[m], 95):.0f}]"
            print(line)


if __name__ == "__main__":
    main()
