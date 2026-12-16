"""After a field: save cutouts and small map crops of every compact detection, then free disk space.

Only files made tonight are removed, and only ones that can be rebuilt or downloaded again: full
nightly maps of tiles without a priority detection, and, when space is short, downloaded images
that no priority tile uses. Images that existed before tonight are links here and are never touched."""
import json, os, shutil, sys
from pathlib import Path
sys.path.insert(0, str(next(p for p in Path(__file__).resolve().parents if p.name == "scripts")))
import codepaths  # noqa: E402
codepaths.add()
import numpy as np
from astropy.time import Time
from PIL import Image, ImageDraw
from scipy.ndimage import map_coordinates
from v5.measure import frame
from v9_rank import paths

HERE = Path("data/decam_single_season/overnight")
rd = lambda p: json.loads(Path(p).read_text())


def picture(z, track, title, path):
    w, n = 150, len(track)
    cols = min(n + 1, 6)
    im = Image.new("RGB", (cols*w, 22 + w*((n + cols)//cols)), "#102139")
    d = ImageDraw.Draw(im)
    d.text((8, 5), title, fill="white")
    c = np.array([z["nx"], z["ny"]])/2 - .5
    dy, dx = np.mgrid[-24:25, -24:25]
    P = F = 0
    panels = []
    for k in range(n):
        x, y = c + track[k]*[-1, 1]/float(z["pix"])
        a, b = (map_coordinates(m[k], [y - dy, x + dx], order=1, cval=0) for m in (z["psi"], z["phi"]))
        P, F = P + a, F + b
        sn = a[24, 24]/np.sqrt(b[24, 24]) if b[24, 24] > 0 else None
        panels.append((Time(z["mjd"][k], format="mjd").iso[5:10] + ("  masked" if sn is None else f"  {sn:+.1f}"), a, b))
    panels.append(("ALL NIGHTS", P, F))
    for k, (t, a, b) in enumerate(panels):
        g = np.clip(110 + 30*a/np.sqrt(np.maximum(b, 1e-30)), 0, 255).astype("uint8")
        rgb = np.repeat(g[:, :, None], 3, 2)
        rgb[b <= 0] = [29, 62, 97]
        l, t0 = k % cols*w, 22 + k//cols*w
        im.paste(Image.fromarray(rgb).resize((125, 125)), (l + 12, t0 + 4))
        d.ellipse((l + 64, t0 + 56, l + 85, t0 + 77), outline="#ffb450")
        d.text((l + 12, t0 + 132), t, fill="white")
    im.save(path)


def finish(name):
    root = HERE/name/"field"
    out = HERE/name/"candidates"
    out.mkdir(exist_ok=True)
    rows, keep = [], set()
    for rv in sorted(root.glob("tiles/*/seed_0/review.json")):
        tile, maps = rv.parents[1].name, rv.parent/"nightly.npz"
        good = [r for r in rd(rv) if not r["extended"]]
        if any(r["priority"] for r in good):
            keep.add(tile)
        if not good or not maps.exists():
            continue
        cand = rd(rv.parent/"candidates_wide_nightly.json")["candidates"]
        point = rd(rv.parent/"input.json")["config"][:2]
        with np.load(maps) as f:
            z = dict(f)
        for r in good:
            c = cand[r["index"]]
            e, n = frame(point).world_to_pixel_values(c["ra"], c["dec"])
            tr = paths(np.array([[e, n, c["v_e"], c["v_n"], 1/c["dist_au"]]], float), z["mjd"], float(z["ref"]), point)[0]
            tag = f"{tile}_{r['index']}"
            picture(z, tr, f"{name} {tag}  score {r['score']:.2f}  rank {r['rank']:.3f}  {c['dist_au']:.0f} AU  north up", out/f"{tag}.png")
            mid = np.rint(np.array([z["nx"], z["ny"]])/2 - .5 + tr.mean(0)*[-1, 1]/float(z["pix"])).astype(int)
            h = 200
            x0, y0 = np.clip(mid - h, 0, None)
            np.savez_compressed(out/f"{tag}.npz", psi=z["psi"][:, y0:y0+2*h, x0:x0+2*h], phi=z["phi"][:, y0:y0+2*h, x0:x0+2*h],
                                corner=[x0, y0], mjd=z["mjd"], ref=z["ref"], pix=z["pix"], nx=z["nx"], ny=z["ny"], track=tr)
            rows.append(dict(field=name, tile=tile, index=r["index"], score=r["score"], rank=r["rank"], priority=r["priority"],
                             ra=c["ra"], dec=c["dec"], dist_au=c["dist_au"], v_e=c["v_e"], v_n=c["v_n"], nights=len(z["mjd"]), maps=tile in keep))
    if rows or not (out/"candidates.json").exists():
        (out/"candidates.json").write_text(json.dumps(sorted(rows, key=lambda r: -r["rank"]), indent=1))
    for p in root.glob("tiles/*/seed_0/nightly.npz"):
        if p.parents[1].name not in keep:
            p.unlink()
    raw = Path("data/common/field_runs")/name/"raw"
    freed = 0
    if shutil.disk_usage(".").free < 45e9:
        need = {p.name for t in keep for p in (root/"tiles"/t/"raw").glob("*.fits")}
        for p in raw.glob("*.fits"):
            if p.is_file() and not p.is_symlink() and p.name not in need:
                freed += p.stat().st_size
                p.unlink()
    print("finish", name, len(rows), "compact,", len(keep), "priority tiles, images removed GB %.1f," % (freed/1e9),
          "free GB %.0f" % (shutil.disk_usage(".").free/1e9), flush=True)


if __name__ == "__main__":
    for n in sys.argv[1:]:
        finish(n)
