"""Post-detection astrometric fit on known stamps. Compare against JPL minus SkyBoT."""
import json
from pathlib import Path
import sys

import numpy as np
from astropy.table import Table

sys.path.insert(0, str(Path(__file__).resolve().parent))
from known_score import OUT, B_MAX
from known_horizons import compare
from refine import subpixel


def astrometry(obj, root, hits):
    name = obj["name"]
    stem = name.replace(" ", "_")
    with np.load(root/"stamps"/f"{stem}.npz") as z:
        p, f, mjd, pix = z["psi"], z["phi"], z["mjd"], float(z["pix"])
    dt = mjd - (mjd.max()+mjd.min())/2
    centre = (p.shape[-1]-1)/2
    seed = obj["pos"]
    axes = np.array([-1., 1.])
    position = centre + axes*np.array([[seed["east"], seed["north"]]])/pix
    velocity = axes*np.array([[seed["ve"], seed["vn"]]])
    path = velocity[..., None]*dt
    # Once accepted, remove clipping for localization to avoid flat bright peaks.
    _, xy, speed, _, _, _ = subpixel(p, f, dt, pix, position, path, velocity, 1,
                                      cap=None, vmax=B_MAX)
    delta, _ = compare(root/f"{stem}_horizons.txt", hits[hits["name"] == name], mjd)

    def residual(pos, vel):
        track = ((pos-centre)*pix + dt[:, None]*vel)*axes
        return float(np.sqrt(np.mean(np.sum((track-delta)**2, axis=1))))

    east, north = (xy[0]-centre)*pix*axes
    ve, vn = speed[0]*axes
    return dict(name=name, mjd_ref=float(mjd.mean()-dt.mean()), east=east, north=north,
                ve=ve, vn=vn, grid_rms=residual(position, velocity), fit_rms=residual(xy, speed))


def main():
    root = Path(OUT)
    hits = Table.read(root/"hits.ecsv")
    run = json.loads((root/"joint.json").read_text())
    results = [astrometry(obj, root, hits) for obj in run["objects"]
               if obj["name"] in run["summary"]["detected"]]
    for rec in results:
        print(rec["name"], round(rec["grid_rms"], 3), round(rec["fit_rms"], 3))
    summary = {k: float(np.median([r[k] for r in results])) for k in ("grid_rms", "fit_rms")}
    print(summary)
    (root/"astrometry.json").write_text(json.dumps(dict(summary=summary, objects=results), indent=2))


if __name__ == "__main__":
    main()
