"""2015/2017 check of one detection with the wider paths of wide_paths.py. Score and nights as in season_check.py.

    wide_check.py prepare|calibrate|score FIELD TILE INDEX

prepare downloads and builds maps. Cutoff fixed on 13 December 2026 before any detection was scored: 6.0, and 4 without the
best night. 600 noise searches reached 5.30. calibrate uses only empty positions and simulated objects. score reads the detection."""
import json
import sys
from pathlib import Path

import numpy as np
sys.path.insert(0, str(next(p for p in Path(__file__).resolve().parents if p.name == "scripts")))
import codepaths  # noqa: E402

codepaths.add()
sys.path.insert(0, str(Path(__file__).resolve().parent))
import cross_archive as ca  # noqa: E402

step, field, tile, index = sys.argv[1], sys.argv[2], sys.argv[3], int(sys.argv[4])
HERE = Path("data/decam_single_season/overnight/seasons")
name = f"{tile}_{index}"
OLD, ROOT = HERE/f"{field}_{name}", HERE/f"wide_{field}_{name}"
ca.RAW, ca.ROOT = HERE/field/"raw", ROOT
ROOT.mkdir(exist_ok=True)
import cross_maps  # noqa: E402
import cross_season  # noqa: E402
import v9_link  # noqa: E402
from known_query import ccd_wcs  # noqa: E402
from v9_motion import ESCAPE, HIGH, LOW, Projection  # noqa: E402
from wide_paths import family, tracks  # noqa: E402

v9_link.alternatives = family
job = ca.read(OLD/"queue.json")[0]
q0, ref, point = np.array(job["q"]), job["ref"], job["point"]
discovery = Projection(np.array(job["times"]), ref, point)
MARGIN = 38 + 100  # stamps and mask reach, then room for empty test positions
SIG = 1.6/2.355


def prepare():
    rows = ca.read(HERE/field/"chosen.json")
    t = np.array([r[1]["mjd_obs"] for r in rows])
    m = Projection(t, ref, point)
    xy = tracks(m, q0, family(discovery, q0))
    lo, hi = xy.min(0) - MARGIN, xy.max(0) + MARGIN
    plan = []
    for k, (key, im, mk, _) in enumerate(rows):
        want = []
        for i, h in enumerate(ca.read(ca.RAW/f"{key}_hdr.json")[1:], 1):
            w, nx, ny = ccd_wcs(h)
            box = np.array(m.w.world_to_pixel_values(*w.all_pix2world([0, nx, 0, nx, nx/2], [0, 0, ny, ny, ny/2], 0))).T
            if (box.max(0) > lo[k]).all() and (box.min(0) < hi[k]).all():
                want.append([i, h["EXTNAME"]])
        if want:
            plan.append([key, im, mk, want])
    lo, hi = lo.min(0), hi.max(0)
    ca.save(ROOT/f"{name}_adjacent.json", dict(origin=((lo+hi)/2).tolist(), extent=np.ceil((hi-lo)/2+20).astype(int).tolist(), plan=plan))
    files = list(cross_maps.inputs(plan))
    print(field, name, len(plan), "exposures,", len(files)//2, "CCDs, files missing", sum(not f.exists() for f in files),
          "map arcsec", np.round(hi-lo).tolist(), flush=True)
    ca.fetch(plan)
    cross_maps.build(job, "adjacent")


def maps():
    path, origin = cross_maps.build(job, "adjacent")
    with np.load(path) as z:
        z = dict(z)
    return z, np.array(origin), Projection(z["mjd"], ref, point)


def search(z, origin, m, q):
    return v9_link.search(discovery, m, (z["psi"], z["phi"], float(z["pix"])), q, origin)


def flux():
    """Brightness of the detection in its own 2016 maps."""
    from scipy.ndimage import map_coordinates
    with np.load(f"data/decam_single_season/overnight/{field}/field/tiles/{tile}/seed_0/nightly.npz") as d:
        xy = discovery.track(q0)*[-1, 1]/float(d["pix"]) + np.array([d["nx"], d["ny"]])/2 - .5
        p, f = (np.array([map_coordinates(a[k], xy[k, ::-1, None], order=1)[0] for k in range(len(a))]) for a in (d["psi"], d["phi"]))
    return p[f > 0].sum()/f[f > 0].sum()


def calibrate(n=120):
    z, origin, m = maps()
    rng = np.random.default_rng(20261213)
    noise = []
    for _ in range(n//2):
        a, r = rng.uniform(0, 2*np.pi), rng.uniform(25, 95)
        pos, neg = search(z, origin, m, q0 + np.r_[r*np.cos(a), r*np.sin(a), 0, 0, 0])
        noise += [[s["score"], s["drop"]] for s in (pos, neg) if s]
    F, errors = flux(), [e for e in json.loads(Path(f"data/decam_single_season/prediction_check/errors_{field}_{name}.json").read_text()) if e["score"] < 8.5]
    pix, half = float(z["pix"]), np.array([z["nx"], z["ny"]])/2 - .5
    out = dict(noise=noise)
    for scale in (1.0, 0.8):
        rows = []
        for _ in range(n):
            e = errors[rng.integers(len(errors))]
            true = q0 + np.r_[rng.uniform(-15, 15, 2), 0, 0, 0]
            q = true + np.array(e["q"]) - e["qt"]
            q[4] = np.clip(q[4], LOW, HIGH)
            q[2:4] *= min(1, ESCAPE*q[4]**1.5/max(1e-30, np.linalg.norm(q[2:4])))
            psi = z["psi"].copy()
            for k, (x, y) in enumerate((m.track(true) - origin)*[-1/pix, 1/pix] + half):
                s = np.s_[max(round(y)-12, 0):round(y)+13, max(round(x)-12, 0):round(x)+13]
                yy, xx = np.mgrid[s]
                psi[k][s] += scale*F*z["phi"][k][s]*np.exp(-((xx-x)**2+(yy-y)**2)*pix**2/(4*SIG**2))
            pos, _ = search(dict(z, psi=psi), origin, m, q)
            if not pos:
                rows.append([0, 0, 99, True])
                continue
            got = np.array(pos["q"])
            off = float(np.sqrt(((m.track(got)-m.track(true))**2).sum(1).mean()))
            rows.append([pos["score"], pos["drop"], off, cross_season.measure(m, dict(z, psi=psi), origin, got, ref)[0]["extended"]])
        out[str(scale)] = rows
    ca.save(ROOT/"calibration.json", out)
    s = np.array(noise)[:, 0]
    print(field, name, "noise median %.2f 95%% %.2f max %.2f of %d" % (np.median(s), np.percentile(s, 95), s.max(), len(s)), "|", *(
        "flux %s: " % k + " ".join("%.1f:%.0f%%" % (c, 100*np.mean([r[0] >= c and r[1] >= 4 and r[2] < 2 and not r[3] for r in out[k]])) for c in (5.5, 6, 6.5)) for k in ("1.0", "0.8")), flush=True)


def score():
    z, origin, m = maps()
    pos, neg = search(z, origin, m, q0)
    q = np.array(pos["q"])
    row, track = cross_season.measure(m, z, origin, q, ref)
    cross_season.stamps(z, track, row, ROOT/name/"adjacent/cutouts.png")
    ca.save(ROOT/"result.json", dict(positive=pos, negative=neg, measured=row))
    print(field, name, "score %.2f drop %.2f nights %d of %d paths %d | inverted %.2f | extended %s | %.0f AU" %
          (pos["score"], pos["drop"], pos["nights"], len(m.dt), pos["tested"], neg["score"], row["extended"], 1/q[4]), flush=True)


dict(prepare=prepare, calibrate=calibrate, score=score)[step]()
