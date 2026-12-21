"""Experimental adjacent-season search. Keeps discovery measurements unchanged."""

import numpy as np
from scipy.ndimage import map_coordinates
import sys
from pathlib import Path
sys.path.insert(0, str(next(p for p in Path(__file__).resolve().parents if p.name == "scripts")))
import codepaths; codepaths.add()  # noqa: E401,E402
from v9_motion import ARC, ESCAPE, HIGH, LOW, Projection, start
from v9_rank import save
from v9_search import read


def alternatives(discovery, q, *, indices=None):
    # Change transverse velocity by up to 50 arcsec/year. Profile over
    # origin and parallax to minimize changes on the discovery dates.
    _, j = discovery.local(q)(q)
    j = j.reshape(-1, 5)
    if indices is None:
        u, v = np.mgrid[-62:63, -62:63]
    else:
        u, v = np.divmod(indices, 125)
        u, v = u - 62, v - 62
    vel = np.stack((u.ravel(), v.ravel()), axis=1) * (0.8 / 365.25)
    vel = vel[np.linalg.norm(vel, axis=1) < 50 / 365.25]
    cols = [0, 1, 4]
    solve = -np.linalg.lstsq(j[:, cols], j[:, 2:4], rcond=None)[0]
    shift = vel @ solve.T
    shift[:, 2] = np.clip(shift[:, 2], LOW - q[4], HIGH - q[4])
    shift[:, :2] = -(
        (vel @ j[:, 2:4].T + shift[:, 2, None] * j[:, 4]).reshape(len(vel), -1, 2)
    ).mean(1)
    delta = np.column_stack((shift[:, :2], vel, shift[:, 2]))
    trial = q + delta
    valid = (
        np.linalg.norm(trial[:, 2:4], axis=1) <= ESCAPE * trial[:, 4] ** 1.5 + 1.0e-12
    )
    valid &= np.mean((delta @ j.T) ** 2, axis=1) * 2 <= 0.8**2
    return trial[valid]


def search(discovery, season, planes, q, origin=(0.0, 0.0)):
    # Use a common local rotation for the small origin adjustments.
    trial = alternatives(discovery, q)
    if not len(trial):
        return [None, None]
    rot = season.rotation(q)
    base = rot[2, 2]
    h = (
        season.delta * trial[:, None, 4:5]
        + season.dt * (trial[:, 2:4] @ rot[:2])[:, None, :]
    )

    proj = (base * trial[:, None, :2] + h[:, :, :2]) / (base + h[:, :, 2:] / ARC)
    psi, phi, pix = planes
    xy = (proj - origin) * [-1 / pix, 1 / pix] + np.array(psi.shape[:0:-1]) / 2 - 0.5

    def sample(a):
        return np.stack(
            [
                map_coordinates(img, xy[:, k, ::-1].T, order=1)
                for k, img in enumerate(a)
            ],
            axis=1,
        )

    p, f = sample(psi), sample(phi)
    good = (f > 0) & np.isfinite(f) & np.isfinite(p)
    valid = good.sum(1) >= 5
    for before in (True, False):
        subset = (season.dt[:, 0] < 0) == before
        valid &= good[:, subset].sum(1) >= 2
    if not valid.any():
        return [None, None]
    sn = np.where(good, p / np.sqrt(np.maximum(f, 1e-30)), 0)
    n = good.sum(1)
    output = []
    for sign in (1, -1):
        s = np.clip(sign * sn, -4, 4)
        total = s.sum(1)
        score = total / np.sqrt(n.clip(1))
        drop = (total - s.max(1)) / np.sqrt((n - 1).clip(1))
        i = np.argmax(np.where(valid, score, -np.inf))
        baseline = np.argmin(np.sum((trial - q) ** 2, axis=1))
        fixed = bool(valid[baseline] and score[baseline] >= 6.5 and drop[baseline] >= 4)
        output.append(
            {
                "fixed_accepted": fixed,
                "fixed_eligible": bool(valid[baseline]),
                "score": float(score[i]),
                "drop": float(drop[i]),
                "nights": int(n[i]),
                "accepted": bool(score[i] >= 6.5 and drop[i] >= 4),
                "q": trial[i].tolist(),
                "tested": int(valid.sum()),
            }
        )
    return output


def link(work, rows):
    cfg = read(work / "input.json")
    tag = cfg["tag"]
    point = cfg["config"][:2]
    with np.load(work / (tag + ".npz")) as z:
        ref = float(z["ref"])
        discovery = Projection(z["mjd"], ref, point)
    with np.load(work / "season" / (tag + ".npz")) as z:
        if float(z["ref"]) != ref or np.min(abs(z["mjd"] - ref)) <= 180:
            raise ValueError("incompatible season")
        season = Projection(z["mjd"], ref, point)
        planes = (z["psi"], z["phi"], float(z["pix"]))
    output = []
    for row in rows:
        q = start(row["motion"], season.w)
        pos, neg = search(discovery, season, planes, q)
        output.append({"index": row["index"], "positive": pos, "negative": neg})
    return output


if __name__ == "__main__":
    import argparse
    from pathlib import Path

    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("work", type=Path)
    work = p.parse_args().work
    save(work / "links.json", link(work, read(work / "review.json")))
