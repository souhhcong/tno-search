"""Local catalogue screen and exploratory orbit check of multi-season peaks."""

import numpy as np
from astropy import units as u
from astropy.constants import GM_sun
from astropy.coordinates import SkyCoord, get_body_barycentric
from astropy.time import Time
import sys
from pathlib import Path
sys.path.insert(0, str(next(p for p in Path(__file__).resolve().parents if p.name == "scripts")))
import codepaths; codepaths.add()  # noqa: E401,E402
from cross_archive import CACHE, read
from scipy.integrate import solve_ivp
from scipy.optimize import least_squares
from v9_motion import ARC, Projection, basis


def catalog(job, q):
    epochs = read(CACHE / "matches.json")
    m = Projection(np.array([r["mjd"] for r in epochs]), job["ref"], job["point"])
    hits = []
    uncertain = []
    checked = 0
    for row, xy in zip(epochs, m.track(q), strict=True):
        target = SkyCoord(*m.w.pixel_to_world_values(*xy), unit="deg")
        if target.separation(SkyCoord(7.8744, -43.0096, unit="deg")).deg > 1.15:
            continue
        lines = (CACHE / "skybot" / f"{row['day']}.txt").read_text().splitlines()
        if not lines[0].startswith("# Flag: 1"):
            continue
        checked += 1
        for line in lines:
            if line.startswith("#") or "|" not in line:
                continue
            a = [x.strip() for x in line.split("|")]
            sep = target.separation(
                SkyCoord(a[2] + " " + a[3], unit=(u.hourangle, u.deg))
            ).arcsec
            if sep <= 5:
                hits.append([a[1], row["day"], float(sep)])
            elif sep <= 3 * float(a[6]):
                uncertain.append([a[1], row["day"], float(sep), float(a[6])])
    return dict(
        cached_epochs=checked,
        matches_within_5_arcsec=hits,
        large_uncertainty_overlaps=uncertain,
    )


def peaks(z, job, q, origin):
    """Local matched-filter peak positions. Never used for MPC astrometry."""
    m = Projection(z["mjd"], job["ref"], job["point"])
    pix = float(z["pix"])
    scale = np.array([-pix, pix])
    center = np.array([z["nx"], z["ny"]]) / 2 - 0.5
    out = []
    for t, xy, p, f in zip(z["mjd"], m.track(q), z["psi"], z["phi"], strict=True):
        at = (xy - origin) / scale + center
        x, y = np.rint(at).astype(int)
        if min(x, y, p.shape[1] - x, p.shape[0] - y) < 5:
            continue
        s = np.s_[y - 3 : y + 4, x - 3 : x + 4]
        if f[s].min() <= 0.85 * f[s].max():
            continue
        a = p[s] / np.sqrt(f[s])
        j, i = np.unravel_index(a.argmax(), a.shape)
        pos = np.array([x + i - 3, y + j - 3])
        if a[j, i] >= 3 and np.linalg.norm((pos - at) * scale) <= 1.25:
            out.append([float(t), *((pos - center) * scale + origin).tolist()])
    return out


def fit(job, q, rows):
    """Fit a bound heliocentric two-body trajectory to coarse peaks only."""
    ref = job["ref"]
    t, e, n = np.asarray(rows).T
    if min(sum(t < ref - 180), sum(t > ref + 180), sum(abs(t - ref) < 30)) < 2:
        return dict(status="insufficient peaks", peaks=rows)
    mu = GM_sun.to_value(u.au**3 / u.day**2)
    epochs = Time(np.r_[ref, t], format="mjd")
    earth = (
        get_body_barycentric("earth", epochs) - get_body_barycentric("sun", epochs)
    ).xyz.to_value(u.au).T @ basis(job["point"]).T
    dt = t - ref

    def residual(x):
        line = np.r_[x[:2] / ARC, 1.0]
        r = earth[0] + line / np.linalg.norm(line) * 1000 / x[2]
        v = x[3:] / np.sqrt(1 + x[3:] @ x[3:]) * np.sqrt(2 * mu / np.linalg.norm(r))

        def rhs(_, s):
            return np.r_[s[3:], -mu * s[:3] / np.linalg.norm(s[:3]) ** 3]

        pos = np.empty_like(earth[1:])
        for sign in [-1, 1]:
            sel = dt * sign >= 0
            sol = solve_ivp(
                rhs,
                (0, dt[sel][np.argmax(abs(dt[sel]))]),
                np.r_[r, v],
                dense_output=True,
                rtol=1e-11,
                atol=1e-13,
            )
            pos[sel] = sol.sol(dt[sel])[:3].T
        rel = pos - earth[1:]
        return (ARC * rel[:, :2] / rel[:, 2:] - np.column_stack((e, n))).ravel()

    v = q[2:4] / (ARC * np.sqrt(2 * mu) * q[4] ** 1.5)
    x = np.r_[q[:2], q[4] * 1000, v / np.sqrt(max(0.02, 1 - v @ v)), 0.0]
    sol = least_squares(
        residual,
        x,
        bounds=(
            [-np.inf, -np.inf, 0.5, -30, -30, -30],
            [np.inf, np.inf, 4, 30, 30, 30],
        ),
        x_scale="jac",
    )
    if not sol.success:
        return dict(status="fit failed", peaks=rows)
    return dict(
        status="exploratory only",
        peaks=rows,
        distance_au=1000 / sol.x[2],
        rms_arcsec=float(np.linalg.norm(sol.fun) / np.sqrt(len(rows))),
        parameters=sol.x.tolist(),
    )
