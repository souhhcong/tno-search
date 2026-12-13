"""Wider set of paths for linking a detection to other years.

Forty days cannot separate distance from motion, so motion is uncertain by hundreds of arcseconds a year along
the parallax direction but only by about ten across it. v9_link tries 50 in every direction. This follows the
long direction to the physical limits: 250 to 2000 AU and speeds bound to the Sun. v9_link itself is unchanged."""
import numpy as np
from v9_motion import ARC, ESCAPE, HIGH, LOW


def family(discovery, q, along=400.0, across=24.0, step=0.8, rms=0.8, depth=2):
    """Paths whose mean distance from the discovery track stays below rms arcsec.

    along, across, step are arcsec per year. depth adds that many distance steps either side of the best one."""
    _, j = discovery.local(q)(q)
    j = j.reshape(-1, 5)
    slope = np.polyfit(discovery.dt[:, 0], discovery.delta[:, :2], 1)[0]
    u = slope/np.linalg.norm(slope)
    w = np.array([-u[1], u[0]])
    a = np.arange(-np.floor(along/step), np.floor(along/step)+1)*step
    b = np.arange(-np.floor(across/step), np.floor(across/step)+1)*step
    vel = (a[:, None, None]*u + b[None, :, None]*w).reshape(-1, 2)/365.25
    # Best distance for each motion, with the start position free.
    fit = -np.linalg.lstsq(j[:, [0, 1, 4]], j[:, 2:4], rcond=None)[0]
    inv = vel @ fit[2]
    free = j[:, 4] - j[:, :2] @ np.linalg.lstsq(j[:, :2], j[:, 4], rcond=None)[0]
    # One distance step moves the discovery track by rms/(depth+0.5) arcsec.
    unit = rms/(depth+.5)/np.sqrt(2*np.mean(free**2))
    out = []
    for k in range(-depth, depth+1):
        trial = np.clip(inv + k*unit, LOW-q[4], HIGH-q[4])
        pos = -((vel @ j[:, 2:4].T + trial[:, None]*j[:, 4]).reshape(len(vel), -1, 2)).mean(1)
        out.append(np.column_stack((pos, vel, trial)))
    delta = np.concatenate(out)
    path = q + delta
    ok = np.linalg.norm(path[:, 2:4], axis=1) <= ESCAPE*path[:, 4]**1.5 + 1e-12
    ok &= np.mean((delta @ j.T)**2, axis=1)*2 <= rms**2
    return np.unique(path[ok], axis=0)


def tracks(season, q, path):
    """Season positions, arcsec, shape (paths, nights, 2)."""
    rot = season.rotation(q)
    base = rot[2, 2]
    h = season.delta*path[:, None, 4:5] + season.dt*(path[:, 2:4] @ rot[:2])[:, None, :]
    return (base*path[:, None, :2] + h[:, :, :2])/(base + h[:, :, 2:]/ARC)
