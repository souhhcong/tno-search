"""Synthetic 600 AU cutout. No real exposures or catalogue positions."""
from pathlib import Path
from tempfile import mkdtemp

import numpy as np

from search import OUT, observer, ASEC, OB, K


def fixture(directory):
    # Ecliptic longitude 90 degrees at aphelion, ascending node, 10 deg tilt.
    mid = 60665.25
    dt = np.array([-14., -11., -6., -2., 3., 9., 14.])
    mjd = mid+dt
    earth = observer(np.r_[mjd, mid])
    point = np.array([0, np.cos(OB), np.sin(OB)])
    tangent = np.array([-np.cos(np.pi/18), -np.sin(OB)*np.sin(np.pi/18),
                        np.cos(OB)*np.sin(np.pi/18)])
    # Kepler propagation independent of the search's constant-velocity tracks.
    m = np.pi + K*dt/400**1.5
    E = m.copy()
    for _ in range(7):
        E -= (E-.5*np.sin(E)-m)/(1-.5*np.cos(E))
    ray = 400*((.5-np.cos(E[:,None]))*point -
               np.sqrt(.75)*np.sin(E[:,None])*tangent)-earth[:-1]
    u = 600*point-earth[-1]
    u /= np.linalg.norm(u)
    ra, dec = np.arctan2(u[1],u[0]), np.arcsin(u[2])
    east = np.array([-np.sin(ra), np.cos(ra), 0])
    pix = .263
    offset = ASEC/pix*(ray@np.stack((east,np.cross(u,east))).T)/(ray@u)[:,None]
    y, x = np.indices((101,801))
    sig = 1/2.355/pix
    rng = np.random.default_rng(42)
    noise = rng.normal(size=(len(dt),*x.shape))
    star = np.stack([np.exp(-((x-403-dx)**2+(y-48-dy)**2)/(2*sig**2)) for dx,dy in offset])
    star *= 4/np.sqrt((star**2).sum((1,2)))[:,None,None]
    for name, raw in [('noise',noise), ('planet',noise+star)]:
        ky, kx = np.mgrid[-6:7,-6:7]
        kernel = np.exp(-(kx**2+ky**2)/(2*sig**2))
        psfs = np.repeat((kernel/kernel.sum())[None],len(raw),axis=0)
        np.savez(directory/f"{name}.npz", mjd=mjd, night=np.floor(mjd-.625),
                 ra=np.rad2deg(ra), dec=np.rad2deg(dec), pix=pix, images=raw,
                 ivar=np.ones_like(raw), psfs=psfs)


if __name__ == "__main__":
    OUT.mkdir(exist_ok=True, parents=True)
    path = Path(mkdtemp(prefix="demo_", dir=OUT))
    fixture(path)
    print(path)
