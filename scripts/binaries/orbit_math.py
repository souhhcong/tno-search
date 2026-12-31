"""Constants and small functions shared by the orbit fits of this folder."""

import numpy as np

AU = 149597870.7                             # km
GRAVITY = 6.6743e-20                         # km3 / kg / s2
ARCSEC = np.pi/648000


def sky_axes(ra, dec):
    a, d = np.radians(ra), np.radians(dec)
    return np.array([[-np.sin(a), np.cos(a), 0], [-np.sin(d)*np.cos(a), -np.sin(d)*np.sin(a), np.cos(d)]])


def anomaly(mean, eccentricity):
    mean = np.mod(mean+np.pi, 2*np.pi)-np.pi
    e = mean+eccentricity*np.sin(mean)
    for _ in range(12):
        e = e-(e-eccentricity*np.sin(e)-mean)/(1-eccentricity*np.cos(e))
    return e
