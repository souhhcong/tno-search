"""Shared config + trajectory model for the DES SN-S2 shift-and-stack search."""
import numpy as np
from astropy.coordinates import get_body_barycentric
from astropy.time import Time

FIELD_RA, FIELD_DEC = 41.1937, -0.9884      # DES SN-S2 pointing centre
MJD_LO, MJD_HI = 57680.0, 57724.0           # Oct 19 - Dec 2 2016 season
BOX_ARCMIN = 10.0                           # search box side at reference epoch
PIX = 0.5                                   # common grid pixel scale, arcsec (2x2-ish binning)
TARGET_FWHM = 1.6                           # PSF-homogenised FWHM, arcsec; worse images dropped
D_MIN, D_MAX = 250.0, 2000.0                # distance range searched, AU
V_ORB_MAX = 0.5                             # max |orbital drift|, arcsec/day (bound at ~>300 AU)
RAW = "data/common/s2_raw"
WORK = "data/decam_single_season/s2_work"
from fields import RA as FIELD_RA, DEC as FIELD_DEC, LO as MJD_LO, HI as MJD_HI, RAW_DIR as RAW, OUT as WORK


def _unit(ra, dec):
    a, d = np.radians(ra), np.radians(dec)
    return np.array([np.cos(d) * np.cos(a), np.cos(d) * np.sin(a), np.sin(d)])


def earth_xyz(mjd):
    """Geocentre barycentric position (AU), shape (N,3)."""
    return get_body_barycentric("earth", Time(np.atleast_1d(mjd), format="mjd")).xyz.to_value("AU").T


def offsets(mjds, mjd_ref, inv_d, v_orb=(0.0, 0.0), ra0=FIELD_RA, dec0=FIELD_DEC):
    """Tangent-plane offsets (east, north) in arcsec of a body seen at (ra0,dec0) at mjd_ref,
    at topocentric distance 1/inv_d AU, moving with transverse barycentric drift v_orb
    (arcsec/day as seen at the reference epoch, east/north). Returns array (N,2)."""
    mjds = np.atleast_1d(mjds)
    u0 = _unit(ra0, dec0)
    e = np.array([-np.sin(np.radians(ra0)), np.cos(np.radians(ra0)), 0.0])
    n = np.cross(u0, e)
    d = 1.0 / inv_d
    E0 = earth_xyz(mjd_ref)[0]
    r0 = E0 + d * u0
    vel = (np.asarray(v_orb)[0] * e + np.asarray(v_orb)[1] * n) / 206264.806 * d  # AU/day
    E = earth_xyz(mjds)
    r = r0 + np.outer(mjds - mjd_ref, vel) - E
    r /= np.linalg.norm(r, axis=1)[:, None]
    # gnomonic projection about u0
    w = r @ u0
    return np.stack([(r @ e) / w, (r @ n) / w], 1) * 206264.806


def star_radius_arcsec(g):
    # halo + over-subtraction ring: 82" at G=9.3, 24" at G=12, 9.5" at G=14, 3" floor
    # (sized from the null run, whose maximum sits in a 44-56" ring around the G=9.3 star)
    return np.maximum(3.0, 60.0 * 10 ** (-0.2 * (g - 10.0)))


def search_options(description):
    """Keep mode, maps and injection truth together across stack and evaluation."""
    import argparse
    import os

    parser = argparse.ArgumentParser(description=description)
    parser.add_argument("filename")
    modes = parser.add_mutually_exclusive_group()
    modes.add_argument("--plain", action="store_true", help="uncapped likelihood, drop-two ranking")
    modes.add_argument("--refined", action="store_true", help="original refined search with Gaia exclusions")
    modes.add_argument("--capped", action="store_true", help="dense capped grid without refinement")
    args = parser.parse_args()
    args.refine = not (args.plain or args.capped)
    args.wide = args.refine and not args.refined
    tag = "wide_" if args.wide else "refined_" if args.refine else "plain_" if args.plain else "capped_"
    return args, args.filename, os.path.dirname(args.filename) or ".", tag + os.path.splitext(os.path.basename(args.filename))[0]
