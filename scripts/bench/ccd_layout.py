"""Where each DECam CCD sits relative to the pointing centre, read from local image headers."""

import collections
from pathlib import Path

import numpy as np
from astropy.io import fits

DATA = Path(__file__).resolve().parents[2] / "data"


def layout():
    """Offset (arcsec) of each CCD from the pointing centre, which every CCD header carries as CRVAL."""
    off = collections.defaultdict(list)
    for d in sorted({p.parent for pat in ("*/raw", "*/*/raw", "*/*/*/raw", "*_raw") for p in DATA.glob(pat + "/c4d_*_img.fits")}):
        if "e2" in str(d).lower():
            continue
        for p in sorted(d.glob("c4d_*_img.fits")):
            k = p.name.split("_")[3]
            if len(off[k]) < 5 and p.exists():
                h = fits.getheader(p, 1)
                off[k].append(((h["CENRA1"] - h["CRVAL1"]) * np.cos(np.radians(h["CRVAL2"])) * 3600, (h["CENDEC1"] - h["CRVAL2"]) * 3600))
    return {k: np.median(v, axis=0) for k, v in off.items() if v}
