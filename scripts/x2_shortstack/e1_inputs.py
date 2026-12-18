"""Prepare a local-only retired E1 S14 fixture. No archive or Drive transfers."""
import json
import sys
from pathlib import Path
from tempfile import mkdtemp

import numpy as np
from astropy.io import fits
from astropy.time import Time
from astropy.wcs import WCS

from search import OUT

sys.path.insert(0, str(Path(__file__).resolve().parents[1]/"common"))
from image_cache import images
from psf_stamps import extract_star_library, save_star_library

RAW = OUT.parent/"common/field_runs/e1/tiles/t-04+02/raw"


def prepare():
    rows = json.loads((RAW/"plan.json").read_text())
    expected = [RAW/f"{key}_{ccd}_{kind}.fits" for key, _, _, want in rows
                for _, ccd in want for kind in ("img", "dqm")]
    if len(expected) != 240 or any(not f.is_file() or not f.stat().st_size for f in expected):
        raise RuntimeError("Incomplete retired tile. Stop before cache pin.")
    OUT.mkdir(exist_ok=True, parents=True)
    folder = Path(mkdtemp(prefix="e1_", dir=OUT))
    print(folder, flush=True)
    manifest = []
    with images(RAW):
        for key, im, _, want in rows[:19]:
            band = im["ifilter"][0]
            if band not in "iz":
                continue
            assert 'S14' in [c for _, c in want]
            with fits.open(RAW/f"{key}_S14_img.fits") as z:
                h = z[1].header.copy()
                zp = float(z[0].header.get("MAGZERO") or h["MAGZERO"])
                img = z[1].data.astype(np.float32)
            with fits.open(RAW/f"{key}_S14_dqm.fits") as mask:
                img[mask[1].data != 0] = np.nan
            # Stay near the tile centre while leaving room for the full trail.
            if not manifest:
                w = WCS(h)
                pos = w.all_world2pix([[6.96761164415641, -42.67626666666666]],0)[0]
                x,y = np.clip(pos, [650,890], np.array(img.shape[::-1])-[650,890])
                center = w.all_pix2world([[x,y]],0)[0].tolist()
                print("CCD shape, target, crop centre",img.shape,pos,center,flush=True)
            sky = float(np.nanmedian(img[::4,::4]))
            lib = extract_star_library(img-sky,float(h["FWHM"]),float(h["SATURATE"])-sky)
            print(key, len(lib.stars), "stars",flush=True)
            if not lib.stars:
                raise RuntimeError("No empirical PSF")
            save_star_library(folder/f"{key}_stars.npz",lib)
            cx,cy = WCS(h).all_world2pix([center],0)[0].round().astype(int)
            x0,y0 = cx-520,cy-760
            crop = img[y0:cy+760,x0:cx+520]
            assert crop.shape == (1520,1040)
            np.save(folder/f"{key}.npy",crop)
            manifest.append(dict(key=key,band=band,zp=zp,fwhm=float(h["FWHM"]),
                                 x0=int(x0),y0=int(y0),wcs=WCS(h).to_header().tostring(),
                                 center=center,mjd=float(Time(im["dateobs_center"].rstrip("Z")).mjd)))
    assert len(manifest)==15
    (folder/"inputs.json").write_text(json.dumps(manifest))


if __name__ == "__main__":
    prepare()
