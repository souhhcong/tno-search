"""Bound working memory during exact per-tile map construction."""
import os
from pathlib import Path
import zipfile

import numpy as np


def save_maps(path, *, psi, phi, **metadata):
    """Write one night at a time using the same NPY headers as np.savez."""
    path = Path(path)
    part = path.with_suffix(".npz.part")
    with zipfile.ZipFile(part, "w", allowZip64=True) as z:
        for name in ("mjd", "psi", "phi", "nx", "ny", "pix", "ref"):
            with z.open(name + ".npy", "w", force_zip64=True) as stream:
                if name not in ("psi", "phi"):
                    np.lib.format.write_array(stream, np.asanyarray(metadata[name]), allow_pickle=False)
                    continue
                planes = psi if name == "psi" else phi
                first = planes[0]
                header = np.lib.format.header_data_from_array_1_0(first)
                header.update(shape=(len(planes), *first.shape), fortran_order=False)
                np.lib.format.write_array_header_1_0(stream, header)
                for plane in planes:
                    if plane.shape != first.shape or plane.dtype != first.dtype or not plane.flags.c_contiguous:
                        raise ValueError("inconsistent map planes")
                    stream.write(memoryview(plane).cast("B"))
    os.replace(part, path)


def stage(entry):
    """Only specialize the disposable copy, and reject a changed driver."""
    source = entry.read_text()
    changes = [
        ('tick("exposures_wall")', 'tick("exposures_wall")\nprep.backend.release()'),
        ('    lst = nights[n]', '''    lst = nights[n]
    if not EXPORT:
        # Each night has one consumer. Drop full images once its coadd is finished.
        nights[n] = [(t, None, s, b) for t, _, s, b in lst]'''),
        ('        tick("coadd")', '''        if not EXPORT:
            lst = nights[n]
        tick("coadd")'''),
        ('''np.savez(os.path.join(WORK, f"nightly{tag}.npz"), mjd=np.array(out_mjd), psi=np.stack(psis),
                    phi=np.stack(phis), nx=NX, ny=NY, pix=PIX, ref=REF)''',
         '''from v20_stream import save_maps
prep.backend.release()
save_maps(os.path.join(WORK, f"nightly{tag}.npz"), mjd=np.array(out_mjd), psi=psis,
          phi=phis, nx=NX, ny=NY, pix=PIX, ref=REF)'''),
    ]
    for before, after in changes:
        if source.count(before) != 1:
            raise ValueError(f"unexpected staged code around {before[:40]}")
        source = source.replace(before, after)
    fast = entry.with_name("s2_process_stream.py")
    fast.write_text(source)
    return fast


class HeaderCache:
    """Shared metadata lives only as long as the worker. Re-stat each new job."""

    def reset(self):
        super().reset()
        self.versions = {}

    def version(self, path):
        if path not in self.versions:
            self.versions[path] = super().version(path)
        return self.versions[path]

    def headers(self, path):
        from astropy.io import fits

        key = self.version(path)
        if key not in self.cards:
            # Only MAGZERO, FWHM, dimensions and celestial WCS are used.
            # Read the two header blocks without instantiating a table HDU.
            with open(path, "rb") as f:
                primary = fits.Header.fromfile(f)
                if primary.get("NAXIS") != 0:
                    return super().headers(path)
                image = fits.Header.fromfile(f)
            if image.get("ZCMPTYPE") != "RICE_1" or image.get("ZNAXIS") != 2 or not image.get("ZIMAGE"):
                return super().headers(path)
            for name in ("BITPIX", "NAXIS", "NAXIS1", "NAXIS2"):
                image[name] = image["Z" + name]
            self.cards[key] = primary, image
        return self.cards[key]
