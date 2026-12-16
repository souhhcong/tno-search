"""Build one tiny synthetic field serially and with every device and decoder."""

import json
import os
import shutil
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

import numpy as np
from astropy.io import fits
sys.path.insert(0, str(next(p for p in Path(__file__).resolve().parents if p.name == "scripts")))
import codepaths; codepaths.add()  # noqa: E401,E402
from test_v10_decode import archive_layout
from test_v10_metal import backend

HERE = Path(__file__).parent
POINT = (7.5, -43.0)
NX, NY = 640, 520


def write_field(raw):
    """Three nights of one exposure and two of three, with stars and masks."""
    rng = np.random.default_rng(2)
    stars = rng.uniform(20, [NX - 20, NY - 20], (40, 2))
    flux = 10 ** rng.uniform(2.5, 4.5, 40)
    yy, xx = np.mgrid[:NY, :NX]
    plan = []
    for k, day in enumerate([0, 5, 10, 10.02, 10.04, 16, 21, 21.02, 21.04]):
        mjd = 57692.1 + day
        dx, dy = rng.uniform(-6, 6, 2)
        fwhm = rng.uniform(3.2, 4.2)
        a = rng.normal(900 + xx * 0.05, 14)
        for (x, y), s in zip(stars, flux, strict=True):
            r2 = (xx - x - dx) ** 2 + (yy - y - dy) ** 2
            a += s * np.exp(-r2 * 4 * np.log(2) / fwhm**2)
        m = np.zeros((NY, NX), np.int32)
        m[:, 300 + k] = 1
        m[rng.integers(0, NY, 60), rng.integers(0, NX, 60)] = 16
        hdu = fits.CompImageHDU(
            a.astype(np.float32),
            compression_type="RICE_1",
            quantize_method=1,
            dither_seed=k + 1,
            tile_shape=(1, NX),
        )
        hdu.header.update(
            CTYPE1="RA---TAN",
            CTYPE2="DEC--TAN",
            CRVAL1=POINT[0],
            CRVAL2=POINT[1],
            CRPIX1=NX / 2 + dx,
            CRPIX2=NY / 2 + dy,
            CD1_1=-0.263 / 3600,
            CD1_2=0.0,
            CD2_1=0.0,
            CD2_2=0.263 / 3600,
            FWHM=fwhm,
            MAGZERO=30.0 + 0.1 * (k % 3),
        )
        key = f"exposure{k}"
        path = raw / f"{key}_S1_img.fits"
        fits.HDUList([fits.PrimaryHDU(), hdu]).writeto(path)
        archive_layout(path)
        mask = fits.CompImageHDU(m, compression_type="PLIO_1", tile_shape=(1, NX))
        fits.HDUList([fits.PrimaryHDU(), mask]).writeto(raw / f"{key}_S1_dqm.fits")
        plan.append([key, dict(ifilter="r DECam", mjd_obs=mjd), {}, [[1, "S1"]]])
    (raw / "plan.json").write_text(json.dumps(plan))


class PipelineTest(unittest.TestCase):
    def test_every_path_builds_the_same_maps(self):
        backend()
        with tempfile.TemporaryDirectory() as tmp:
            tmp = Path(tmp)
            raw = tmp / "raw"
            raw.mkdir()
            write_field(raw)
            mover = dict(
                e0=10.0, n0=-5.0, ra=POINT[0], dec=POINT[1], inv_d=1 / 400, mag=22.0
            )
            (tmp / "movers.json").write_text(json.dumps([mover | dict(ve=0.01, vn=0)]))
            outputs = {}
            # The standalone V9 process is the serial reference, with no driver.
            for device in ("serial", "cpu", "metal"):
                for decoder in ("astropy", "native")[: 1 if device == "serial" else 2]:
                    driver = [str(HERE / "v10_process.py")]
                    if device == "serial":
                        driver = []
                    out = tmp / f"{device}_{decoder}"
                    code = out / "code"
                    shutil.copytree(
                        HERE / "v9/code",
                        code,
                        ignore=shutil.ignore_patterns("__pycache__"),
                    )
                    (code / "fields.py").write_text(
                        f"RA, DEC, LO, HI, RAW_DIR = {(*POINT, 57680.0, 57724.0, str(raw))!r}\n"
                        f"OUT = {str(out)!r}\nBLOCK = 1\nMAP_EXTENT = (70, 60)\n"
                    )
                    result = subprocess.run(
                        [
                            sys.executable,
                            "-B",
                            *driver,
                            str(code / "s2_process.py"),
                            "--fakes-file",
                            str(tmp / "movers.json"),
                        ],
                        env=dict(os.environ, V10_PREP=device, V10_DECODE=decoder),
                        capture_output=True,
                        text=True,
                        check=False,
                    )
                    self.assertEqual(result.returncode, 0, result.stdout + result.stderr)
                    if driver:
                        profile = json.loads((out / "profile.json").read_text())
                        self.assertEqual(
                            (profile["device"], profile["decoder"]), (device, decoder)
                        )
                        # A declined file would silently compare astropy with itself.
                        stage = f"{decoder}_decode_and_mask"
                        self.assertEqual(profile["calls"][stage], 9)
                    outputs[device, decoder] = (out / "nightly_fakes1.npz").read_bytes()
                    with np.load(out / "nightly_fakes1.npz") as z:
                        self.assertEqual(len(z["mjd"]), 5)
                        snr = z["psi"] / np.sqrt(np.maximum(z["phi"], 1e-9))
                        self.assertGreater((z["phi"] > 0).mean(), 0.5)
                        self.assertGreater(snr.max(), 5)
            self.assertEqual(len(outputs), 5)
            first = outputs["serial", "astropy"]
            for key, data in outputs.items():
                self.assertTrue(data == first, key)


if __name__ == "__main__":
    unittest.main()
