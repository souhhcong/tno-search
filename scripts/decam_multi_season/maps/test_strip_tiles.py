"""Tiles read from masked strips against a field that is assembled and masked whole."""
from pathlib import Path
import shutil
import tempfile
from types import SimpleNamespace
import unittest

import numpy as np

from field_strips import Planes
from search_tile import CFG
from season_layers import SeasonLayer
import star_mask
import strip_tiles
import v20_stream

MASK = dict(z_thr=CFG.static_z_thr, dilate_px=CFG.static_dilate_px, var_slack=CFG.static_var_slack)
WIDTH, HEIGHT = 1300, 620
NIGHTS = [[57680 + i for i in range(8)], [57700 + i for i in range(8)]]
CORES = [(0, 40), (40, 240), (240, 440), (440, 620)]
WINDOWS = dict(low=(40, 1060, 40, 330), high=(201, 1221, 235, 619))


def sky():
    """Noise with fixed stars, a broad artifact on one night across a strip boundary, noisy pixels and gaps."""
    rng = np.random.default_rng(7)
    phi = rng.uniform(.5, 2, (16, HEIGHT, WIDTH)).astype(np.float32)
    z = rng.normal(size=phi.shape).astype(np.float32)
    for y, x in zip(rng.integers(HEIGHT, size=120), rng.integers(WIDTH, size=120)):
        z[:, y-1:y+2, x-1:x+2] += 8
    z[5, 225:275, 500:560] += 6
    z[:, 300:310, 700:760] *= 3
    phi[3, 100:260, 300:420] = 0
    phi[:, :40] = 0
    phi[9, 240:440] = 0
    psi = np.where(phi > 0, z*np.sqrt(phi), 0).astype(np.float32)
    psi[2, 350, 640] = np.nan
    return psi, phi


def strips(psi, phi, folder, dtype=None):
    """The field cut into stored strips. A night without weight in a strip is not stored there."""
    active = [[], []]
    for j, nights in enumerate(NIGHTS):
        for i, (a, b) in enumerate(CORES):
            slots = [k for k in range(8*j, 8*j+8) if phi[k, a:b].any()]
            path = None
            if slots:
                path = Path(folder) / f"{j}_{i}.npz"
                v20_stream.save_maps(path, mjd=np.zeros(1), nx=WIDTH, ny=b-a, pix=.5, ref=0,
                                     psi=Planes(psi[slots, a:b], dtype=dtype), phi=Planes(phi[slots, a:b], dtype=dtype))
            active[j].append(dict(core=(a, b), rect=(0, WIDTH, max(0, a-32), min(HEIGHT, b+32)), path=path,
                                  mjd=np.array([nights[k-8*j] + .8 for k in slots])))
    return active


def field_layers():
    windows = {name: (window, (.1, -.2)) for name, window in WINDOWS.items()}
    return [SimpleNamespace(windows=windows, rows=lambda: (40, 619), plan={n: (dict(mjd_obs=n+.8), None, None) for n in nights}) for nights in NIGHTS]


class StripTiles(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.folder = tempfile.TemporaryDirectory()
        psi, phi = sky()
        cls.active = strips(psi, phi, cls.folder.name)
        cls.masks = strip_tiles.StripMasks(field_layers(), CFG)
        cls.masks.update(cls.active, HEIGHT)
        cls.psi, cls.phi = psi.copy(), phi.copy()
        layer = SeasonLayer("field", np.arange(16.), cls.psi, cls.phi, 0., 0., .5, np.arange(16))
        _, cls.stats = star_mask.mask_static_residuals([layer], in_place=True, **MASK)

    @classmethod
    def tearDownClass(cls):
        cls.folder.cleanup()

    def tile(self, name):
        x0, x1, y0, y1 = WINDOWS[name]
        layer = self.masks.tile(name, self.active, lambda mjd: np.zeros(len(mjd), int))
        return layer, self.psi[:, y0:y1, x0:x1], self.phi[:, y0:y1, x0:x1]

    def test_the_sky_exercises_every_mask(self):
        self.assertGreater(min(self.stats[k] for k in ("masked_frac", "var_down_frac", "patch_masked_frac")), 0)

    def test_blocks_equal_the_masked_field(self):
        for name in WINDOWS:
            layer, psi, phi = self.tile(name)
            np.testing.assert_array_equal(layer.psi[:, :, :], psi)
            np.testing.assert_array_equal(layer.phi[:, 7:290, 500:1011], phi[:, 7:290, 500:1011])

    def test_times_and_order(self):
        layer, _, _ = self.tile("high")
        np.testing.assert_allclose(layer.mjd, np.concatenate(NIGHTS) + .8)

    def test_a_night_missing_under_a_tile_is_empty(self):
        with tempfile.TemporaryDirectory() as folder:
            psi, phi = sky()
            psi[4], phi[4] = 0, 0
            masks = strip_tiles.StripMasks(field_layers(), CFG)
            active = strips(psi, phi, folder)
            masks.update(active, HEIGHT)
            layer = masks.tile("high", active, lambda mjd: np.full(len(mjd), 2))
            np.testing.assert_allclose(layer.mjd, np.concatenate(NIGHTS) + .8)
            self.assertFalse(layer.phi[:, :, :][4].any())
            self.assertTrue(layer.phi[:, :, :][5].any())

    def test_a_strip_waits_for_the_next(self):
        masks = strip_tiles.StripMasks(field_layers(), CFG)
        masks.update([live[:3] for live in self.active], HEIGHT)
        self.assertEqual(sorted(masks.done), CORES[:2])
        self.assertFalse(masks.covers("low"))
        with self.assertRaises(ValueError):
            masks.tile("low", [live[:3] for live in self.active], np.zeros_like)
        masks.update([live[1:] for live in self.active], HEIGHT)
        self.assertEqual(sorted(masks.done), CORES[1:])

    def test_half_precision_strips(self):
        psi, phi = (m.astype(np.float16).astype(np.float32) for m in sky())
        nights, rows, columns = (np.random.default_rng(2).integers(n, size=500) for n in (16, 290, 1020))
        with tempfile.TemporaryDirectory() as folder:
            found = []
            for dtype in (np.float16, np.float32):
                Path(folder, str(dtype)).mkdir()
                active = strips(psi, phi, Path(folder, str(dtype)), dtype)
                masks = strip_tiles.StripMasks(field_layers(), CFG)
                masks.update(active, HEIGHT)
                layer = masks.tile("low", active, lambda mjd: np.zeros(len(mjd), int))
                found.append((layer.psi[:, :, :], layer.phi[nights, rows, columns]))
        for half, single in zip(*found):
            np.testing.assert_array_equal(half, single)

    def test_feed_delivers_the_same_tiles_and_deletes_strips(self):
        cores = {core: i for i, core in enumerate((a, min(a+200, HEIGHT-1)) for a in range(40, HEIGHT-1, 200))}
        psi, phi = sky()
        with tempfile.TemporaryDirectory() as folder:
            def build(layer, core):
                j, work = layers.index(layer), Path(folder, f"{layers.index(layer)}_{cores[core]}")
                work.mkdir()
                a, b = core
                v20_stream.save_maps(work/"maps.npz", mjd=np.zeros(1), nx=WIDTH, ny=b-a, pix=.5, ref=0,
                                     psi=Planes(psi[8*j:8*j+8, a:b]), phi=Planes(phi[8*j:8*j+8, a:b]))
                return dict(core=core, rect=(0, WIDTH, a, b), path=work/"maps.npz", mjd=np.array(NIGHTS[j])+.8, work=work)
            layers = field_layers()
            whole = strip_tiles.StripMasks(layers, CFG)
            every = [[build(layer, core) for core in cores] for layer in layers]
            whole.update(every, HEIGHT-1)
            season = lambda mjd: np.zeros(len(mjd), int)
            expected = {name: whole.tile(name, every, season).psi[:, :, :] for name in WINDOWS}
            for live in every:
                for part in live:
                    shutil.rmtree(part["work"])
            with strip_tiles.StripFeed(strip_tiles.StripMasks(layers, CFG), build, size=200, ahead=1) as feed:
                for name in ("low", "high"):
                    np.testing.assert_array_equal(feed.tile(name, season).psi[:, :, :], expected[name])
            self.assertLess(len(list(Path(folder).iterdir())), 2*len(cores)+1)

    def test_feed_reports_a_failed_build(self):
        def build(layer, core):
            raise OSError("disk full")
        with strip_tiles.StripFeed(strip_tiles.StripMasks(field_layers(), CFG), build) as feed:
            with self.assertRaisesRegex(RuntimeError, "could not build"):
                feed.tile("low", None)

    def test_a_tile_is_never_copied_by_accident(self):
        with self.assertRaises(TypeError):
            np.asarray(self.tile("low")[0].psi)


if __name__ == "__main__":
    unittest.main()
