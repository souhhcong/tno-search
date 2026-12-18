"""CPU tests for the exact v17_fast speed-ups: map handoff, in-place masking and indexed shuffles."""
from __future__ import annotations

import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

import numpy as np
sys.path.insert(0, str(next(p for p in Path(__file__).resolve().parents if p.name == "scripts")))
import codepaths  # noqa: E402

codepaths.add()

from decam_multi_season import v17_maps  # noqa: E402


class TestPyramidLayout(unittest.TestCase):
    def test_full_and_partial_blocks_are_bijective(self):
        # Exercise the actual integer address function without requiring a GPU.
        source = Path(__file__).with_name("v17_metal.metal").read_text()
        start = source.index("inline uint pyramid_index(")
        body = source[start:source.index("\n}", start) + 2]
        probe = "typedef unsigned int uint;\nstatic " + body + """
        int main(void) {
            for (uint h = 1; h <= 35; h++) for (uint w = 1; w <= 35; w++) {
                unsigned char seen[35 * 35] = {0};
                for (uint y = 0; y < h; y++) for (uint x = 0; x < w; x++) {
                    uint i = pyramid_index(x, y, w, h);
                    if (i >= w * h || seen[i]++) return 1;
                }
            }
            return 0;
        }
        """
        with tempfile.TemporaryDirectory() as folder:
            exe = Path(folder) / "layout"
            subprocess.run(["cc", "-x", "c", "-", "-o", str(exe)], input=probe, text=True, check=True)
            subprocess.run([str(exe)], check=True)


class TestReadNpz(unittest.TestCase):
    def arrays(self):
        rng = np.random.default_rng(7)
        return dict(
            mjd=rng.uniform(57000, 58000, 5),
            psi=rng.normal(size=(5, 17, 23)).astype(np.float32),
            phi=np.asfortranarray(rng.uniform(size=(3, 4)).astype(np.float32)),
            nx=np.int64(23), pix=0.263, ref=57500.5, empty=np.zeros((0, 3), np.float32),
            flag=np.array([True, False]), ints=np.arange(6, dtype=np.int16).reshape(2, 3),
        )

    def check(self, path, mmap):
        got = v17_maps.read_npz(path, mmap=mmap)
        with np.load(path) as z:
            self.assertEqual(sorted(got), sorted(z.files))
            for k in z.files:
                want = z[k]
                self.assertEqual(got[k].dtype, want.dtype, k)
                self.assertEqual(got[k].shape, want.shape, k)
                self.assertEqual(np.isfortran(got[k]), np.isfortran(want), k)
                self.assertEqual(np.asarray(got[k]).tobytes("A"), want.tobytes("A"), k)

    def test_same_bytes_as_np_load(self):
        with tempfile.TemporaryDirectory() as d:
            plain, packed = Path(d) / "a.npz", Path(d) / "b.npz"
            np.savez(plain, **self.arrays())
            np.savez_compressed(packed, **self.arrays())
            for path in (plain, packed):
                for mmap in (False, True):
                    self.check(path, mmap)

    def test_arrays_are_writable_and_independent(self):
        with tempfile.TemporaryDirectory() as d:
            path = Path(d) / "a.npz"
            np.savez(path, **self.arrays())
            got = v17_maps.read_npz(path)
            self.assertTrue(got["psi"].flags.writeable and got["psi"].flags.owndata)
            got["psi"][:] = 0
            self.assertFalse(np.all(v17_maps.read_npz(path)["psi"] == 0))
            self.assertFalse(v17_maps.read_npz(path, mmap=True)["psi"].flags.writeable)

    def test_truncated_file_raises(self):
        with tempfile.TemporaryDirectory() as d:
            path = Path(d) / "a.npz"
            np.savez(path, **self.arrays())
            data = path.read_bytes()
            # Keep the central directory, cut the data of the first member short.
            with self.assertRaises(Exception):
                path.write_bytes(data[:200])
                v17_maps.read_npz(path)

    def test_load_layers_matches_reference_loader(self):
        from decam_multi_season import validate_v17

        rng = np.random.default_rng(3)
        with tempfile.TemporaryDirectory() as d:
            paths = {}
            for name, n in (("2016", 4), ("15_17", 6)):
                paths[name] = Path(d) / f"{name}.npz"
                np.savez(paths[name], mjd=np.sort(rng.uniform(57300, 57800, n)),
                         psi=rng.normal(size=(n, 9, 11)).astype(np.float32),
                         phi=rng.uniform(size=(n, 9, 11)).astype(np.float32), nx=11, ny=9, pix=0.263, ref=57500.)
            old_layers = validate_v17.t5.LAYERS
            try:
                validate_v17.t5.LAYERS = ["2016", "15_17"]
                want = validate_v17._load_layers_from_paths(paths)
            finally:
                validate_v17.t5.LAYERS = old_layers
            got = v17_maps.load_layers(paths, ["2016", "15_17"])
            for a, b in zip(got, want, strict=True):
                self.assertEqual((a.name, a.pix, a.origin_e, a.origin_n), (b.name, b.pix, b.origin_e, b.origin_n))
                for k in ("mjd", "psi", "phi", "season_ids"):
                    x, y = getattr(a, k), getattr(b, k)
                    self.assertEqual((x.dtype, x.shape), (y.dtype, y.shape))
                    self.assertEqual(x.tobytes(), y.tobytes())


class TestNightIndexed(unittest.TestCase):
    """A shuffled 2016 layer is read by Metal through the order and copied only on request."""

    def test_copy_matches_fancy_index_and_refuses_silent_copies(self):
        from decam_multi_season.v17_search import NightIndexed

        src = np.arange(2 * 3 * 4, dtype=np.float32).reshape(2, 3, 4)
        x = NightIndexed(src, [1, 0])
        self.assertEqual((x.shape, x.order.tolist()), ((2, 3, 4), [1, 0]))
        np.testing.assert_array_equal(x.copy(), src[[1, 0]])
        self.assertFalse(np.shares_memory(x.copy(), src))
        with self.assertRaises(TypeError):
            np.asarray(x)



class TestMaskInPlace(unittest.TestCase):
    """Masking the loaded maps themselves gives the bytes the copying mask gives."""

    def test_in_place_matches_copy(self):
        from decam_multi_season.v13_multiseason import SeasonLayer
        from decam_multi_season.v17_clean import mask_static_residuals

        rng = np.random.default_rng(11)
        layers = []
        for i, (n, h, w, oe, on) in enumerate([(6, 50, 60, 0.0, 0.0), (5, 54, 58, 1.0, -0.5), (7, 48, 64, -1.5, 1.0)]):
            psi = rng.normal(size=(n, h, w)).astype(np.float32)
            phi = rng.uniform(0.5, 2.0, size=(n, h, w)).astype(np.float32)
            psi[:, 20, 25] += 9.0 * np.sqrt(phi[:, 20, 25])  # a static residual on every night
            psi[: n // 2, 30:33, 40] += 5.0
            phi[1, 5:9, 5:9] = 0
            mjd = 57000.0 + 365.0 * i + np.arange(n, dtype=np.float64)
            layers.append(SeasonLayer(f"L{i}", mjd, psi, phi, oe, on, 0.5, np.full(n, i, np.int32)))
        how = dict(z_thr=3.5, dilate_px=1, var_slack=1.8)
        want, stats = mask_static_residuals(layers, **how)
        mine = [SeasonLayer(L.name, L.mjd, L.psi.copy(), L.phi.copy(), L.origin_e, L.origin_n, L.pix, L.season_ids)
                for L in layers]
        got, stats2 = mask_static_residuals(mine, **how, in_place=True)
        self.assertEqual(stats, stats2)
        self.assertGreater(stats["masked_frac"], 0)
        for a, b, m in zip(want, got, mine, strict=True):
            self.assertIs(b.psi, m.psi)
            self.assertEqual(a.psi.tobytes(), b.psi.tobytes())
            self.assertEqual(a.phi.tobytes(), b.phi.tobytes())
        with self.assertRaises(ValueError):
            ro = layers[0].psi.copy()
            ro.flags.writeable = False
            mask_static_residuals([SeasonLayer("x", layers[0].mjd, ro, layers[0].phi, 0, 0, .5, layers[0].season_ids)],
                                  **how, in_place=True)


class TestFastSearchMaps(unittest.TestCase):
    """night.search(fast=True) masks the loaded maps in place and reads the clean maps again only for cutouts."""

    def run_search(self, scores):
        from types import SimpleNamespace
        from unittest.mock import patch
        from decam_multi_season import multiseason_search_v17 as night

        events = []

        def load_fast(paths):
            layers = [SimpleNamespace(name="2016", mjd=np.array([1.0, 2.0]))]
            events.append(("load", layers))
            return layers

        def mask(layers, in_place=False, **how):
            events.append(("mask", in_place))
            return layers, {"masked_frac": 0.0}

        def look(c, layers, png):
            events.append(("look", layers))
            return {"score": c["score"]}

        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            with patch.object(night, "use", lambda *a, **k: setattr(night.t5, "ROOT", root)), \
                    patch.object(night, "build_maps", return_value={"2016": root / "x.npz"}), \
                    patch.object(night, "load_fast", side_effect=load_fast), \
                    patch.object(night, "mask_static_residuals", side_effect=mask), \
                    patch.object(night.t5, "layer_perms", return_value=[]), \
                    patch.object(night, "fast_search", return_value=([{"score": x} for x in scores], 7.0, {})), \
                    patch.object(night, "merge", side_effect=lambda cands, mjd: cands), \
                    patch.object(night, "look", side_effect=look), \
                    patch.object(night.v17_maps, "unlink_maps") as unlink:
                res = night.search({"field": "e1", "tile": "t"}, fast=True)
            unlink.assert_called_once()
        return res, events

    def test_clean_maps_are_read_again_only_for_cutouts(self):
        res, events = self.run_search([8.0, 6.0])
        self.assertEqual([e[0] for e in events], ["load", "mask", "load", "look"])
        self.assertTrue(events[1][1])
        self.assertIsNot(events[3][1], events[0][1])
        self.assertIs(events[3][1], events[2][1])
        self.assertEqual(res["found"], [{"score": 8.0}])

    def test_nothing_passed_reads_nothing_more(self):
        res, events = self.run_search([6.0])
        self.assertEqual([e[0] for e in events], ["load", "mask"])
        self.assertEqual(res["found"], [])


if __name__ == "__main__":
    unittest.main()
