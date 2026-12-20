"""Synthetic geometry and input checks for the shared projection experiment."""
import json
from pathlib import Path
import tempfile
import unittest

import numpy as np

from v21_grid import PIX, grid, layout, union_plan, window
from v21_compare import read_window, transport


class SharedGeometry(unittest.TestCase):
    def test_cropped_sky(self):
        centres = [(48.01, -31.01), (48.22, -31.06)]
        shared, pad = layout(centres)
        for local in centres:
            for shape in ((2640, 1840), (5000, 3800)):
                w, h = shape
                big = np.array(shape) + 2*pad
                (ys, xs), origin = window(shared, big, local, shape)
                self.assertEqual((xs.stop-xs.start, ys.stop-ys.start), shape)
                self.assertLessEqual(np.max(abs(origin)), PIX/2)
                xy = np.array([[0., 0.], [w-1, h-1], [w/2-.5, h/2-.5], [117.3, 432.1]])
                en = (xy - (np.array(shape)-1)/2) * [-PIX, PIX]
                target = transport(local, shared)(en)
                world = grid(local, shape).all_pix2world(xy, 0)
                pixels = grid(shared, big).all_world2pix(world, 0)
                actual = (pixels-[xs.start, ys.start]-(np.array(shape)-1)/2)*[-PIX, PIX]+origin
                np.testing.assert_allclose(target, actual, rtol=0, atol=1e-7)

    def test_reject_truncated(self):
        with self.assertRaises(ValueError):
            window((48., -31.), (400, 400), (48.2, -31.), (400, 400))


class JointInputs(unittest.TestCase):
    def test_read_window(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "cube.npy"
            data = np.arange(3*337*39, dtype=np.float32).reshape(3, 337, 39)
            np.save(path, data)
            mapped = np.load(path, mmap_mode="r")
            sl = slice(8, 301), slice(5, 35)
            for a in (mapped, mapped[1:], data):
                part = read_window(a, sl)
                self.assertTrue(part.flags.c_contiguous and part.flags.writeable)
                np.testing.assert_array_equal(part, a[:, 8:301, 5:35])

    def test_unique_pairs_and_conflicts(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            a, b = root/"a", root/"b"
            for folder, chips in ((a, [[1, "A"]]), (b, [[1, "A"], [2, "B"]])):
                folder.mkdir()
                (folder/"plan.json").write_text(json.dumps([["exp", {}, {}, chips]]))
                for _, chip in chips:
                    for kind in ("img", "dqm"):
                        path = root/f"exp_{chip}_{kind}.fits"
                        path.touch()
                        (folder/path.name).symlink_to(path)
            self.assertEqual(union_plan([a, b], root/"ok"), 2)
            self.assertEqual(len(list((root/"ok").glob("*.fits"))), 4)
            (b/"plan.json").write_text(json.dumps([["exp", {"changed": True}, {}, [[1, "A"]]]]))
            with self.assertRaises(ValueError):
                union_plan([a, b], root/"bad")


if __name__ == "__main__":
    unittest.main()
