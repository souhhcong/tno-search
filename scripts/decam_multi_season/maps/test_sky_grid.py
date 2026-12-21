"""Synthetic checks of the geometry shared by a field and its tiles."""
import unittest

import numpy as np

from sky_grid import PIX, grid, layout, localize, to_local, transport, window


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


class LocalOffsets(unittest.TestCase):
    def test_to_local_inverts_transport(self):
        local, shared = (55.1, -28.4), (54.27, -29.1)
        en = np.array([[0., 0.], [280., -275.], [-1200., 900.]])
        project = transport(local, shared)
        np.testing.assert_allclose(to_local(project, project(en)), en, atol=1e-6)

    def test_localize_restores_position_and_velocity(self):
        local, centre = (359.7, -42.), (0.45, -43.)
        project = transport(local, centre)
        xy, v = np.array([215., -196.]), np.array([.031, -.105])
        e, n = project(xy)
        ve, vn = (project(xy+v)-project(xy-v))/2
        c, = localize([dict(e0=e, n0=n, ve=ve, vn=vn)], local, centre)
        np.testing.assert_allclose([c[k] for k in ("e0", "n0", "ve", "vn")], [*xy, *v], atol=1e-8, rtol=0)


if __name__ == "__main__":
    unittest.main()
