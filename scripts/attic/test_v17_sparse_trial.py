"""Small CPU checks of the exploratory sparse replay."""
import unittest

import numpy as np

from v17_sparse_trial import replay


class Replay(unittest.TestCase):
    def test_shuffled_path_and_cap(self):
        psi = np.zeros((3, 11, 11), np.float32)
        phi = np.ones_like(psi)
        offsets = np.array([[[0, 0, 0], [0, 0, 0]], [[-1, 0, 1], [0, 1, 0]]])
        order = np.array([2, 0, 1])
        psi[order, [4, 6, 4], [4, 6, 8]] = [100, 3, 2]
        x, y, score, track = replay(psi, phi, offsets, np.array([[0, 1]]), np.array([2]), np.array([3]), 2, 4, order)
        self.assertEqual((x[0], y[0], track[0]), (3, 2, 1))
        self.assertAlmostEqual(float(score[0]), 9 / np.sqrt(3), places=5)

    def test_invalid_samples_and_off_image_are_ignored(self):
        psi = np.zeros((4, 7, 7), np.float32)
        phi = np.ones_like(psi)
        offsets = np.array([[[0, -3, 0, 0], [0, 0, 0, 0]]])
        psi[:, 0, 0] = [2, 4, np.nan, 3]
        phi[3] = 0
        x, y, score, _ = replay(psi, phi, offsets, np.array([[0]]), np.array([0]), np.array([0]), 2, 4, None)
        self.assertEqual((x[0], y[0], score[0]), (0, 0, 2))


if __name__ == "__main__":
    unittest.main()
