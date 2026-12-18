"""v17_fast on Metal: the anchor scan reads shuffled nights through the order, and wrappers live only per batch.
Needs the GPU, and fails without it."""

import unittest
from dataclasses import replace

import numpy as np
import sys
from pathlib import Path
sys.path.insert(0, str(next(p for p in Path(__file__).resolve().parents if p.name == "scripts")))
import codepaths; codepaths.add()  # noqa: E401,E402

from decam_multi_season import path_check as pc
from decam_multi_season.v17_search import ControlBatch, V17Config, search_v17
from test_v18 import sky

WHERE = dict(tile_ra=pc.TILE[0], tile_dec=pc.TILE[1], ref_mjd=pc.REF, box_e=(-150.0, 150.0), box_n=(-150.0, 150.0),
             d_min=180.0)


class TestV17FastGpu(unittest.TestCase):
    def test_template_inputs(self):
        from decam_multi_season.v17_template import Template
        from v16_process import Median

        direct, stacked = Template(), Median()
        rng = np.random.default_rng(43)
        for shape, depth in [((5, 7), 1), ((151, 173), 8), ((512, 513), 17), ((256, 256), 32)]:
            images = [rng.standard_normal(shape, dtype=np.float32) for _ in range(depth)]
            for a in images:
                a[rng.random(shape) < 0.3] = np.nan
                a[0, :3] = [np.nan, 0.0, -0.0]
            self.assertEqual(direct(images).tobytes(), stacked(np.stack(images)).tobytes())
        with self.assertRaises(ValueError):
            direct(images + images)
        with self.assertRaises(ValueError):
            direct([images[0].T])

    def test_batched_shuffles_match_copies(self):
        rng = np.random.default_rng(8)
        layers = [replace(L, psi=1.9 * L.psi + rng.normal(size=L.psi.shape).astype(np.float32)) for L in sky(0.0)]
        orders = [
            [[1, 0, *range(2, len(L.mjd))] for L in layers],  # the object is still found
            [rng.permutation(len(L.mjd)).tolist() for L in layers],
            [rng.permutation(len(L.mjd)).tolist() for L in layers],
        ]
        cfg = replace(V17Config(), static_mask=False)
        want = {}
        for i, order in enumerate(orders):
            copies = [replace(L, psi=L.psi[p], phi=L.phi[p]) for L, p in zip(layers, order)]
            for anti in (False, True):
                want[i, anti] = search_v17(copies, cfg, anti_parallax=anti, **WHERE)
        self.assertGreater(len(want[0, False]), 0)
        self.assertNotEqual(want[1, False], want[2, False])
        for _ in range(2):  # a second batch on the same arrays gets a new serial
            with ControlBatch(layers) as batch:
                for (i, anti), found in want.items():
                    got = search_v17(layers, cfg, anti_parallax=anti, order=orders[i], batch=batch, **WHERE)
                    self.assertEqual(got, found, (i, anti))
                # An unbatched search in between, on other arrays, then the batch again.
                self.assertEqual(search_v17(layers, cfg, order=orders[2], **WHERE), want[2, False])
                self.assertEqual(search_v17(layers, cfg, order=orders[1], batch=batch, **WHERE), want[1, False])
        # The same addresses with new contents, in a new batch, are rewrapped and read afresh.
        for L in layers:
            L.psi[...] = L.psi[::-1]
        flipped = [replace(L, psi=L.psi[p], phi=L.phi[p]) for L, p in zip(layers, orders[1])]
        with ControlBatch(layers) as batch:
            self.assertEqual(search_v17(layers, cfg, order=orders[1], batch=batch, **WHERE),
                             search_v17(flipped, cfg, **WHERE))


if __name__ == "__main__":
    unittest.main()
