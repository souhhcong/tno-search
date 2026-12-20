"""CPU-only checks for the two-layer strip scheduler and sky projection."""
from pathlib import Path
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import numpy as np

import v33_field as grid


class Streaming(unittest.TestCase):
    def test_reversed_windows_and_reuse(self):
        def layer(name, starts):
            windows = {t: ((0, 190000, y, y+95),) for t, y in zip("abc", starts)}
            return SimpleNamespace(name=name, windows=windows, rows=lambda: (0, 300),
                                   dims=(190000, 300), rect=lambda y: (0, 190000, *y))

        layers = [layer("one", [0, 70, 205]), layer("two", [76, 1, 205])]
        def build(layer, job, worker, root, truth, seed, log):
            index, core, rect = job
            work = root/layer.name/str(index)
            work.mkdir(parents=True)
            log.append((layer.name, index))
            return dict(core=core, work=work, path=None)

        def assemble(layer, tile, live):
            a, b = layer.windows[tile][0][2:]
            rows = [y for s in live if s["work"].is_dir() for y in range(*s["core"]) if a<=y<b]
            self.assertEqual(rows, list(range(a,b)))
            return layer.name, tile

        def visit(tile, maps, reload):
            self.assertEqual(maps, ("one", "two"))
            self.assertEqual(reload(), [("one", tile), ("two", tile)])
            return {}

        with tempfile.TemporaryDirectory() as root, patch.object(grid,"build",build), patch.object(grid,"assemble",assemble):
            result = grid.stream(layers, "cba", None, root, visit)
            self.assertEqual(list(Path(root).iterdir()), [])
        self.assertEqual(list(result["tiles"]), list("abc"))
        self.assertCountEqual(result["strips"], [(l.name,i) for l in layers for i,*_ in grid.schedule(l,"abc")])

    def test_projection(self):
        from v21_compare import transport
        local, centre = (359.7, -42.), (0.45, -43.)
        project = transport(local, centre)
        xy, v = np.array([215., -196.]), np.array([.031, -.105])
        e, n = project(xy)
        ve, vn = (project(xy+v)-project(xy-v))/2
        c, = grid.localize([dict(e0=e, n0=n, ve=ve, vn=vn)], local, centre)
        np.testing.assert_allclose([c[k] for k in ("e0","n0","ve","vn")], [*xy,*v], atol=1e-8, rtol=0)


if __name__ == "__main__":
    unittest.main()
