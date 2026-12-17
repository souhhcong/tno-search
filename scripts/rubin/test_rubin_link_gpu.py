"""The Metal linker gives the same links as rubin_link. Needs a Metal GPU; fails without one. No data files."""
import unittest

import numpy as np

from scripts.rubin.rubin_link import Night, link as cpu_link, observer
from scripts.rubin import rubin_link_gpu
from scripts.rubin.rubin_link_gpu import link as gpu_link
from scripts.rubin.rubin_pilot import FRAME, simulate


def sky(seed: int, background: int):
    """Three movers (180, 500, 2000 AU) on seven nights plus uniform background in a 30' field."""
    rng = np.random.default_rng(seed)
    t0 = 61217.41
    ts = np.array([0., 4., 11., 15., 18., 125.6, 141.6])
    earth = observer(t0 + ts, FRAME)
    template = [Night(np.zeros((1, 2)), np.array([t]), e[None, :], np.array([0])) for t, e in zip(ts, earth)]
    movers, _ = simulate(rng, template, np.array([180, 500, 2000]), (-3652.5, observer(t0 - 3652.5, FRAME)))
    nights = []
    for day, (n, t, e) in enumerate(zip(movers, ts, earth)):
        xy = np.r_[n.xy, rng.uniform(-1800, 1800, (background, 2))]
        ids = np.r_[2**59 + np.arange(3) * 10 + day, 2**60 + day * 100000 + np.arange(background)]
        nights.append(Night(xy, np.full(len(xy), t), np.tile(e, (len(xy), 1)), ids))
    return nights


def run(link, nights, device, min_nights, near):
    return sorted((tuple(s.ids), tuple(b.ids), tuple(np.round(b.state, 12)), round(b.chi, 9))
                  for s, b in link(nights[:5], nights[5:], device=device, min_nights=min_nights, near=near))


class GpuLinkTest(unittest.TestCase):
    def test_same_links_as_cpu(self):
        small = rubin_link_gpu.SMALL
        try:
            for every_search_on_gpu in (False, True):
                rubin_link_gpu.SMALL = 0 if every_search_on_gpu else small
                for seed, background, near in ((3, 400, False), (4, 1500, False), (5, 300, True)):
                    nights = sky(seed, background)
                    for m in (3, 4):
                        want = run(cpu_link, nights, "cpu", m, near)
                        got = run(gpu_link, nights, "metal", m, near)
                        self.assertEqual(got, want, f"seed {seed}, background {background}, near {near}, "
                                                    f"min_nights {m}, all on GPU {every_search_on_gpu}")
                        if not near:
                            movers = {(int(i) - 2**59) // 10 for _, ids, _, _ in want for i in ids if int(i) < 2**60}
                            self.assertEqual(movers, {0, 1, 2})
        finally:
            rubin_link_gpu.SMALL = small

    def test_refuses_cpu(self):
        with self.assertRaises(ValueError):
            list(gpu_link(sky(3, 10)[:5], [], device="cpu"))


if __name__ == "__main__":
    unittest.main()
