"""unlinked_search and extend_arc on made-up groups: objects seen on some nights among groups that belong to nothing."""
import math
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import numpy as np

from scripts.common.orbits import MU, integrate_gravity
from scripts.hsc import extend_arc as E, unlinked_search as U
from scripts.planet_x2.ssp_bright import observer_xyz

NIGHTS = [57600.3, 57610.3, 57630.3, 57960.3]
DISTANCES = [35.0, 42.0, 60.0, 120.0]


def made_up() -> tuple[np.ndarray, list[str]]:
    """Detections (MJD, RA, Dec, magnitude, group) and the group names: junk, then each object on every night."""
    rng, rows, names = np.random.default_rng(4), [], []
    times = lambda n: n + np.array([0, .02, .05])
    def add(t, ra, dec, name):
        rows.append(np.c_[t, ra + rng.normal(0, .08, 3) / 3600, dec + rng.normal(0, .08, 3) / 3600, np.full(3, 24.), np.full(3, len(names))])
        names.append(name)
    for night in NIGHTS:
        for i in range(60):
            t = times(night)
            speed = rng.uniform(-3, 3, 2) / 3600 * 24 * (t - t[0])[:, None]
            add(t, 350 + rng.uniform(-1, 1) + speed[:, 0], rng.uniform(-1, 1) + speed[:, 1], f"junk{len(names)}")
    ref = NIGHTS[0]
    eye = observer_xyz(np.array([ref]))[0][0]
    for i, r in enumerate(DISTANCES):
        r0 = eye + r * U.D.unit(350 + .4 * i - .6, .2 * i - .3)[0]
        way = rng.normal(size=3)
        v0 = way / np.linalg.norm(way) * math.sqrt(MU / r)
        for night in NIGHTS:
            t = times(night)
            add(t, *integrate_gravity(r0, v0, ref, t, observer_xyz(t)[0]), f"obj{i}")
    return np.concatenate(rows), names


class Unlinked(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.home = tempfile.TemporaryDirectory()
        cls.addClassCleanup(cls.home.cleanup)
        out = patch.object(U, "OUT", Path(cls.home.name))
        out.start()
        cls.addClassCleanup(out.stop)
        rows, names = made_up()
        np.savez(U.OUT / "groups.npz", rows=rows, names=np.array(names), bands=np.array(["r"] * len(names)))
        np.savez(U.OUT / "all_groups.npz", rows=rows[:, :3], size=np.full(len(names), 3), name=np.array(names), station=np.array(["T09"] * len(names)))
        cls.g = U.load()
        cls.links = U.search(cls.g, U.patches(cls.g))
        for x in cls.links:
            x["names"] = [str(cls.g["names"][i]) for i in x["groups"]]
            x["mjd"] = [float(cls.g["all"][i, 3]) for i in x["groups"]]

    def test_links_every_object_and_no_junk(self):
        self.assertEqual(sorted({n for x in self.links for n in x["names"]}), [f"obj{i}" for i in range(4)])
        self.assertEqual([x["nights"] for x in self.links], [3] * 4)

    def test_extension_finds_the_next_year_and_the_distance(self):
        for x in self.links:
            got = E.follow((x, 0.0))
            i = int(x["names"][0][3:])
            self.assertEqual([a[0] for a in got["added"]], [f"obj{i}"])
            self.assertLess(abs(got["orbit"]["r"] / DISTANCES[i] - 1), .03)

    def test_extension_ignores_a_shifted_sky(self):
        self.assertEqual(sum(len(E.follow((x, E.SHIFT))["added"]) for x in self.links), 0)

    def test_reads_an_mpc_line(self):
        line = "     K086028*%C2026 02 19.47513012 25 28.223+05 50 43.19         25.1 rW     T09"
        mjd, ra, dec, mag = U.detection(line)
        self.assertAlmostEqual(mjd, 61090.47513, 4)
        self.assertAlmostEqual(ra, 186.36760, 4)
        self.assertAlmostEqual(dec, 5.84533, 4)
        self.assertEqual(mag, 25.1)


if __name__ == "__main__":
    unittest.main()
