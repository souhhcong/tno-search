"""v18 must follow a near object that moves toward or away from us. Needs the GPU, and fails without it."""

import unittest
from dataclasses import replace

import numpy as np
import sys
from pathlib import Path
sys.path.insert(0, str(next(p for p in Path(__file__).resolve().parents if p.name == "scripts")))
import codepaths; codepaths.add()  # noqa: E401,E402

from decam_multi_season import path_check as pc
from decam_multi_season.v13_multiseason import SeasonLayer, _season_id_from_mjd
from decam_multi_season.v17_search import ControlBatch, s2_common, search_v17
from decam_multi_season.v18_gpu import link
from decam_multi_season.v18_search import ARC, V18Config, earth_parts, mask_settings, path, refit, search_v18, unmasked

PIX, HALF = 1.0, 900
TRUE = dict(e0=20.0, n0=-30.0, dist_au=200.0, ve=-0.5, vn=0.3)


def sky(w: float) -> list[SeasonLayer]:
    """Noise-free maps of one object, 2 sigma on each of 27 nights."""
    season = _season_id_from_mjd(pc.NIGHTS)
    layers = []
    for name, seasons in (("2016", (2,)), ("15_17", (1, 3)), ("14_18", (0, 4))):
        mjd = pc.NIGHTS[np.isin(season, seasons)]
        psi = np.zeros((len(mjd), 2 * HALF, 2 * HALF), np.float32)
        for k, (e, n) in enumerate(path(TRUE | dict(w=w), mjd, pc.REF, *pc.TILE)):
            x, y = HALF - 0.5 - e / PIX, HALF - 0.5 + n / PIX
            iy, ix = np.mgrid[int(y) - 6 : int(y) + 8, int(x) - 6 : int(x) + 8]
            psi[k, iy, ix] = 2.0 * np.exp(-((ix - x) ** 2 + (iy - y) ** 2) * PIX**2 / (4 * pc.SIGMA**2))
        layers.append(SeasonLayer(name=name, mjd=mjd, psi=psi, phi=np.ones_like(psi), origin_e=0.0, origin_n=0.0, pix=PIX, season_ids=_season_id_from_mjd(mjd)))
    return layers


class TestV18(unittest.TestCase):
    def test_masked_maps_are_not_masked_again(self):
        cfg = V18Config()
        self.assertEqual(mask_settings(cfg), dict(z_thr=cfg.v17.static_z_thr, dilate_px=1, var_slack=1.8))
        self.assertIsNone(mask_settings(unmasked(cfg)))
        self.assertEqual(replace(unmasked(cfg), v17=cfg.v17), cfg)

    def test_links_and_refits_an_object_moving_away(self):
        escape = float(s2_common.ESCAPE)
        for u in (-0.7, 0.7):
            w = u * escape * (1.0 / 200.0) ** 1.5 / ARC
            layers = sky(w)
            mjd = np.concatenate([L.mjd for L in layers])
            nights = dict(dt=mjd - pc.REF, earth=earth_parts(mjd, pc.REF, *pc.TILE), season=np.concatenate([L.season_ids for L in layers]),
                          layer=np.repeat([0, 1, 2], [len(L.mjd) for L in layers]), night=np.concatenate([np.arange(len(L.mjd)) for L in layers]))
            par = -nights["earth"][:, :2] * ARC
            m = nights["layer"] == 0
            slope = nights["dt"][m] @ par[m] / (nights["dt"][m] ** 2).sum()
            size = np.linalg.norm(slope)
            along = slope / size
            across = np.array([-along[1], along[0]])
            v = np.array([TRUE["ve"], TRUE["vn"]]) + slope / TRUE["dist_au"]
            flat, right = link(np.array([[TRUE["e0"], TRUE["n0"], v @ along, v @ across]]), [(0.0, 1.0, 0.0), (u, 0.85, 0.0)], s_hat=along,
                               p_hat=across, slope_norm=size, escape=escape, inv_min=1 / 2000, inv_max=1 / 180, dt=nights["dt"], par=par,
                               eu=nights["earth"][:, 2], season=nights["season"], layer=nights["layer"], night=nights["night"],
                               psi=[L.psi for L in layers], phi=[L.phi for L in layers], origin=np.zeros((3, 2)), pix=np.full(3, PIX), cap=4.0,
                               min_seas=2, min_nights_2s=8, pen_2s=0.0, dist_pen_k=0.0)
            full = 0.0  # the score along the true path on these maps, whose 1 arcsec pixels cost some signal
            for L in layers:
                e, n = path(TRUE | dict(w=w), L.mjd, pc.REF, *pc.TILE).T
                full += L.psi[np.arange(len(e)), np.rint(HALF - 0.5 + n / PIX).astype(int), np.rint(HALF - 0.5 - e / PIX).astype(int)].sum()
            full /= np.sqrt(len(mjd))
            self.assertGreater(right["score"][0], 0.85 * full)
            self.assertLess(flat["score"][0], 0.9 * right["score"][0])  # v17's assumption, with the exact path otherwise
            c = dict(score=float(right["score"][0]), e0=float(right["e0"][0]), n0=float(right["n0"][0]), dist_au=1 / float(right["inv_d"][0]),
                     ve=float(right["ve"][0]), vn=float(right["vn"][0]), w=0.8 * w)
            got = refit([c], layers, V18Config(), nights, (-300.0, 300.0), (-300.0, 300.0), 180.0, 2000.0)[0]
            self.assertGreater(got["raw_score"] + 0.12 * np.log(2000.0 / got["dist_au"]), 0.9 * full)  # 1 arcsec pixels; real maps have 0.5
            miss = np.hypot(*(path(got, mjd, pc.REF, *pc.TILE) - path(TRUE | dict(w=w), mjd, pc.REF, *pc.TILE)).T)
            self.assertLess(np.median(miss), 0.7)

    def test_shuffling_by_index_equals_shuffling_the_maps(self):
        """Control runs reorder the nights through an index. Copies in that order must give the same candidates."""
        rng = np.random.default_rng(5)
        layers = [replace(L, psi=1.9 * L.psi + rng.normal(size=L.psi.shape).astype(np.float32)) for L in sky(0.0)]  # bright, as the seed scan reads every second 1 arcsec pixel
        order = [[1, 0, *range(2, len(L.mjd))] for L in layers]  # two nights swapped, so the object is still found
        copies = [replace(L, psi=L.psi[p], phi=L.phi[p]) for L, p in zip(layers, order)]
        where = dict(tile_ra=pc.TILE[0], tile_dec=pc.TILE[1], ref_mjd=pc.REF, box_e=(-150.0, 150.0), box_n=(-150.0, 150.0), d_min=180.0)
        cfg = V18Config(speeds=(0.0, 0.7))
        cfg = replace(cfg, v17=replace(cfg.v17, static_mask=False))
        for search, c in ((lambda m, **k: search_v18(m, cfg, **k), "v18"), (lambda m, **k: search_v17(m, cfg=cfg.v17, **k), "v17")):
            found = search(layers, order=order, **where)
            self.assertGreater(len(found), 0, c)
            self.assertEqual(found, search(copies, **where), c)
            unshuffled = search(layers, **where)
            self.assertNotEqual(found, unshuffled, c)
            if c == "v17":
                with ControlBatch(layers) as batch:
                    self.assertEqual(found, search(layers, order=order, batch=batch, **where))
                    self.assertEqual(unshuffled, search(layers, batch=batch, **where))
                    # An intervening search overwrites the native pyramid with different maps.
                    self.assertEqual(found, search(copies, **where))
                    self.assertEqual(unshuffled, search(layers, batch=batch, **where))
        with self.assertRaises(ValueError):
            search_v18(layers, cfg, order=[order[0], order[1], order[2][:-1]], **where)


if __name__ == "__main__":
    unittest.main()
