"""Cross-season doublet seeding and 5-night follow-up selection.

    .venv/bin/python -B -m unittest scripts.south.test_doublets
"""
import ctypes as ct
import unittest
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np
import pandas as pd

from scripts.common.orbits import integrate_gravity
from scripts.common.rubin_orbit import site_position
from scripts.rubin.season_search import unit
from scripts.south import doublets as D2
from scripts.south import pictures as P
from scripts.south import recovery as R
from scripts.south import search as L
from scripts.south import simulation as M
from scripts.south.catalogue import PILOT
from scripts.south.leads import DIFFERENT, SAME_OBJECT, UNSETTLED

PATCH = PILOT[0]
# Two nights in each of three seasons: NO three nights fall inside 200 days.
SPLIT_DAYS = np.array([0.1, 10.2, 365.1, 375.2, 730.1, 740.2]) + 57500


def make_sky(days: np.ndarray = SPLIT_DAYS, slide: bool = False, inward: float = 0.3, prograde: bool = False) -> L.Sky:
    rng = np.random.default_rng(7)
    place = [site_position("W84", t) for t in days]
    tdb, xyz = np.array([float(t) for t, _ in place]), np.array([x for _, x in place])
    rows = []
    for body, (distance, dra, ddec) in enumerate(((40, -1.2, 0.8), (60, 1.0, 1.0), (90, 0.0, -1.2), (130, 1.2, -0.5))):
        start = xyz[0] + distance * unit(np.array([PATCH.ra + dra]), np.array([PATCH.dec + ddec]))[0]
        speed = np.cross(M.POLE, start) if prograde else np.cross(start, [0.0, 0.0, 1.0])
        speed *= 0.9 * np.sqrt(L.MU / np.linalg.norm(start)) / np.linalg.norm(speed)
        speed -= inward * np.sqrt(L.MU / np.linalg.norm(start)) * start / np.linalg.norm(start)
        ra, dec = integrate_gravity(start, speed, tdb[0], tdb, xyz)
        for i in range(len(days)):
            rows.append(dict(
                ra=ra[i] + rng.normal(0, M.SCATTER) / 3600 / np.cos(np.radians(dec[i])),
                dec=dec[i] + rng.normal(0, M.SCATTER) / 3600,
                tdb=tdb[i], tai=days[i], night=int(np.floor(days[i] - 0.5)),
                ox=xyz[i, 0], oy=xyz[i, 1], oz=xyz[i, 2],
                body=body, mag_auto=21.8, magerr_auto=0.1, filter="r",
            ))
    s = L.Sky(pd.DataFrame(rows), PATCH)
    return s.slid(rng) if slide else s


def pure_bodies(s: L.Sky, rows: np.ndarray) -> set[int]:
    if not len(rows):
        return set()
    bs = s.d.body.values[rows]
    pure = (bs >= 0).all(axis=1) & (bs == bs[:, :1]).all(axis=1)
    return set(bs[pure, 0].astype(int).tolist())


class Doublets(unittest.TestCase):
    def test_first_quad_and_state_survive_across_groups(self):
        rng = np.random.default_rng(331)
        data = np.empty(10000, D2._HLQUAD_DTYPE)
        data["rows"] = rng.integers(0, 1_000_000, (10000, 4))
        data["rows"][0] = 0
        data["rows"][6000:] = data["rows"][:4000]
        data["state"] = rng.normal(size=(10000, 6))
        first = L.first_of_each(data["rows"])
        rows, states = D2._unique_quads(np.split(data, [0, 3000, 7011]))
        self.assertEqual(rows.dtype, np.int64)
        np.testing.assert_array_equal(rows, data["rows"][first])
        np.testing.assert_array_equal(states, data["state"][first])

    def test_hl_seen_matches_hl_first(self):
        rng = np.random.default_rng(332)
        data = np.empty(10000, D2._HLQUAD_DTYPE)
        data["rows"] = rng.integers(0, 1_000_000, (10000, 4))
        data["rows"][0] = 0
        data["rows"][5000] = 0
        data["rows"][6000:] = data["rows"][:4000]
        data["state"] = rng.normal(size=(10000, 6))
        first = L.first_of_each(data["rows"])
        exp_rows, exp_states = D2._unique_quads(np.split(data, [0, 3000, 7011]))
        lib = D2._library()
        weights = np.random.default_rng(0).integers(1, 2 ** 63, 4, dtype="u8") | np.uint64(1)
        seen = lib.hl_seen_new(weights.ctypes.data_as(ct.POINTER(ct.c_uint64)), 16)
        self.assertTrue(seen)
        kept_chunks = []
        try:
            for chunk in np.split(data, [0, 13, 3000, 5001, 7011, 9999]):
                if not len(chunk):
                    continue
                keep = np.empty(len(chunk), dtype=np.uint8)
                self.assertEqual(
                    lib.hl_seen_filter(seen, chunk.ctypes.data, len(chunk), keep.ctypes.data_as(ct.POINTER(ct.c_uint8))),
                    1,
                )
                kept_chunks.append(chunk[keep.view(bool)])
        finally:
            lib.hl_seen_free(seen)
        got = np.concatenate(kept_chunks)
        np.testing.assert_array_equal(got["rows"].astype(np.int64), data["rows"][first])
        np.testing.assert_array_equal(got["state"].astype(np.float64), data["state"][first])
        np.testing.assert_array_equal(got["rows"].astype(np.int64), exp_rows)
        np.testing.assert_array_equal(got["state"].astype(np.float64), exp_states)


    def test_compact_grid_retries_without_losing_any_quads(self):
        s = make_sky()
        # Repeated copies force dense velocity bins and more than one output per group.
        dense = L.Sky(pd.concat([s.d] * 8, ignore_index=True), PATCH)
        expected = D2.quads(dense, mag_fn=L.brightness, workers=1)
        self.assertGreater(expected[3]["lin_ok"], 100)
        with patch.object(D2, "MAX_OUT_PER_G", 1):
            actual = D2.quads(dense, mag_fn=L.brightness, workers=2)
        self.assertEqual(expected[2:], actual[2:])
        self.assertEqual(actual[3]["overflow"], 0)
        for a, b in zip(actual[:2], expected[:2]):
            np.testing.assert_array_equal(a, b)

    def test_delta_keeps_either_new_doublet_and_skips_unchanged_slices(self):
        self.assertEqual([D2.dt_max_for(r) for r in (49, 50, 75)], [20, 45, 80])
        self.assertEqual([D2.dt_max_for(r, D2.LONGER) for r in (49, 50, 75)], [25, 80, 80])
        for first, second in ((10, 10), (10, 23), (23, 10), (23, 23), (55, 10), (10, 55)):
            s = make_sky(np.array([.1, first + .2, 365.1, 365.2 + second]) + 57500, inward=0)
            wide = D2.quads(s, mag_fn=L.brightness)[0]
            full = D2.quads(s, mag_fn=L.brightness, limits=D2.LONGER)[0]
            new, _, _, stats = D2.quads(s, mag_fn=L.brightness, limits=D2.LONGER, previous=D2.WIDE)
            self.assertLess(stats["g_steps"], 137)
            self.assertEqual(set(map(tuple, full)), set(map(tuple, wide)) | set(map(tuple, new)))
            if first == second == 10:
                self.assertFalse(len(new))
            else:
                self.assertIn(0 if max(first, second) == 23 else 1, pure_bodies(s, new))

    def test_cross_season_quads_all_distances(self):
        s = make_sky()
        rows, states, _, stats = D2.quads(s, near=L.NEAR, far=L.FAR, chance_p=L.CHANCE_P, mag_fn=L.brightness, workers=2)
        self.assertEqual(stats["overflow"], 0)
        self.assertEqual(pure_bodies(s, rows), {0, 1, 2, 3})
        self.assertEqual(states.shape, (len(rows), 6))

    def test_slid_nights_produce_no_quads(self):
        s = make_sky(slide=True)
        rows, _, _, stats = D2.quads(s, near=L.NEAR, far=L.FAR, chance_p=L.CHANCE_P, mag_fn=L.brightness, workers=2)
        self.assertEqual(stats["overflow"], 0)
        self.assertEqual(len(rows), 0)

    def test_first_mask_gates_quads(self):
        s = make_sky()
        s.first[:] = False
        rows, _, _, _ = D2.quads(s, near=L.NEAR, far=L.FAR, chance_p=L.CHANCE_P, mag_fn=L.brightness, workers=2)
        self.assertEqual(len(rows), 0)
        s.first[s.night == s.night.min()] = True
        rows, _, _, _ = D2.quads(s, near=L.NEAR, far=L.FAR, chance_p=L.CHANCE_P, mag_fn=L.brightness, workers=2)
        self.assertEqual(pure_bodies(s, rows), {0, 1, 2, 3})

    def test_brightness_jump_breaks_quads(self):
        s = make_sky()
        every_other = np.unique(s.night)[::2]
        s.d.loc[s.d.night.isin(every_other), "mag_auto"] += 3.0
        rows, _, _, _ = D2.quads(s, near=L.NEAR, far=L.FAR, chance_p=L.CHANCE_P, mag_fn=L.brightness, workers=2)
        self.assertEqual(len(rows), 0)

    def test_has_cross_season_doublets(self):
        self.assertTrue(D2.has_cross_season_doublets(np.array([0, 10, 365, 375]), 40.0))
        self.assertFalse(D2.has_cross_season_doublets(np.array([0, 30, 365, 395]), 40.0))
        self.assertTrue(D2.has_cross_season_doublets(np.array([0, 30, 365, 395]), 60.0))
        self.assertTrue(D2.has_cross_season_doublets(np.array([0, 45, 365, 410]), 90.0))
        self.assertFalse(D2.has_cross_season_doublets(np.array([0, 10, 20, 30]), 90.0))
        self.assertFalse(D2.has_cross_season_doublets(np.array([0, 10, 365]), 90.0))

    def test_followup_candidates(self):
        leads = [
            dict(nights=5, bound=True, known=[], skydex={}, elements=dict(q=35.0, i=12.0)),   # 0: good TNO-like 5n
            dict(nights=5, bound=True, known=[], skydex={}, elements=dict(q=18.0, i=60.0)),   # 1: fails orbit prior
            dict(nights=6, bound=True, known=[], skydex={}, elements=dict(q=40.0, i=5.0)),    # 2: good 6n
            dict(nights=5, bound=False, known=[], skydex={}, elements=dict(q=40.0, i=5.0)),   # 3: unbound
            dict(nights=5, bound=True, known=[dict(name="2010 FX86", offset=3.0, drift=21.0)], skydex={}, elements=dict(q=40.0, i=5.0)),  # 4: known
            dict(nights=5, bound=True, known=[], skydex={"X": 1}, elements=dict(q=40.0, i=5.0)),       # 5: skydex
            dict(nights=4, bound=True, known=[], skydex={}, elements=dict(q=40.0, i=5.0)),    # 6: too few nights
        ]
        self.assertEqual(P.followup_candidates(leads, min_nights=5), [0, 1, 2])
        self.assertEqual(P.followup_candidates(leads, min_nights=5, max_nights=5), [0, 1])
        self.assertEqual(P.followup_candidates(leads, min_nights=5, prior=True), [0, 2])

    def test_only_the_same_object_makes_a_lead_known(self):
        """A similar orbit nearly hid EAST0001."""
        lead = lambda verdict: dict(nights=5, bound=True, known=[], skydex={}, look_alikes=[dict(name="GCT0112", verdict=verdict)])
        self.assertEqual(P.followup_candidates([lead(DIFFERENT), lead(UNSETTLED), lead(SAME_OBJECT)]), [0, 1])
        self.assertEqual(P.why_known(lead(SAME_OBJECT)), "GCT0112 on Skydex")
        self.assertEqual(P.why_known(dict(known=[dict(name="2010 FX86")], skydex={"X": 2})), "2010 FX86 in the MPC's catalogue, X on Skydex, 2 positions on the path")


def separated_sky():
    days = np.array([0.1, 365.1, 775.2, 1140.1, 1550.2]) + 57500
    s = make_sky(days, prograde=True)
    s.watch = SimpleNamespace(frame=L.basis(PATCH.ra, PATCH.dec), chance=lambda *args: 1.)
    s.d["repeats"] = 1
    return s


class Recovery(unittest.TestCase):
    def test_grid_allocation_failure_releases_the_first_grid(self):
        points = np.empty(0, L.DET)
        lib = L._library()
        grid = lib.grid_new(points.ctypes.data_as(ct.c_void_p), 0, ct.c_double(100.))
        with (patch.object(lib, "grid_new", side_effect=[grid, None]),
              patch.object(lib, "grid_free", wraps=lib.grid_free) as free):
            with self.assertRaises(MemoryError):
                L.Night(points)
            free.assert_called_once()
            self.assertEqual(free.call_args.args[0].value, grid)

    def test_empty_middle_is_skipped_without_renumbering_the_others(self):
        sky = make_sky(days=np.array([0.1, 10.2, 20.1]) + 57500)
        points = L.packed(sky.pts, *L.brightness(sky.d))
        a, b, c = [L.Night(p) for p in np.split(points, 3)]
        rows, g, w = L.starts(a, [b], c, most=1)
        self.assertGreater(len(rows), 0)
        actual = L.starts(a, [L.Night(points[:0]), b], c, most=1)
        rows[:, 1] += 1
        for expected, got in zip((rows, g, w), actual):
            np.testing.assert_array_equal(expected, got)


    def test_delta_triples_include_short_and_long_edges_once(self):
        s = make_sky(np.array([.1, 1.1, 2.1, 5.1, 200.1, 330.1, 331.1]) + 57500)
        def rows(**options):
            return {tuple(r) for batch, _, _ in L.all_starts(s, **options) for r in batch}
        wide = rows()
        delta = rows(window=L.LONGER, skip=L.WIDE)
        self.assertFalse(wide & delta)
        self.assertEqual(wide | delta, rows(window=L.LONGER))
        self.assertTrue({2, 330} <= {np.ptp(s.night[list(r)]) for r in delta})
        self.assertTrue({5, 200} <= {np.ptp(s.night[list(r)]) for r in wide})

    def test_cross_and_sparse_split_by_repeat_support(self):
        s = separated_sky()
        keep = np.arange(len(s.d))
        def bodies(mode):
            return {b for rows, _, _ in R.long_starts(s, keep, mode) for b in pure_bodies(s, rows)}
        self.assertEqual(bodies("cross"), set())
        self.assertEqual(bodies("sparse"), {2, 3})
        s.d.loc[s.d.body == 3, "repeats"] = 2
        self.assertEqual(bodies("cross"), {3})
        self.assertEqual(bodies("sparse"), {2})

    def test_local_counts_separate_repeat_class_brightness_and_night(self):
        s = separated_sky()
        s.pts["x"] = s.pts["y"] = 0
        s.d.loc[0, "repeats"] = 2
        s.d.loc[1, "mag_auto"] += .6
        s.pts["x"][4] = 601 / L.AS
        self.assertEqual(R.neighbours(s)[:12].tolist(), [1, 1, 2, 2, 1, 3, 3, 3, 4, 4, 4, 4])

    def test_widely_spaced_starts_respect_ownership_and_original_indices(self):
        s = separated_sky()
        self.assertFalse(list(L.all_starts(s)))
        keep = np.flatnonzero(s.d.body.values != 1)
        s.first[:] = False
        self.assertFalse(list(R.long_starts(s, keep)))
        s.first[:4] = True
        rows = np.concatenate([r for r, _, _ in R.long_starts(s, keep)])
        self.assertTrue(s.first[rows[:, 0]].all())
        self.assertEqual(pure_bodies(s, rows), {0, 2, 3})

    def test_prograde_starts_retry_small_buffer_and_reject_reverse_direction(self):
        s = separated_sky()
        points = L.packed(s.pts, *L.brightness(s.d))
        a, b, c = [L.Night(r) for r in np.split(points, 5)[:3]]
        pole = s.watch.frame @ M.POLE
        east = np.array([pole[1], -pole[0]])
        east /= np.linalg.norm(east)
        expected = L.starts(a, [b], c, 20, prograde=tuple(east))
        self.assertGreater(len(expected[0]), 1)
        for x, y in zip(expected, L.starts(a, [b], c, 1, prograde=tuple(east))):
            np.testing.assert_array_equal(x, y)
        self.assertFalse(len(L.starts(a, [b], c, 20, prograde=tuple(-east))[0]))

    def test_competition_requires_visibility_and_keeps_rows_exclusive(self):
        s = separated_sky()
        s.pts[1] = s.pts[0]
        original = (0, 4, 8, 12, 16)
        alternate = (1, 4, 8, 12, 16)
        fit = (2., 40., np.array([.01, .01, .00005, 0., .025, 0.]), 0.)
        fits = {original: fit, alternate: fit}
        density = np.ones(len(s.d))
        density[0] = 50
        self.assertEqual(R.reconsider(s, [original], fits, density), [alternate])
        other = (1, 5, 9, 13, 17)
        self.assertEqual(R.reconsider(s, [original, other], fits, density), [original, other])
        s.watch.chance = lambda *args: 0.
        self.assertEqual(R.reconsider(s, [original], fits, density), [original])

    @unittest.skipIf(D2._gpu_library() is None, "Metal GPU unavailable")
    def test_dense_longer_grid_preserves_order_and_states_on_retry(self):
        # Every quad needs the 55-day pair, so the full and residual searches
        # must agree despite their different spatial and velocity grids.
        s = make_sky(np.array([.1, 55.2, 1825.1, 1835.2]) + 57500, inward=0)
        dense = L.Sky(pd.concat([s.d] * 8, ignore_index=True), PATCH)
        options = dict(near=50., far=75., limits=D2.LONGER, mag_fn=L.brightness, use_gpu=True)
        full = D2.quads(dense, workers=1, **options)
        self.assertGreater(len(full[0]), 100)
        self.assertGreater(full[3]["slices"], full[3]["g_steps"])
        with patch.object(D2, "MAX_OUT_PER_G", 1):
            delta = D2.quads(dense, workers=2, previous=D2.WIDE, **options)
        self.assertEqual(full[2:], delta[2:])
        for a, b in zip(full[:2], delta[:2]):
            np.testing.assert_array_equal(a, b)

    @unittest.skipIf(D2._gpu_library() is None, "Metal GPU unavailable")
    def test_doublets_gpu_matches_cpu(self):
        s = make_sky()
        rc, sc, tc, stc = D2.quads(s, mag_fn=L.brightness, workers=2, use_gpu=False)
        rg, sg, tg, stg = D2.quads(s, mag_fn=L.brightness, workers=2, use_gpu=True)
        self.assertEqual(tc, tg)
        self.assertEqual(pure_bodies(s, rc), pure_bodies(s, rg))
        self.assertEqual(stc["unique_lin"], stg["unique_lin"])
        np.testing.assert_array_equal(rc, rg)
        np.testing.assert_allclose(sc, sg, atol=1e-8, rtol=1e-3)

    @unittest.skipIf(not L.T_GPU.available(), "Metal GPU unavailable")
    def test_triples_gpu_matches_cpu(self):
        def pack(it):
            blocks = list(it)
            if not blocks:
                return np.empty((0, 3), np.int64), np.empty(0), np.empty(0)
            r = np.concatenate([b[0] for b in blocks])
            g = np.concatenate([b[1] for b in blocks])
            w = np.concatenate([b[2] for b in blocks])
            o = np.lexsort((r[:, 2], r[:, 1], r[:, 0]))
            return r[o], g[o], w[o]

        s1 = make_sky(np.array([0.1, 10.2, 20.1, 45.2]) + 57500)
        rc, gc, wc = pack(L.all_starts(s1, use_gpu=False))
        rg, gg, wg = pack(L.all_starts(s1, use_gpu=True))
        np.testing.assert_array_equal(rc, rg)
        np.testing.assert_allclose(gc, gg, atol=1e-8, rtol=1e-3)
        np.testing.assert_allclose(wc, wg, atol=1e-8, rtol=1e-3)

        s2 = separated_sky()
        keep = np.arange(len(s2.d))
        rc, gc, wc = pack(R.long_starts(s2, keep, "local", use_gpu=False))
        rg, gg, wg = pack(R.long_starts(s2, keep, "local", use_gpu=True))
        np.testing.assert_array_equal(rc, rg)
        np.testing.assert_allclose(gc, gg, atol=1e-8, rtol=1e-3)
        np.testing.assert_allclose(wc, wg, atol=1e-8, rtol=1e-3)

    @unittest.skipIf(D2._gpu_library() is None, "Metal GPU unavailable")
    def test_doublets_gpu_short_doublets_far_from_opposition(self):
        # 1-night and 2-night doublets ~60-70 deg from opposition, both seasons on
        # one side of a 2400-day arc and ~12 deg off the tangent-plane center.
        # Pins Opus 5.6 finding C1 (Schur cutoff & Cramer cancellation).
        rng = np.random.default_rng(17)
        body_days = np.array([600.1, 601.1, 965.1, 966.1]) + 57500
        anchor_days = np.array([-1200.1, 1200.1]) + 57500
        all_days = np.concatenate([anchor_days, body_days])
        place = [site_position("W84", t) for t in all_days]
        tdb = np.array([float(t) for t, _ in place])
        xyz = np.array([x for _, x in place])
        rows = []
        for idx in (0, 1):
            rows.append(dict(
                ra=PATCH.ra + 12.0, dec=PATCH.dec - 6.0,
                tdb=tdb[idx], tai=all_days[idx], night=int(np.floor(all_days[idx] - 0.5)),
                ox=xyz[idx, 0], oy=xyz[idx, 1], oz=xyz[idx, 2],
                body=-1, mag_auto=25.0, magerr_auto=0.1, filter="r",
            ))
        for body, distance in enumerate((40.0, 55.0)):
            start = xyz[2] + distance * unit(np.array([PATCH.ra + 10.0]), np.array([PATCH.dec - 6.0]))[0]
            speed = np.cross(start, [0.0, 0.0, 1.0])
            speed *= 0.85 * np.sqrt(L.MU / np.linalg.norm(start)) / np.linalg.norm(speed)
            ra, dec = integrate_gravity(start, speed, tdb[2], tdb[2:], xyz[2:])
            for k in range(len(body_days)):
                rows.append(dict(
                    ra=ra[k] + rng.normal(0, M.SCATTER) / 3600 / np.cos(np.radians(dec[k])),
                    dec=dec[k] + rng.normal(0, M.SCATTER) / 3600,
                    tdb=tdb[2 + k], tai=body_days[k], night=int(np.floor(body_days[k] - 0.5)),
                    ox=xyz[2 + k, 0], oy=xyz[2 + k, 1], oz=xyz[2 + k, 2],
                    body=body, mag_auto=21.5, magerr_auto=0.1, filter="r",
                ))
        s = L.Sky(pd.DataFrame(rows), PATCH)
        rc, _, _, _ = D2.quads(s, mag_fn=L.brightness, workers=1, use_gpu=False)
        rg, _, _, _ = D2.quads(s, mag_fn=L.brightness, workers=1, use_gpu=True)
        cpu_set = set(map(tuple, rc.tolist()))
        gpu_set = set(map(tuple, rg.tolist()))
        self.assertEqual(pure_bodies(s, rc), {0, 1})
        self.assertEqual(cpu_set - gpu_set, set())

    @unittest.skipIf(not L.T_GPU.available(), "Metal GPU unavailable")
    def test_triples_gpu_deterministic_order(self):
        # Pins Opus 5.6 finding H2: repeated GPU runs return identical unsorted order.
        s1 = make_sky(np.array([0.1, 10.2, 20.1, 45.2]) + 57500)
        b1 = [np.concatenate(x) for x in zip(*L.all_starts(s1, use_gpu=True))]
        b2 = [np.concatenate(x) for x in zip(*L.all_starts(s1, use_gpu=True))]
        for a, b in zip(b1, b2):
            np.testing.assert_array_equal(a, b)

        s2 = separated_sky()
        keep = np.arange(len(s2.d))
        l1 = [np.concatenate(x) for x in zip(*R.long_starts(s2, keep, "local", use_gpu=True))]
        l2 = [np.concatenate(x) for x in zip(*R.long_starts(s2, keep, "local", use_gpu=True))]
        for a, b in zip(l1, l2):
            np.testing.assert_array_equal(a, b)

    @unittest.skipIf(D2._gpu_library() is None, "Metal GPU unavailable")
    def test_doublets_gpu_rejects_unbound(self):
        # Fast unbound object whose positions still pass the loose box cuts must be rejected.
        days = np.array([0.1, 2.1, 365.1, 367.1]) + 57500
        place = [site_position("W84", t) for t in days]
        tdb = np.array([float(t) for t, _ in place])
        xyz = np.array([x for _, x in place])
        start = xyz[0] + 50.0 * unit(np.array([PATCH.ra]), np.array([PATCH.dec]))[0]
        speed = np.cross(start, [0.0, 0.0, 1.0])
        speed *= 2.5 * np.sqrt(2.0 * L.MU / np.linalg.norm(start)) / np.linalg.norm(speed)
        ra, dec = integrate_gravity(start, speed, tdb[0], tdb, xyz)
        rows = [
            dict(ra=ra[k], dec=dec[k], tdb=tdb[k], tai=days[k], night=int(np.floor(days[k] - 0.5)),
                 ox=xyz[k, 0], oy=xyz[k, 1], oz=xyz[k, 2], body=0, mag_auto=21.5, magerr_auto=0.1, filter="r")
            for k in range(len(days))
        ]
        s = L.Sky(pd.DataFrame(rows), PATCH)
        rc, _, _, _ = D2.quads(s, mag_fn=L.brightness, workers=1, use_gpu=False)
        rg, _, _, _ = D2.quads(s, mag_fn=L.brightness, workers=1, use_gpu=True)
        self.assertEqual(len(rc), 0)
        self.assertEqual(len(rg), 0)


if __name__ == "__main__":
    unittest.main()
