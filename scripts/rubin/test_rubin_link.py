"""Synthetic catalogue regression checks. No data files or network required."""
import unittest
import numpy as np

from scripts.rubin.rubin_pilot import FRAME, simulate
from scripts.rubin.rubin_link import Night, link, observer
from scripts.rubin.rubin_plan import plan


class RubinTest(unittest.TestCase):
    def setUp(self):
        self.t0 = 61217.41
        ts = np.array([0.,4.,11.,15.,18.,125.6,141.6])
        earth = observer(self.t0+ts, FRAME)
        template = [Night(np.zeros((1,2)),np.array([t]),e[None,:],np.array([0]))
                    for t,e in zip(ts,earth)]
        self.old = self.t0-3652.5
        self.sky,_ = simulate(np.random.default_rng(72),template,np.array([180,500,2000]),
                              (-3652.5,observer(self.old,FRAME)))
        for day,n in enumerate(self.sky):
            n.ids = 2**59 + np.arange(3)*10 + day

    def test_held_out_and_forecast(self):
        early = list(link(self.sky[:5],[],device='cpu'))
        self.assertEqual(len(early),3)
        tracks = list(plan(self.sky,self.t0,[self.old], 'cpu'))
        self.assertEqual(len(tracks),3)
        for row,d in zip(sorted(tracks,key=lambda r:r['distance_au']),[180,500,2000]):
            self.assertLess(abs(row['distance_au']/d-1),.04)
            self.assertEqual(row['late_nights'],2)
            self.assertEqual(len({(int(i)-2**59)//10 for i in row['source_ids']}),1)
            point=row['pointings'][0]
            self.assertTrue(0 <= point['ra_deg'] < 360)
            self.assertTrue(-90 <= point['dec_deg'] <= 90)
            self.assertGreater(point['semiminor95_arcsec'],0)
            self.assertGreaterEqual(point['semimajor95_arcsec'],point['semiminor95_arcsec'])
            self.assertAlmostEqual(point['area95_arcsec2'],
                                   np.pi*point['semimajor95_arcsec']*point['semiminor95_arcsec'])

    def test_preserve_four_night_baseline(self):
        self.assertFalse(list(link(self.sky[:3],self.sky[5:],device='cpu')))

    def test_three_nights_with_independent_fourth(self):
        pairs = list(link(self.sky[:3], self.sky[3:4], device='cpu', min_nights=3))
        self.assertEqual(len(pairs), 3)
        for seed, extended in pairs:
            self.assertEqual(len(seed.ids), 3)
            self.assertEqual(len(extended.ids), 4)
            self.assertEqual(extended.ids[:3], seed.ids)
            self.assertEqual(extended.ids[3], seed.ids[0] + 3)

    def test_two_nights_cannot_seed(self):
        self.assertFalse(list(link(self.sky[:2], self.sky[2:4], device='cpu', min_nights=3)))

    def test_repeat_night_cannot_confirm_itself(self):
        with self.assertRaises(ValueError):
            list(link(self.sky[:3], self.sky[2:3], device='cpu', min_nights=3))

    def test_three_night_no_confirming_detection(self):
        pairs = list(link(self.sky[:3], [], device='cpu', min_nights=3))
        self.assertEqual(len(pairs), 3)
        for seed, refit in pairs:
            self.assertEqual(seed.ids, refit.ids)

    def test_no_late_match(self):
        for n in self.sky[5:]:
            n.xy[:,1] += 1000
        self.assertFalse(list(plan(self.sky,self.t0,[self.old],'cpu')))

    def test_no_device_fallback(self):
        with self.assertRaises(ValueError):
            list(link(self.sky[:5],self.sky[5:],device='metal'))
