"""Additional checks become active only after the corresponding held-out reports are sealed."""
import unittest
from pathlib import Path
import sys
sys.path.insert(0, str(next(p for p in Path(__file__).resolve().parents if p.name == "scripts")))
import codepaths; codepaths.add()  # noqa: E401,E402
from validated_search import read,sha

class AdditionalHoldouts(unittest.TestCase):
    def test_c2(self):
        root=Path('data/decam_single_season/v4/c2')
        if not (root/'comparison.json').exists():
            self.skipTest('awaiting C2 comparison')
        c=read(root/'comparison.json')
        for k in ['short','long']:
            d=c[k]
            self.assertEqual(d['overall']['n'],240)
            self.assertEqual(d['overall']['hits'],sum(b['hits'] for b in d['bins'].values()))
            self.assertEqual(d['clean'],d['arms']['0']['unmatched'])
            self.assertEqual(d['faint']['hits'],
                             sum(d['bins'][key]['hits'] for key in ['24.5-25.0','25.0-25.5']))
        for seed in (0,20261221,20261222):
            a,b=[root/v/f'seed_{seed}' for v in ('short','long')]
            self.assertEqual(sha(a/'fakes.json'),sha(b/'fakes.json'))
        a,b=c['short'],c['long']
        self.assertEqual(c['retain'],all(a[k]['hits']<b[k]['hits'] for k in ('overall','track','faint'))
                         and b['clean']<=a['clean'] and b['seconds']<6*a['seconds'])

    def test_e1(self):
        root=Path('data/decam_single_season/v5/e1')
        if not (root/'comparison.json').exists():
            self.skipTest('awaiting E1 comparison')
        d=read(root/'comparison.json')
        stats=d['stats']
        self.assertEqual(d['n'],sum(len(a['rows']) for a in d['arms']))
        self.assertEqual(d['retain'],all(s['new'][0]<s['old'][0] for s in stats.values()) and
                         stats['rms']['new'][1]<stats['rms']['old'][1] and
                         stats['future']['new'][1]<=stats['future']['old'][1] and
                         d['seconds']<.05*sum(a['n'] for a in d['arms']) and d['n']>=50)
        for a in d['arms']:
            self.assertEqual(a['n'],sum(a['status'].values()))
