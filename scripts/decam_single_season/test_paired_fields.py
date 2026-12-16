"""Audit completed arm comparisons. Skip a field until all its reductions have sealed."""
from pathlib import Path
import hashlib
import json
import unittest
from v2.compare import decision

def read(p):
    return json.loads(p.read_text())

class Fields(unittest.TestCase):
    def check(self,field):
        root=Path('data/decam_single_season/v2')/field
        if not (root/'comparison.json').exists():
            self.skipTest('awaiting '+field)
        comparison=read(root/'comparison.json')
        freeze=read(root/'freeze.json')
        self.assertEqual(hashlib.sha256((root/'freeze.json').read_bytes()).hexdigest(),comparison['freeze_sha256'])
        self.assertEqual(comparison['checks'],decision(comparison['baseline'],comparison['trial']))
        self.assertEqual(comparison['retain'],all(comparison['checks'].values()))
        wins=losses=mutual=0
        for seed in freeze['seeds']:
            arms=[root/version/f'seed_{seed}' for version in ('baseline','trial')]
            files=[p/'fakes.json' for p in arms]
            self.assertEqual(files[0].read_bytes(),files[1].read_bytes())
            self.assertEqual(len(read(files[0])),120 if seed else 0)
            if seed:
                a,b=[read(p/'evaluation_wide_nightly_fakes120.json')['recovery'] for p in arms]
                for x,y in zip(a,b,strict=True):
                    self.assertEqual(x['mag'],y['mag'])
                    wins+=y['recovered'] and not x['recovered']
                    losses+=x['recovered'] and not y['recovered']
                    mutual+=x['recovered'] and y['recovered']
            else:
                for version,p in zip(('baseline','trial'),arms):
                    d=read(p/'candidates_wide_nightly.json')
                    expected=sum(c['score']>d['threshold'] for c in d['candidates'])
                    self.assertEqual(expected,comparison[version]['clean']['count'])
        self.assertEqual([wins,losses,mutual],[comparison['paired'][k] for k in ('gained','lost','mutual')])
        for name,hits in [('baseline',mutual+losses),('trial',mutual+wins)]:
            a=comparison[name]
            self.assertEqual(a['overall']['n'],240)
            self.assertEqual(a['overall']['hits'],hits)
            self.assertEqual(sum(b['hits'] for b in a['bins'].values()),hits)
            self.assertEqual(sum(b['n'] for b in a['bins'].values()),240)
            self.assertEqual(a['faint']['hits'],sum(a['bins'][k]['hits'] for k in ['24.5-25.0','25.0-25.5']))
            if (root/'coverage.json').exists():
                coverage=read(root/'coverage.json')[name]
                self.assertEqual(coverage['eligible']['total']+coverage['gap']['total'],240)
                self.assertEqual(coverage['eligible']['recovered']+coverage['gap']['recovered'],hits)

    def test_heldout_x1(self):
        self.check('x1')

    def test_heldout_x2(self):
        self.check('x2')
