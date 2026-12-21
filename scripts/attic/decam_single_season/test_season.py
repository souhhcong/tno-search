"""Long-season geometry and audit checks."""
from pathlib import Path
import json
import unittest
import numpy as np
import sys
sys.path.insert(0, str(next(p for p in Path(__file__).resolve().parents if p.name == "scripts")))
import codepaths; codepaths.add()  # noqa: E401,E402
from s2_common import offsets
from validated_search import FIELDS

class Season(unittest.TestCase):
    def test_footprint_margin_and_reference(self):
        t=np.linspace(57658,57746,177)
        for ra,dec in [FIELDS['x1'][:2],(54.2743,-29.0884)]:
            for d in (250.,2000.):
                for ve in (-.5,.5):
                    for vn in (-.5,.5):
                        delta=offsets(t,57702.,1/d,(ve,vn),ra,dec)
                        self.assertTrue((np.max(abs(delta),axis=0)+300+10<[990,690]).all())
                        np.testing.assert_allclose(delta[len(t)//2],0,atol=1e-9)

    def test_original_epochs_identical(self):
        t=np.arange(57658,57746.)
        ra,dec=FIELDS['x1'][:2]
        short=(57680<=t)&(t<=57724)
        args=(57702.,1/330.,(.27,-.133),ra,dec)
        np.testing.assert_allclose(offsets(t,*args)[short],offsets(t[short],*args),atol=1e-9)

    def test_cached_arms(self):
        p=Path('data/decam_single_season/v3/c1/comparison.json')
        if not p.exists():
            self.skipTest('awaiting C1 seal')
        result=json.loads(p.read_text())
        a,b=result['base'],result['polish']
        self.assertEqual(a['overall']['n'],240)
        self.assertEqual(b['overall']['n'],240)
        self.assertEqual(b['overall']['hits']-a['overall']['hits'],result['paired']['gained']-result['paired']['lost'])
        expected=(b['overall']['hits']>a['overall']['hits'] and b['bright']>a['bright'] and
                  b['track']['hits']>=a['track']['hits'] and b['faint']['hits']>=a['faint']['hits'] and
                  b['clean']<=a['clean'] and b['seconds']<=1.1*a['seconds'])
        self.assertEqual(expected,result['retain'])
        for seed in [0,20261219,20261220]:
            self.assertTrue((p.parent/'base'/f'seed_{seed}'/'fakes.json').samefile(p.parent/'polish'/f'seed_{seed}'/'fakes.json'))
