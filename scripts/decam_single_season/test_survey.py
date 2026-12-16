"""Integration tests on real, cached survey runs with native injected sources."""
from pathlib import Path
import unittest
import numpy as np
import sys
sys.path.insert(0, str(next(p for p in Path(__file__).resolve().parents if p.name == "scripts")))
import codepaths; codepaths.add()  # noqa: E401,E402
from validated_search import read,sha
from v5.measure import Motion,parameters,frame

class Survey(unittest.TestCase):
    def check(self,run,source,seed):
        folder=Path('data/decam_single_season/search_runs')/run
        if not (folder/'summary.json').is_file():
            self.skipTest('awaiting '+run)
        arm=folder/f'seed_{seed}'
        for f in ['fakes.json','evaluation_wide_nightly_fakes120.json','candidates_wide_nightly_fakes120.json']:
            self.assertEqual(sha(arm/f),sha(Path(source)/f'seed_{seed}'/f))
        self.assertTrue(read(folder/'run.json')['joint'])
        raw=read(arm/'candidates_wide_nightly_fakes120.json')
        fits=read(arm/'measurements.json')['measurements']
        self.assertEqual([r['index'] for r in fits],[i for i,p in enumerate(raw['candidates']) if p['score']>raw['threshold']])
        self.assertTrue(all(not r['confirmed'] and 250<=r['model_distance_au']<=2000 for r in fits))
        return arm,raw,fits

    def test_c2_deep(self):
        self.check('c2_deep','data/decam_single_season/v4/c2/long',20261221)

    def test_e1_short(self):
        arm,raw,fits=self.check('e1_measured','data/decam_single_season/v5/e1',20261223)
        truth=read(arm/'fakes.json')
        with np.load(arm/'nightly_fakes120.npz') as z:
            m=Motion(z['mjd'],float(z['ref']),(7.8744,-43.0096))
        grid=frame((7.8744,-43.0096))
        detections=[raw['candidates'][r['index']] for r in fits]
        centers=np.array([parameters(r,grid,False)[:2] for r in detections])
        for row in read(Path('data/decam_single_season/v5/e1/comparison.json'))['arms'][0]['rows']:
            q=np.array([truth[row['id']][k] for k in ['e0','n0','ve','vn','inv_d']])
            ids=np.flatnonzero(np.linalg.norm(centers-q[:2],axis=1)<2)
            def rank(i):
                def error(use_fit):
                    p=parameters(detections[i],grid,use_fit)
                    return float(np.sqrt(np.mean(np.sum((m.track(p)-m.track(q))**2,axis=1))))
                return detections[i]['score'],error(False),error(True)
            j=max(ids,key=rank)
            fit=fits[j]
            new=parameters(dict(fit,dist_au=fit['model_distance_au']),grid,False)
            rms=np.sqrt(np.mean(np.sum((m.track(new)-m.track(q))**2,axis=1)))
            self.assertAlmostEqual(rms,row['after']['rms'],places=6)
