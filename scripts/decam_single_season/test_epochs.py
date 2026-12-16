"""Check that outer-epoch validation never reused a fitting exposure."""
from pathlib import Path
import unittest
import numpy as np
import sys
sys.path.insert(0, str(next(p for p in Path(__file__).resolve().parents if p.name == "scripts")))
import codepaths; codepaths.add()  # noqa: E401,E402
from validated_search import read,sha

class EpochTest(unittest.TestCase):
    def test_disjoint_inventory(self):
        base=Path('data/decam_single_season/v5/e1/raw')
        new=Path('data/decam_single_season/v6/e1_epochs/inventory')
        if not (new/'plan.json').exists():
            self.skipTest('pending inventory')
        orig=read(base/'plan.json')
        used={r[0] for r in orig}
        epochs=[r for r in read(new/'plan.json') if not 57680<=r[1]['mjd_obs']<=57724]
        self.assertTrue(epochs)
        self.assertFalse(used.intersection(r[0] for r in epochs))
        self.assertFalse({r[1]['md5sum'] for r in orig}.intersection(r[1]['md5sum'] for r in epochs))
        self.assertFalse({int(r[1]['mjd_obs']-.625) for r in orig}.intersection(int(r[1]['mjd_obs']-.625) for r in epochs))

    def test_no_prediction_changes(self):
        root=Path('data/decam_single_season/v6/e1_epochs')
        m=read(root/'freeze.json')
        for seed in m['seeds']:
            path=root/f'predictions_{seed}.json'
            self.assertEqual(sha(path),m['hashes'][str(path)])
            self.assertEqual(len(read(path)),m['prediction_counts'][str(seed)])

    def test_epoch_metrics(self):
        root=Path('data/decam_single_season/v6/e1_epochs')
        if not (root/'results.json').is_file():
            self.skipTest('pending outer-epoch maps')
        report=read(root/'results.json')
        rows=[r for k,arm in report['arms'].items() if k!='0' for r in arm]
        self.assertEqual(len(rows),165)
        for k in ('rms','common_nights_score'):
            metric=report[k]
            sample=rows if k=='rms' else [r for r in rows if r['eligible']]
            self.assertEqual(len(sample),metric['n'])
            a,b=np.array([r['rms' if k=='rms' else 'scores'] for r in sample]).T
            self.assertAlmostEqual(np.median(a),metric['median_before'])
            self.assertAlmostEqual(np.median(b),metric['median_after'])
            self.assertEqual(int((a>b if k=='rms' else b>a).sum()),metric['better'])
            self.assertEqual(int((a==b).sum()),metric['tie'])
