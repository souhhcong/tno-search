"""Verify the installed image search entry point against real frozen output."""
from pathlib import Path
import unittest
import subprocess,sys
sys.path.insert(0, str(next(p for p in Path(__file__).resolve().parents if p.name == "scripts")))
import codepaths; codepaths.add()  # noqa: E401,E402
from validated_search import choose,read

class ValidatedSearch(unittest.TestCase):
    def test_real_reproduction(self):
        first=Path('data/decam_single_season/search_runs/first_native')
        if not (first/'summary.json').is_file():
            self.skipTest('cached integration run unavailable')
        self.assertEqual(choose(),('trial',True))
        run=read(first/'summary.json')
        self.assertTrue(run['fast_kernel'])
        ref=Path('data/decam_single_season/v2/x1/trial/seed_20261217')
        for name in ('evaluation_wide_nightly_fakes120.json','candidates_wide_nightly_fakes120.json','fakes.json'):
            self.assertEqual((ref/name).read_bytes(),(first/'seed_20261217'/name).read_bytes())

    def test_duplicate_and_path_escape(self):
        for name in ('../test-run','first_native'):
            if name=='first_native' and not Path('data/decam_single_season/search_runs/first_native').exists():
                continue
            run=subprocess.run([sys.executable,'-I','-B','scripts/decam_single_season/validated_search.py','x1',name],capture_output=True,text=True)
            self.assertNotEqual(run.returncode,0)
            self.assertIn('File exists' if name=='first_native' else 'simple run name',run.stderr)

class RecenteredSearch(unittest.TestCase):
    def test_real_c1_reproduction(self):
        run=Path('data/decam_single_season/search_runs/accepted_native')
        if not (run/'summary.json').is_file():
            self.skipTest('awaiting C1 CLI output')
        trial=Path('data/decam_single_season/v3/c1/polish/seed_20261220')
        for name in ('evaluation_wide_nightly_fakes120.json','candidates_wide_nightly_fakes120.json','fakes.json'):
            self.assertEqual((trial/name).read_bytes(),(run/'seed_20261220'/name).read_bytes())
        for name in ('../escape','accepted_native'):
            p=subprocess.run([sys.executable,'-I','-B','scripts/decam_single_season/search_images.py','c1',name],capture_output=True,text=True)
            self.assertNotEqual(p.returncode,0)
            self.assertIn('error:',p.stderr)

class RealSourceTest(unittest.TestCase):
    def test_targeted_controls(self):
        p=Path('data/decam_single_season/v4/real_s1/comparison.json')
        if not p.is_file():
            self.skipTest('no archived real S1 comparison')
        result=read(p)
        self.assertEqual(len(result['eligible']),3)
        for key in ('before','after'):
            d=result[key]
            self.assertEqual((d['tp'],d['fn']),(3,0))
            self.assertEqual((d['controls']['usable'],d['controls']['above']),(195,0))
            self.assertEqual((d['gaia']['usable'],d['gaia']['above']),(21,0))
            self.assertEqual(d['non_tno_triggers'],['2014 SB349'])
