"""Independent astrometry validation, with selection fixed and measurements applied after search."""
from pathlib import Path
from datetime import datetime,timezone
import json,sys,os,shutil,time,subprocess
sys.path.insert(0, str(next(p for p in Path(__file__).resolve().parents if p.name == "scripts")))
import codepaths  # noqa: E402
codepaths.add()
from validated_search import FIELDS,read,sha
from search_images import install
from v4.long_search import run
from v2.paired import save,verify
from v5.bench import arm,compare

ROOT=Path('data/decam_single_season/v5/e1')
POINT=(7.8744,-43.0096)
SEEDS=[0,20261223,20261224]
def now():
    return datetime.now(timezone.utc).isoformat()

def freeze():
    ROOT.mkdir()
    FIELDS['e1']=(*POINT,57680.,57724.,str(ROOT/'raw'))
    code=ROOT/'code'
    install(code,'e1',True)
    s=Path('scripts/decam_single_season/v2/acquire.py').read_text().replace('assert str(raw).startswith("data/decam_single_season/v2/")',"assert raw == Path('data/decam_single_season/v5/e1/raw')")
    (code/'acquire.py').write_text(s)
    paths=list(code.iterdir())+[Path('scripts')/p for p in ['decam_single_season/v5/holdout.py','decam_single_season/v5/measure.py','decam_single_season/v5/bench.py',
           'common/s2_common.py','decam_single_season/v4/long_search.py','decam_single_season/v2/paired.py','decam_single_season/v2/compare.py','decam_single_season/validated_search.py','decam_single_season/search_images.py',
           'common/validation_data.py','decam_single_season/validation_download.py','common/known_query.py']]
    for name in ('measure','bench'):
        shutil.copyfile(f'scripts/decam_single_season/v5/{name}.py',ROOT/f'{name}.py')
        paths.append(ROOT/f'{name}.py')
    save(ROOT/'freeze.json',dict(frozen=now(),field='DES E1',pointing=POINT,ref=57702,range_mjd=[57680,57724],
        seeds=SEEDS,counts=[0,120,120],detector='v3 native X1 Moffat injections. Separate clean control.',
        fit='Only on peaks already selected. Exact parallax + position and drift via QR and constrained SLSQP. Original astrometry retained on failure. No selection changes.',
        comparison='Best matched pre-fit detection for each recovered fake, original evaluation order. Euclidean tangent plane arcsec. Simulated future at last night +14 days. Include fallbacks.',
        gate='>=50 matched. Lower median RMS and 90th percentile RMS, lower median reference error, fractional distance error and 14-day prediction error. No increase in 90th prediction error. Mean fit time <0.05s per selected peak.',
        hashes={str(p):sha(p) for p in paths}))
    (ROOT/'freeze.sha256').write_text(sha(ROOT/'freeze.json')+'  '+str(ROOT/'freeze.json')+'\n')
    for p in ROOT.rglob('*'):
        if p.is_file():
            p.chmod(0o444)
    print(sha(ROOT/'freeze.json'))
def check():
    assert sha(ROOT/'freeze.json')==(ROOT/'freeze.sha256').read_text().split()[0]
    verify(read(ROOT/'freeze.json')['hashes'])

def execute():
    check()
    raw=ROOT/'raw'
    inputs=[raw/'plan.json']
    for key,_,_,want in read(raw/'plan.json'):
        inputs.extend(raw/f'{key}_{ext}_{k}.fits' for i,ext in want for k in ['img','dqm'])
    save(ROOT/'inputs.json',{str(p):sha(p) for p in inputs})
    for seed in SEEDS:
        run(ROOT,seed)
    check()
    verify(read(ROOT/'inputs.json'))
    save(ROOT/'sealed.json',dict(completed=now(),hashes={str(p):sha(p) for p in ROOT.glob('seed_*/*') if p.suffix in ['.json','.npz']}))
    report()

def report():
    check()
    verify(read(ROOT/'sealed.json')['hashes'])
    summary=compare([arm(ROOT/f'seed_{seed}',POINT) for seed in SEEDS[1:]])
    verify(read(ROOT/'sealed.json')['hashes'])
    clean=read(ROOT/'seed_0/evaluation_wide_nightly.json')
    stats=summary['stats']
    gate={k:v['new'][0]<v['old'][0] for k,v in stats.items()}
    gate.update(sample=summary['n']>=50,tail=stats['rms']['new'][1]<stats['rms']['old'][1],
                future_tail=stats['future']['new'][1]<=stats['future']['old'][1],
                time=summary['seconds']<.05*sum(a['n'] for a in summary['arms']))
    summary.update(clean_unconfirmed=len(clean['candidates']),checks=gate,retain=all(gate.values()))
    save(ROOT/'comparison.json',summary)
    print(summary['n'],stats,gate,flush=True)

if __name__=='__main__':
    {'freeze':freeze,'run':execute,'report':report}[sys.argv[1]]()
