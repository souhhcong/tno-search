"""Test the observing window on a new field, with matched epochs, source lists and detector versions."""
from pathlib import Path
import os,sys,time,json,subprocess,shutil
from datetime import datetime,timezone
sys.path.insert(0, str(next(p for p in Path(__file__).resolve().parents if p.name == "scripts")))
import codepaths  # noqa: E402

codepaths.add()
from validated_search import choose,sha,read,FIELDS
from search_images import install
from v4.long_search import prepare,run
from v2.compare import describe,paired
from v2.paired import save,verify

ROOT=Path('data/decam_single_season/v4/c2')
RA,DEC=54.2743,-29.0884
SEEDS=[0,20261221,20261222]
def now():
    return datetime.now(timezone.utc).isoformat()

def freeze():
    version,kernel=choose()
    ROOT.mkdir()
    for v in ('short','long'):
        folder=ROOT/v
        folder.mkdir()
        code=folder/'code'
        if v=='short':
            FIELDS['c2']=(RA,DEC,57680.,57724.,str(folder/'raw'))
            install(code,'c2',True)
            s=Path('scripts/decam_single_season/v2/acquire.py').read_text()
            s=s.replace('assert str(raw).startswith("data/decam_single_season/v2/")',"assert raw == Path('data/decam_single_season/v4/c2/short/raw')")
            (code/'acquire.py').write_text(s)
        else:
            prepare(folder,'c2_long',RA,DEC,version,kernel)
            shutil.copyfile(ROOT/'short/code/polish.py',code/'polish.py')
            s=(ROOT/'short/code/s2_stack.py').read_text()
            assert s.count('1.25*SPIX if args.wide')==1
            assert s.count('threshold = max(7.1,')==1
            s=s.replace('threshold = max(7.1,','threshold = max(7.5,')
            (code/'s2_stack.py').write_text(s.replace('1.25*SPIX if args.wide','2.0*SPIX if args.wide'))
    sources=list(ROOT.glob('*/code/*'))+[Path('scripts')/n for n in [
        'decam_single_season/v4/long_pair.py','decam_single_season/v4/long_search.py','decam_single_season/v4/season_inputs.py','decam_single_season/validated_search.py','decam_single_season/search_images.py',
        'decam_single_season/v2/paired.py','decam_single_season/v2/compare.py','decam_single_season/validation_download.py','common/validation_data.py','common/known_query.py','common/s2_common.py']]
    save(ROOT/'freeze.json',dict(frozen=now(),field='DES C2',pointing=[RA,DEC],area_deg2=1/36,
          seeds=SEEDS,counts=[0,120,120],short=[57680.,57724.],long=[57658.,57746.],ref=57702.,
          detectors='v3 native Moffat both arms. Long uses 3960x2760 map, 64-row templates, 2 arcsec bank versus 1.25 short.',
          inputs='all short plan entries reused, extend only with seeing-accepted riz paired CCDs in outer windows',
          scoring='strict score > max(floor, negative maximum), floor 7.1 short and 7.5 long, <2 arcsec reference. Track adds <2 arcsec RMS. Faint >=24.5.',
          gate='Optional deep mode only. Require higher total, track and faint recovery, no more clean peaks, and total wall time under 6x short. No substitution for the fast default.',
          hashes={str(p):sha(p) for p in sources}))
    (ROOT/'freeze.sha256').write_text(sha(ROOT/'freeze.json')+'  '+str(ROOT/'freeze.json')+'\n')
    for p in ROOT.rglob('*'):
        if p.is_file():
            p.chmod(0o444)
    print(sha(ROOT/'freeze.json'))
def check():
    assert sha(ROOT/'freeze.json')==(ROOT/'freeze.sha256').read_text().split()[0]
    verify(read(ROOT/'freeze.json')['hashes'])

def extend():
    check()
    from v4.season_inputs import acquire
    acquire(ROOT/'short/raw',ROOT/'long/raw',RA,DEC)

def execute():
    check()
    files=[]
    plans={}
    for v in ['short','long']:
        raw=ROOT/v/'raw'
        files.append(raw/'plan.json')
        rows=read(raw/'plan.json')
        plans[v]={key:[im,m,want] for key,im,m,want in rows}
        assert len(plans[v])==len(rows)
        for key,im,mask,want in rows:
            files.extend(raw/f'{key}_{ext}_{k}.fits' for _,ext in want for k in ['img','dqm'])
    assert all(plans['long'][k]==e for k,e in plans['short'].items())
    assert len(plans['long'])>len(plans['short'])
    save(ROOT/'inputs.json',{str(p):sha(p) for p in files})
    for i,seed in enumerate(SEEDS):
        for v in (('short','long') if i%2==0 else ('long','short')):
            check()
            folder=ROOT/v/f'seed_{seed}'
            if (folder/'completed.json').exists():
                verify(read(folder/'completed.json'))
                continue
            print(now(),v,seed,flush=True)
            run(ROOT/v,seed)
            save(folder/'completed.json',{str(p):sha(p) for p in folder.iterdir() if p.suffix in ('.json','.npz')})
    check()
    verify(read(ROOT/'inputs.json'))
    save(ROOT/'sealed.json',dict(time=now(),hashes={str(p):sha(p) for p in ROOT.glob('*/seed_*/*.json')}))
    report()

def report():
    verify(read(ROOT/'sealed.json')['hashes'])
    stats={}
    data=[]
    for v in ['short','long']:
        arms={}
        rows=[]
        for seed in SEEDS:
            f=ROOT/v/f'seed_{seed}'
            verify(read(f/'completed.json'))
            assert sha(f/'fakes.json')==sha(ROOT/'short'/f'seed_{seed}'/'fakes.json')
            tag='nightly_fakes120' if seed else 'nightly'
            ev=read(f/f'evaluation_wide_{tag}.json')
            assert len(ev['recovery'])==(120 if seed else 0)
            times=read(f/'times.json')
            arms[seed]=dict(cut=ev['threshold'],unmatched=len(ev['candidates']),seconds=sum(times.values()))
            if seed:
                arms[seed].update(describe(ev['recovery']))
            rows.extend(ev['recovery'])
        stats[v]=dict(**describe(rows),arms=arms,clean=arms[0]['unmatched'],seconds=sum(a['seconds'] for a in arms.values()))
        data.append(rows)
    a,b=stats.values()
    gate={k:b[k]['hits']>a[k]['hits'] for k in ('overall','faint','track')}
    gate.update(clean=b['clean']<=a['clean'],time=b['seconds']<6*a['seconds'])
    out=dict(**stats,checks=gate,retain=all(gate.values()),paired=paired(*data))
    save(ROOT/'comparison.json',out)
    print(gate,out['paired'])

if __name__=='__main__':
    {'freeze':freeze,'extend':extend,'run':execute,'report':report}[sys.argv[1]]()
