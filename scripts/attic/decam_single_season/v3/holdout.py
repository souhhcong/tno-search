"""One-field blind paired comparison of two search stages over identical native injection maps."""
from datetime import datetime,timezone
from pathlib import Path
import os
import json
import sys
import shutil
import subprocess
import time
import hashlib
sys.path.insert(0, str(next(p for p in Path(__file__).resolve().parents if p.name == "scripts")))
import codepaths  # noqa: E402

codepaths.add()
from validated_search import choose,snapshot,FIELDS,reserve,sha,read
from v2.compare import paired,describe
from v3.build import add_polish,link_inputs,save

ROOT=Path('data/decam_single_season/v3/c1')
SEEDS=[0,20261219,20261220]
FIELDS['c1']=(54.2743,-27.1116,57680.,57724.,str(ROOT/'raw'))
def now():
    return datetime.now(timezone.utc).isoformat()

def freeze():
    version,kernel=choose()
    dev=read(Path('data/decam_single_season/v3/dev_x2b')/version/'summary.json')
    assert dev['0']['unmatched']<=dev['0']['previous_unmatched']
    assert sum(d['gained']-d['lost'] for d in dev.values())>0
    ROOT.mkdir()
    for name in ['base','polish']:
        code=ROOT/name/'code'
        code.parent.mkdir()
        snapshot(code,'c1',version,kernel,native=True)
        if name=='polish':
            add_polish(code)
    shutil.copyfile('scripts/decam_single_season/v2/acquire.py',ROOT/'base/code/acquire.py')
    sources=list(ROOT.glob('*/code/*'))+[Path('scripts')/f for f in [
        'decam_single_season/v3/holdout.py','decam_single_season/v3/polish.py','decam_single_season/v3/build.py','decam_single_season/validated_search.py','decam_single_season/v2/compare.py',
        'decam_single_season/v2/paired.py','common/validation_data.py','decam_single_season/validation_download.py','common/known_query.py']]
    save(ROOT/'freeze.json',dict(frozen=now(),version=version,kernel=kernel,pointing=FIELDS['c1'],
        seeds=SEEDS,counts=[0,120,120],area_deg2=1/36,injection='per-chip Moffat, beta=3.5, 2x2, X1 distribution and rendering',
        change='if original shape passes, score >7, failed flux and >=3 nights clipped, refit at cap 16. Recheck shape, flux and cap 4, retain lesser score. Both signs.',
        match='original S2 prefit <2 arcsec above cut. Track additionally <2 arcsec RMS.',
        gate='require more total, more bright (<23), no fewer faint (>=24.5) or track, no extra clean peaks, no slower than 1.10x aggregate search time. No tuning on C1.',
        hashes={str(p):sha(p) for p in sources}))
    (ROOT/'freeze.sha256').write_text(sha(ROOT/'freeze.json')+'  '+str(ROOT/'freeze.json')+'\n')
    for p in ROOT.rglob('*'):
        if p.is_file():
            p.chmod(0o444)
    print(sha(ROOT/'freeze.json'))

def verify(hashes):
    for p,h in hashes.items():
        if sha(Path(p))!=h:
            raise RuntimeError(p)

def run():
    assert sha(ROOT/'freeze.json')==(ROOT/'freeze.sha256').read_text().split()[0]
    settings=read(ROOT/'freeze.json')
    verify(settings['hashes'])
    raw=ROOT/'raw'
    files=[raw/'plan.json']
    for key,im,mask,want in read(raw/'plan.json'):
        files.extend(raw/f'{key}_{ext}_{kind}.fits' for i,ext in want for kind in ('img','dqm'))
    save(ROOT/'inputs.json',{str(p):sha(p) for p in files})
    env=dict(os.environ,TMPDIR=str(Path('data/decam_single_season/v2/tmp').resolve()),S2_THREADS='8',S2_PREP_THREADS='3')
    def step(version,seed,stage):
        reserve()
        code=ROOT/version/'code'
        folder=code.parent/f'seed_{seed}'
        tag='nightly_fakes120' if seed else 'nightly'
        args=['--fakes',str(120 if seed else 0),'--seed',str(seed)] if stage=='process' else [str(folder/(tag+'.npz'))]
        print(now(),version,seed,stage,flush=True)
        start=time.monotonic()
        with (folder/(stage+'.log')).open('x') as out:
            subprocess.run([sys.executable,'-B',str(code/f's2_{stage}.py'),*args],env=env,stdout=out,stderr=subprocess.STDOUT,check=True)
        return time.monotonic()-start
    times={}
    for i,seed in enumerate(SEEDS):
        folder=ROOT/'base'/f'seed_{seed}'
        folder.mkdir()
        times[seed]=dict(process=step('base',seed,'process'))
        link_inputs(folder,ROOT/'polish'/folder.name,seed)
        for v in (['base','polish'] if i%2==0 else ['polish','base']):
            times[seed][v]=step(v,seed,'stack')
    verify(settings['hashes'])
    verify(read(ROOT/'inputs.json'))
    save(ROOT/'sealed.json',dict(completed=now(),seconds=times,
         hashes={str(p):sha(p) for p in ROOT.glob('*/seed_*/*') if p.suffix in ('.json','.npz')}))
    for seed in SEEDS:
        for v in ('base','polish'):
            step(v,seed,'evaluate')
    report()
def report():
    seal=read(ROOT/'sealed.json')
    verify(seal['hashes'])
    records={}
    metrics={}
    for v in ('base','polish'):
        rows=[]
        arms={}
        for seed in SEEDS:
            folder=ROOT/v/f'seed_{seed}'
            tag='nightly_fakes120' if seed else 'nightly'
            d=read(folder/f'evaluation_wide_{tag}.json')
            assert len(d['recovery'])==(120 if seed else 0)
            item=dict(cut=d['threshold'],unmatched=len(d['candidates']))
            if seed:
                item.update(describe(d['recovery']))
            rows.extend(d['recovery'])
            arms[seed]=item
        records[v]=rows
        metrics[v]=dict(**describe(rows),bright=sum(r['mag']<23 and r['recovered'] for r in rows),
                        n_bright=sum(r['mag']<23 for r in rows),arms=arms,clean=arms[0]['unmatched'],
                        seconds=sum(x[v] for x in seal['seconds'].values()))
    a,b=metrics.values()
    gate=dict(total=b['overall']['hits']>a['overall']['hits'],bright=b['bright']>a['bright'],
              track=b['track']['hits']>=a['track']['hits'],faint=b['faint']['hits']>=a['faint']['hits'],
              clean=b['clean']<=a['clean'],time=b['seconds']<=1.10*a['seconds'])
    comparison=dict(**metrics,paired=paired(*records.values()),checks=gate,retain=all(gate.values()))
    save(ROOT/'comparison.json',comparison)
    print(gate,comparison['paired'],flush=True)

if __name__=='__main__':
    {'freeze':freeze,'run':run}[sys.argv[1]]()
