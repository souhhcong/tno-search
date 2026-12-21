"""One-shot comparison. Freeze before acquisition. Resume completed stages by hash only."""
import hashlib, json, os, shutil, subprocess, sys, time
from datetime import datetime,timezone
from pathlib import Path
ROOT = Path("data/decam_single_season/v2/x2")
SRC = Path("scripts/decam_single_season/v2")
SEEDS = [0,20261214,20261215]
def now():
    return datetime.now(timezone.utc).isoformat()
def digest(p):
    with Path(p).open('rb') as f:
        return hashlib.file_digest(f,'sha256').hexdigest()
def save(p,obj):
    with p.open('x') as f:
        json.dump(obj,f,indent=2,allow_nan=False)
def read(p):
    return json.loads(p.read_text())
def freeze():
    ROOT.mkdir()
    for version in ('baseline','trial'):
        dest = ROOT/version/'code'
        dest.mkdir(parents=True)
        for f in ['s2_common.py','fields.py','s2_process.py','resample.py','s2_stack.py','s2_evaluate.py','refine.py','fast_stack.py','stack_kernel.c','paired.py','acquire.py']:
            source = SRC/f
            if version=='baseline' and f=='s2_process.py':
                source = Path('scripts')/f
            text = source.read_text()
            if version=='trial' and f=='s2_stack.py':
                old='threshold = max(c[metric] for c in null)'
                assert text.count(old)==1
                text=text.replace(old,'threshold = max(7.1, max(c[metric] for c in null))')
            (dest/f).write_text(text)
        for f in ['s2_stack.py','s2_evaluate.py','refine.py','fast_stack.py','stack_kernel.c']:
            assert digest(SRC/f)==digest(Path('scripts')/f)
    files=list(ROOT.glob('*/code/*'))+[Path('scripts')/n for n in ['common/validation_data.py','decam_single_season/validation_download.py','common/known_query.py']]
    settings=dict(frozen=now(),field='DES X2 35.6645,-6.4121',mjd=[57680.,57724.],bands='riz',seeds=SEEDS,
        counts=[0,120,120],area_deg2=1/36,model='S1 wide distributions, pre-template injection at homogenized resolution',
        baseline='original wide, maximum surviving negative score per arm',
        trial='0.8 pixel prefilter and seeing compensation, 32 px mesh, separable filter, max(7.1, negative maximum)',
        matching='strict above cut and <2 arcsec prefit reference, secondary also <2 arcsec all-night RMS',
        metrics='Pool 240 paired injections including gaps. Exact 95% binomial intervals and paired two-sided sign test. Report both seeds separately. Faint >=24.5. Median fitted RMS on mutual hits. Total process + stack time, 3 arms. Count all clean peaks conservatively.',
        decision='Retain bundle only for strictly more total hits, at least as many track hits and faint hits, no extra clean peaks, shorter aggregate process+stack time. No changes on X2.',
        hashes={str(p):digest(p) for p in files})
    save(ROOT/'freeze.json',settings)
    print(digest(ROOT/'freeze.json'))
    (ROOT/'freeze.sha256').write_text(digest(ROOT/'freeze.json')+'  '+str(ROOT/'freeze.json')+'\n')
    for p in list(ROOT.glob('*/code/*'))+[ROOT/'freeze.json',ROOT/'freeze.sha256']:
        p.chmod(0o444)
def verify(files):
    for p,h in files.items():
        if digest(p)!=h:
            raise RuntimeError(f'changed {p}')
def run():
    assert digest(ROOT/'freeze.json')==(ROOT/'freeze.sha256').read_text().split()[0]
    verify(read(ROOT/'freeze.json')['hashes'])
    raw=ROOT/'raw'
    inputs=ROOT/'inputs.json'
    if not inputs.exists():
        files=[raw/'plan.json']
        for key,im,m,want in read(raw/'plan.json'):
            for i,ext in want:
                files.extend(raw/f'{key}_{ext}_{k}.fits' for k in ['img','dqm'])
        save(inputs,{str(p):digest(p) for p in files})
    verify(read(inputs))
    for i,seed in enumerate(SEEDS):
        for version in (('baseline','trial') if i%2==0 else ('trial','baseline')):
            folder=ROOT/version/f'seed_{seed}'
            folder.mkdir(exist_ok=True)
            code=ROOT/version/'code'
            n=120 if seed else 0
            tag='nightly_fakes120' if seed else 'nightly'
            maps=folder/(tag+'.npz')
            env=dict(os.environ,TNO_FIELD='x2',TNO_VERSION=version,TMPDIR=str(Path('data/decam_single_season/v2/tmp').resolve()),S2_THREADS='8',S2_PREP_THREADS='3')
            for step,args,products in [
                ('process',['--seed',str(seed),'--fakes',str(n)],[maps,folder/'fakes.json']),
                ('stack',[str(maps)],[folder/f'candidates_wide_{tag}.json']),
                ('evaluate',[str(maps)],[folder/f'evaluation_wide_{tag}.json'])]:
                record=folder/(step+'.json')
                if record.exists():
                    verify(read(record)['hashes'])
                    continue
                if shutil.disk_usage('.').free < 24_000_000_000:
                    raise RuntimeError("disk reserve")
                verify(read(ROOT/'freeze.json')['hashes'])
                print(now(),version,seed,step,flush=True)
                start=time.monotonic()
                with (folder/(step+'.log')).open('x') as log:
                    subprocess.run([sys.executable,'-B',str(code/f's2_{step}.py'),*args],env=env,stdout=log,stderr=subprocess.STDOUT,check=True)
                save(record,dict(seconds=time.monotonic()-start,hashes={str(p):digest(p) for p in products}))
    verify(read(inputs))
    verify(read(ROOT/'freeze.json')['hashes'])
    save(ROOT/'sealed.json',dict(completed=now(),hashes={str(p):digest(p) for p in ROOT.glob('*/seed_*/*.json')}))
if __name__=='__main__':
    {'freeze':freeze,'run':run}[sys.argv[1]]()
