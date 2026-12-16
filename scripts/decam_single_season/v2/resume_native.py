"""Resume the unstarted trial from saved code with local imports enabled."""
from pathlib import Path
import json,os,sys,time,subprocess
from native_test import ROOT,SEED,N
code=ROOT/'trial/code'
folder=code.parent/f'seed_{SEED}'
maps=folder/f'nightly_fakes{N}.npz'
env=dict(os.environ,TNO_FIELD='s1',TNO_VERSION='trial',TMPDIR=str(Path('data/decam_single_season/v2/tmp').resolve()))
t=time.monotonic()
for step,args in [('process',['--seed',str(SEED),'--fakes',str(N)]),('stack',[str(maps)]),('evaluate',[str(maps)])]:
    with (folder/(step+'.resume.log')).open('x') as stream:
        subprocess.run([sys.executable,'-B',str(code/f's2_{step}.py'),*args],env=env,stdout=stream,stderr=subprocess.STDOUT,check=True)
elapsed=time.monotonic()-t
out={}
for v,seconds in [('baseline',67.94326654201723),('trial',elapsed)]:
    folder=ROOT/v/f'seed_{SEED}'
    d=json.loads((folder/f'evaluation_wide_nightly_fakes{N}.json').read_text())
    rows=d['recovery']
    out[v]=dict(timing=seconds,cut=d['threshold'],hits=sum(r['recovered'] for r in rows),
            track=sum(r['track_recovered'] for r in rows),faint=sum(r['mag']>=24.5 and r['recovered'] for r in rows),
            n_faint=sum(r['mag']>=24.5 for r in rows),unmatched=len(d['candidates']))
assert (ROOT/'baseline'/f'seed_{SEED}/fakes.json').read_bytes()==(ROOT/'trial'/f'seed_{SEED}/fakes.json').read_bytes()
print(out)
with (ROOT/'result.json').open('x') as f:
    json.dump(out,f,indent=2)
