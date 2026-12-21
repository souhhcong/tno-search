"""Run the held-out validated search on cached survey images. All output stays local."""
import argparse
from datetime import datetime,timezone
import json
import os
from pathlib import Path
import re
import shutil
import subprocess
import sys
import time
sys.path.insert(0, str(next(p for p in Path(__file__).resolve().parents if p.name == "scripts")))
import codepaths  # noqa: E402

codepaths.add()
from validated_search import FIELDS, OUT, choose, read, reserve, sha, snapshot

C1=Path('data/decam_single_season/v3/c1')
FIELDS['c1']=(54.2743,-27.1116,57680.,57724.,'data/decam_single_season/v3/c1/raw')

def install(code,field,native):
    version,kernel=choose()
    snapshot(code,field,version,kernel,native)
    config=read(C1/'freeze.json')
    if sha(C1/'freeze.json')!=(C1/'freeze.sha256').read_text().split()[0]:
        raise ValueError('C1 manifest mismatch')
    result=read(C1/'comparison.json')
    if sha(C1/'comparison.json')!=read(C1/'audit.json')['comparison_sha256']:
        raise ValueError('C1 comparison mismatch')
    if not result['retain'] or not all(result['checks'].values()):
        raise ValueError('C1 gate did not pass')
    if (version,kernel)!=(config['version'],config['kernel']):
        raise ValueError('C1 parent version mismatch')
    for name in ('polish.py','s2_stack.py'):
        src=C1/'polish/code'/name
        if sha(src)!=config['hashes'][str(src)]:
            raise ValueError(f'Frozen file mismatch {name}')
        shutil.copyfile(src,code/name)
    return {p.name:sha(p) for p in code.iterdir()}

def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('field',choices=FIELDS)
    parser.add_argument('run_name')
    parser.add_argument('--fakes',type=int,default=0,metavar='N')
    parser.add_argument('--seed',type=int,default=0)
    parser.add_argument('--native',action='store_true',help='inject Moffat sources before reprojection')
    a=parser.parse_args()
    if not re.fullmatch('[A-Za-z0-9][A-Za-z0-9_.-]{0,79}',a.run_name):
        parser.error('choose a simple run name')
    if not 0<=a.fakes<=500 or a.seed<0 or bool(a.fakes)!=bool(a.seed) or (a.native and not a.fakes):
        parser.error('use 1–500 injections with a positive seed, or omit injection flags')
    reserve()
    raw=Path(FIELDS[a.field][-1])
    plan=raw/'plan.json'
    for key,_,_,want in read(plan):
        for _,ext in want:
            for kind in ('img','dqm'):
                path=raw/f'{key}_{ext}_{kind}.fits'
                if not path.is_file():
                    raise FileNotFoundError(path)
    folder=OUT/a.run_name
    if folder.exists():
        parser.error('run already exists, choose an unused name')
    folder.mkdir(parents=True)
    code=folder/'code'
    hashes=install(code,a.field,a.native)
    config=dict(version='v3',args=vars(a),start=datetime.now(timezone.utc).isoformat(),hashes=hashes,
                plan_sha256=sha(plan))
    (folder/'run.json').write_text(json.dumps(config,indent=2))
    env=dict(os.environ,TMPDIR=str(folder.resolve()),S2_THREADS='8',S2_PREP_THREADS='3')
    tag='nightly'+(f'_fakes{a.fakes}' if a.fakes else '')
    arm=folder/f'seed_{a.seed}'
    times={}
    for step in ('process','stack','evaluate'):
        reserve()
        args=['--seed',str(a.seed),'--fakes',str(a.fakes)] if step=='process' else [str(arm/(tag+'.npz'))]
        start=time.monotonic()
        with (folder/f'{step}.log').open('x') as stream:
            subprocess.run([sys.executable,'-B',str(code/f's2_{step}.py'),*args],env=env,
                           stdout=stream,stderr=subprocess.STDOUT,check=True)
        times[step]=time.monotonic()-start
        print(step,round(times[step],2),'s',flush=True)
    d=read(arm/f'evaluation_wide_{tag}.json')
    summary=dict(times=times,threshold=d['threshold'],total=a.fakes,
                 recovered=sum(x['recovered'] for x in d['recovery']),
                 track=sum(x['track_recovered'] for x in d['recovery']),unconfirmed=len(d['candidates']))
    (folder/'summary.json').write_text(json.dumps(summary,indent=2))
    print(summary)
if __name__=='__main__':
    main()
