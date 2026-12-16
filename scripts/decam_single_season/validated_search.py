"""Run the strongest accepted version on a cached field, in a new output directory.

This entry point selects only bundles that passed the precommitted comparisons.
A private run directory contains immutable inputs by reference and its own outputs.
"""
import argparse
from datetime import datetime,timezone
import hashlib
import json
import os
from pathlib import Path
import re
import shutil
import subprocess
import sys
import time

CACHE=Path('data/decam_single_season/v2')
OUT=Path('data/decam_single_season/search_runs')
FIELDS={
    's1':(42.82,0.,57680.,57732.,'data/decam_single_season/s1_blind/raw'),
    's2':(41.1937,-.9884,57680.,57724.,'data/common/s2_raw'),
    'x1':(34.4757,-4.9295,57680.,57724.,'data/decam_single_season/v2/x1/raw'),
    'x2':(35.6645,-6.4121,57680.,57724.,'data/decam_single_season/v2/x2/raw'),
}
def read(p):
    return json.loads(p.read_text())
def sha(path):
    with path.open('rb') as stream:
        return hashlib.file_digest(stream,'sha256').hexdigest()
def choose():
    results=[read(CACHE/f/'comparison.json') for f in ('x2','x1')]
    for field,result in zip(('x2','x1'),results):
        assert sha(CACHE/field/'freeze.json')==result['freeze_sha256']
        assert bool(result['retain'])==all(result['checks'].values())
    projector=all(r['retain'] for r in results)
    k=read(CACHE/'x1/kernel.json')
    kernel=k['speedup']>1.05 and not any(any(x) for x in k['discrepancies'])
    assert kernel==k['retain']
    return 'trial' if projector else 'baseline',kernel

def snapshot(code,field,version,kernel,native=False):
    exp='x1' if native else 'x2'
    source=CACHE/exp/version/'code'
    manifest=read(CACHE/exp/'freeze.json')['hashes']
    code.mkdir()
    files=['s2_common.py','s2_stack.py','s2_evaluate.py','s2_process.py','refine.py',
           'fast_stack.py','stack_kernel.c','resample.py']
    if native:
        files+=['native_test.py']
    for name in files:
        p=source/name
        if name=='stack_kernel.c' and kernel:
            p=CACHE/'x1/kernel/stack_kernel.c'
            expected=read(CACHE/'x1/freeze.json')['hashes'][str(p)]
        else:
            expected=manifest[str(p)]
        if sha(p)!=expected:
            raise RuntimeError(f'changed validated code {p}')
        shutil.copyfile(p,code/name)
    (code/'fields.py').write_text(
        f'RA, DEC, LO, HI, RAW_DIR = {FIELDS[field]!r}\nOUT = {str(code.parent)!r}\n')
    return {str(p):sha(p) for p in code.iterdir()}

def reserve():
    if shutil.disk_usage('.').free<24_000_000_000:
        raise RuntimeError('insufficient disk headroom')

def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('field',choices=FIELDS)
    parser.add_argument('run_name')
    parser.add_argument('--fakes',type=int,default=0,choices=range(0,501),metavar='0..500')
    parser.add_argument('--seed',type=int,default=0)
    parser.add_argument('--native',action='store_true',help='render Moffat injections before resampling')
    args=parser.parse_args()
    if not re.fullmatch(r'[A-Za-z0-9][A-Za-z0-9._-]{0,79}',args.run_name):
        parser.error('use a simple run name')
    if args.seed<0 or bool(args.fakes)!=bool(args.seed) or (args.native and not args.fakes):
        parser.error('choose a positive seed for injections only')
    reserve()
    version,kernel=choose()
    raw=Path(FIELDS[args.field][-1])
    for key,_,_,want in read(raw/'plan.json'):
        for _,ext in want:
            for kind in ('img','dqm'):
                path=raw/f'{key}_{ext}_{kind}.fits'
                if not path.is_file():
                    raise FileNotFoundError(path)
    root=OUT/args.run_name
    root.mkdir(parents=True,exist_ok=False)
    code=root/'code'
    hashes=snapshot(code,args.field,version,kernel,args.native)
    config=dict(start=datetime.now(timezone.utc).isoformat(),args=vars(args),version=version,
                fast_kernel=kernel,hashes=hashes,plan_sha256=sha(raw/'plan.json'))
    (root/'run.json').write_text(json.dumps(config,indent=2))
    env=dict(os.environ,TMPDIR=str(root.resolve()),S2_THREADS='8',S2_PREP_THREADS='3')
    tag='nightly'+(f'_fakes{args.fakes}' if args.fakes else '')
    target=root/f'seed_{args.seed}'
    times={}
    for step in ('process','stack','evaluate'):
        reserve()
        params=['--seed',str(args.seed),'--fakes',str(args.fakes)] if step=='process' else [str(target/(tag+'.npz'))]
        start=time.monotonic()
        with (root/f'{step}.log').open('x') as stream:
            subprocess.run([sys.executable,'-B',str(code/f's2_{step}.py'),*params],stdout=stream,stderr=subprocess.STDOUT,
                           env=env,check=True)
        times[step]=time.monotonic()-start
        print(step,round(times[step],2),'s',flush=True)
    ev=read(target/f'evaluation_wide_{tag}.json')
    out=dict(version=version,fast_kernel=kernel,seconds=times,cut=ev['threshold'],total=args.fakes,
             recovered=sum(r['recovered'] for r in ev['recovery']),
             track=sum(r['track_recovered'] for r in ev['recovery']),unconfirmed=len(ev['candidates']))
    (root/'summary.json').write_text(json.dumps(out,indent=2))
    print(out)
if __name__=='__main__':
    main()
