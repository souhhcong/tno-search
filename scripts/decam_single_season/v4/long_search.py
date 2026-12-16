"""An enlarged reference-centered grid with a memory-bounded template and coarser seed bank."""
from pathlib import Path
import os,shutil,json,sys,subprocess,time
sys.path.insert(0, str(next(p for p in Path(__file__).resolve().parents if p.name == "scripts")))
import codepaths  # noqa: E402
codepaths.add()
from validated_search import snapshot,choose,FIELDS,sha,read
from v2.compare import describe,paired
ROOT=Path('data/decam_single_season/v4/long_x1')
REFERENCE=Path('data/decam_single_season/v2/x1/trial')

def prepare(root,field,ra,dec,version,kernel):
    code=root/'code'
    FIELDS[field]=(ra,dec,57658.,57746.,str(root/'raw'))
    snapshot(code,field,version,kernel,native=True)
    proc=code/'s2_process.py'
    text=proc.read_text()
    text=text[:text.index('ext_e =')]+'''# Support all 250 AU paths over an 88-day span, including drift and fitting margin.
ext_e, ext_n = 990, 690
'''+text[text.index('NX, NY ='):]
    text=text.replace('yy, xx = np.mgrid[0:NY, 0:NX]','')
    text=text.replace('    tmpl = np.nanmedian(np.stack([x["img"] for x in bx]), axis=0)','''    tmpl = np.empty((NY,NX),np.float32)
    for first in range(0, NY, 64):
        block = slice(first,first+64)
        tmpl[block] = np.nanmedian(np.stack([x["img"][block] for x in bx]), axis=0)''')
    text=text.replace('        d = x["img"] - tmpl','        d = x.pop("img") - tmpl')
    text=text.replace('    lst = nights[n]','    lst = nights.pop(n)')
    assert 'nights.pop' in text and 'tmpl[block]' in text
    # This runner never exports exposure differences. Fail explicitly instead of using consumed buffers.
    text=text.replace('if EXPORT:\n    allx', 'if EXPORT:\n    raise ValueError("Long search does not retain exposure differences")\n    allx')
    proc.write_text(text)
    stack=code/'s2_stack.py'
    stack.write_text(stack.read_text().replace('1.25*SPIX if args.wide','2.0*SPIX if args.wide'))
    return {str(p):sha(p) for p in code.iterdir()}

def run(root,seed):
    if shutil.disk_usage('.').free<26_000_000_000:
        raise RuntimeError("disk reserve")
    env=dict(os.environ,S2_THREADS='8',S2_PREP_THREADS='2',TMPDIR=str(Path('data/decam_single_season/v2/tmp').resolve()))
    tag='nightly_fakes120' if seed else 'nightly'
    folder=root/f'seed_{seed}'
    folder.mkdir()
    seconds={}
    for step in ('process','stack','evaluate'):
        start=time.monotonic()
        params=['--seed',str(seed),'--fakes',str(120 if seed else 0)] if step=='process' else [str(folder/(tag+'.npz'))]
        print(seed,step,flush=True)
        with (folder/f'{step}.log').open('x') as stream:
            subprocess.run([sys.executable,'-B',str(root/'code'/f's2_{step}.py'),*params],env=env,
                           stdout=stream,stderr=subprocess.STDOUT,check=True)
        seconds[step]=time.monotonic()-start
    with (folder/'times.json').open('x') as f:
        json.dump(seconds,f,indent=2)
    return seconds

def dev():
    raw=ROOT/'raw'
    plan=read(raw/'plan.json')
    for key,_,_,want in plan:
        for _,ext in want:
            for kind in ('img','dqm'):
                assert (raw/f'{key}_{ext}_{kind}.fits').is_file()
    assert Path('data/decam_single_season/v3/c1/comparison.json').exists(), 'do not overlap with C1 timings'
    version,kernel=choose()
    hashes=prepare(ROOT,'long_x1',34.4757,-4.9295,version,kernel)
    with (ROOT/'design.json').open('x') as f:
        json.dump(dict(hashes=hashes,plan=sha(raw/'plan.json'),seeds=[20261217,20261218,0],
                       spacing=2.,period=[57658,57746],reference=57702,model='native Moffat'),f,indent=2)
    results={}
    old,new=[],[]
    for seed in (20261217,20261218,0):
        times=run(ROOT,seed)
        tag='nightly_fakes120' if seed else 'nightly'
        a,b=[d/f'seed_{seed}' for d in (REFERENCE,ROOT)]
        assert sha(a/'fakes.json')==sha(b/'fakes.json')
        ref,trial=[read(d/f'evaluation_wide_{tag}.json') for d in (a,b)]
        old.extend(ref['recovery'])
        new.extend(trial['recovery'])
        item=dict(seconds=times,unmatched=len(trial['candidates']),threshold=trial['threshold'])
        if seed:
            item.update(describe(trial['recovery']))
        results[seed]=item
        with (b/'summary.json').open('x') as f:
            json.dump(item,f,indent=2)
        print(seed,item.get('overall'),item['unmatched'],flush=True)
    out=dict(arms=results,old=describe(old),new=describe(new),paired=paired(old,new))
    with (ROOT/'result.json').open('x') as f:
        json.dump(out,f,indent=2)
if __name__=='__main__':
    dev()
