"""Build isolated snapshots for the recentering experiment, preserving all previous artifacts."""
import json, os, shutil, subprocess, sys, time
from pathlib import Path
import hashlib
ROOT=Path('data/decam_single_season/v3')
DEV=Path('data/decam_single_season/v2/x2')
SRC=Path('scripts/decam_single_season/v3')
def read(path):
    return json.loads(path.read_text())
def save(path,obj):
    with path.open('x') as f:
        json.dump(obj,f,indent=2,allow_nan=False)
def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()

def add_polish(code):
    shutil.copyfile(SRC/'polish.py',code/'polish.py')
    p=code/'s2_stack.py'
    text=p.read_text()
    anchor='        for score, pos, v, param, p, f in zip(scores, positions, vel, params[t], ps, fs):'
    assert text.count(anchor)==1
    text=text.replace(anchor,'''        if args.wide:
            from polish import polish
            polished_paths = models[t] + (vel-velocity)[..., None]*dt
            polish(full_p, full_f, dt, pix, scores, positions, vel, polished_paths, ps, fs,
                   tracks, sign, limits, TARGET_FWHM)
'''+anchor)
    p.write_text(text)

def run_search(code,folder,field,version,seed):
    env=dict(os.environ,TNO_FIELD=field,TNO_VERSION=version,S2_THREADS='8',
             TMPDIR=str(Path('data/decam_single_season/v2/tmp').resolve()))
    tag='nightly_fakes120' if seed else 'nightly'
    start=time.monotonic()
    for command in ['stack','evaluate']:
        with (folder/(command+'.log')).open('x') as stream:
            subprocess.run([sys.executable,'-B',str(code/f's2_{command}.py'),str(folder/(tag+'.npz'))],
                           env=env,stdout=stream,stderr=subprocess.STDOUT,check=True)
    return time.monotonic()-start

def link_inputs(src,folder,seed):
    folder.mkdir(parents=True)
    for name in ['fakes.json','nightly_fakes120.npz' if seed else 'nightly.npz']:
        if not (src/name).is_file():
            raise FileNotFoundError(src/name)
        (folder/name).symlink_to(os.path.relpath(src/name,folder))

def dev():
    if not (Path('data/decam_single_season/v2/x1')/'kernel.json').exists():
        raise RuntimeError('Do not interfere with held-out timings')
    for version in ['trial','baseline']:
        root=ROOT/'dev_x2b'/version
        code=root/'code'
        shutil.copytree(DEV/version/'code',code,copy_function=shutil.copyfile)
        add_polish(code)
        save(root/'hashes.json',{p.name:sha(p) for p in code.iterdir() if p.is_file()})
        summary={}
        for seed in read(DEV/'freeze.json')['seeds']:
            src=DEV/version/f'seed_{seed}'
            folder=root/f'seed_{seed}'
            link_inputs(src,folder,seed)
            seconds=run_search(code,folder,'x2',version,seed)
            name='evaluation_wide_nightly'+('_fakes120' if seed else '')+'.json'
            base,new=read(src/name),read(folder/name)
            before,after=base['recovery'],new['recovery']
            assert len(before)==len(after)
            summary[seed]=dict(seconds=seconds,cut=new['threshold'],previous_cut=base['threshold'],
                hits=sum(r['recovered'] for r in after),previous=sum(r['recovered'] for r in before),
                gained=sum(b['recovered'] and not a['recovered'] for a,b in zip(before,after)),
                lost=sum(a['recovered'] and not b['recovered'] for a,b in zip(before,after)),
                track=sum(r['track_recovered'] for r in after),previous_track=sum(r['track_recovered'] for r in before),
                unmatched=len(new['candidates']),previous_unmatched=len(base['candidates']))
            print(version,seed,summary[seed],flush=True)
        save(root/'summary.json',summary)
if __name__=='__main__':
    dev()
