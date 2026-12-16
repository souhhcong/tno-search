"""Search cached survey images using held-out validated options. No network access."""
from pathlib import Path
import argparse
import json
import os
import re
import shutil
import sys
from datetime import datetime,timezone
import time
import numpy as np
sys.path.insert(0, str(next(p for p in Path(__file__).resolve().parents if p.name == "scripts")))
import codepaths  # noqa: E402

codepaths.add()
from validated_search import FIELDS,OUT,reserve,read,sha
from search_images import install
from v5.measure import frame,parameters,Motion,fit_motion
from v4.long_search import run

C2=Path('data/decam_single_season/v4/c2')
E1=Path('data/decam_single_season/v5/e1')
FIELDS.update(c2=(54.2743,-29.0884,57680.,57724.,str(C2/'short/raw')),
              e1=(7.8744,-43.0096,57680.,57724.,str(E1/'raw')))
DEEP={'c2':C2/'long/raw','x1':Path('data/decam_single_season/v4/long_x1/raw')}

def accepted(root,key):
    audit=root/'audit.json'
    if not audit.is_file():
        return False
    if sha(root/'comparison.json')!=read(audit)[key]:
        raise RuntimeError(f'comparison integrity failure at {root}')
    result=read(root/'comparison.json')
    if sha(root/'freeze.json')!=(root/'freeze.sha256').read_text().split()[0]:
        raise RuntimeError(f'protocol integrity failure at {root}')
    return result['retain'] and all(result['checks'].values())

def configure(folder,field,deep):
    code=folder/'code'
    if deep:
        if field not in DEEP or not accepted(C2,'comparison_sha256'):
            raise ValueError('deep mode unavailable')
        source=C2/'long/code'
        hashes=read(C2/'freeze.json')['hashes']
        code.mkdir()
        for p in source.iterdir():
            if not p.is_file() or p.name=='fields.py':
                continue
            if sha(p)!=hashes[str(p)]:
                raise ValueError(p)
            shutil.copyfile(p,code/p.name)
        config=(*FIELDS[field][:2],57658.,57746.,str(DEEP[field]))
        (code/'fields.py').write_text(f'RA, DEC, LO, HI, RAW_DIR = {config!r}\nOUT = {str(folder)!r}\n')
    else:
        install(code,field,True)
    return {p.name:sha(p) for p in code.iterdir()}

def measure(folder,field,tag):
    for src in ['scripts/decam_single_season/v5/measure.py','scripts/common/s2_common.py']:
        if sha(Path(src))!=read(E1/'freeze.json')['hashes'][src]:
            raise ValueError(f'astrometry code mismatch {src}')
    peaks=read(folder/f'candidates_wide_{tag}.json')
    selected=[(i,p) for i,p in enumerate(peaks['candidates']) if p['score']>peaks['threshold']]
    results=[]
    start=time.monotonic()
    if selected:
        pointing=FIELDS[field][:2]
        w=frame(pointing)
        with np.load(folder/(tag+'.npz')) as z:
            m=Motion(z['mjd'],float(z['ref']),pointing)
            psi,phi,pix=z['psi'],z['phi'],float(z['pix'])
        for i,p in selected:
            initial=parameters(p,w)
            fit,status=fit_motion(m,psi,phi,pix,initial)
            ra,dec=w.pixel_to_world_values(fit[0],fit[1])
            results.append(dict(index=i,confirmed=False,status=status,ra=float(ra),dec=float(dec),
                                v_e=float(fit[2]),v_n=float(fit[3]),model_distance_au=float(1/fit[4])))
    with (folder/'measurements.json').open('x') as f:
        json.dump(dict(reference='unchanged peak indices, approximate distances only',measurements=results),
                  f,indent=2,allow_nan=False)
    return time.monotonic()-start

def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('field',choices=FIELDS)
    parser.add_argument('name',help='unused local run name')
    parser.add_argument('--deep',action='store_true',help='88-day window on X1 or C2 if validated')
    parser.add_argument('--injections',type=int,choices=[0,120],default=0,help='native CCD Moffat test sources')
    parser.add_argument('--seed',type=int,default=0)
    args=parser.parse_args()
    if args.seed<0 or bool(args.injections)!=bool(args.seed):
        parser.error('provide a positive seed with injections only')
    if not re.fullmatch('[A-Za-z0-9][A-Za-z0-9_.-]{0,79}',args.name):
        parser.error('choose a simple run name')
    if args.deep and (args.field not in DEEP or not accepted(C2,'comparison_sha256')):
        parser.error('deep mode requires a passing C2 audit and an X1 or C2 field')
    joint=accepted(E1,'sha256')
    raw=DEEP[args.field] if args.deep else Path(FIELDS[args.field][-1])
    reserve()
    if shutil.disk_usage('.').free<26_000_000_000:
        parser.error('insufficient disk headroom')
    for key,_,_,want in read(raw/'plan.json'):
        for _,ext in want:
            for kind in ('img','dqm'):
                path=raw/f'{key}_{ext}_{kind}.fits'
                if not path.is_file():
                    raise FileNotFoundError(path)
    folder=OUT/args.name
    if folder.exists():
        parser.error('run already exists')
    folder.mkdir(parents=True)
    hashes=configure(folder,args.field,args.deep)
    config=dict(start=datetime.now(timezone.utc).isoformat(),args=vars(args),hashes=hashes,
                joint=joint,plan_sha256=sha(raw/'plan.json'))
    (folder/'run.json').write_text(json.dumps(config,indent=2))
    times=run(folder,args.seed)
    arm=folder/f'seed_{args.seed}'
    tag='nightly_fakes120' if args.seed else 'nightly'
    if joint:
        times['joint']=measure(arm,args.field,tag)
    d=read(arm/f'evaluation_wide_{tag}.json')
    summary=dict(times=times,threshold=d['threshold'],total=len(d['recovery']),
                 recovered=sum(r['recovered'] for r in d['recovery']),
                 track=sum(r['track_recovered'] for r in d['recovery']),unconfirmed=len(d['candidates']))
    (folder/'summary.json').write_text(json.dumps(summary,indent=2))
    print(summary)

if __name__=='__main__':
    main()
