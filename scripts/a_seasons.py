"""Retrieve the same fixed group of E1 detectors on adjacent seasons."""
from field_search import Field
from pathlib import Path
import validation_data as vd, sys
august="august" in sys.argv
import json, concurrent.futures as cf
f=Field.__new__(Field)
f.root=Path('data/candidate_a')
vd.RAW=f.raw=f.root/('august' if august else 'seasons')
f.raw.mkdir(exist_ok=True)
def load(prod):
    return json.loads((f.root/(prod+'.json')).read_text())
masks={Path(r['archive_filename']).name.replace('_ood_', '_ooi_'):r for r in load('dqmask')}
entries={}
for r in sorted(load('image'),key=lambda x:x['archive_filename']):
    name=Path(r['archive_filename']).name
    if name in masks and name[4:10] in (['170816','170820','170825'] if august else ['151103','151108','151113','171107','171114','171119']) and r['ifilter'][0] in 'riz':
        key=name.split('_ooi_')[0]
        entries[key]=(key,r,masks[name])
def plan(row):
    key,im,mk=row
    vd.header(row)
    hdr=json.loads((f.raw/f'{key}_hdr.json').read_text())
    want=[[i,h['EXTNAME']] for i,h in enumerate(hdr[1:],1) if h['EXTNAME'] in (['S23','S24'] if august else ['S17','S18','S23','S24'])]
    assert len(want)==(2 if august else 4)
    return key,im,mk,want
with cf.ThreadPoolExecutor(5) as pool:
    rows=list(pool.map(plan,entries.values()))
    (f.raw/'plan.json').write_text(json.dumps(rows))
    print(len(rows),flush=True)
    jobs=[]
    for key,im,mk,want in rows:
        for kind,r in [('img',im),('dqm',mk)]:
            if not all(f.path(key,ext,kind).exists() for _,ext in want):
                jobs.append(pool.submit(f.retrieve,key,kind,r['md5sum'],want))
    for j in jobs:j.result()
