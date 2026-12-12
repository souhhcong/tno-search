"""Public E1 field only. No candidate information used."""
import json,requests,concurrent.futures as cf
from pathlib import Path
import numpy as np
import known_query as k
from validation_data import API
root=Path('data/candidate_a')
k.OUT=str(root)
(root/'skybot').mkdir(exist_ok=True,parents=True)
a,d=7.8744,-43.0096
plans=sum((json.loads(Path(f'data/{s}/raw/plan.json').read_text()) for s in ('v5/e1','v6/e1_epochs')),[])
def lookup(day):
    t=np.mean([im['mjd_obs'] for _,im,*_ in plans if int(im['mjd_obs']-.625)==day])
    k.skybot(str(day),t,a,d)
    print(day,flush=True)
def season(prod):
    path=root/(prod+'.json')
    if path.exists():return
    payload=dict(outfields=['md5sum','archive_filename','ifilter','exposure','dateobs_center','ra_center','dec_center','filesize'],
                 search=[['instrument','decam'],['proc_type','instcal'],['prod_type',prod],['ra_center',a-.06,a+.06],['dec_center',d-.06,d+.06],['caldat','2014-07-01','2019-03-01'],['exposure',89,1000]])
    r=requests.post(API+'/adv_search/find/?limit=5000',json=payload,timeout=120)
    r.raise_for_status()
    rows=r.json()[1:]
    assert len(rows)<4999
    path.write_text(json.dumps(rows))
    print(prod,len(rows),flush=True)
with cf.ThreadPoolExecutor(4) as pool:
    jobs=[pool.submit(season,p) for p in ('image','dqmask')]+[pool.submit(lookup,n) for n in sorted({int(im['mjd_obs']-.625) for _,im,*_ in plans})]
    for j in jobs:j.result()
for p in (root/'skybot').glob('*.txt'):
    if not p.stat().st_size:
        day=int(p.stem)
        t=np.mean([im['mjd_obs'] for _,im,*_ in plans if int(im['mjd_obs']-.625)==day])
        r=requests.get(k.SKYBOT,params={'-ep':f'{t+2400000.5:.6f}','-ra':a,'-dec':d,'-rd':2.5,'-mime':'text','-output':'all','-loc':'807','-filter':0,'-objFilter':'111'},timeout=90)
        r.raise_for_status()
        if r.text.startswith('# Flag: 1'):
            p.write_text(r.text)
            print('widened',day,flush=True)
