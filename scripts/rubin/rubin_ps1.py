"""Small assisted PS1 warp recovery benchmark. Offline unless --fetch is given."""
import argparse
import json
import shutil

import requests
from astropy.time import Time
from requests.adapters import HTTPAdapter
from urllib3.util.retry import Retry

from scripts.rubin.rubin_history import targets
from scripts.rubin.rubin_mpc import MPC
from scripts.rubin.rubin_mpc_replay import archived
from scripts.rubin.rubin_progressive import DEST, measure, setup, write
from scripts.common.rubin_orbit import Observation, correct, regions

ROOT = DEST/'ps1'
URL = 'https://ps1images.stsci.edu/cgi-bin/'
SIZE = 256


def prepare(key, rows, dates, device):
    model, early, _, initial = setup(rows, dates, device)
    orbit = initial
    train = list(early)
    for obs in archived(key, model.frame, ('F51','F52'), .2):
        if obs.night >= '2015' and measure(next(regions(model, orbit, [obs])), obs)['hit']:
            train.append(obs)
            orbit = correct(model, train, orbit.state)
    return model, early, initial, train, orbit


def reference(key):
    records = json.loads((MPC/(key+'.json')).read_text())[0]['ADES_DF']
    return {r['obstime']:r for r in records if r['stn']=='F51' and not r['deprecated']
            and r['Obstype']=='optical' and '2010'<=r['obstime']<'2015' and r['band']!='w'}


def epoch(frame, stamp, ra, dec):
    return Observation.make(frame,'F51',Time(stamp,scale='utc').tai.mjd,ra,dec,.25,stamp)


def get(session, path, **params):
    res = session.get(URL+path, params=params, timeout=35)
    res.raise_for_status()
    return res


def fetch(key, model, orbit, rows, session):
    # Use times and bands only. Predict the center without the historical coordinates.
    refs = reference(key)
    times = sorted(refs, key=lambda t:(refs[t]['band'] in list('grizy'), t), reverse=True)
    if not times:
        return []
    epochs = [epoch(model.frame,t,rows[0]['r:ra'],rows[0]['r:dec']) for t in times]
    plans = list(zip(times,regions(model,orbit,epochs)))
    chosen = []
    seen = set()
    for stamp, pred in plans:
        if stamp[:10] in seen or len(chosen)>=2:
            continue
        point = dict(ra=round(pred['ra'],7),dec=round(pred['dec'],7))
        table = ROOT/f"{key}_{point['ra']}_{point['dec']}.txt"
        if not table.exists():
            body = get(session,'ps1filenames.py',type='warp',filters='grizy',**point).text
            if not body.startswith('projcell'):
                raise ValueError(body[:200])
            table.write_text(body)
        head,*lines = table.read_text().splitlines()
        visits = [dict(zip(head.split(),line.split())) for line in lines if line.strip()]
        mjd = Time(stamp).utc.mjd
        matches = [v for v in visits if abs(float(v['mjd'])-mjd)*86400<65
                   and v['badflag']=='0' and v['type']=='warp']
        if not matches:
            continue
        v = min(matches,key=lambda v:abs(float(v['mjd'])-mjd))
        path = ROOT/f"ps1_{key}_{v['shortname']}"
        if not path.exists():
            if shutil.disk_usage(ROOT).free < 20_100_000_000 or len(list(ROOT.glob('*.fits')))>=24:
                raise RuntimeError('sample or disk limit')
            data = get(session,'fitscut.cgi',format='fits',red=v['filename'],size=SIZE,**point).content
            if not data.startswith(b'SIMPLE') or len(data)>1000000 or len(data)%2880:
                raise ValueError(data[:150])
            with path.open('xb') as f:
                f.write(data)
        chosen.append(dict(key=key,stamp=stamp,path=path.name,remote=v['filename'],**point))
        print(key,stamp,path.name,flush=True)
        seen.add(stamp[:10])
    return chosen


def download(device):
    ROOT.mkdir(exist_ok=True,parents=True)
    session = requests.Session()
    session.mount('https://',HTTPAdapter(max_retries=Retry(total=2,backoff_factor=1,status_forcelist=[502,503,504])))
    manifest = []
    for key,rows,dates in sorted(targets(),key=lambda x:x[0] not in ('Gonggong','Ritona')):
        model,_,_,_,orbit = prepare(key,rows,dates,device)
        chosen = fetch(key,model,orbit,rows,session)
        print(key,len(chosen),flush=True)
        manifest.extend(chosen)
        (ROOT/'manifest.json').write_text(json.dumps(manifest,indent=2))



def pairs(model, early, initial, fields):
    """Test every first-night peak. Use no pointing anchors for association."""
    (first, sources), (second, candidates) = fields
    if not len(sources) or not len(candidates):
        return []
    one = [epoch(model.frame,first,*p[:2]) for p in sources]
    two = [epoch(model.frame,second,*p[:2]) for p in candidates]
    prior = next(regions(model,initial,one[:1]))
    matches = []
    for a in one:
        if not measure(prior,a)['hit']:
            continue
        fit = correct(model,early+[a],initial.state)
        if not fit.bound:
            continue
        gate = next(regions(model,fit,two[:1]))
        for b in two:
            if measure(gate,b)['hit']:
                full = correct(model,early+[a,b],fit.state)
                if full.bound:
                    matches.append((full,a,b))
    return matches


def score(key,rows,dates,entries,device):
    import numpy as np
    from scripts.rubin.rubin_history import historical
    from scripts.rubin.ps1_peaks import read_warp,select
    model,early,initial,train,assisted = prepare(key,rows,dates,device)
    orbit = assisted
    refs = reference(key)
    results = []
    accepted = []
    fields = []
    for item in sorted(entries,key=lambda x:x['stamp'],reverse=True):
        stamp = item['stamp']
        utc = Time(stamp)
        wcs,points,valid = read_warp(ROOT/item['path'],utc)
        fields.append((stamp,points))
        when = epoch(model.frame,stamp,item['ra'],item['dec'])
        prior = next(regions(model,orbit,[when]))
        pick = select(points,prior)
        controls = sum(select(points,prior,x,y) is not None
                       for x in range(-20,21,10) for y in range(-20,21,10) if x or y)
        if pick is not None:
            obs = epoch(model.frame,stamp,*pick[:2])
            accepted.append(obs)
            orbit = correct(model,train+accepted,orbit.state)
        # Score after association. An incorrect acceptance still updates the fit.
        ref = refs[stamp]
        ra,dec = float(ref['ra']),float(ref['dec'])
        x,y = np.rint(wcs.all_world2pix([[ra,dec]],0)[0]).astype(int)
        covered = 0<=y<valid.shape[0] and 0<=x<valid.shape[1] and valid[y,x]
        truth = epoch(model.frame,stamp,ra,dec)
        direct = next(regions(model,initial,[when]))
        def offset(a,d):
            return (ra-a)*3600*np.cos(np.deg2rad(dec)),(dec-d)*3600
        dx,dy = offset(direct['ra'],direct['dec'])
        err = np.hypot(*offset(*pick[:2])) if pick is not None else np.nan
        results.append(dict(key=key,date=stamp,anchors=len(train)-len(early),
                            direct_error=np.hypot(dx,dy),direct_in_box=int(max(abs(dx),abs(dy))<32),
                            predicted_error=measure(prior,truth)['error'],major=prior['major'],
                            minor=prior['minor'],peaks=len(points),controls=controls,
                            reference_pixel_valid=int(covered),valid_fraction=float(valid.mean()),
                            ra=pick[0] if pick is not None else None,dec=pick[1] if pick is not None else None,
                            contrast=pick[2] if pick is not None else None,error=err,success=int(err<=1)))
    # Isolate the information carried by pixel measurements without including
    # the pointing anchors in this refit. Selection itself remains assisted.
    pixels = correct(model,early+accepted,initial.state) if accepted else initial
    links = pairs(model,early,initial,fields) if len(fields)==2 else []
    paired = initial
    verified = False
    if len(links)==1:
        paired,a,b = links[0]
        def separation(obs):
            ref = refs[obs.night]
            truth = epoch(model.frame,obs.night,float(ref['ra']),float(ref['dec']))
            u,v = [np.r_[o.xy/206264.806,1.] for o in (obs,truth)]
            return np.arctan2(np.linalg.norm(np.cross(u,v)),u@v)*206264.806
        verified = max(separation(a),separation(b))<=1
    print(key,'pairs',len(links),'verified',verified,flush=True)
    name = rows[0]['f:sso_name']
    site,stamp,mjd,ra,dec = next(x for x in historical(key,name) if x[1].startswith('2013'))
    goal = Observation.make(model.frame,site,mjd,ra,dec,.15,stamp)
    checks = []
    for target in [goal]+archived(key,model.frame,('W84',),.15):
        line = dict(key=key,date=target.night,source='Horizons' if target is goal else 'MPC',
                    accepted=len(accepted),pairs=len(links),verified=int(verified))
        for label,fit in [('rubin',initial),('assisted',assisted),('pixels',pixels),
                          ('combined',orbit),('pair',paired)]:
            m = measure(next(regions(model,fit,[target])),target)
            line.update({label+'_'+k:m[k] for k in ('area','error','hit')})
        checks.append(line)
    return results,checks


def run(device):
    from scripts.common.image_cache import images
    manifest = json.loads((ROOT/'manifest.json').read_text())
    results,checks = [],[]
    with images(*(ROOT/m['path'] for m in manifest)):
        for key,rows,dates in targets():
            entries = [m for m in manifest if m['key']==key]
            if not entries:
                print(key,'no sample')
                continue
            scores,forecasts = score(key,rows,dates,entries,device)
            results.extend(scores)
            checks.extend(forecasts)
            print(key,[(r['success'],round(r['error'],3),r['controls']) for r in scores],flush=True)
    write(ROOT/'scores.csv',results)
    write(ROOT/'decam.csv',checks)


if __name__=='__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--device',choices=['cpu'],required=True)
    parser.add_argument('--fetch',action='store_true')
    args = parser.parse_args()
    if args.fetch:
        download(args.device)
    else:
        run(args.device)
