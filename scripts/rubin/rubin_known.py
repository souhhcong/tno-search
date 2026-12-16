"""Known-object and shuffled background checks using the local Fink snapshot."""
import argparse
from collections import defaultdict
import json
from pathlib import Path
import numpy as np
from astropy.time import Time

from scripts.rubin.rubin_link import Night, basis, link, observer, project

ROOT = Path('data/rubin/rubin_known')


def read(key):
    return json.loads((ROOT/(key+'.json')).read_text())


def day(r):
    return str(r['r:visit'])[:8]


def verified(key, alerts):
    """Check each Fink SSO observation against topocentric JPL output in UTC."""
    text = (ROOT/(key+'.txt')).read_text()
    lines = text.split('$$SOE')[1].split('$$EOE')[0].strip().splitlines()
    rows = sorted(alerts,key=lambda r:r['r:midpointMjdTai'])
    result, errors = [], []
    for r,line in zip(rows,lines,strict=True):
        fields = line.split(',')
        jd = Time(r['r:midpointMjdTai'],format='mjd',scale='tai').utc.jd
        if abs(jd-float(fields[0]))*86400 > .1:
            raise ValueError('Exposure time mismatch for '+key)
        ra,dec,dist = map(float,fields[3:6])
        delta = 3600*np.hypot((r['r:ra']-ra)*np.cos(np.deg2rad(dec)),r['r:dec']-dec)
        errors.append(float(delta))
        if delta<=1 and r['r:psfFlux']>0 and not r['r:isNegative']:
            result.append((r,dist))
    return result, max(errors)


def nights(rows, dates, frame):
    grouped = defaultdict(dict)
    for r in rows:
        if day(r) in dates and r['r:psfFlux']>0 and not r['r:isNegative']:
            grouped[day(r)][r['r:diaSourceId']] = r
    result = []
    for date in dates:
        block = grouped[date]
        rr = list(block.values())
        ts = np.array([x['r:midpointMjdTai'] for x in rr])
        times,index = np.unique(ts,return_inverse=True)
        if not result:
            t0 = times[0]
        xy = project(np.array([basis(x['r:ra'],x['r:dec'])[2] for x in rr])@frame.T)
        result.append(Night(xy,ts-t0,observer(times,frame)[index],np.array(list(block),dtype=np.int64)))
    return result


def check(key, alerts, device):
    hits, maximum = verified(key,alerts)
    dates = sorted({day(r) for r,d in hits})
    result = dict(name=alerts[0]['f:sso_name'],raw=len(alerts),verified=len(hits),nights=len(dates),
                  max_error=maximum,au=hits[0][1] if hits else None)
    if len(dates)<3:
        return result
    # Keep the known labels outside the linker. Every row has a real sky position.
    labels = {r['r:diaSourceId'] for r,d in hits}
    rows = read('field0_'+key)
    if len(dates)>=4:
        rows += read('field1_'+key)
    result['cones_only'] = len({r['r:diaSourceId'] for r in rows} & labels)
    first = hits[0][0]
    frame = basis(first['r:ra'],first['r:dec'])
    ns = nights(rows+[r for r,d in hits],dates[:4],frame)
    result['sizes'] = [len(n.t) for n in ns]
    for near,tag in [(False,'distant'),(True,'comparison')]:
        pairs = list(link(ns[:3],ns[3:],device=device,min_nights=3,near=near))
        seeds = [(a,b) for a,b in pairs if set(a.ids)<=labels]
        result[tag] = dict(seed=bool(seeds),later=any(len(b.ids)>3 and set(b.ids)<=labels
                          for a,b in seeds) if len(dates)>=4 else None,
                          other=sum(not set(a.ids)<=labels for a,b in pairs),
                          wrong_late=sum(len(b.ids)>3 and not set(b.ids)<=labels for a,b in pairs),
                          est_au=float(seeds[0][0].distance) if seeds else None)
    return result


def controls(device):
    rows = read('wide')
    dates = '20260625 20260629 20260706 20260710 20260713 20261029 20261114'.split()
    ns = nights(rows,dates,basis(330.,-12.4))
    rng = np.random.default_rng(20261214)
    counts = []
    for _ in range(10):
        shuffled = []
        for n,index in zip(ns,rng.permutation(len(ns))):
            other = ns[index]
            shuffled.append(Night(other.xy,np.full(len(other.t),np.median(n.t)),
                                   np.tile(np.median(n.earth,axis=0),(len(other.t),1)),other.ids))
        pairs = list(link(shuffled[:5],shuffled[5:],device=device,min_nights=3))
        counts.append([len(pairs),sum(len(a.ids)<len(b.ids) for a,b in pairs)])
        print('shuffle',counts[-1],flush=True)
    return dict(rows=len(rows),sizes=[len(n.t) for n in ns],counts=counts)


if __name__ == '__main__':
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--device',choices=['cpu'],required=True)
    args = p.parse_args()
    targets = read('targets')
    checks = []
    for key in targets:
        alerts = read(key)
        if alerts:
            item = check(key,alerts,args.device)
            checks.append(item)
            print(item,flush=True)
    report = dict(queried=len(targets),checks=checks,control=controls(args.device))
    (ROOT/'report.json').write_text(json.dumps(report,indent=2)+'\n')
