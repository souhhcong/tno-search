"""Forecast from first three Rubin nights, score locally against W84 ephemerides."""
import argparse
import csv
import json
import time

import numpy as np
from astropy.time import Time
from astropy.coordinates import angular_separation

from scripts.rubin.rubin_known import ROOT, read, day, nights
from scripts.rubin.rubin_link import basis, link, fit, point
from scripts.rubin.rubin_plan import forecast

OUT = ROOT / 'history'
DATES = Time([f'{y}-{m:02d}-01T04:00:00' for y in range(2013,2026)
              for m in range(1,13)], scale='utc')


def targets():
    for key in read('targets'):
        rows = sorted([r for r in read(key) if r['r:psfFlux']>0 and not r['r:isNegative']],
                      key=lambda r:r['r:midpointMjdTai'])
        dates = sorted(set(map(day,rows)))
        if len(dates)>=3:
            yield key, rows, dates


def download():
    import requests
    for key,rows,_ in targets():
        dest=OUT/(key+'.txt')
        if dest.exists():
            continue
        name=rows[0]['f:sso_name']
        cmd=name+';' if name.isalpha() else 'DES='+name+';'
        params=dict(format='text',COMMAND="'"+cmd+"'",CENTER="'W84'",
                    START_TIME="'2013-01-01 04:00'",STOP_TIME="'2025-12-02 04:00'",STEP_SIZE="'1 mo'",
                    QUANTITIES="'1,4,23,36'",CSV_FORMAT="'YES'",ANG_FORMAT="'DEG'",
                    EXTRA_PREC="'YES'",CAL_FORMAT="'JD'")
        response=requests.get('https://ssd.jpl.nasa.gov/api/horizons.api',params=params,timeout=60)
        response.raise_for_status()
        if '$$SOE' not in response.text:
            raise ValueError(response.text[:500])
        dest.write_text(response.text)
        print(key, len(response.content), flush=True)
        time.sleep(.5)


def historical(key, name):
    text = (OUT/(key+'.txt')).read_text()
    target = text.split('Target body name:')[1].splitlines()[0]
    if name not in target or 'Center-site name: Cerro Tololo-DECam' not in text:
        raise ValueError(f'Wrong target or site for {key}')
    lines = text.split('$$SOE')[1].split('$$EOE')[0].strip().splitlines()
    for epoch, fields in zip(DATES,csv.reader(lines),strict=True):
        if abs(float(fields[0])-epoch.jd)*86400 > .1:
            raise ValueError(f'Wrong epoch for {name}')
        if float(fields[6])>=30 and float(fields[7])>=90:
            yield ('W84',epoch.utc.isot,epoch.tai.mjd,float(fields[3]),float(fields[4]))


def training(rows, dates, key, device):
    early = [r for r in rows if day(r) in dates[:3]]
    first = early[0]
    frame = basis(first['r:ra'],first['r:dec'])
    # Screen the same background as the known-target exercise, before using labels.
    mixed = nights(read('field0_'+key)+early,dates[:3],frame)
    t0 = first['r:midpointMjdTai'] - mixed[0].t[
        list(mixed[0].ids).index(first['r:diaSourceId'])]
    labels = {r['r:diaSourceId'] for r in early}
    seeds = [a for a,_ in link(mixed,[],device=device,min_nights=3,near=True)
             if set(a.ids)<=labels]
    # This second fit requires correct associations for every same-night row.
    pts = [point(n,j) for n in mixed for j,i in enumerate(n.ids) if i in labels]
    pts.sort(key=lambda p:p[1])
    if len(pts)!=len(early):
        raise ValueError('Missing or duplicate observations')
    return frame,t0,dict(triplet=min(seeds,key=lambda a:a.chi,default=None),
                         all_three=fit(pts,near=True))


def score(device):
    details, summary = [], []
    for k,(key,rows,dates) in enumerate(targets()):
        name = rows[0]['f:sso_name']
        frame,t0,fits = training(rows,dates,key,device)
        truth = list(historical(key,name))
        truth += [('X05',day(r),r['r:midpointMjdTai'],r['r:ra'],r['r:dec'])
                  for r in rows if day(r) not in dates[:3]]
        for mode,f in fits.items():
            info = dict(name=name,mode=mode,nights=dates[:3],accepted=f is not None)
            summary.append(info)
            if f is None:
                print(name,mode,'miss',flush=True)
                continue
            predictions = forecast(f,t0,[r[2] for r in truth],frame,np.random.default_rng(20261214+k))
            info.update(distance=float(f.distance),count=len(f.ids),ids=list(map(str,f.ids)))
            for (site,stamp,mjd,ra,dec),p in zip(truth,predictions,strict=True):
                angle = angular_separation(*np.radians([ra,dec,p['ra_deg'],p['dec_deg']]))
                details.append(dict(name=name,mode=mode,site=site,date=stamp,
                                    error_arcsec=float(np.degrees(angle)*3600),
                                    truth_ra=ra,truth_dec=dec,**p))
            for site in ('W84','X05'):
                sample = [r for r in details if r['name']==name and r['mode']==mode and r['site']==site]
                if sample:
                    errors = [r['error_arcsec'] for r in sample]
                    info[site] = dict(n=len(sample),median=float(np.median(errors)),maximum=max(errors),
                                      inside=sum(r['error_arcsec'] <= r['model_p90_arcsec']
                                                 for r in sample if r['model_p90_arcsec'] is not None))
            print(name,mode,len(f.ids),round(info['W84']['median']/60,2),flush=True)
    with (OUT/'errors.csv').open('w',newline='') as stream:
        writer = csv.DictWriter(stream,fieldnames=details[0].keys())
        writer.writeheader()
        writer.writerows(details)
    (OUT/'summary.json').write_text(json.dumps(summary,indent=2,allow_nan=False)+'\n')


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--device',required=True,choices=['cpu'])
    parser.add_argument('--fetch',action='store_true')
    args=parser.parse_args()
    OUT.mkdir(exist_ok=True)
    if args.fetch:
        download()
    score(args.device)
