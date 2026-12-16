"""Replay archived optical measurements locally. No network or image access."""
import argparse
from datetime import datetime, timedelta
import json

import numpy as np
from astropy.time import Time

from scripts.rubin.rubin_history import targets
from scripts.rubin.rubin_mpc import MPC
from scripts.rubin.rubin_progressive import (DEST, SEED, artificial, replay, setup, write)
from scripts.common.rubin_orbit import Observation, regions, sampled_regions


def archived(key,frame,sites,floor):
    records = json.loads((MPC/(key+'.json')).read_text())[0]['ADES_DF']
    groups = {}
    for row in records:
        if row['stn'] not in sites or row['Obstype']!='optical' or row['deprecated']:
            continue
        stamp = row['obstime']
        if not '2013' <= stamp[:4] <= '2025':
            continue
        # Group by observatory-local night at W84, and by UTC year for Pan-STARRS.
        group = ((datetime.fromisoformat(stamp.replace('Z','+00:00'))-timedelta(hours=16))
                 .date().isoformat() if sites==('W84',) else stamp[:4])
        if group not in groups or stamp>groups[group]['obstime']:
            groups[group]=row
    result=[]
    for group in sorted(groups,reverse=True):
        row = groups[group]
        err = [max(floor,float(row[k] or 0)) for k in ('rmsra','rmsdec')]
        mjd = Time(row['obstime'],format='isot',scale='utc').tai.mjd
        result.append(Observation.make(frame,row['stn'],mjd,float(row['ra']),float(row['dec']),
                                       err,row['obstime']))
    return result


def run(device, sampled=False):
    all_scores = []
    for i,(key,rows,dates) in enumerate(targets()):
        name = rows[0]['f:sso_name']
        model,early,_,initial = setup(rows,dates,device)
        w84 = archived(key,model.frame,('W84',),.15)
        ps = archived(key,model.frame,('F51','F52'),.2)
        cross = [o for o in ps if int(o.night[:4])>2016]
        scenarios = [('W84',w84),('PS',ps)]
        if cross:
            goal = artificial(key,name,model.frame,np.random.default_rng(SEED+i))[9]
            assert goal.night.startswith('2016')
            scenarios.append(('PS_to_sim2016',cross+[goal]))
        for tag,obs in scenarios:
            if not obs:
                print(name,tag,'no astrometry',flush=True)
                continue
            scores = list(replay(name,tag,model,early,initial,obs,
                                 initial_regions=sampled_regions if sampled else regions))
            print(name,tag,len(scores),sum(x['direct_hit'] for x in scores),
                  sum(x['hit'] for x in scores),scores[-1]['prior_matches'],flush=True)
            all_scores.extend(scores)
    write(DEST/('sampled.csv' if sampled else 'actual.csv'),all_scores)


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--device',choices=['cpu'],required=True)
    p.add_argument('--sampled',action='store_true')
    args = p.parse_args()
    run(args.device,args.sampled)
