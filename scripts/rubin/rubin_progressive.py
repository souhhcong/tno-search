"""Offline conditional astrometry replay. Areas in arcsec squared, axes in arcsec."""
import argparse
import csv


import numpy as np

from scripts.rubin.rubin_history import OUT, historical, targets
from scripts.rubin.rubin_known import day
from scripts.rubin.rubin_link import AS, basis, project
from scripts.common.rubin_orbit import Dynamics, Observation, Q95, correct, regions

SEED = 20261214
DEST = OUT/'progressive'


def setup(rows,dates,device):
    frame = basis(rows[0]['r:ra'],rows[0]['r:dec'])
    def rubin(r):
        sigma = np.hypot(.02,3600*np.array([r['r:raErr'],r['r:decErr']]))
        return Observation.make(frame,'X05',r['r:midpointMjdTai'],r['r:ra'],r['r:dec'],
                                sigma,day(r))
    early = [rubin(r) for r in rows if day(r) in dates[:3]]
    held = [rubin(r) for r in rows if day(r) not in dates[:3]]
    model = Dynamics(frame,early[-1].t,device=device)
    pts = [(o.xy,o.t-model.epoch,o.station,i) for i,o in enumerate(early)]
    # Use a linear initialization only. No JPL elements or ranges enter the fit.
    xy,t,e,_ = map(np.asarray,zip(*pts))
    design = np.column_stack((np.kron(np.c_[np.ones(len(t)),t],np.eye(2)),
                              (xy*e[:,2:]-AS*e[:,:2]).ravel()))
    start = np.r_[np.linalg.lstsq(design,xy.ravel(),rcond=None)[0],0.]
    initial = correct(model,early,start)
    return model,early,held,initial


def artificial(key,name,frame,rng):
    eligible = list(historical(key,name))
    result = []
    for year in range(2025,2012,-1):
        pool = [x for x in eligible if x[1].startswith(str(year))]
        site,date,mjd,ra,dec = pool[rng.integers(len(pool))]
        o = Observation.make(frame,site,mjd,ra,dec,.15,date[:10])
        o.xy += rng.normal(0,.15,2)
        result.append(o)
    return result


def measure(ellipse,obs):
    delta = project(ellipse['local']@np.r_[obs.xy/AS,1.])
    d2 = float(delta@np.linalg.solve(ellipse['cov'],delta))
    return dict(**{k:v for k,v in ellipse.items() if k not in ('local','cov')},
                error=float(np.linalg.norm(delta)),d2=d2,hit=int(d2<=Q95))


def replay(name,case,model,early,initial,archive,*,initial_regions=regions):
    base = list(initial_regions(model,initial,archive))
    current = initial
    training = list(early)
    for i,(obs,direct) in enumerate(zip(archive,base,strict=True)):
        # Forecast without passing the position into the objective or using
        # any missed measurement to change the future search.
        ellipse = direct if current is initial else next(regions(model,current,[obs]))
        a,b = measure(direct,obs),measure(ellipse,obs)
        yield dict(name=name,case=case,date=obs.night,prior_matches=len(training)-len(early),
                   bound=current.bound,**{'direct_'+k:v for k,v in a.items()},**b)
        if b['hit'] and i+1<len(archive):
            training.append(obs)
            current = correct(model,training,current.state)


def write(path,rows):
    with path.open('w',newline='') as f:
        w = csv.DictWriter(f,fieldnames=rows[0].keys())
        w.writeheader()
        w.writerows(rows)


def run(device):
    DEST.mkdir(exist_ok=True)
    scores,holdout = [],[]
    for i,(key,rows,dates) in enumerate(targets()):
        name = rows[0]['f:sso_name']
        model,early,held,initial = setup(rows,dates,device)
        if held:
            for h,r in zip(held,regions(model,initial,held),strict=True):
                holdout.append(dict(name=name,date=h.night,**measure(r,h)))
        archive = artificial(key,name,model.frame,np.random.default_rng(SEED+i))
        for case,epochs in [('annual',archive),('sparse',archive[::3])]:
            results = list(replay(name,case,model,early,initial,epochs))
            scores.extend(results)
            print(name,case,'bound',initial.bound,'hits',sum(x['hit'] for x in results),
                  'area ratio',round(sum(x['direct_area'] for x in results)/
                                     sum(x['area'] for x in results),1),flush=True)
    write(DEST/'replay.csv',scores)
    write(DEST/'rubin.csv',holdout)


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--device',choices=['cpu'],required=True)
    run(parser.parse_args().device)
