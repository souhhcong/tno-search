"""Produce local DECam pointing estimates for the seven-night Fink pilot.

Run from the project root with python -m scripts.rubin.rubin_plan --device cpu
and one or more --mjd-tai arguments. No network or image access.
"""
import argparse
import json

import numpy as np

from scripts.rubin.rubin_pilot import FRAME, ROOT, load
from scripts.common.rubin_orbit import Dynamics, Observation, correct, regions, site_position
from scripts.rubin.rubin_link import AS, MU, Fit, link, observer


def forecast(fit, t0, dates, frame, rng):
    """Return nominal pointing and a model spread, not a calibrated confidence limit."""
    if np.any(np.abs(np.asarray(dates)-t0) > 14*365.25):
        raise ValueError('Short historical model limited to 14 years')
    states = rng.multivariate_normal(fit.state, fit.cov, size=1024)
    # Draw radial speeds inside the bound-orbit envelope. The track alone
    # does not determine this component well on a single apparition.
    ensemble = []
    for state in states:
        g = state[4]
        if g <= 0:
            continue
        limit2 = 2*MU*g - np.sum((state[2:4]/(g*AS))**2)
        if limit2 > 0:
            ensemble.append((Fit((),state,fit.cov,0.), rng.uniform(-1,1)*np.sqrt(limit2)))
    out = []
    for mjd, e in zip(dates,observer(dates,frame)):
        dt = mjd-t0
        xy = fit.position(dt,e)
        los = np.r_[xy/AS,1.] @ frame
        ra = np.degrees(np.arctan2(los[1],los[0])) % 360
        dec = np.degrees(np.arctan2(los[2],np.hypot(*los[:2])))
        offsets = [np.linalg.norm(f.position(dt,e,v)-xy) for f,v in ensemble]
        out.append(dict(mjd_tai=mjd,ra_deg=float(ra),dec_deg=float(dec),
                        bound_draws=len(offsets),
                        model_p90_arcsec=float(np.percentile(offsets,90)) if len(offsets)>=100 else None))
    return out


def plan(nights, t0, dates, device, min_nights=3):
    lookup = {int(i):(day,n,j) for day,n in enumerate(nights) for j,i in enumerate(n.ids)}
    for early,best in link(nights[:5],nights[5:],device=device,min_nights=min_nights):
        if len(best.ids) == len(early.ids):
            continue
        obs = []
        for i in best.ids:
            day,n,j = lookup[i]
            t,station = site_position('X05',float(t0+n.t[j]))
            obs.append(Observation(t,FRAME@station,n.xy[j],np.full(2,.12),str(day)))
        model = Dynamics(FRAME,max(o.t for o in obs),device=device)
        start = np.r_[best.state,0.]
        start[:2] += start[2:4]*max(lookup[i][1].t[lookup[i][2]] for i in best.ids)
        orbit = correct(model,obs,start)
        epochs = [Observation.make(FRAME,'W84',t,330.,-12.4,.15,'forecast') for t in dates]
        points = []
        for t,r in zip(dates,regions(model,orbit,epochs),strict=True):
            points.append(dict(mjd_tai=t,ra_deg=r['ra'],dec_deg=r['dec'],
                               semimajor95_arcsec=r['major'],semiminor95_arcsec=r['minor'],
                               pa_east_of_north_deg=r['pa'],area95_arcsec2=r['area']))
        yield dict(source_ids=[str(i) for i in best.ids],early_nights=len(early.ids),
                   late_nights=len(best.ids)-len(early.ids),distance_au=float(np.linalg.norm(np.r_[orbit.state[:2]/AS,1.])/orbit.state[4]),
                   bound=orbit.bound,
                   pointings=points)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--device',choices=['cpu'],required=True)
    parser.add_argument('--mjd-tai',type=float,action='append',required=True)
    parser.add_argument('--min-nights', type=int, choices=(3,4), default=3)
    args = parser.parse_args()
    t0, sky = load()
    rows = list(plan(sky,t0,args.mjd_tai,args.device,args.min_nights))
    path = ROOT/'pointings.json'
    path.write_text(json.dumps(dict(dates=args.mjd_tai,tracks=rows),indent=2,allow_nan=False)+'\n')
    print(len(rows),'tracks with later matches, saved locally to',path)
