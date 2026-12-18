"""Evaluate dependence on the velocity prior and proximity to the searched tracks."""
from scripts.rubin.cosmos_audit import S, B, O, ROOT, OUT, read, NIGHTS
import numpy as np
import pandas as pd


def main():
    c=S.candidates(2,negative=False)
    reports=read(ROOT/'survey_link/retired_348_dev/late_fourth_diagnostics.json')['reports']
    tests=[]
    for lead in NIGHTS:
        rows=read(OUT/f'ccds_{lead}.json')
        bank=np.load(OUT/f'dense_{lead}.npz')
        grid=np.array([bank[r['key']] for r in rows])
        report=next(a for a in reports if round(a['link']['distance_au'])==lead)
        ids=np.array(report['link']['ids'],dtype=np.int64)
        k=np.flatnonzero(np.isin(c['diaSourceId'],ids))
        det=[B.Detection(float(c['midpointMjdTai'][i]),float(c['ra'][i]),float(c['dec'][i]),.14,str(c['day'][i]))
             for i in sorted(k,key=lambda i:c['day'][i])]
        model,frame,orb=B.fit(det,'cpu')
        obs=[O.Observation.make(frame,'X05',d.mjd_tai,d.ra,d.dec,.14,d.night) for d in det]
        e=[O.Observation.make(frame,'W84',r['mjd'],0,0,.1,'decam') for r in rows]
        def predict(fit):
            return np.array([[r['ra'],r['dec']] for r in O.regions(model,fit,e)])
        nominal=predict(orb)
        scale=3600*np.c_[np.cos(np.radians(nominal[:,1])),np.ones(len(rows))]
        for initial in [200,1/orb.state[4],400,800,1600]:
            start=orb.state.copy()
            start[4]=1/initial
            fit=O.correct(model,obs,start)
            pred=predict(fit)
            delta=np.linalg.norm((pred-nominal)*scale,axis=1)
            errors=np.linalg.norm((grid-pred[:,:,None])*scale[:,:,None],axis=1)
            rms=np.mean(errors**2,axis=0)**.5
            tests.append(dict(lead=lead,prior_distance=initial,fitted_au=1/fit.state[4],bound=fit.bound,
                              chi2=fit.residual_chi2,max_shift_arcsec=delta.max(),
                              nearest_track_rms_arcsec=rms.min(),max_error_arcsec=errors[:,rms.argmin()].max()))
    t=pd.DataFrame(tests)
    t.to_csv(OUT/'prior_sensitivity.csv',index=False)
    print(t.round(3).to_string(index=False))


if __name__=='__main__':
    main()
