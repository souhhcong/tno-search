"""Select deep nights and propagate the same bound orbits through every DECam exposure."""
import json
from pathlib import Path
import sys
import numpy as np
import pandas as pd
from astropy.time import Time
from scripts.rubin.cosmos_archive import ROOT, OUT, read
from scripts.rubin.rubin_backsearch import RECENT, Detection, fit
from scripts.common.rubin_orbit import Observation, sample_directions
from scripts.rubin import survey_link as S

NIGHTS={315:['03-04','02-26','04-18','01-27','04-21','03-01'],
        245:['03-04','02-26','04-18','01-27','04-21','03-01'],
        231:['04-17','03-22','03-31','03-04','01-27','02-20'],
        185:['04-17','03-22','03-31','03-04','01-27','02-20']}


def select():
    reports=read(ROOT/'survey_link/retired_348_dev/late_fourth_diagnostics.json')['reports']
    df=pd.read_csv(RECENT,low_memory=False).set_index('archive_filename')
    md={Path(r['archive_filename']).name:r['md5sum'] for prod in ['dqmask','wtmap'] for r in read(OUT/f'{prod}.json')[1:]}
    for l,dates in NIGHTS.items():
        rep=next(a for a in reports if round(a['link']['distance_au'])==l)
        frame=pd.DataFrame(rep['decam']['exposures']).join(df[['md5sum','dateobs_center','depth','seeing','proposal']],on='file')
        frame=frame[(frame.band==('g' if l>240 else 'i')) & (frame.proposal=='2024A-755342')]
        rows=[]
        for day in dates:
            for r in frame[frame.date=='2025-'+day].sort_values('depth',ascending=False).to_dict('records'):
                name=Path(r['file']).name
                r['key']=name.split('_ooi_')[0]
                r['mjd']=float(Time(r['dateobs_center'],scale='utc').tai.mjd)
                r['products']={'img':r['md5sum'],'dqm':md[name.replace('_ooi_','_ood_')],'wt':md[name.replace('_ooi_','_oow_')]}
                rows.append(r)
        print(l,len(rows),rows[0]['key'])
        (OUT/f'{l}.json').write_text(json.dumps(rows,indent=1))


def propagate(count=8192):
    reports=read(ROOT/'survey_link/retired_348_dev/late_fourth_diagnostics.json')['reports']
    c=S.candidates(2,negative=False)
    for l in NIGHTS:
        rep=next(a for a in reports if round(a['link']['distance_au'])==l)
        k=np.flatnonzero(np.isin(c['diaSourceId'],np.array(rep['link']['ids'],dtype=np.int64)))
        det=[Detection(float(c['midpointMjdTai'][i]),float(c['ra'][i]),float(c['dec'][i]),.14,str(c['day'][i])) for i in sorted(k,key=lambda i:c['day'][i])]
        model,frame,orbit=fit(det,'cpu',scaled=False)  # as searched on 18 Dec 2026
        assert orbit.bound and abs(orbit.residual_chi2-rep['decam']['chi2'])<1e-5
        rows=read(OUT/f'{l}.json')
        epochs=[Observation.make(frame,'W84',r['mjd'],0.,0.,.1,'decam') for r in rows]
        result={}
        for r,dirs in zip(rows,sample_directions(model,orbit,epochs,np.random.default_rng(20261218+l),count=count),strict=True):
            xyz=dirs@frame
            result[r['key']]=np.stack([np.degrees(np.arctan2(xyz[:,1],xyz[:,0]))%360,np.degrees(np.arcsin(xyz[:,2]))])
        np.savez(OUT/(f'{l}.npz' if count==8192 else f'dense_{l}.npz'),**result)
        print(l,1/orbit.state[4],np.ptp(next(iter(result.values())),axis=1)*3600,flush=True)


if __name__=='__main__':
    {'select':select,'propagate':propagate}[sys.argv[1]]()
