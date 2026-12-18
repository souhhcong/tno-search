"""Independent Cartesian propagation and on-image astrometry for the four historical tracks."""
import csv
import json
import numpy as np
import pandas as pd
import pyarrow.parquet as pq
from astropy.io import fits
from astropy.time import Time
from astropy.wcs import WCS
from scipy.ndimage import gaussian_filter
from scripts.common import orbits as C, rubin_orbit as O
from scripts.rubin import survey_link as S, rubin_backsearch as B
from scripts.rubin.cosmos_archive import ROOT, OUT, read
from scripts.rubin.cosmos_measure import preflight, verify, files
from scripts.rubin.cosmos_plan import NIGHTS


def references():
    t = pq.read_table(S.OUT/'input.parquet',filters=[('ra','>',149.7),('ra','<',152.),('dec','>',1.2),('dec','<',3.7),
        ('ssObjectId','=',0),('one_night','=',False),('flagged','=',False),('snr','>=',10.)],
        columns=['diaObjectId','day','ra','dec']).to_pandas()
    g=t[t.diaObjectId!=0].groupby('diaObjectId')
    keep=(g.day.nunique()>=3)&(g.ra.std()<.15/3600)&(g.dec.std()<.15/3600)
    return g[['ra','dec']].median()[keep].values


def alignment(img,good,w,ref):
    # Test for point sources independently centred in a 13x13 stamp, from the brightest pixel.
    center=w.all_pix2world([[1023,2047]],0)[0]
    near=ref[np.linalg.norm(ref-center,axis=1)<.19]
    xy=w.all_world2pix(near,0)
    inside=((xy>14)&(xy<[2032,4080])).all(axis=1)
    xy=xy[inside]
    dx,dy=np.meshgrid(np.arange(-6,7),np.arange(-6,7))
    x,y=np.rint(xy).astype(int).T
    xx=x[:,None,None]+dx
    yy=y[:,None,None]+dy
    box=img[yy,xx]
    box-=np.median(box[:,np.hypot(dx,dy)>5],axis=1)[:,None,None]
    noise=np.median(np.abs(box[:,np.hypot(dx,dy)>5]),axis=1)*1.4826
    smooth=gaussian_filter(box,(0,1,1))
    peak=np.argmax(smooth.reshape(len(box),-1),axis=1)
    px=dx.ravel()[peak].astype(float)
    py=dy.ravel()[peak].astype(float)
    for _ in range(8):
        weight=np.exp(-((dx-px[:,None,None])**2+(dy-py[:,None,None])**2)/8)*box
        den=weight.sum(axis=(1,2)).clip(.0001)
        px=(weight*dx).sum(axis=(1,2))/den
        py=(weight*dy).sum(axis=(1,2))/den
    ok=good[yy,xx].all(axis=(1,2))&(box.max(axis=(1,2))>10*noise)&(np.hypot(px,py)<4)
    residual=(np.c_[x+px,y+py]-xy)[ok]
    if len(residual)==0: raise ValueError('no astrometric references')
    return residual


def audit(lead,c,rep,ref):
    rows=read(OUT/f'ccds_{lead}.json')
    bank=np.load(OUT/f'dense_{lead}.npz')
    ids=np.array(rep['link']['ids'],dtype=np.int64)
    k=np.flatnonzero(np.isin(c['diaSourceId'],ids))
    det=[B.Detection(float(c['midpointMjdTai'][i]),float(c['ra'][i]),float(c['dec'][i]),.14,str(c['day'][i]))
         for i in sorted(k,key=lambda i:c['day'][i])]
    model,frame,orb=B.fit(det,'cpu',scaled=False)  # as searched on 18 Dec 2026
    obs=[O.Observation.make(frame,'X05',d.mjd_tai,d.ra,d.dec,.14,d.night) for d in det]
    res=model.evaluate(orb.state,obs)[0]-np.array([o.xy for o in obs])
    e=[O.Observation.make(frame,'W84',r['mjd'],0,0,.1,'decam') for r in rows]
    nominal=np.array([[r['ra'],r['dec']] for r in O.regions(model,orb,e)])
    # Convert tangent coordinates to equatorial Cartesian state, independently from initial().
    x,y,u,v,g,w=orb.state
    pos=np.array([x/C.ARC,y/C.ARC,1.])@frame/g
    vel=np.array([u/C.ARC,v/C.ARC,w])@frame/g
    times=Time([r['mjd'] for r in rows],format='mjd',scale='tai')
    alt=np.array(C.integrate_gravity(pos,vel,model.epoch,times.tdb.mjd,C.observer_ephemeris(times.utc.mjd)[0])).T
    delta=np.linalg.norm((alt-nominal)*[np.cos(np.radians(nominal[0,1])),1],axis=1)*3600
    # Compare the local covariance draws used in the actual search with direct dense integration.
    rng=np.random.default_rng(20261218+lead)
    candidates=rng.multivariate_normal(orb.state,orb.covariance,size=65536*2)
    draws=[]
    for state in candidates:
        pv=O.initial(state)[0]
        if 1/4000<state[4]<1/20 and np.dot(pv[3:],pv[3:])<2*O.MASSES.sum()/np.linalg.norm(pv[:3]):
            draws.append(state)
            if len(draws)==8: break
    saved=np.array([bank[r['key']][:,:8] for r in rows])
    check=np.stack([np.array([[p['ra'],p['dec']] for p in O.regions(model,O.Orbit(s,orb.covariance,0,True),e)]) for s in draws],axis=2)
    alts=[]
    for initial in B.STARTS:
        start=orb.state.copy()
        start[4]=1/initial
        fit=O.correct(model,obs,start)
        pred=np.array([[r['ra'],r['dec']] for r in O.regions(model,fit,e)])
        d=np.linalg.norm(pred-nominal,axis=1)*3600
        alts.append([initial,round(1/fit.state[4],2),fit.bound,round(fit.residual_chi2,3),round(d.max(),2)])
    print(lead,'arc days',det[-1].mjd_tai-det[0].mjd_tai,'residuals arcsec',np.linalg.norm(res,axis=1).round(3),
          'max independent arcsec',delta.max(),'max draw arcsec',np.max(np.abs(saved-check))*3600,'starts',alts,flush=True)
    result=[]
    with preflight(rows):
        for r in rows: verify(r)
        for r,(ra,dec) in zip(rows,nominal):
            paths=files(r)
            with fits.open(paths['img']) as h:
                ph=h[0].header
                assert ph['TIMESYS']=='UTC'
                midpoint=Time((ph['MJD-OBS']+ph['MJD-END'])/2,format='mjd',scale='utc')
                dt=(midpoint.tai.mjd-r['mjd'])*86400
                wc=WCS(h[1].header)
                img=h[1].data.astype(float)
            with fits.open(paths['dqm']) as h: good=h[1].data==0
            with fits.open(paths['wt']) as h: good &= h[1].data>0
            err=alignment(img,good,wc,ref)
            x,y=wc.all_world2pix(ra,dec,1)
            a,b=wc.all_world2pix(*bank[r['key']],1)
            inside=(a>=1)&(a<=2046)&(b>=1)&(b<=4094)
            dx,dy=np.median(err,axis=0)
            radius=np.hypot(a-x,b-y)
            result.append(dict(lead=lead,utc=midpoint.utc.isot,exposure=r['key'],ccd=r['ext'],ra_deg=ra,dec_deg=dec,
                x_fits=float(x),y_fits=float(y),x025=np.percentile(a,2.5),x975=np.percentile(a,97.5),
                y025=np.percentile(b,2.5),y975=np.percentile(b,97.5),on_ccd=inside.mean(),
                radial95_arcsec=np.percentile(radius,95)*.263,clock_error_s=dt,refs=len(err),
                dx_px=dx,dy_px=dy,median_offset_as=np.median(np.linalg.norm(err,axis=1))*.263))
    return result


if __name__=='__main__':
    reports=read(ROOT/'survey_link/retired_348_dev/late_fourth_diagnostics.json')['reports']
    ref=references()
    print('reference objects',len(ref),flush=True)
    c=S.candidates(2,negative=False)
    out=[]
    for l in NIGHTS:
        rep=next(a for a in reports if round(a['link']['distance_au'])==l)
        out.extend(audit(l,c,rep,ref))
    pd.DataFrame(out).to_csv(OUT/'positions.csv',index=False,float_format='%.8f')
