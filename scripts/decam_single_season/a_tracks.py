"""Local track diagnostics. No predicted position is an observation."""
from pathlib import Path
import json
import numpy as np
from scipy.optimize import minimize
from scipy.ndimage import map_coordinates
from v5.measure import Motion,frame
from astropy.coordinates import SkyCoord
from astropy import units as u
from astropy.constants import GM_sun
out=Path('data/decam_single_season/candidate_a')
tile='t+02+03'
base=Path('data/common/field_runs/e1/tiles')/tile
outer=Path('data/decam_single_season/e1_followup')/tile
def read(p):return json.loads(p.read_text())
def write(p,x):p.write_text(json.dumps(x,indent=1,allow_nan=False))
task=read(outer.parent/'predictions.json')[tile]
point=task['point']
w=frame(point)
ref=57702.
tracks={k:np.array(task['peaks'][0][k]) for k in ('old','new')}
K=np.sqrt(2*GM_sun.to_value(u.au**3/u.day**2))*u.rad.to(u.arcsec)
def escape(q):return K*q[4]**1.5
def predict(ts,q):
    return Motion(np.asarray(ts),ref,point).track(q)
def transform(x):
    inv=x[4]/1000
    return np.array([*x[:2],*(x[2:4]*K*inv**1.5),inv])
def fit():
    with np.load(base/'seed_0/nightly.npz') as z:
        ts=z['mjd']
        m=Motion(ts,ref,point)
        a,b=z['psi'],z['phi']
        origin=np.array([z['nx'],z['ny']])/2-.5
        scale=np.array([-1.,1.])/float(z['pix'])
    def stat(q):
        xy=origin+scale*m.track(q)
        def sample(c):return np.array([map_coordinates(im,[[y],[x]],order=1,output=float)[0] for im,(x,y) in zip(c,xy)])
        aa,bb=sample(a),sample(b)
        return np.clip(aa,-4*np.sqrt(bb),4*np.sqrt(bb)).sum()/np.sqrt(max(1e-20,bb.sum()))
    fits={}
    for name,q in tracks.items():
        target=m.track(q)
        def rms(x):return np.mean(np.sum((m.track(transform(x))-target)**2,axis=1))
        def opt(fn,start):
            return minimize(fn,start,method='SLSQP',bounds=[(292,304),(107,119),(-1,1),(-1,1),(.5,4.)],
              constraints={'type':'ineq','fun':lambda x:1-x[2:4]@x[2:4]},options={'ftol':1e-10,'maxiter':150,'eps':1e-6})
        sols=[opt(rms,np.r_[q[:2],0.,0.,v]) for v in (.55,1,2,4)]
        r=min((s for s in sols if s.success),key=lambda x:x.fun)
        best=opt(lambda x:-stat(transform(x)),r.x)
        q2=transform(best.x if best.success else r.x)
        fits[name]=dict(speed=float(np.linalg.norm(q[2:4])),escape=escape(q),distance=1/q[4],rms_to_nearest_bound=float(np.sqrt(r.fun)),score=stat(q),nearest=transform(r.x).tolist(),bound=q2.tolist(),bound_score=stat(q2),optimized=bool(best.success))
    write(out/'tracks.json',fits)
    print(fits)
def catalog():
    plan=read(base/'raw/plan.json')+read(outer/'raw/plan.json')
    checks=[]
    for day in sorted(set(int(r[1]['mjd_obs']-.625) for r in plan)):
        t=np.mean([r[1]['mjd_obs'] for r in plan if int(r[1]['mjd_obs']-.625)==day])
        lines=(out/f'skybot/{day}.txt').read_text().splitlines()
        assert lines[0].startswith('# Flag: 1')
        objs=[list(map(str.strip,l.split('|'))) for l in lines if not l.startswith('#') and '|' in l]
        row=dict(day=day,mjd=t,n=len(objs))
        if objs:
            c=SkyCoord([o[2]+' '+o[3] for o in objs],unit=(u.hourangle,u.deg))
            for k,q in tracks.items():
                ra,dec=w.pixel_to_world_values(*predict([t],q)[0])
                sep=c.separation(SkyCoord(ra,dec,unit='deg')).arcsec
                row[k]=float(min(sep))
                row[k+'_within_3err']=[o[1] for o,s in zip(objs,sep) if s<max(5,3*float(o[6]))]
        checks.append(row)
    write(out/'matches.json',checks)
    print('catalog',len(checks),sum(x['n'] for x in checks),min((x.get('old',1e9) for x in checks)),sum(len(x.get('old_within_3err',[])) for x in checks))
if __name__=='__main__':
    fit()
    catalog()
