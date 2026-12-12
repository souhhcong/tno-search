"""Two-body compatibility of predicted tracks only, not an astrometric orbit."""
from a_tracks import *
from astropy.coordinates import get_body_barycentric
from astropy.time import Time
from scipy.integrate import solve_ivp
from scipy.optimize import least_squares
from astropy.io import fits
from astropy.wcs import WCS
import warnings
warnings.filterwarnings('ignore',module='astropy')
mu=GM_sun.to_value(u.au**3/u.day**2)
asec=u.rad.to(u.arcsec)
def orbit():
    with np.load(base/'seed_0/nightly.npz') as z:ts=z['mjd']
    a,d=np.radians(point)
    basis=np.array([[-np.sin(a),np.cos(a),0],[-np.cos(a)*np.sin(d),-np.sin(a)*np.sin(d),np.cos(d)],[np.cos(a)*np.cos(d),np.sin(a)*np.cos(d),np.sin(d)]])
    time=Time(np.r_[ref,ts],format='mjd')
    earth=(get_body_barycentric('earth',time)-get_body_barycentric('sun',time)).xyz.to_value(u.au).T@basis.T
    def state(x):
        line=np.r_[x[:2]/asec,1.]
        r=earth[0]+line/np.linalg.norm(line)*1000/x[2]
        v=x[3:]*np.sqrt(2*mu/np.linalg.norm(r))
        return np.r_[r,v]
    def evaluate(x):
        y=state(x)
        def rhs(t,s):return np.r_[s[3:],-mu*s[:3]/np.linalg.norm(s[:3])**3]
        r=np.zeros((len(ts),3))
        for sign in [-1,1]:
            sel=(ts-ref)*sign>0
            sol=solve_ivp(rhs,[0,sign*25],y,dense_output=True,rtol=1e-11,atol=1e-13)
            r[sel]=sol.sol(ts[sel]-ref)[:3].T
        rel=r-earth[1:]
        return rel[:,:2]/rel[:,2:]*asec
    report={}
    for name,q in tracks.items():
        pred=predict(ts,q)
        def error(x):return np.mean(np.sum((evaluate(x)-pred)**2,axis=1))
        solutions=[minimize(error,np.r_[q[:2],inv,0.,-.85,0.],method='SLSQP',
                     bounds=[(270,325),(80,145),(.5,4)]+[(-1,1)]*3,
                     constraints={'type':'ineq','fun':lambda x:.999999-x[3:]@x[3:]},
                     options={'ftol':1e-9,'eps':1e-6,'maxiter':150}) for inv in (.52,1.5,3.8)]
        res=min((s for s in solutions if s.success),key=lambda s:s.fun)
        report[name]=dict(rms=float(np.sqrt(res.fun)),distance=1000/res.x[2],escape_fraction=float(np.linalg.norm(res.x[3:])),
           residuals=(evaluate(res.x)-pred).tolist(),mjd=ts.tolist())
    write(out/'two_body.json',report)
    print([(n,r['rms'],r['distance'],r['escape_fraction']) for n,r in report.items()])
def width():
    item=next(r for r in read(out/'audit.json') if r['model']=='bound' and 'peak' in r)
    q=np.array(read(out/'tracks.json')['new']['bound'])
    ra,dec=w.pixel_to_world_values(*(predict([item['mjd']],q)[0]+item['offset_arcsec']))
    with fits.open(base/'raw'/(item['key']+'_S23_img.fits')) as f:
        x,y=WCS(f[1].header).world_to_pixel_values(ra,dec)
        i,j=int(round(float(x))),int(round(float(y)))
        img=f[1].data[j-8:j+9,i-8:i+9].astype(float)
        fwhm=f[1].header['FWHM']
    yy,xx=np.mgrid[-8:9,-8:9]
    def resid(p):
        a,b,h,sx,sy,c=p
        return (c+h*np.exp(-.5*(((xx-a)/sx)**2+((yy-b)/sy)**2))-img).ravel()
    result=least_squares(resid,[0,0,np.ptp(img),1,1,np.median(img)],bounds=([-3,-3,0,.15,.15,-np.inf],[3,3,np.inf,5,5,np.inf]))
    print(result.x, fwhm)
    write(out/'spot.json',dict(key=item['key'],native_fwhm_pix=(result.x[3:5]*2.355).tolist(),expected_fwhm_pix=fwhm))
if __name__=='__main__':
    width()
    orbit()
