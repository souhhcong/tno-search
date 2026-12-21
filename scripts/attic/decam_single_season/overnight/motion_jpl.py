"""Check the path formula against JPL Horizons for made-up orbits. Nothing from our detections is sent."""
import sys; sys.path.insert(0,"scripts/decam_single_season/overnight")
from motion_orbits import *
from scipy import ndimage
import warnings; warnings.simplefilter("ignore")
from astropy.io import fits; from astropy.wcs import WCS; from scipy.spatial import cKDTree
# 1. JPL Horizons, made-up orbits given as heliocentric ecliptic elements
eps=np.radians(84381.448/3600); R=np.array([[1,0,0],[0,np.cos(eps),np.sin(eps)],[0,-np.sin(eps),np.cos(eps)]])
point,ref,td,ts=case(*CASES[2]); rng=np.random.default_rng(3); worst=[];model=[]
t=np.sort(np.r_[td,ts]); m=Projection(t,ref,point)
for k in range(12):
    d,r,v=draw(rng,point,ref); s,sv=get_body_barycentric_posvel("sun",Time(ref,format="mjd")); h=R@(r-s.xyz.to_value(u.au)); w=R@(v-sv.xyz.to_value(u.au/u.day))
    L=np.cross(h,w); E=np.cross(w,L)/MU-h/np.linalg.norm(h); e=np.linalg.norm(E); a=1/(2/np.linalg.norm(h)-w@w/MU); q=a*(1-e)
    inc=np.arccos(L[2]/np.linalg.norm(L)); node=np.arctan2(L[0],-L[1]); n=np.array([np.cos(node),np.sin(node),0]); om=np.arctan2(np.cross(n,E)@L/np.linalg.norm(L),n@E)
    nu=np.arctan2(np.cross(E,h)@L/np.linalg.norm(L),E@h); EA=2*np.arctan2(np.sqrt(1-e)*np.sin(nu/2),np.sqrt(1+e)*np.cos(nu/2)); M=EA-e*np.sin(EA); tp=ref-M/np.sqrt(MU/a**3)
    # elements at epoch ref (TDB)
    p=dict(format="text",COMMAND="';'",OBJECT="'test'",ECLIP="'J2000'",EPOCH=f"'{ref+2400000.5:.9f}'",EC=f"'{e:.12f}'",QR=f"'{q:.10f}'",TP=f"'{tp+2400000.5:.8f}'",OM=f"'{np.degrees(node)%360:.10f}'",W=f"'{np.degrees(om)%360:.10f}'",IN=f"'{np.degrees(inc):.10f}'",CENTER="'W84'",TLIST="'"+" ".join(f"{x+2400000.5:.8f}" for x in t)+"'",QUANTITIES="'1'",CSV_FORMAT="'YES'",ANG_FORMAT="'DEG'",EXTRA_PREC="'YES'",MAKE_EPHEM="'YES'",EPHEM_TYPE="'OBSERVER'",TIME_TYPE="'UT'")
    x=requests.get("https://ssd.jpl.nasa.gov/api/horizons.api",params=p,timeout=60).text
    if "$$SOE" not in x: print(x[-700:]); break
    g=np.array([[float(z) for z in l.split(",")[3:5]] for l in x.split("$$SOE")[1].split("$$EOE")[0].strip().splitlines()])
    J=np.array(m.w.world_to_pixel_values(g[:,0],g[:,1])).T; T=plane(m,truth(r,v,ref,t)); worst.append(np.linalg.norm(J-T,axis=1).max())
    vt=(basis(point)@v)[:2]*ARC/d; q0=np.r_[T[0]*0,vt,1/d]; q0[:2]=plane(m,truth(r,v,ref,np.array([ref-.001,ref+.001])))[0]; model.append(np.linalg.norm(m.track(fitq(m,J,q0))-J,axis=1).max())
print("JPL vs my orbits, max arcsec:",np.round(worst,3)); print("path formula vs JPL, max arcsec over 3 years:",np.round(model,3))
