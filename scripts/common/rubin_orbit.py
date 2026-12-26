"""Six-component barycentric differential correction and local prediction ellipses.

Coordinates are in a fixed orthonormal frame about the first sightline. The
six parameters are projected position and velocity, reciprocal line-of-sight
distance and fractional line-of-sight speed. Epoch is the last arrival time.
"""
from dataclasses import dataclass
from functools import lru_cache

import numpy as np
from astropy import units as u
from astropy.constants import c
from astropy.coordinates import EarthLocation, get_body_barycentric
from astropy.time import Time
from astropy.utils import iers
from scipy.integrate import solve_ivp
from scipy.interpolate import CubicSpline
from scipy.optimize import least_squares
from scipy.stats import chi2

from scripts.rubin.rubin_link import AS, MU, basis, project

LIGHT = c.to_value(u.au/u.day)
SITES = dict(X05=(-70.7494,-30.244623,2693.92), W84=(-70.8064,-30.1695802,2211.12))
# Solar-system masses in solar units (giant planet systems).
MASSES = MU*np.array([1., 1/1047.3486, 1/3497.898, 1/22902.98, 1/19412.24])
BODIES = ('sun','jupiter','saturn','uranus','neptune')
Q95 = chi2.ppf(.95,2)


@lru_cache(maxsize=1)
def planets():
    grid = np.arange(55000., 63001., 10.)
    t = Time(grid,format='mjd',scale='tdb')
    xyz = [get_body_barycentric(body,t,ephemeris='builtin').xyz.to_value(u.au).T
           for body in BODIES]
    return CubicSpline(grid,np.stack(xyz,axis=1),extrapolate=False)


@lru_cache(maxsize=1024)
def site_position(site, mjd_tai):
    return site_positions(site, mjd_tai)


def site_positions(site, mjd_tai):
    """TDB and barycentric xyz (AU) at one or many TAI times, with xyz on the first axis."""
    t = Time(mjd_tai,format='mjd',scale='tai')
    if site in ('F51','F52'):
        # MPC station parallax constants, equatorial radius in metres.
        rho,z = (.936241,.351543) if site=='F51' else (.936239,.351545)
        lon = np.radians(203.74409)
        xyz = 6378137*np.array([rho*np.cos(lon),rho*np.sin(lon),z])
        loc = EarthLocation.from_geocentric(*xyz,unit=u.m)
    else:
        lon,lat,height = SITES[site]
        loc = EarthLocation.from_geodetic(lon*u.deg,lat*u.deg,height*u.m)
    with iers.conf.set_temp('auto_download',False), iers.conf.set_temp('auto_max_age',None):
        t.delta_ut1_utc = 0.
        offset = loc.get_gcrs_posvel(t)[0].xyz.to_value(u.au)
    earth = get_body_barycentric('earth',t,ephemeris='builtin').xyz.to_value(u.au)
    return t.tdb.mjd,earth+offset


@dataclass
class Observation:
    t: float
    station: np.ndarray
    xy: np.ndarray
    sigma: np.ndarray
    night: str

    @classmethod
    def make(cls,frame,site,mjd,ra,dec,sigma,night):
        t,pos = site_position(site,float(mjd))
        return cls(t,frame@pos,project(frame@basis(ra,dec)[2]),
                   np.broadcast_to(sigma,(2,)),night)


def initial(state):
    """Cartesian state and its derivative with respect to fit coordinates."""
    x,y,u0,v,g,w = state
    posvel = np.array([x/AS,y/AS,1.,u0/AS,v/AS,w])/g
    jac = np.zeros((6,6))
    jac[[0,1,3,4],[0,1,2,3]] = 1/(AS*g)
    jac[:,4] = -posvel/g
    jac[5,5] = 1/g
    return posvel,jac


class Dynamics:
    def __init__(self,frame,epoch,*,device):
        if device!='cpu':
            raise ValueError("Orbit fitting requires explicit device='cpu'")
        self.frame,self.epoch = frame,epoch
        self.ephem = planets()

    def rhs(self,dt,y):
        # Integrate the state transition matrix with the physical trajectory.
        a = y.reshape(6,7)
        dr = self.ephem(self.epoch+dt)@self.frame.T - a[:3,0]
        r2 = np.sum(dr*dr,axis=1)
        weights = MASSES/r2**1.5
        tidal = dr.T@((3*weights/r2)[:,None]*dr)-np.eye(3)*weights.sum()
        out = np.empty_like(a)
        out[:3] = a[3:]
        out[3:,0] = weights@dr
        out[3:,1:] = tidal@a[:3,1:]
        return out.ravel()

    def evaluate(self,state,obs):
        """Apparent astrometric tangent positions at reception and their Jacobian."""
        centers = np.array([o.station for o in obs])
        dt = np.array([o.t-self.epoch for o in obs])
        if self.epoch+dt.min()-30 < self.ephem.x[0] or self.epoch+max(0,dt.max())>self.ephem.x[-1]:
            raise ValueError('outside planetary ephemeris grid')
        pv,j0 = initial(state)
        y0 = np.column_stack((pv,np.eye(6))).ravel()
        past = solve_ivp(self.rhs,(0,min(dt.min(),0.)-30.),y0,method='DOP853',
                         rtol=2e-11,atol=1e-13,dense_output=True)
        future = None
        if dt.max()>0:
            future = solve_ivp(self.rhs,(0,dt.max()),y0,method='DOP853',
                               rtol=2e-11,atol=1e-13,dense_output=True)
        if not past.success or (future and not future.success):
            raise RuntimeError('Orbit integration failed')
        emission = dt.copy()
        for _ in range(5):
            if emission.min()<past.t[-1]:
                raise ValueError('light time outside integration interval')
            sol = np.empty((len(dt),6,7))
            for flag,orbit in [(emission<=0,past),(emission>0,future)]:
                if np.any(flag):
                    sol[flag] = orbit.sol(emission[flag]).T.reshape(-1,6,7)
            rel = sol[:,:3,0]-centers
            ranges = np.linalg.norm(rel,axis=1)
            emission = dt-ranges/LIGHT
        vel = sol[:,3:,0]
        unit = rel/ranges[:,None]
        dx = sol[:,:3,1:]@j0
        delay = np.einsum('ni,nij->nj',unit,dx)/(LIGHT+(unit*vel).sum(axis=1))[:,None]
        dx -= vel[:,:,None]*delay[:,None,:]
        if np.any(rel[:,2]<=0):
            raise ValueError('orbit left tangent plane')
        xy = project(rel)
        jac = (AS*dx[:,:2]-xy[:,:,None]*dx[:,2:])/rel[:,2,None,None]
        return xy,jac


@dataclass
class Orbit:
    state: np.ndarray
    covariance: np.ndarray
    residual_chi2: float
    bound: bool


def correct(model,obs,start):
    """MAP with a broad velocity prior, Gaussian nightly systematics and local covariance."""
    ordered = sorted(obs,key=lambda o:o.t)
    xy = np.array([o.xy for o in ordered])
    labels = np.array([o.night for o in ordered])
    noise = np.diag(np.array([o.sigma for o in ordered]).ravel()**2)
    noise += .03**2*np.kron(labels[:,None]==labels[None,:],np.eye(2))
    white = np.linalg.inv(np.linalg.cholesky(noise))
    scale = np.sqrt(MU)*start[4]**1.5
    prior = np.eye(6)[[2,3,5]]/np.array([AS*scale,AS*scale,scale])[:,None]
    cache = {}
    def residual(x):
        if 'x' not in cache or not np.array_equal(x,cache['x']):
            prediction,jac = model.evaluate(x,ordered)
            cache.update(x=x.copy(),r=np.r_[white@(prediction-xy).ravel(),prior@x],
                         j=np.vstack((white@jac.reshape(-1,6),prior)))
        return cache['r']
    def derivative(x):
        residual(x)
        return cache['j']
    lower = np.full(6,-np.inf)
    lower[4] = 1/4000
    upper = np.full(6,np.inf)
    upper[4] = 1/20
    res = least_squares(residual,start,jac=derivative,x_scale='jac',bounds=(lower,upper),
                        ftol=1e-9,xtol=1e-12,max_nfev=60)
    if not res.success or res.active_mask.any():
        raise ValueError(res.message+' (check inverse-distance limits)')
    _,s,v = np.linalg.svd(res.jac,full_matrices=False)
    cov = (v.T/s**2)@v
    pv,_ = initial(res.x)
    bound = np.dot(pv[3:],pv[3:]) < 2*MASSES.sum()/np.linalg.norm(pv[:3])
    return Orbit(res.x,cov,float(np.sum(res.fun[:-3]**2)),bool(bound))


def regions(model,orbit,epochs):
    """Return sky-plane 95% ellipses including measurement error at each epoch."""
    xy,jac = model.evaluate(orbit.state,epochs)
    for o,centre,j in zip(epochs,xy,jac):
        # Rotate from the original gnomonic chart to a local tangent plane.
        direction = np.r_[centre/AS,1.]
        length = np.linalg.norm(direction)
        ray = direction/length
        east = np.cross(model.frame[:,2],ray)
        east /= np.linalg.norm(east)
        local = np.stack((east,np.cross(ray,east),ray))
        h = local[:2,:2]@j/length
        cov = h@orbit.covariance@h.T+np.diag(o.sigma**2+.03**2)
        vals,vecs = np.linalg.eigh(cov)
        minor,major = np.sqrt(Q95*vals)
        los = model.frame.T@ray
        yield dict(ra=float(np.degrees(np.arctan2(los[1],los[0]))%360),
                   dec=float(np.degrees(np.arcsin(los[2]))),
                   major=float(major),minor=float(minor),
                   pa=float(np.degrees(np.arctan2(*vecs[:,1]))%180),
                   area=float(np.pi*major*minor),local=local,cov=cov)


def sample_directions(model, orbit, epochs, rng, count=512):
    """Nonlinear short-arc check. Propagate bound draws, independent of observed positions."""
    vals = []
    for _ in range(20):
        candidates = rng.multivariate_normal(orbit.state,orbit.covariance,size=count*2)
        for state in candidates:
            if not 1/4000 < state[4] < 1/20:
                continue
            pv,_ = initial(state)
            if np.dot(pv[3:],pv[3:]) < 2*MASSES.sum()/np.linalg.norm(pv[:3]):
                vals.append(pv)
                if len(vals)==count:
                    break
        if len(vals)==count:
            break
    if len(vals)<count:
        raise ValueError('Insufficient bound state samples')
    times = np.array([o.t-model.epoch for o in epochs])
    if np.any(times>=0):
        raise ValueError('Historical epochs must precede Rubin')
    unique,idx = np.unique(times,return_inverse=True)
    def acceleration(t,p):
        dr = (model.ephem(t+model.epoch)@model.frame.T)[None,:,:]-p[:,None,:]
        weights = MASSES/np.sum(dr*dr,axis=-1)**1.5
        return np.einsum('ij,ijk->ik',weights,dr)
    def rhs(t,y):
        pv = y.reshape(-1,6)
        return np.column_stack((pv[:,3:],acceleration(t,pv[:,:3]))).ravel()
    parts = []
    for start in range(0,count,64):
        block = np.array(vals[start:start+64])
        sol = solve_ivp(rhs,(0,unique[0]),block.ravel(),t_eval=unique[::-1],
                        method='DOP853',rtol=2e-11,atol=1e-13)
        if not sol.success:
            raise RuntimeError(sol.message)
        parts.append(sol.y.T[::-1].reshape(len(unique),len(block),6)[idx])
    for o,t,pv in zip(epochs,times,np.concatenate(parts,axis=1),strict=True):
        # Second-order retarded position over the light travel time.
        rel = pv[:,:3]-o.station
        acc = acceleration(t,pv[:,:3])
        ray = rel
        for _ in range(4):
            tau = np.linalg.norm(ray,axis=1)[:,None]/LIGHT
            ray = rel - tau*pv[:,3:] + .5*tau*tau*acc
        yield ray/np.linalg.norm(ray,axis=1)[:,None]


def sampled_regions(model,orbit,epochs,seed=20261214):
    """Approximate the propagated cloud by one ellipse, scaled to contain 95% of draws."""
    rng = np.random.default_rng(seed)
    for o,rays in zip(epochs,sample_directions(model,orbit,epochs,rng),strict=True):
        centre = rays.mean(axis=0)
        centre /= np.linalg.norm(centre)
        los = model.frame.T@centre
        ra = float(np.degrees(np.arctan2(los[1],los[0]))%360)
        dec = float(np.degrees(np.arcsin(los[2])))
        local = basis(ra,dec)@model.frame.T
        xy = project(rays@local.T)
        xy += rng.normal(size=xy.shape)*np.hypot(o.sigma,.03)
        cov = np.cov(xy.T)
        d2 = np.einsum('ij,jk,ik->i',xy,np.linalg.inv(cov),xy)
        cov *= np.quantile(d2,.95)/Q95
        eig,vec = np.linalg.eigh(cov)
        minor,major = np.sqrt(Q95*eig)
        yield dict(ra=ra,dec=dec,major=float(major),minor=float(minor),
                   pa=float(np.degrees(np.arctan2(*vec[:,1]))%180),
                   area=float(np.pi*major*minor),local=local,cov=cov)
