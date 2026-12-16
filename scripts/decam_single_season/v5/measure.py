"""Post-selection astrometry only. Fit inverse distance, drift and origin together."""
import numpy as np
from astropy.wcs import WCS
from scipy.optimize import LinearConstraint,minimize
from s2_common import earth_xyz

class Motion:
    def __init__(self,t,ref,pointing):
        a,d=np.radians(pointing)
        basis=np.array([[-np.sin(a),np.cos(a),0.],
                        [-np.cos(a)*np.sin(d),-np.sin(a)*np.sin(d),np.cos(d)],
                        [np.cos(a)*np.cos(d),np.sin(a)*np.cos(d),np.sin(d)]])
        delta=(earth_xyz(ref)-earth_xyz(t))@basis.T
        self.parallax=206264.806*delta[:,:2]
        self.radial=delta[:,2:]
        self.dt=(np.asarray(t)-ref)[:,None]

    def track(self,q):
        return q[:2]+(self.dt*q[2:4]+self.parallax*q[4])/(1+self.radial*q[4])

    def jacobian(self,q):
        den=1.+self.radial*q[4]
        n=len(self.dt)
        j=np.zeros((n,2,5))
        j[:,0,0]=j[:,1,1]=1.
        j[:,0,2]=j[:,1,3]=(self.dt/den).ravel()
        j[:,:,4]=(self.parallax-self.dt*q[2:4]*self.radial)/den**2
        return j.reshape(-1,5)

def frame(pointing):
    w=WCS(naxis=2)
    w.wcs.ctype=['RA---TAN','DEC--TAN']
    w.wcs.crval=pointing
    w.wcs.crpix=[1.,1.]
    w.wcs.cdelt=[1/3600,1/3600]
    return w

def parameters(row,w,fit=True):
    a=row['astrometry'] if fit else row
    e,n=w.world_to_pixel_values(a['ra'],a['dec'])
    return np.array([float(e),float(n),a['v_e'],a['v_n'],1/row['dist_au']])

def interpolate(img,idx,xy):
    """Tensor quadratic sample and analytic gradient in x and y, one stamp per night."""
    ij=np.rint(xy).astype(int)
    u=xy-ij
    weights=np.stack((u*(u-1)*.5,1-u*u,u*(u+1)*.5),axis=-1)
    deriv=np.stack((u-.5,-2*u,u+.5),axis=-1)
    patch=img[idx[:,None,None],ij[:,1,None,None]+np.arange(-1,2)[:,None],
              ij[:,0,None,None]+np.arange(-1,2)]
    fx=np.einsum('nij,ni->nj',patch,weights[:,1])
    val=np.sum(fx*weights[:,0],axis=1)
    dx=np.sum(fx*deriv[:,0],axis=1)
    dy=np.einsum('nij,ni,nj->n',patch,deriv[:,1],weights[:,0])
    return val,np.column_stack((dx,dy))

def fit_motion(motion,psi,phi,pix,start):
    """Use fixed near-uniform coverage nights and a bounded trust region about the old fit."""
    old=motion.track(start)
    center=np.array(psi.shape[:0:-1])/2-.5
    scale=np.array([-1/pix,1/pix])
    xy=center+old*scale
    ij=np.rint(xy).astype(int)
    N,H,W=psi.shape
    if np.any(ij<7) or np.any(ij>=[W-7,H-7]):
        return start,'edge'
    k=np.arange(N)
    window=np.arange(-3,4)
    f=phi[k[:,None,None],ij[:,1,None,None]+window[:,None],ij[:,0,None,None]+window]
    use=(f.min((1,2))>.85*f.max((1,2)))&(f.min((1,2))>0)
    if use.sum()<5:
        return start,'coverage'
    idx=k[use]
    j=motion.jacobian(start)
    basis,r=np.linalg.qr(j)
    if np.linalg.cond(r)>1.e9:
        return start,'ill-conditioned'
    trans=np.linalg.inv(r)
    low=np.array([-.5,-.5,1/2000])-start[2:]
    high=np.array([.5,.5,1/250])-start[2:]
    constraints=[LinearConstraint(trans[2:],low,high),LinearConstraint(basis,-1.,1.)]
    norm=np.sqrt(f[use,3,3].sum())
    def objective(x):
        q=start+trans@x
        path=motion.track(q)
        val,grad=interpolate(psi,idx,center+path[use]*scale)
        jac=(motion.jacobian(q)@trans).reshape(N,2,5)[use]
        total_grad=(grad*scale).ravel()@jac.reshape(-1,5)
        return -val.sum()/norm,-total_grad/norm
    result=minimize(objective,np.zeros(5),method='SLSQP',jac=True,constraints=constraints,
                    options={'maxiter':30,'ftol':1.e-6})
    q=start+trans@result.x
    if not result.success or np.max(abs(motion.track(q)-old))>1.02 or not np.all(np.isfinite(q)):
        return start,'fit-failed'
    if result.fun>objective(np.zeros(5))[0]:
        return start,'no-improvement'
    q[2:]=np.clip(q[2:],[-.5,-.5,.0005],[.5,.5,.004])
    return q,'fit'
