"""Experimental near-threshold search. Always rerun the shape and flux checks on proposed fits."""
import numpy as np
from measure import Motion,parameters,fit_motion
from fast_stack import CAP
from refine import extended

def improve(cands,sign,grid,p,f,t,ref,pix,pointing,limits,floor):
    model=Motion(t,ref,pointing)
    center=np.array(p.shape[:0:-1])/2-.5
    scale=np.array([-1.,1.])/pix
    k=np.arange(len(t))
    if sign<0:
        p=-p
    changed=0
    for c in cands:
        if not 5.8<c['score']<=floor:
            continue
        xy=grid.all_world2pix([[c['ra'],c['dec']]],0)[0]
        prev=(xy-center)/scale
        start=np.r_[prev,c['v_e'],c['v_n'],1/c['dist_au']]
        q,status=fit_motion(model,p,f,pix,start)
        if status!='fit' or np.max(np.abs(q[:2]))>=300:
            continue
        coords=center+model.track(q)*scale
        ij=np.rint(coords).astype(int)
        x,y=ij.T
        u,v=(coords-ij).T
        ps=np.zeros(len(t))
        fs=np.zeros(len(t))
        for j in (-1,0,1):
            for i in (-1,0,1):
                gx=u*(u+i)*.5 if i else 1-u*u
                gy=v*(v+j)*.5 if j else 1-v*v
                ps+=p[k,y+j,x+i]*gx*gy
                fs+=f[k,y+j,x+i]*np.maximum(1-abs(u-i),0)*np.maximum(1-abs(v-j),0)
        ok=(fs>0)&np.isfinite(ps)&np.isfinite(fs)
        if ok.sum()<5:
            continue
        a,b=ps[ok],fs[ok]
        clip=CAP*np.sqrt(b)
        score=float(np.clip(a,-clip,clip).sum()/np.sqrt(b.sum()))
        if score<=floor:
            continue
        flux=a.sum()/b.sum()
        sn=a/np.sqrt(b)
        chisq=np.sum((sn-flux*np.sqrt(b))**2/(1+.25**2*flux**2*b))
        if chisq>limits[len(a)-1] or extended(p,f,ij.T[None],pix,1,1.6,.2)[0]:
            continue
        ra,dec=grid.all_pix2world([center+q[:2]*scale],0)[0]
        keep=np.argsort(sn)[:-2]
        pn=np.full(len(t),np.nan)
        pn[ok]=sn
        c.update(original_score=c['score'],score=score,ra=float(ra),dec=float(dec),
                 v_e=float(q[2]),v_n=float(q[3]),dist_au=float(1/q[4]),
                 chisq=float(chisq),flux=float(flux),snr=float(a.sum()/np.sqrt(b.sum())),
                 robust_snr=float(a[keep].sum()/np.sqrt(b[keep].sum())),n_nights=len(a),n_pos=int((sn>1).sum()),
                 max_night_frac=float(sn.max()/sn.sum()) if sn.sum()>0 else 1.,
                 per_night=[round(float(z),2) if np.isfinite(z) else None for z in pn])
        changed+=1
    return changed
