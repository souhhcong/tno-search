"""Exploratory X2 cadence only. Run .venv/bin/python -B scripts/planet_x2/x2_cadence.py
Uses the local public pointing inventory, no images. Counts each orbit once per criterion.
"""
import numpy as np
import pandas as pd
from scipy.spatial import cKDTree
from astropy.coordinates import get_body_barycentric, SkyCoord
from astropy.time import Time
from astropy import units as u
import next_fields as nf

N = 200_000
K = 0.01720209895
RADIUS = nf.DS.RADIUS


def kepler(m, e):
    E = m.copy()
    for _ in range(7):
        E -= (E - e*np.sin(E) - m)/(1 - e*np.cos(E))
    return E


def orbits():
    rng = np.random.default_rng(1)
    a = rng.uniform(350, 500, N)
    e = 1 - 200/a
    m = rng.uniform(0, 2*np.pi, N)
    r = a*(1-e*np.cos(kepler(m,e)))
    diam = 12742*rng.uniform(1.2,1.8,N)
    mag = 5*np.log10(1329*r*(r-1)/(diam*np.sqrt(rng.uniform(.1,.5,N))))
    inc = np.radians(rng.uniform(1,15,N))
    node, arg = rng.uniform(0,2*np.pi,(2,N))
    def axis(w):
        x = np.cos(node)*np.cos(w)-np.sin(node)*np.sin(w)*np.cos(inc)
        y = np.sin(node)*np.cos(w)+np.cos(node)*np.sin(w)*np.cos(inc)
        z = np.sin(w)*np.sin(inc)
        ob = np.radians(23.43928)
        return np.c_[x,y*np.cos(ob)-z*np.sin(ob),y*np.sin(ob)+z*np.cos(ob)]
    P, Q = axis(arg), axis(arg+np.pi/2)
    def xyz(i, days):
        E = kepler(m[i]+K*days/a[i]**1.5,e[i])
        return ((a[i]*(np.cos(E)-e[i]))[:,None]*P[i] +
                (a[i]*np.sqrt(1-e[i]**2)*np.sin(E))[:,None]*Q[i])
    return r, mag, xyz


def measure():
    ex = nf.load("grizYV")
    dt = pd.to_datetime(ex.dateobs_center, format="mixed", utc=True, errors="coerce")
    print("Missing times",dt.isna().sum())
    ex = ex.assign(t=(dt-pd.Timestamp("2019-01-01",tz="UTC")).dt.total_seconds()/86400)
    ex = ex.dropna(subset=["t"]).sort_values("t").reset_index(drop=True)
    print(len(ex),ex.night.min(),ex.night.max(),ex.band.value_counts().to_dict())
    t, day = ex.t.to_numpy(), ex.day.to_numpy()
    assert np.all(np.diff(day)>=0)
    assert np.max(abs(t)) < 2700
    # Interpolate the heliocentric Earth vector at each exposure.
    grid = np.arange(np.floor(t.min()),np.ceil(t.max())+1)
    epoch = Time("2019-01-01")+grid*u.day
    pos = (get_body_barycentric("earth",epoch)-get_body_barycentric("sun",epoch)).xyz.value
    earth = np.stack([np.interp(t,grid,v) for v in pos],axis=1)
    centers = nf.B.unit(ex.ra_center.values,ex.dec_center.values)
    tree = cKDTree(centers)
    weight = 25*10**(.8*(ex.m5V.to_numpy()-23))
    assert np.isfinite(weight).all()
    r, mag, xyz = orbits()
    span = np.select([r<300,r<400,r<500],[4,8,16],28)
    ref = xyz(slice(None),0)/r[:,None]
    lon, beta = nf.B.to_ecl(np.degrees(np.arctan2(ref[:,1],ref[:,0])),np.degrees(np.arcsin(ref[:,2])))
    beta9 = np.degrees(np.arcsin(np.sin(np.radians(16))*np.sin(np.radians(lon-97))))
    swath = (np.abs(beta-beta9)<12) & (ref[:,2]>-0.5)
    des = ex.proposal.to_numpy()=="2012B-0001"
    lat = SkyCoord(x=ref[:,0],y=ref[:,1],z=ref[:,2],representation_type="cartesian").galactic
    out = dict(span=span,off_plane=np.abs(lat.spherical.lat.deg)>=15)
    for name in ['any3','exp7','night3','night5','night7','both','repeat','repeat7','sn8','near_opp','strict','strict_repeat','new_strict','new_repeat','thin']:
        out[name] = np.zeros(N,bool)
    for start in range(0,N,2000):
        # 0.98 deg field plus <1.2 deg orbital travel and <0.30 deg parallax.
        hits = tree.query_ball_point(ref[start:start+2000],2*np.sin(np.radians(2.55)/2),return_sorted=True)
        i = np.repeat(np.arange(start,start+len(hits)),[len(h) for h in hits])
        j = np.concatenate(hits).astype(int)
        x = xyz(i,t[j])-earth[j]
        x /= np.linalg.norm(x,axis=1)[:,None]
        ok = (x*centers[j]).sum(1)>=np.cos(np.radians(RADIUS))
        i,j = i[ok],j[ok]
        if not len(j):
            continue
        cuts = np.r_[0,np.flatnonzero(np.diff(i))+1,len(i)]
        for lo,hi in zip(cuts[:-1],cuts[1:]):
            k = i[lo]
            ids = j[lo:hi]
            if len(ids)<3:
                continue
            dates = t[ids]
            nights = np.cumsum(np.r_[True,np.diff(day[ids])!=0])
            if nights[-1]<3:
                out['exp7'][k] = len(ids)>=7 and np.any(dates[6:]-dates[:-6]<=span[k])
                continue
            out["any3"][k] = True
            end = np.searchsorted(dates,dates+span[k],side="right")
            count = end-np.arange(len(ids))
            distinct = nights[end-1]-nights+1
            out["exp7"][k] = count.max()>=7
            for n in [3,5,7]:
                out[f"night{n}"][k] = distinct.max()>=n
            good = distinct>=3
            if not good.any():
                continue
            both = good & (count>=7)
            out['both'][k] = both.any()
            out['thin'][k] = np.any(good & (count==distinct))
            out['repeat'][k] = np.ptp(dates[good])>120
            out['repeat7'][k] = both.any() and np.ptp(dates[both])>120
            cs = np.r_[0,np.cumsum(weight[ids])]
            sn = np.sqrt(cs[end]-cs[:-1])*10**(.4*(23-mag[k]))
            out['sn8'][k] = np.any(both & (sn>=8))
            if both.any():
                mid = (dates[both]+dates[end[both]-1])/2
                ev = np.stack([np.interp(mid,grid,v) for v in pos],axis=1)
                near = (ev@ref[k])/np.linalg.norm(ev,axis=1)>=np.cos(np.radians(30))
                out["near_opp"][k] = near.any()
                # Extra scenario: require 8 expected sigma after a 10% loss.
                strong = mid[near & (0.9*sn[both]>=8)]
                if len(strong):
                    out["strict"][k] = True
                    out["strict_repeat"][k] = np.ptp(strong)>120
                    prior = (swath[k] and mag[k]<21) or (mag[k]<nf.DES_V and
                        len(np.unique(day[ids[des[ids]]]))>=nf.DES_NIGHTS)
                    out["new_strict"][k] = not prior
                    out["new_repeat"][k] = not prior and np.ptp(strong)>120
    return pd.DataFrame(out)


if __name__ == "__main__":
    result = measure()
    print(result.groupby("span").size())
    print((result.groupby("span").mean().T*100).round(3))
    print(result.drop(columns="span").sum())
    print("Outside plane, counts",result[result.off_plane].drop(columns="span").sum())
