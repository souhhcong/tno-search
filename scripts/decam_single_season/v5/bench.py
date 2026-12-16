"""Fit all selected detections without truth, then score on paired, previously recovered injections."""
from pathlib import Path
import json,sys,time,collections
import numpy as np
sys.path.insert(0, str(next(p for p in Path(__file__).resolve().parents if p.name == "scripts")))
import codepaths  # noqa: E402
codepaths.add()
from v5.measure import Motion,frame,parameters,fit_motion

def read(p):
    return json.loads(p.read_text())
def arm(folder,pointing):
    peaks=read(folder/'candidates_wide_nightly_fakes120.json')
    chosen=[p for p in peaks['candidates'] if p['score']>peaks['threshold']]
    with np.load(folder/'nightly_fakes120.npz') as m:
        t=m['mjd']
        ref=float(m['ref'])
        pix=float(m['pix'])
        psi,phi=m['psi'],m['phi']
    motion=Motion(t,ref,pointing)
    after=Motion([max(t)+14],ref,pointing)
    w=frame(pointing)
    initial=[parameters(p,w) for p in chosen]
    start=time.monotonic()
    fits=[fit_motion(motion,psi,phi,pix,q) for q in initial]
    elapsed=time.monotonic()-start
    # Only after fitting every peak, use the original match rule and truth.
    centers=np.stack([parameters(p,w,False)[:2] for p in chosen])
    rows=[]
    truth=read(folder/'fakes.json')
    for i,f in enumerate(truth):
        q=np.array([f[k] for k in ['e0','n0','ve','vn','inv_d']])
        ids=np.flatnonzero(np.linalg.norm(centers-q[:2],axis=1)<2)
        if not len(ids):
            continue
        # The stored evaluator orders ties lexicographically by pre-fit then fitted RMS.
        def rank(j):
            def rms(q0):
                return float(np.sqrt(np.mean(np.sum((motion.track(q0)-motion.track(q))**2,axis=1))))
            return chosen[j]['score'],rms(parameters(chosen[j],w,False)),rms(initial[j])
        j=max(ids,key=rank)
        old=initial[j]
        new,status=fits[j]
        def metrics(a):
            return dict(rms=float(np.sqrt(np.mean(np.sum((motion.track(a)-motion.track(q))**2,axis=1)))),
                        reference=float(np.linalg.norm(a[:2]-q[:2])),
                        future=float(np.linalg.norm(after.track(a)-after.track(q))),
                        fractional_distance=float(abs(q[4]/a[4]-1)))
        rows.append(dict(id=i,mag=f['mag'],status=status,before=metrics(old),after=metrics(new)))
    ev=read(folder/'evaluation_wide_nightly_fakes120.json')
    assert len(rows)==sum(r['recovered'] for r in ev['recovery'])
    reference={r['mag']:r['fitted_rms_arcsec'] for r in ev['recovery'] if r['recovered']}
    np.testing.assert_allclose([r['before']['rms'] for r in rows],[reference[r['mag']] for r in rows],atol=1.e-6)
    return dict(n=len(chosen),seconds=elapsed,status=dict(collections.Counter(s for _,s in fits)),rows=rows)

def compare(arms):
    rows=[r for a in arms for r in a['rows']]
    stats={}
    for k in ['rms','reference','future','fractional_distance']:
        a,b=[np.array([r[v][k] for r in rows]) for v in ['before','after']]
        stats[k]=dict(old=np.percentile(a,[50,90]).tolist(),new=np.percentile(b,[50,90]).tolist(),
                      better=int((b<a).sum()),worse=int((b>a).sum()))
    return dict(n=len(rows),seconds=sum(r['seconds'] for r in arms),stats=stats,arms=arms)
if __name__=='__main__':
    for name,folder in [('short','data/decam_single_season/v2/x1/trial'),('long','data/decam_single_season/v4/long_x1')]:
        results=compare([arm(Path(folder)/f'seed_{s}',(34.4757,-4.9295)) for s in [20261217,20261218]])
        print(name,results['n'],results['seconds'],results['stats'],flush=True)
        with Path('data/decam_single_season/v5',name+'_paired.json').open('x') as out:
            json.dump(results,out,indent=2,allow_nan=False)
