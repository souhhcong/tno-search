"""Check both frozen predictions against nearby tracks and omit each night in turn."""
import numpy as np
from scipy.ndimage import map_coordinates
from e1_followup import BASE, CENTER, ROOT, REF, Motion, read, save

def diagnostic(folder, task, rows):
    with np.load(folder/'seed_0/nightly.npz') as z:
        t = z['mjd']
        m = Motion(t,REF,task['point'])
        scale = np.array([-1.,1.])/float(z['pix'])
        center = np.array([int(z['nx']),int(z['ny'])])/2-.5
        psi,phi = z['psi'],z['phi']
    grid = np.mgrid[-15:16,-15:16].reshape(2,-1).T*8
    offsets = np.vstack(([0,0],grid[np.linalg.norm(grid,axis=1)>=16]))
    for p,row in zip(task['peaks'],rows,strict=True):
        if not row['eligible']:
            continue
        valid = np.flatnonzero(np.isin(t,row['mjd']))
        for k,arm in enumerate(('old','new')):
            xy = m.track(np.array(p[arm]))*scale+center
            def sample(arr):
                return np.stack([map_coordinates(arr[j],(xy[j]+offsets)[:,::-1].T,order=1) for j in valid])
            a,b = sample(psi),sample(phi)
            ok = ((b>0)&np.isfinite(a)&np.isfinite(b)).all(0)
            assert ok[0]
            a,b = a[:,ok],b[:,ok]
            cap = 4*np.sqrt(b)
            a = np.clip(a,-cap,cap)
            scores = a.sum(0)/np.sqrt(b.sum(0))
            np.testing.assert_allclose(scores[0],row['scores'][k],atol=1e-5)
            omitted = []
            for i in range(len(valid)):
                mask = np.arange(len(valid))!=i
                omitted.append(float(a[mask,0].sum()/np.sqrt(b[mask,0].sum())))
            row[arm] = dict(controls=len(scores)-1,at_least=int((scores[1:]>=scores[0]).sum()),
                            leave_one_out=omitted)
    return rows

if __name__ == '__main__':
    tasks = read(ROOT/'predictions.json')
    for name,task in tasks.items():
        path = ROOT/f'{name}.json'
        out = ROOT/'diagnostics'/path.name
        out.parent.mkdir(exist_ok=True)
        if path.exists() and not out.exists():
            save(out,diagnostic(BASE if name==CENTER else ROOT/name,task,read(path)))
