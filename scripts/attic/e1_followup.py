"""Offline fixed-track follow-up of E1 field detections using the V6 epoch method."""
from pathlib import Path
import json, os, shutil, subprocess, sys, time
import numpy as np
from scipy.ndimage import map_coordinates
from field_search import footprint, ccd_wcs
from v5.measure import Motion, frame, parameters

BASE = Path('data/v6/e1_epochs')
FIELD = Path('data/field_runs/e1')
ROOT = Path('data/e1_followup')
REF = 57702.
CENTER = 't+00+00'

def read(path):
    return json.loads(path.read_text())

def save(path, value):
    temp = path.with_suffix('.tmp')
    temp.write_text(json.dumps(value, indent=2, allow_nan=False))
    temp.replace(path)

def freeze():
    outer = read(BASE/'raw/plan.json')
    inner = read(Path('data/v5/e1/raw/plan.json'))
    for key in (lambda r:r[0], lambda r:r[1]['md5sum'], lambda r:int(r[1]['mjd_obs']-.625)):
        assert set(map(key, outer)).isdisjoint(map(key, inner))
    assert all(not 57680 <= im['mjd_obs'] <= 57724 for _,im,_,_ in outer)
    tasks = {}
    for name in read(FIELD/'summary.json')['boxes_with_peaks']:
        tile = FIELD/'tiles'/name
        info = read(tile/'done.json')
        point = [info['ra'], info['dec']]
        w = frame(point)
        arm = tile/'seed_0'
        data = read(arm/'candidates_wide_nightly.json')
        peaks = []
        for fit in read(arm/'measurements.json')['measurements']:
            i = fit['index']
            p = data['candidates'][i]
            assert p['score'] > data['threshold']
            peaks.append(dict(index=i, discovery=p['score'], status=fit['status'],
                old=parameters(p,w).tolist(),
                new=parameters(dict(astrometry=fit, dist_au=fit['model_distance_au']),w).tolist()))
        assert len(peaks) == info['above']
        tasks[name] = dict(point=point, peaks=peaks)
    assert sum(len(t['peaks']) for t in tasks.values()) == 36
    save(ROOT/'predictions.json', tasks)
    return tasks

def prepare(tasks):
    outer = read(BASE/'raw/plan.json')
    coords = {}
    for key, *_ in outer:
        coords[key] = []
        for i,h in enumerate(read(BASE/f'inventory/{key}_hdr.json')[1:],1):
            w,x,y = ccd_wcs(h)
            ra,dec = w.all_pix2world([0,x,0,x,x/2],[0,0,y,y,y/2],0)
            coords[key].append((i,h['EXTNAME'],ra,dec))
    for name,task in tasks.items():
        if name == CENTER:
            continue
        folder = ROOT/name
        raw = folder/'raw'
        raw.mkdir(parents=True,exist_ok=True)
        a,d = task['point']
        lo,hi = footprint(a,d,np.array([r[1]['mjd_obs'] for r in outer]), REF)
        plan = []
        for k,(key,im,mask,_) in enumerate(outer):
            want = []
            for i,ext,ra,dec in coords[key]:
                xy = np.array([(ra-a)*np.cos(np.radians(d)),dec-d])*3600
                if (xy.max(1)>lo[k]).all() and (xy.min(1)<hi[k]).all():
                    want.append([i,ext])
                    for kind in ('img','dqm'):
                        path = raw/f'{key}_{ext}_{kind}.fits'
                        if not path.is_symlink():
                            path.symlink_to(Path('../../raw')/path.name)
            if want:
                plan.append([key,im,mask,want])
        save(raw/'plan.json',plan)
        code = folder/'code'
        code.mkdir(exist_ok=True)
        for src in (BASE/'code').glob('*.py'):
            if src.name != 'fields.py':
                shutil.copyfile(src,code/src.name)
        (code/'fields.py').write_text(f"RA, DEC, LO, HI, RAW_DIR = {(a,d,57658.,57746.,str(raw))!r}\nOUT = {str(folder)!r}\n")

def score(name,task,folder):
    with np.load(folder/'seed_0/nightly.npz') as z:
        t = z['mjd']
        assert float(z['ref']) == REF and np.all((t<57680)|(t>57724))
        m = Motion(t,REF,task['point'])
        scale = np.array([-1.,1.])/float(z['pix'])
        center = np.array([int(z['nx']),int(z['ny'])])/2-.5
        psi,phi = z['psi'],z['phi']
    rows = []
    for p in task['peaks']:
        xy = np.stack([m.track(np.array(p[k])) for k in ('old','new')])*scale+center
        def sample(arr):
            return np.stack([map_coordinates(img,xy[:,j,::-1].T,order=1) for j,img in enumerate(arr)],axis=1)
        a,b = sample(psi),sample(phi)
        valid = ((b>0)&np.isfinite(b)&np.isfinite(a)).all(0)
        row = dict(tile=name,index=p['index'],discovery=p['discovery'],status=p['status'],
                   nights=int(valid.sum()),eligible=bool(valid.sum()>=3),mjd=t[valid].tolist())
        if valid.any():
            a,b = a[:,valid],b[:,valid]
            bound = 4*np.sqrt(b)
            row['snr_per_night'] = (a/np.sqrt(b)).tolist()
            row['scores'] = (np.clip(a,-bound,bound).sum(1)/np.sqrt(b.sum(1))).tolist()
        if row['eligible']:
            # Translate the fitted track locally. Require coverage on exactly the
            # nights used for the target. These are descriptive noise controls.
            offsets = np.mgrid[-15:16,-15:16].reshape(2,-1).T*8
            offsets = offsets[np.linalg.norm(offsets,axis=1)>=16]
            def controls(arr):
                return np.stack([map_coordinates(arr[j],(xy[1,j]+offsets)[:,::-1].T,order=1)
                                 for j in np.flatnonzero(valid)])
            aa,bb = controls(psi),controls(phi)
            ok = ((bb>0)&np.isfinite(aa)&np.isfinite(bb)).all(0)
            aa,bb = aa[:,ok],bb[:,ok]
            cap = 4*np.sqrt(bb)
            noise = np.clip(aa,-cap,cap).sum(0)/np.sqrt(bb.sum(0))
            row['controls'] = len(noise)
            row['controls_at_least_as_high'] = int((noise>=row['scores'][1]).sum())
        rows.append(row)
    if name == CENTER:
        ref = read(BASE/'results.json')['arms']['0'][0]
        np.testing.assert_allclose(rows[0]['scores'],ref['scores'],atol=1e-5)
    save(ROOT/f'{name}.json',rows)
    print(name,[(r['nights'],np.round(r.get('scores',[]),2).tolist()) for r in rows],flush=True)

def main():
    ROOT.mkdir(exist_ok=True)
    tasks = read(ROOT/'predictions.json') if (ROOT/'predictions.json').exists() else freeze()
    if '--prepare' in sys.argv:
        prepare(tasks)
        score(CENTER,tasks[CENTER],BASE)
        return
    pending = [n for n in tasks if not (ROOT/f'{n}.json').exists()]
    while pending:
        name = next((n for n in pending if all(p.exists() for p in (ROOT/n/'raw').glob('*.fits'))),None)
        if name is None and '--wait' in sys.argv:
            time.sleep(10)
            continue
        if not name:
            raise RuntimeError('Incomplete downloads')
        pending.remove(name)
        task = tasks[name]
        folder = ROOT/name
        files = list((folder/'raw').glob('*.fits'))
        assert files and all(p.exists() for p in files), 'Incomplete download'
        if not (folder/'seed_0/nightly.npz').exists():
            if shutil.disk_usage('.').free < 24e9:
                raise RuntimeError('disk reserve')
            with (folder/'process.log').open('w') as log:
                subprocess.run([sys.executable,'-B',str(folder/'code/s2_process.py'),'--seed','0'],
                    env=dict(os.environ,S2_PREP_THREADS='4'),stdout=log,stderr=subprocess.STDOUT,check=True)
        score(name,task,folder)
    rows = [r for name in tasks for r in read(ROOT/f'{name}.json')]
    assert len(rows)==36
    save(ROOT/'results.json',rows)

if __name__ == '__main__':
    main()
