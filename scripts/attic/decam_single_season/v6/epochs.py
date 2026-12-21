"""Offline E1 epoch check. All predictions and the test definition precede new observations."""
from pathlib import Path
import datetime
import sys,os,json,shutil,subprocess
import numpy as np
from scipy.ndimage import map_coordinates
from scipy.stats import binomtest
sys.path.insert(0, str(next(p for p in Path(__file__).resolve().parents if p.name == "scripts")))
import codepaths  # noqa: E402

codepaths.add()
from validated_search import read,sha,choose
from v2.paired import save,verify
from v4.long_search import prepare
from v5.measure import Motion,parameters,frame,fit_motion
from v4.season_inputs import acquire

BASE=Path('data/decam_single_season/v5/e1')
ROOT=Path('data/decam_single_season/v6/e1_epochs')
POINT=(7.8744,-43.0096)
SEEDS=[0,20261223,20261224]
def freeze():
    ROOT.mkdir()
    prepare(ROOT,'outer',*POINT,*choose())
    predictions={}
    w=frame(POINT)
    for seed in SEEDS:
        arm=BASE/f'seed_{seed}'
        tag='nightly_fakes120' if seed else 'nightly'
        run=read(arm/f'candidates_wide_{tag}.json')
        peaks=[p for p in run['candidates'] if p['score']>run['threshold']]
        pred=[]
        with np.load(arm/(tag+'.npz')) as z:
            times=z['mjd']
            motion=Motion(times,float(z['ref']),POINT)
            psi,phi=z['psi'],z['phi']
            for p in peaks:
                old=parameters(p,w)
                new,status=fit_motion(motion,psi,phi,float(z['pix']),old)
                pred.append(dict(old=old.tolist(),new=new.tolist(),status=status))
        del psi,phi
        if seed:
            # Deduplicate using original matches, without consulting any new dates.
            truth=read(arm/'fakes.json')
            centers=np.stack([parameters(p,w,False)[:2] for p in peaks])
            matched=[]
            for idx,f in enumerate(truth):
                q=np.array([f[k] for k in ['e0','n0','ve','vn','inv_d']])
                ijs=np.flatnonzero(np.linalg.norm(centers-q[:2],axis=1)<2)
                if not len(ijs):
                    continue
                def rank(i):
                    def error(fit):
                        path=motion.track(parameters(peaks[i],w,fit))
                        return float(np.sqrt(np.mean(np.sum((path-motion.track(q))**2,axis=1))))
                    return peaks[i]['score'],error(False),error(True)
                j=max(ijs,key=rank)
                matched.append(dict(pred[j],index=idx,mag=f['mag'],truth=q.tolist()))
            assert len(matched)==sum(r['recovered'] for r in read(arm/f'evaluation_wide_{tag}.json')['recovery'])
            pred=matched
        save(ROOT/f'predictions_{seed}.json',pred)
        predictions[seed]=len(pred)
    files=list((ROOT/'code').iterdir())+list(ROOT.glob('predictions*.json'))+[Path('scripts')/f for f in [
        'decam_single_season/v6/epochs.py','decam_single_season/v5/measure.py','decam_single_season/v4/season_inputs.py','decam_single_season/v4/long_search.py','common/s2_common.py',
        'common/validation_data.py','decam_single_season/validation_download.py','common/known_query.py']]
    save(ROOT/'freeze.json',dict(created=datetime.datetime.now(datetime.timezone.utc).isoformat(),
        pointing=POINT,prediction_counts=predictions,seeds=SEEDS,
        rule='Use only outer 57658..57746 dates outside 57680..57724. Templates from outer dates only. Native injections as E1. No refitting or peak optimization on new dates. Compare capped SNR at predicted paths and true trajectory RMS. Joint mask requires >=3 common positive-weight nights. Include fallbacks. Describe clean peak without classification or claim.',
        hashes={str(p):sha(p) for p in files}))
    (ROOT/'freeze.sha256').write_text(sha(ROOT/'freeze.json')+'  '+str(ROOT/'freeze.json')+'\n')
    for p in ROOT.rglob('*'):
        if p.is_file():
            p.chmod(0o444)
    print(predictions,sha(ROOT/'freeze.json'))
def check():
    assert sha(ROOT/'freeze.json')==(ROOT/'freeze.sha256').read_text().split()[0]
    verify(read(ROOT/'freeze.json')['hashes'])

def gather():
    check()
    # Uses field metadata alone. The archive utility does not receive predictions.
    acquire(BASE/'raw',ROOT/'inventory',*POINT)
    raw=ROOT/'raw'
    raw.mkdir(exist_ok=True)
    rows=read(ROOT/'inventory/plan.json')
    old={r[0] for r in read(BASE/'raw/plan.json')}
    outer=[r for r in rows if r[0] not in old]
    assert outer and all(not 57680<=im['mjd_obs']<=57724 for _,im,_,_ in outer)
    for key,im,mask,want in outer:
        for _,ext in want:
            for kind in ('img','dqm'):
                name=f'{key}_{ext}_{kind}.fits'
                path=ROOT/'inventory'/name
                if not path.is_file():
                    raise FileNotFoundError(path)
                if not (raw/name).exists():
                    (raw/name).symlink_to(Path('../inventory')/name)
    save(raw/'plan.json',outer)
    print(len(outer),'outer exposures',flush=True)

def process():
    check()
    assert (ROOT/'raw/plan.json').is_file()
    for seed in SEEDS:
        folder=ROOT/f'seed_{seed}'
        if shutil.disk_usage('.').free<26_000_000_000:
            raise RuntimeError('disk reserve')
        folder.mkdir()
        env=dict(os.environ,S2_PREP_THREADS='2',TMPDIR=str(Path('data/decam_single_season/v2/tmp').resolve()))
        with (folder/'process.log').open('x') as stream:
            subprocess.run([sys.executable,'-B',str(ROOT/'code/s2_process.py'),'--seed',str(seed),
                           '--fakes',str(120 if seed else 0)],stdout=stream,stderr=subprocess.STDOUT,env=env,check=True)
        assert sha(folder/'fakes.json')==sha(BASE/f'seed_{seed}/fakes.json')
        print('processed',seed,flush=True)
    check()
    save(ROOT/'sealed.json',{str(p):sha(p) for p in ROOT.glob('seed_*/*.npz')})
    report()
def score(seed):
    folder=ROOT/f'seed_{seed}'
    tag='nightly_fakes120' if seed else 'nightly'
    with np.load(folder/(tag+'.npz')) as z:
        t=z['mjd']
        assert np.all((t<57680)|(t>57724))
        psi,phi=z['psi'],z['phi']
        m=Motion(t,float(z['ref']),POINT)
        scale=np.array([-1.,1.])/float(z['pix'])
        center=np.array([int(z['nx']),int(z['ny'])])/2-.5
    rows=[]
    for p in read(ROOT/f'predictions_{seed}.json'):
        old,new=[m.track(np.array(p[k])) for k in ['old','new']]
        xy=np.stack([old,new])*scale+center
        def sample(a):
            return np.stack([map_coordinates(img,xy[:,j,::-1].T,order=1) for j,img in enumerate(a)],axis=1)
        a,b=sample(psi),sample(phi)
        valid=((b>0)&np.isfinite(b)&np.isfinite(a)).all(0)
        row=dict(nights=int(valid.sum()),eligible=bool(valid.sum()>=3),status=p['status'])
        if row['eligible']:
            a,b=a[:,valid],b[:,valid]
            bound=4*np.sqrt(b)
            row['scores']=(np.clip(a,-bound,bound).sum(1)/np.sqrt(b.sum(1))).tolist()
        if seed:
            truth=m.track(np.array(p['truth']))
            row.update(index=p['index'],mag=p['mag'],rms=[float(np.sqrt(np.mean(np.sum((tr-truth)**2,axis=1)))) for tr in [old,new]])
        rows.append(row)
    return rows
def report():
    check()
    verify(read(ROOT/'sealed.json'))
    arms={s:score(s) for s in SEEDS}
    all_rows=arms[SEEDS[1]]+arms[SEEDS[2]]
    matched=[r for r in all_rows if r['eligible']]
    def metric(rows,key):
        if not rows:
            return None
        x,y=np.array([r[key] for r in rows]).T
        improved=x>y if key=='rms' else x<y
        k,n=int(improved.sum()),int((x!=y).sum())
        return dict(n=len(rows),better=k,worse=n-k,tie=len(rows)-n,median_before=float(np.median(x)),median_after=float(np.median(y)),
                    paired_median_change=float(np.median(y-x)),p=binomtest(k,n).pvalue if n else 1.)
    result=dict(arms=arms,rms=metric(all_rows,'rms'),common_nights_score=metric(matched,'scores'))
    save(ROOT/'results.json',result)
    print(result['rms'],result['common_nights_score'])
if __name__=='__main__':
    {'freeze':freeze,'gather':gather,'process':process,'report':report}[sys.argv[1]]()
