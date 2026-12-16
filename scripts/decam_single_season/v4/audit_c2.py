"""Verify sealed C2 results, separate detector coverage and compare on the common short arc."""
from pathlib import Path
import sys,json
import numpy as np
sys.path.insert(0, str(next(p for p in Path(__file__).resolve().parents if p.name == "scripts")))
import codepaths  # noqa: E402
codepaths.add()
from s1_blind_report import geometry,interval
from astropy.io import fits
from validated_search import sha,read
from v2.paired import verify,save
from v2.field_report import rate
from v5.measure import Motion,frame,parameters

ROOT=Path('data/decam_single_season/v4/c2')
def retained_raw(base):
    """Index accepted exposures without altering the raw plan or any maps."""
    raw=base/'raw'
    plans=read(raw/'plan.json')
    logs=[{line.split()[0] for line in path.read_text().splitlines() if ' valid=' in line}
          for path in sorted(base.glob('seed_*/process.log'))]
    assert len(logs)==3 and logs[0]==logs[1]==logs[2]
    included=logs[0]
    if len(included)==len(plans):
        return raw
    directory=base/'coverage_inputs'
    directory.mkdir(exist_ok=True)
    accepted=[]
    for row in plans:
        key,im,mask,want=row
        if key not in included:
            assert all(not np.any(fits.getdata(raw/f'{key}_{ext}_dqm.fits',1)==0) for _,ext in want)
            continue
        accepted.append(row)
        for _,ext in want:
            name=f'{key}_{ext}_img.fits'
            path=directory/name
            if not path.exists():
                path.symlink_to(Path('../raw')/name)
            assert path.samefile(raw/name)
    assert len(accepted)==len(included)
    if not (directory/'plan.json').exists():
        save(directory/'plan.json',accepted)
    assert read(directory/'plan.json')==accepted
    return directory

def check():
    c=read(ROOT/'comparison.json')
    manifest=read(ROOT/'freeze.json')
    verify(manifest['hashes'])
    verify(read(ROOT/'sealed.json')['hashes'])
    verify(read(ROOT/'inputs.json'))
    assert sha(ROOT/'freeze.json')==(ROOT/'freeze.sha256').read_text().split()[0]
    for p in ROOT.glob('*/seed_*/completed.json'):
        verify(read(p))
    data={}
    for v in ('short','long'):
        base=ROOT/v
        rows=[]
        raw=retained_raw(base)
        for seed in manifest['seeds']:
            folder=base/f'seed_{seed}'
            truth=read(folder/'fakes.json')
            tag='nightly_fakes120' if seed else 'nightly'
            ev=read(folder/f'evaluation_wide_{tag}.json')
            run=read(folder/f'candidates_wide_{tag}.json')
            assert ev['threshold']==run['threshold']==max(7.1 if v=='short' else 7.5,run['null_max'])
            if not seed:
                assert not truth and c[v]['clean']==sum(x['score']>run['threshold'] for x in run['candidates'])
                continue
            path=folder/(tag+'.npz')
            nights,exps=geometry(raw,path,truth,manifest['pointing'])
            with np.load(path) as z:
                times=z['mjd']
                ref=float(z['ref'])
            if v=='short':
                common_t=times
            else:
                assert all(np.min(np.abs(times-t))<1e-8 for t in common_t)
            m=Motion(common_t,ref,manifest['pointing'])
            grid=frame(manifest['pointing'])
            peaks=[p for p in run['candidates'] if p['score']>run['threshold']]
            points=np.stack([parameters(p,grid,False)[:2] for p in peaks])
            for i,r in zip(np.argsort([f['mag'] for f in truth]),ev['recovery'],strict=True):
                target=truth[i]
                q=np.array([target[k] for k in ['e0','n0','ve','vn','inv_d']])
                ids=np.flatnonzero(np.linalg.norm(points-q[:2],axis=1)<2.)
                assert r['mag']==target['mag'] and r['recovered']==bool(len(ids))
                rms=None
                if len(ids):
                    j=max(ids,key=lambda j:peaks[j]['score'])
                    err=m.track(parameters(peaks[j],grid))-m.track(q)
                    rms=float(np.sqrt(np.mean(np.sum(err**2,axis=1))))
                rows.append(dict(seed=int(seed),id=int(i),mag=r['mag'],nights=int(nights[i]),recovered=r['recovered'],rms=rms))
        assert len(rows)==240 and sum(r['recovered'] for r in rows)==c[v]['overall']['hits']
        data[v]=dict(rows=rows,nights=len(times),exposures=len(exps),eligible=interval([r for r in rows if r['nights']>=5]))
    a,b=data['short']['rows'],data['long']['rows']
    assert all((x['id'],x['seed'],x['mag'])==(y['id'],y['seed'],y['mag']) for x,y in zip(a,b))
    paired=list(zip(a,b))
    mask=[x['nights']>=5 and y['nights']>=5 for x,y in paired]
    for label,rows in [('short',a),('long',b)]:
        data[label]['both_eligible']=interval([r for r,k in zip(rows,mask) if k])
        data[label]['common_arc_median_rms']=float(np.median([r['rms'] for r,(x,y) in zip(rows,paired) if x['recovered'] and y['recovered']]))
    data['gains_new_coverage']=sum(x['nights']<5<=y['nights'] and y['recovered'] and not x['recovered'] for x,y in paired)
    data['comparison_sha256']=sha(ROOT/'comparison.json')
    save(ROOT/'audit.json',data)
    return c,data

def document(c,d):
    a,b=c['short'],c['long']
    x,y=d['short'],d['long']
    p=c['paired']
    lines=['### Held-out C2 observing-window comparison','',
        f'The short window used {x["exposures"]} exposures on {x["nights"]} nights and the long window',
        f'used {y["exposures"]} on {y["nights"]} nights. Both used identical injections. Intervals',
        'are two-sided exact 95% binomial intervals conditional on this field.',
        '', '| Sample | Short | Long |','|---|---|---|']
    for seed in ['20261221','20261222']:
        lines.append(f'| Seed {seed} | {rate(a["arms"][seed]["overall"])} | {rate(b["arms"][seed]["overall"])} |')
    for key in ['overall','track','faint']:
        lines.append(f'| {key.capitalize()} | {rate(a[key])} | {rate(b[key])} |')
    for key,label in [('eligible','≥5 nights on silicon'),('both_eligible','≥5 nights in both')]:
        lines.append(f'| {label} | {rate(x[key])} | {rate(y[key])} |')
    for key in a['bins']:
        lines.append(f'| {key} | {rate(a["bins"][key])} | {rate(b["bins"][key])} |')
    lines+=['',f'**{"Passed" if c["retain"] else "Rejected"}.** The long run gained {p["gained"]} and lost {p["lost"]} detections',
        f'(paired exact p = {p["sign_test_p"]:.4g}). Of the gains, {d["gains_new_coverage"]} newly met the geometric',
        'five-night minimum. Among mutual hits, median fitted RMS evaluated on the',
        f'same short dates was {x["common_arc_median_rms"]:.3f}″ versus {y["common_arc_median_rms"]:.3f}″.',
        f'The clean lists had {a["clean"]} and {b["clean"]} unconfirmed peaks per 100 arcmin²',
        f'({a["clean"]*36} and {b["clean"]*36} per deg²). Three runs took {a["seconds"]:.1f} s versus {b["seconds"]:.1f} s',
        f'({b["seconds"]/a["seconds"]:.2f}× as long). No acquisition time is included.']
    for k,v in c['checks'].items():
        if not v:
            lines.append({'overall':'Overall recall did not improve.','track':'Track recall did not improve.',
                'faint':'Faint recall did not improve.','clean':'The clean count increased.',
                'time':'The run exceeded the allowed cost.'}[k])
    lines+=['','[C2 comparison](data/decam_single_season/v4/c2/comparison.json) · [Coverage audit](data/decam_single_season/v4/c2/audit.json)']
    with Path('README.md').open('a') as out:
        out.write('\n'+'\n'.join(lines)+'\n')
    print(c['checks'],p,a['overall'],b['overall'],a['clean'],b['clean'])
if __name__=='__main__':
    document(*check())
