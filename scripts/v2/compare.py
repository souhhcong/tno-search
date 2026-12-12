"""Read sealed arm results, enforce the paired gate, and retain per-seed uncertainty."""
import json
from pathlib import Path
import numpy as np
from scipy.stats import binomtest
if __package__:
    from .paired import ROOT, SEEDS, read, save, verify, digest
else:
    from paired import ROOT, SEEDS, read, save, verify, digest

def rate(rows,metric):
    k=sum(bool(r[metric]) for r in rows)
    n=len(rows)
    return dict(hits=k,n=n,rate=k/n if n else None,
                ci95=list(binomtest(k,n).proportion_ci(.95)) if n else None)

def describe(rows):
    bins={}
    for low in np.arange(22.5,25.5,.5):
        group=[r for r in rows if low<=r['mag']<low+.5]
        bins[f'{low:.1f}-{low+.5:.1f}']=rate(group,'recovered')
    assert sum(b['n'] for b in bins.values())==len(rows)
    return dict(overall=rate(rows,'recovered'),track=rate(rows,'track_recovered'),
                faint=rate([r for r in rows if r['mag']>=24.5],'recovered'),bins=bins)

def paired(a,b):
    assert len(a)==len(b)
    assert all((x['mag'],x['dist_au'])==(y['mag'],y['dist_au']) for x,y in zip(a,b))
    wins=sum(y['recovered'] and not x['recovered'] for x,y in zip(a,b))
    lost=sum(x['recovered'] and not y['recovered'] for x,y in zip(a,b))
    both=[(x,y) for x,y in zip(a,b) if x['recovered'] and y['recovered']]
    rms={}
    for j,name in enumerate(('baseline','trial')):
        errors=[p[j]['fitted_rms_arcsec'] for p in both]
        rms[name]=dict(median=float(np.median(errors)),p90=float(np.percentile(errors,90))) if errors else None
    return dict(gained=wins,lost=lost,mutual=len(both),
                sign_test_p=binomtest(wins,wins+lost).pvalue if wins+lost else 1.,
                delta_pp=100*(wins-lost)/len(a),mutual_fitted_rms_arcsec=rms)

def report(version):
    folder=ROOT/version
    rows=[]
    arms={}
    times=[]
    for seed in SEEDS:
        arm=folder/f'seed_{seed}'
        tag='nightly_fakes120' if seed else 'nightly'
        result=read(arm/f'evaluation_wide_{tag}.json')
        peaks=read(arm/f'candidates_wide_{tag}.json')
        r=result['recovery']
        truth=read(arm/'fakes.json')
        assert len(r)==len(truth)==(120 if seed else 0)
        assert sorted(f['mag'] for f in truth)==[t['mag'] for t in r]
        assert all(x['recovered']==(x['score'] is not None and x['score']>result['threshold']) for x in r)
        assert result['threshold']==max(peaks['null_max'],7.1 if version=='trial' else 0)
        selected=[p for p in peaks['candidates'] if p['score']>result['threshold']]
        seconds={step:read(arm/f'{step}.json')['seconds'] for step in ('process','stack')}
        times.append(sum(seconds.values()))
        item=dict(seconds=seconds,cut=result['threshold'],above_cut=len(selected),
                  unmatched=len(result['candidates']),truth_sha256=digest(arm/'fakes.json'))
        if seed:
            item.update(describe(r))
        else:
            assert selected==result['candidates']
            clean=dict(count=len(selected),area_deg2=1/36,conservative_per_deg2=len(selected)*36,
                       status='all unconfirmed',local_list=str(arm/f'evaluation_wide_{tag}.json'))
        arms[str(seed)]=item
        rows.extend(r)
    return dict(arms=arms,clean=clean,seconds=sum(times),**describe(rows)),rows

def decision(a,b):
    return dict(more_hits=b['overall']['hits']>a['overall']['hits'],
                no_track_loss=b['track']['hits']>=a['track']['hits'],
                no_faint_loss=b['faint']['hits']>=a['faint']['hits'],
                no_extra_clean=b['clean']['count']<=a['clean']['count'],
                faster=b['seconds']<a['seconds'])

def main():
    verify(read(ROOT/'sealed.json')['hashes'])
    verify(read(ROOT/'freeze.json')['hashes'])
    verify(read(ROOT/'inputs.json'))
    assert digest(ROOT/'freeze.json')==(ROOT/'freeze.sha256').read_text().split()[0]
    a,x=report('baseline')
    b,y=report('trial')
    for s in SEEDS:
        assert a['arms'][str(s)]['truth_sha256']==b['arms'][str(s)]['truth_sha256']
    gate=decision(a,b)
    out=dict(freeze_sha256=digest(ROOT/'freeze.json'),baseline=a,trial=b,paired=paired(x,y),
             by_seed={str(seed):paired(x[i*120:i*120+120],y[i*120:i*120+120]) for i,seed in enumerate(SEEDS[1:])},
             checks=gate,retain=all(gate.values()),speed_ratio=a['seconds']/b['seconds'],
             note='Exact two-sided binomial 95% intervals conditional on shared images. No independent field-level confidence claim.')
    save(ROOT/'comparison.json',out)
    for v in (a,b):
        print(v['overall'],v['track'],v['faint'],v['seconds'],v['clean']['count'])
    print(out['paired'],gate)
if __name__=='__main__':
    main()
