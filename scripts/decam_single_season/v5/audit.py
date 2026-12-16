"""Independent E1 gate checks. Count unchanged cases and track measurement fallbacks."""
from pathlib import Path
from collections import Counter
import sys, json
import numpy as np
sys.path.insert(0, str(next(p for p in Path(__file__).resolve().parents if p.name == "scripts")))
import codepaths  # noqa: E402
codepaths.add()
from validated_search import read,sha
from v2.paired import save,verify
from scipy.stats import binomtest
ROOT=Path('data/decam_single_season/v5/e1')
def check():
    verify(read(ROOT/'freeze.json')['hashes'])
    verify(read(ROOT/'sealed.json')['hashes'])
    verify(read(ROOT/'inputs.json'))
    result=read(ROOT/'comparison.json')
    rows=[]
    counts={}
    for seed,arm in zip([20261223,20261224],result['arms'],strict=True):
        folder=ROOT/f'seed_{seed}'
        ev=read(folder/'evaluation_wide_nightly_fakes120.json')
        peaks=read(folder/'candidates_wide_nightly_fakes120.json')
        assert len(ev['recovery'])==120
        assert sum(p['score']>peaks['threshold'] for p in peaks['candidates'])==arm['n']
        truth=read(folder/'fakes.json')
        prior={p['mag']:p for p in ev['recovery'] if p['recovered']}
        assert len(prior)==len(arm['rows'])==len(set(p['id'] for p in arm['rows']))
        for r in arm['rows']:
            assert truth[r['id']]['mag']==r['mag']
            assert abs(prior[r['mag']]['fitted_rms_arcsec']-r['before']['rms'])<1.e-6
            if r['status']!='fit':
                assert r['before']==r['after']
        counts[seed]=len(prior)
        rows.extend(arm['rows'])
    assert len(rows)==result['n']==sum(counts.values())
    for k,v in result['stats'].items():
        for method,tag in [('before','old'),('after','new')]:
            np.testing.assert_allclose(np.percentile([r[method][k] for r in rows],[50,90]),v[tag])
    rms=result['stats']['rms']
    wins,losses=rms['better'],rms['worse']
    test=binomtest(wins,wins+losses).pvalue if wins+losses else 1.
    assert result['retain']==all(result['checks'].values())
    out=dict(sha256=sha(ROOT/'comparison.json'),hits_by_seed=counts,matched_status=dict(Counter(r['status'] for r in rows)),
             p_paired_rms=test,unchanged=len(rows)-wins-losses)
    save(ROOT/'audit.json',out)
    return result,out
def document(d,a):
    lines=['### Independent E1 measurement check','',
        'The original detections were selected before fitting and kept fixed.',
        f'The comparison includes all {d["n"]} recovered injections out of 240. The clean',
        f'control had {d["clean_unconfirmed"]} unconfirmed peaks per 100 arcmin². Fallbacks retain their',
        'old measurements. The 14-day test uses the injected track model to predict',
        'positions after the last observation. It does not use later images.',
        '', '| Error | Median before | Median after | 90th before | 90th after |','|---|---:|---:|---:|---:|']
    for k,label in [('rms','Track RMS'),('reference','Reference position'),('future','14-day prediction'),('fractional_distance','Absolute fractional distance')]:
        r=d['stats'][k]
        def fmt(n):
            return f'{100*n:.2f}%' if k=='fractional_distance' else f'{n:.3f}″'
        lines.append('| '+label+' | '+' | '.join(fmt(r[tag][i]) for i in (0,1) for tag in ('old','new'))+' |')
    r=d['stats']['rms']
    lines+=['',f'**{"Passed" if d["retain"] else "Rejected"}.** RMS improved on {r["better"]} tracks, worsened on {r["worse"]}',
        f'and was unchanged on {a["unchanged"]} (paired sign-test p = {a["p_paired_rms"]:.4g}).',
        f'Fitting all {sum(x["n"] for x in d["arms"])} above-cut peaks took {d["seconds"]:.3f} s after loading maps.',
        'Model distances are approximate. No orbit determination was performed.',
        '', '[Measurement comparison](data/decam_single_season/v5/e1/comparison.json) · [Audit](data/decam_single_season/v5/e1/audit.json)']
    with Path('README.md').open('a') as f:
        f.write('\n'+'\n'.join(lines)+'\n')
    print(a,d['stats'],d['checks'])
if __name__=='__main__':
    document(*check())
