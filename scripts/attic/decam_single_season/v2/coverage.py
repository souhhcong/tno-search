"""Additional coverage and paired-error diagnostics. Read outputs only after a field is sealed."""
import json
import sys
import hashlib
from pathlib import Path
import numpy as np
sys.path.insert(0, str(next(p for p in Path(__file__).resolve().parents if p.name == "scripts")))
import codepaths  # noqa: E402
codepaths.add()
from s1_blind_report import geometry, load, interval

def summarize(root,pointing):
    sealed=load(root/'sealed.json')
    for path,h in sealed['hashes'].items():
        if hashlib.sha256(Path(path).read_bytes()).hexdigest()!=h:
            raise ValueError(path)
    settings=load(root/'freeze.json')
    comparison=load(root/'comparison.json')
    per_version={'baseline':[],'trial':[]}
    seeds=settings['seeds'][1:]
    for seed in seeds:
        base=root/'baseline'/f'seed_{seed}'
        truth=load(base/'fakes.json')
        nights,exps=geometry(root/'raw',base/'nightly_fakes120.npz',truth,pointing)
        rank=sorted(range(120),key=lambda i:truth[i]['mag'])
        for version,rows in per_version.items():
            folder=root/version/f'seed_{seed}'
            assert load(folder/'fakes.json')==truth
            with np.load(folder/'nightly_fakes120.npz') as z, np.load(base/'nightly_fakes120.npz') as b:
                np.testing.assert_array_equal(z['mjd'],b['mjd'])
            ev=load(folder/'evaluation_wide_nightly_fakes120.json')
            for i,r in zip(rank,ev['recovery'],strict=True):
                assert r['mag']==truth[i]['mag']
                rows.append(dict(r,seed=seed,id=i,nights=int(nights[i])))
    out=dict(exposures=len(exps),nights=len({ex[3] for ex in exps}),min_nights=5)
    for version,rows in per_version.items():
        assert len(rows)==240
        assert interval(rows)['recovered']==comparison[version]['overall']['hits']
        eligible=[r for r in rows if r['nights']>=5]
        out[version]=dict(eligible=interval(eligible),gap=interval([r for r in rows if r['nights']<5]),
                         eligible_faint=interval([r for r in eligible if r['mag']>=24.5]),
                         by_distance={str(lo):interval([r for r in rows if lo<=r['dist_au']<hi]) for lo,hi in [(250,500),(500,1000),(1000,2000)]})
    paired=list(zip(*per_version.values()))
    out['changed']=[dict(seed=a['seed'],id=a['id'],mag=a['mag'],nights=a['nights'],outcome='gain' if b['recovered'] else 'loss')
                    for a,b in paired if a['recovered']!=b['recovered']]
    assert len(out['changed'])==comparison['paired']['gained']+comparison['paired']['lost']
    out['clean_95_upper_deg2']={}
    from scipy.stats import chi2
    for v in per_version:
        clean=comparison[v]['clean']
        out['clean_95_upper_deg2'][v]=float(chi2.ppf(.95,2*(1+clean['count']))/2/clean['area_deg2'])
    with (root/'coverage.json').open('x') as f:
        json.dump(out,f,indent=2,allow_nan=False)
    print(out['exposures'],out['nights'],out['baseline']['eligible'],out['trial']['eligible'])
if __name__=='__main__':
    field=sys.argv[1]
    summarize(Path('data/decam_single_season/v2')/field,{'x1':(34.4757,-4.9295),'x2':(35.6645,-6.4121)}[field])
