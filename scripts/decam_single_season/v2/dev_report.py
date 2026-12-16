"""Compare archived development experiments, keeping exploratory choices explicit."""
from pathlib import Path
import json
import numpy as np
import re
import sys

root = Path('data/decam_single_season/v2')
def read(path):
    return json.loads(path.read_text())

def summary(field, version, seed, original):
    folder = root/field/version
    arm = folder/f'seed_{seed}'
    ev = read(arm/'evaluation_wide_nightly_fakes120.json')
    truth = read(arm/'fakes.json')
    hits = ev['recovery']
    assert len(hits)==len(truth)==120
    assert [r['mag'] for r in hits]==[r['mag'] for r in original['injections']]
    assert truth==read(Path('data/decam_single_season/s1_blind' if field=='s1' else 'data/decam_single_season/s2_work')/f'seed_{seed}'/'fakes.json')
    matched = [(r,o) for r,o in zip(hits,original['injections']) if r['recovered'] and o['recovered']]
    clean = folder/'seed_0'/'candidates_wide_nightly.json'
    c = read(clean) if clean.exists() else None
    times = re.findall(r'^real\s+(\d+)m([\d.]+)s',(arm/'run.log').read_text(),re.M)
    return dict(hits=sum(r['recovered'] for r in hits),track=sum(r['track_recovered'] for r in hits),
                faint=sum(r['recovered'] and r['mag']>=24.5 for r in hits),
                gained=sum(r['recovered'] for r in hits)-len(matched),
                lost=original['all']['overall']['recovered']-len(matched),
                injected_cut=ev['threshold'],unmatched=len(ev['candidates']),
                clean_above_cut=sum(p['score']>c['threshold'] for p in c['candidates']) if c else None,
                clean_cut=c['threshold'] if c else None,
                paired_median_rms_arcsec_new_old=[float(np.median([pair[j]['fitted_rms_arcsec'] for pair in matched])) for j in (0,1)],
                stack_seconds=sum(float(m)*60+float(s) for m,s in times[-2:-1]))
if __name__=='__main__':
    old = read(Path('data/decam_single_season/s1_blind/results.json'))
    report={}
    for field,seed,original in [('s1',20261213,old['s1']),('s2',20261212,old['s2']['120'])]:
        report[field]={}
        for version in sys.argv[2:]:
            r=summary(field,version,seed,original)
            report[field][version]=r
            print(field,version,r)
    with (root/sys.argv[1]).open('x') as out:
        json.dump(report,out,indent=2,allow_nan=False)
