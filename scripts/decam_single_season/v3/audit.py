"""Independent post-seal checks and local documentation for C1."""
from pathlib import Path
import json,sys
import hashlib
sys.path.insert(0, str(next(p for p in Path(__file__).resolve().parents if p.name == "scripts")))
import codepaths  # noqa: E402
codepaths.add()
from v2.field_report import rate
from validated_search import read,sha

root=Path('data/decam_single_season/v3/c1')
def audit():
    c=read(root/'comparison.json')
    manifest=read(root/'freeze.json')
    seal=read(root/'sealed.json')
    for group in (manifest['hashes'],seal['hashes'],read(root/'inputs.json')):
        for p,h in group.items():
            assert sha(Path(p))==h
    assert sha(root/'freeze.json')==(root/'freeze.sha256').read_text().split()[0]
    assert manifest['frozen']<seal['completed']
    changes=[]
    for seed in manifest['seeds']:
        tag='nightly_fakes120' if seed else 'nightly'
        arms=[root/v/f'seed_{seed}' for v in ('base','polish')]
        assert (arms[0]/(tag+'.npz')).samefile(arms[1]/(tag+'.npz'))
        hits=[]
        for arm,v in zip(arms,('base','polish')):
            run=read(arm/f'candidates_wide_{tag}.json')
            ev=read(arm/f'evaluation_wide_{tag}.json')
            assert run['threshold']==ev['threshold']==max(run['null_max'],7.1)
            if not seed:
                assert c[v]['clean']==sum(p['score']>run['threshold'] for p in run['candidates'])
            hits.append(ev['recovery'])
        for a,b in zip(*hits,strict=True):
            assert a['mag']==b['mag']
            if a['recovered']!=b['recovered']:
                changes.append(dict(seed=seed,mag=a['mag'],before=a['recovered'],after=b['recovered']))
    assert len(changes)==c['paired']['gained']+c['paired']['lost']
    with (root/'audit.json').open('x') as out:
        json.dump(dict(comparison_sha256=sha(root/'comparison.json'),matched_map_files=True,changes=changes),out,indent=2)
    a,b=c['base'],c['polish']
    print(c['checks'],c['paired'])
    print(a['overall'],b['overall'],a['bright'],b['bright'],a['clean'],b['clean'],a['seconds'],b['seconds'])
    lines=['### Held-out C1 recentering test','',
        'The two searches shared exactly the same native-injection maps for each seed.',
        'The shape test and flux-consistency limit were unchanged. Only previously',
        'inconsistent high-score seeds could be refit, in both positive and negative searches.',
        '', '| Sample | Accepted search | With recentering |','|---|---|---|']
    for key in ['20261219','20261220']:
        lines.append(f'| Seed {key} | {rate(a["arms"][key]["overall"])} | {rate(b["arms"][key]["overall"])} |')
    for key in ['overall','track','faint']:
        lines.append(f'| {key.capitalize()} | {rate(a[key])} | {rate(b[key])} |')
    for key in a['bins']:
        lines.append(f'| {key} | {rate(a["bins"][key])} | {rate(b["bins"][key])} |')
    decision='Passed' if c['retain'] else 'Rejected'
    lines+=['',f'**{decision}.** The trial gained {c["paired"]["gained"]} and lost {c["paired"]["lost"]} matches.',
        f'Clean counts were {a["clean"]} and {b["clean"]} per 100 arcmin², or {36*a["clean"]} and {36*b["clean"]} per deg²',
        'if every unconfirmed peak counts as contamination. Aggregate search times',
        f'were {a["seconds"]:.2f} s and {b["seconds"]:.2f} s, excluding the shared reduction.',
        'Intervals are two-sided exact 95% binomial intervals conditional on one field.',
        'Faint means magnitude ≥24.5. The bright criterion uses magnitude <23.0.']
    if not c['retain']:
        failed=dict(total='total recall did not improve',bright='bright recall did not improve',
                    track='track matches decreased',faint='faint matches decreased',clean='clean counts increased',
                    time='the time increase exceeded 10%')
        for k,value in c['checks'].items():
            if not value:
                lines.append('The trial failed because '+failed[k]+'.')
    lines+=['','[C1 comparison](data/decam_single_season/v3/c1/comparison.json) · [Post-seal checks](data/decam_single_season/v3/c1/audit.json)']
    with Path('README.md').open('a') as out:
        out.write('\n'+'\n'.join(lines)+'\n')
if __name__=='__main__':
    audit()
