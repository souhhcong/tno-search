"""S2 regression only. Use fixed historic labels, new clean maps and the frozen trial floor."""
from pathlib import Path
import json
import sys
sys.path.insert(0, str(next(p for p in Path(__file__).resolve().parents if p.name == "scripts")))
import codepaths  # noqa: E402
codepaths.add()
import validation_artifacts as va

def main():
    va.CLEAN=Path('data/decam_single_season/v2/s2/smooth/seed_0')
    assert va.load(va.CLEAN/'fakes.json')==[]
    run=va.load(va.CLEAN/'candidates_wide_nightly.json')
    threshold=max(7.1,run['null_max'])
    assert run['threshold']==threshold
    old=va.load(va.BASE/'seed_0/artifact_replay.json')
    kb=va.load(Path('data/kbmod_compare/kbmod_results/vet.json'))['candidates_above']
    halos=va.load(va.BASE/'evaluation_plain_nightly_fakes40.json')['candidates']
    groups={'G1 extended residual':[c for c in kb if c['ra']>41.22],
            'G2 mask and halo':[c for c in kb if c['ra']<=41.22],
            'Gaia G=9.34 halo':halos}
    for label,examples in groups.items():
        assert old['wide']['groups'][label]['prior_positions']==[[a['ra'],a['dec']] for a in examples]
    forced=va.forced(groups,threshold)
    matches={label:sum(any(p['score']>threshold and va.distance(p,a)<4 for p in run['candidates']) for a in examples)
             for label,examples in groups.items()}
    report=dict(groups_triggered=sum(k>0 for k in matches.values()),matches=matches,
                forced_pass=sum(r['passes_forced_checks'] for r in forced),
                broad=sum(r['broad'] for r in forced),threshold=threshold)
    print(report)
    with (va.CLEAN/'replay.json').open('x') as out:
        json.dump(dict(**report,forced=forced),out,indent=2,allow_nan=False)

if __name__=='__main__':
    main()
