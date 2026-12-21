"""Create a self-contained local report from a sealed comparison and coverage audit."""
from pathlib import Path
import json,sys
def read(p):
    return json.loads(p.read_text())
def rate(item):
    k=item.get('hits',item.get('recovered'))
    n=item.get('n',item.get('total'))
    if not n:
        return '0 eligible'
    l,h=item['ci95']
    return f'{k}/{n} · {100*k/n:.1f}% ({100*l:.1f}–{100*h:.1f}%)'
def build(field):
    root=Path('data/decam_single_season/v2')/field
    result=read(root/'comparison.json')
    coverage=read(root/'coverage.json')
    a,b=result['baseline'],result['trial']
    p=result['paired']
    kind='native CCD Moffat' if field=='x1' else 'homogenized Gaussian'
    title=f'### Held-out DES {field.upper()} with {kind} injections'
    decision='passed' if result['retain'] else 'failed'
    text=[title,'',f'The frozen trial **{decision} the {field.upper()} gate**. Both versions used the same',
          f'{coverage["exposures"]} exposures over {coverage["nights"]} nights. Each injection batch contained',
          '120 independent draws. The two batches and the clean run share a 100 arcmin² box.',
          'Parentheses show exact two-sided 95% binomial intervals conditional on the field.',
          '', '| Sample | Original wide | Trial |','|---|---|---|']
    def add(name,u,v):
        text.append(f'| {name} | {rate(u)} | {rate(v)} |')
    for seed in result['by_seed']:
        add(f'Seed {seed}',a['arms'][seed]['overall'],b['arms'][seed]['overall'])
    add('All injections',a['overall'],b['overall'])
    add('Full-track match',a['track'],b['track'])
    add('≥5 nights on silicon',coverage['baseline']['eligible'],coverage['trial']['eligible'])
    for k in a['bins']:
        add(k,a['bins'][k],b['bins'][k])
    add('Magnitude ≥24.5',a['faint'],b['faint'])
    errors=p['mutual_fitted_rms_arcsec']
    text+=['',f'The trial gained {p["gained"]} and lost {p["lost"]} recoveries ({p["delta_pp"]:+.1f} percentage points,',
           f'paired exact two-sided p = {p["sign_test_p"]:.4g}). Among {p["mutual"]} mutual recoveries,',
           f'median fitted track RMS was {errors["baseline"]["median"]:.3f}″ originally and {errors["trial"]["median"]:.3f}″ in the trial.',
           f'Aggregate processing and search time was {a["seconds"]:.1f} s versus {b["seconds"]:.1f} s',
           f'({result["speed_ratio"]:.2f}×). These timings include three reductions and searches per version.',
           '',f'Original and trial clean peak counts were {a["clean"]["count"]} and {b["clean"]["count"]}, respectively.',
           f'Counting every clean peak conservatively gives {a["clean"]["conservative_per_deg2"]} and {b["clean"]["conservative_per_deg2"]} per deg².',
           f'One-sided 95% Poisson upper limits are {coverage["clean_95_upper_deg2"]["baseline"]:.1f} and {coverage["clean_95_upper_deg2"]["trial"]:.1f} per deg².',
           'All peaks remain unconfirmed. No catalog identity or discovery claim is implied.']
    failed=[k for k,v in result['checks'].items() if not v]
    if failed:
        desc=dict(more_hits='more total recoveries',no_track_loss='no loss in full-track matches',
                  no_faint_loss='no loss among faint injections',no_extra_clean='no increase in clean peaks',
                  faster='shorter aggregate runtime')
        text+=['','The following criteria failed.']+['- '+desc[k].capitalize() for k in failed]
    text+=['',f'[Comparison]({root}/comparison.json) · [Coverage]({root}/coverage.json) · [Protocol]({root}/freeze.json)']
    doc=Path('README.md')
    if title in doc.read_text():
        raise ValueError('already recorded')
    with doc.open('a') as f:
        f.write('\n'+'\n'.join(text)+'\n')
if __name__=='__main__':
    build(sys.argv[1])
