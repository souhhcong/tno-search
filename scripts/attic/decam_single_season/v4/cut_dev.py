"""Post-hoc cutoff comparison on existing development scores. No new searches."""
from pathlib import Path
import json,sys
from scipy.stats import binomtest
root=Path('data/decam_single_season/v4/long_x1')
def read(p):
    return json.loads(p.read_text())
def summarize(folder,seed):
    tag='nightly_fakes120' if seed else 'nightly'
    ev=read(folder/f'evaluation_wide_{tag}.json')
    return [dict(cut=max(floor,ev['threshold']),
                 total=len(ev['recovery']),
                 hits=sum((r['score'] or 0)>max(floor,ev['threshold']) for r in ev['recovery']),
                 faint=sum(r['mag']>=24.5 and (r['score'] or 0)>max(floor,ev['threshold']) for r in ev['recovery']),
                 unmatched=sum(c['score']>max(floor,ev['threshold']) for c in ev['candidates']))
            for floor in (7.1,7.25,7.5,7.75,8.)]
if __name__=='__main__':
    for key in sys.argv[1:]:
        seed=int(key)
        folder=root/f'seed_{seed}'
        table=summarize(folder,seed)
        with (folder/'cutoff_comparison.json').open('x') as f:
            json.dump(table,f,indent=2)
        print(key,table)
