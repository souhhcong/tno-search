"""Development search on C1 and E1. No input edits, no unblinding of new fields."""
import sys
import shutil
import json
from pathlib import Path
sys.path.insert(0, str(next(p for p in Path(__file__).resolve().parents if p.name == "scripts")))
import codepaths  # noqa: E402

codepaths.add()
from v3.build import link_inputs,run_search,save,read,sha
from v2.compare import paired,describe

def install(code,floor=7.1):
    shutil.copyfile('scripts/decam_single_season/v5/measure.py',code/'measure.py')
    shutil.copyfile('scripts/decam_single_season/v7/rescore.py',code/'rescore.py')
    stack=code/'s2_stack.py'
    s=stack.read_text()
    anchor='cands = list(candidates(1))'
    assert s.count(anchor)==1
    s=s.replace(anchor,anchor+f'''
from rescore import improve
for sign, peaks_to_fit in ((-1,null),(1,cands)):
    count=improve(peaks_to_fit,sign,grid,full_p,full_f,mjd,ref,pix,(FIELD_RA,FIELD_DEC),limits,{floor})
    print(sign, count, "rescored",flush=True)
''')
    stack.write_text(s)
def main():
    for field,previous,seeds in [('c1','data/decam_single_season/v3/c1/polish',[0,20261219,20261220]),
                                 ('e1','data/decam_single_season/v5/e1',[0,20261223,20261224])]:
        src=Path(previous)
        root=Path('data/decam_single_season/v7')/field
        code=root/'code'
        shutil.copytree(src/'code',code,copy_function=shutil.copyfile)
        install(code)
        save(root/'design.json',{p.name:sha(p) for p in code.iterdir() if p.is_file()})
        old,new,stats=[],[],{}
        for seed in seeds:
            folder=root/f'seed_{seed}'
            base=src/folder.name
            link_inputs(base,folder,seed)
            seconds=run_search(code,folder,field,'rescore',seed)
            tag='nightly_fakes120' if seed else 'nightly'
            a,b=[read(path/f'evaluation_wide_{tag}.json') for path in (base,folder)]
            old.extend(a['recovery'])
            new.extend(b['recovery'])
            stats[seed]=dict(elapsed=seconds,old_cut=a['threshold'],new_cut=b['threshold'],
                old_unmatched=len(a['candidates']),new_unmatched=len(b['candidates']),
                before=sum(r['recovered'] for r in a['recovery']),after=sum(r['recovered'] for r in b['recovery']))
            print(field,seed,stats[seed],flush=True)
        save(root/'summary.json',dict(arms=stats,baseline=describe(old),trial=describe(new),paired=paired(old,new)))
if __name__=='__main__':
    main()
