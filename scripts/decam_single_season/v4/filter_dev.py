"""Development-only detection filter width experiment on identical X1 native injections."""
from pathlib import Path
import hashlib,json,os,subprocess,sys,time,shutil
sys.path.insert(0, str(next(p for p in Path(__file__).resolve().parents if p.name == "scripts")))
import codepaths  # noqa: E402
codepaths.add()
from validated_search import snapshot,choose,reserve,read,sha
from v2.compare import paired,describe

REF=Path('data/decam_single_season/v2/x1/trial')
def main():
    factor=float(sys.argv[1])
    if not 0.3<=factor<=1.25:
        raise ValueError(factor)
    root=Path('data/decam_single_season/v4')/f'w{factor:.2f}'
    root.mkdir(parents=True)
    version,kernel=choose()
    code=root/'code'
    snapshot(code,'x1',version,kernel,native=True)
    proc=code/'s2_process.py'
    s=proc.read_text()
    start=s.index('P = np.exp')
    end=s.index('P /= P.sum()',start)
    psf=s[start:end].replace('sig_pix**2',f'(sig_pix*{factor})**2')
    assert psf!=s[start:end]
    proc.write_text(s[:start]+psf+s[end:])
    (root/'design.json').write_text(json.dumps(dict(factor=factor,hashes={str(p):sha(p) for p in code.iterdir()}),indent=2))
    env=dict(os.environ,TMPDIR=str(Path('data/decam_single_season/v2/tmp').resolve()),S2_THREADS='8',S2_PREP_THREADS='3')
    all_a,all_b=[],[]
    arms={}
    for seed in (20261217,20261218,0):
        reserve()
        tag='nightly_fakes120' if seed else 'nightly'
        folder=root/f'seed_{seed}'
        folder.mkdir()
        wall=time.monotonic()
        for step in ('process','stack','evaluate'):
            args=['--fakes',str(120 if seed else 0),'--seed',str(seed)] if step=='process' else [str(folder/(tag+'.npz'))]
            with (folder/(step+'.log')).open('x') as f:
                subprocess.run([sys.executable,'-B',str(code/f's2_{step}.py'),*args],env=env,stdout=f,stderr=subprocess.STDOUT,check=True)
        original=REF/f'seed_{seed}'
        assert sha(original/'fakes.json')==sha(folder/'fakes.json')
        name=f'evaluation_wide_{tag}.json'
        old,new=read(original/name),read(folder/name)
        a,b=old['recovery'],new['recovery']
        arms[seed]=dict(seconds=time.monotonic()-wall,cut=new['threshold'],unmatched=len(new['candidates']),
                        hits=sum(r['recovered'] for r in b),track=sum(r['track_recovered'] for r in b),
                        faint=sum(r['recovered'] and r['mag']>=24.5 for r in b))
        print(seed,arms[seed],flush=True)
        (folder/'summary.json').write_text(json.dumps(arms[seed],indent=2))
        all_a.extend(a)
        all_b.extend(b)
    summary=dict(arms=arms,previous=describe(all_a),trial=describe(all_b),paired=paired(all_a,all_b))
    (root/'result.json').write_text(json.dumps(summary,indent=2))
    print(summary['paired'])
if __name__=='__main__':
    main()
