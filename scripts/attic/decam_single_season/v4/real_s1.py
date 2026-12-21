"""Offline test of accepted resampling on real S1 KBOs, with the historical targeted score."""
from pathlib import Path
import hashlib,json,os,shutil,subprocess,sys,time
from datetime import datetime,timezone
ROOT=Path('data/decam_single_season/v4/real_s1')
SRC=Path('data/decam_single_season/validation_s1')
CODE=ROOT/'code'

def design():
    CODE.mkdir(parents=True)
    for p in list(SRC.glob('*_horizons.txt'))+[SRC/'hits.ecsv',SRC/'gaia.ecsv']:
        (ROOT/p.name).symlink_to(os.path.relpath(p,ROOT))
    for name in ['validation_stamps','known_stamps','validation_score']:
        s=Path(f'scripts/{name}.py').read_text()
        s=s.replace('import sys\n','import sys\nsys.path.append(str(__import__("pathlib").Path("scripts").resolve()))\n',1)
        if name=='known_stamps':
            s=s.replace('from reproject import reproject_interp','from resample import project, SIGMA')
            s=s.replace('reproject_interp((data, w_in), grid, shape_out=(NS, NS))','project(data,w_in,grid,(NS,NS))')
            s=s.replace('TARGET_FWHM**2 - ex["fwhm"] ** 2','TARGET_FWHM**2 - ex["fwhm"] ** 2 - (SIGMA*.263*SIG2FWHM)**2')
            assert 'reproject_interp' not in s
        else:
            s=s.replace('from validation_data import RAW, ROOT','from validation_data import RAW\nROOT = Path("data/decam_single_season/v4/real_s1")')
            s=s.replace('from validation_data import ROOT','ROOT = Path("data/decam_single_season/v4/real_s1")')
            s=s.replace('ProcessPoolExecutor(5)','ProcessPoolExecutor(3)')
        (CODE/f'{name}.py').write_text(s)
    shutil.copyfile('data/decam_single_season/v2/x1/trial/code/resample.py',CODE/'resample.py')
    files=list(CODE.iterdir())+[Path('scripts')/(n+'.py') for n in ['known_horizons','known_fast','known_score','s2_common','fast_stack','validation_data','validation_download']]
    plan=dict(frozen=datetime.now(timezone.utc).isoformat(),threshold=4.972386236734271,
              comparison='same target selection, Horizons offsets, shape of stamps, motion family and threshold. Only resampling and compensating blur differ.',
              hashes={str(p):hashlib.sha256(p.read_bytes()).hexdigest() for p in files})
    (ROOT/'plan.json').write_text(json.dumps(plan,indent=2))

def run():
    if not (ROOT/'plan.json').is_file():
        design()
    for name,h in json.loads((ROOT/'plan.json').read_text())['hashes'].items():
        assert hashlib.sha256(Path(name).read_bytes()).hexdigest()==h
    while not Path('data/decam_single_season/v4/long_x1/result.json').exists():
        time.sleep(10)
    if shutil.disk_usage('.').free<26_000_000_000:
        raise RuntimeError('disk reserve')
    env=dict(os.environ,TMPDIR=str(Path('data/decam_single_season/v2/tmp').resolve()),OPENBLAS_NUM_THREADS='1')
    for stage in ['validation_stamps','validation_score']:
        with (ROOT/(stage+'.log')).open('a') as stream:
            subprocess.run([sys.executable,'-B',str(CODE/(stage+'.py'))],env=env,stdout=stream,stderr=subprocess.STDOUT,check=True)
    old,new=[json.loads((p/'scores.json').read_text()) for p in [SRC,ROOT]]
    assert old['summary']['threshold']==new['summary']['threshold']==4.972386236734271
    comp=[]
    for a,b in zip(old['objects'],new['objects'],strict=True):
        assert (a['name'],a['status'])==(b['name'],b['status'])
        if a['status']=='eligible':
            comp.append(dict(name=a['name'],old_score=a['peak']['score'],new_score=b['peak']['score'],
                             old_rms=a['rms_arcsec'],new_rms=b['rms_arcsec']))
    out=dict(before=old['summary'],after=new['summary'],eligible=comp)
    with (ROOT/'comparison.json').open('x') as f:
        json.dump(out,f,indent=2,allow_nan=False)
    print(out)
if __name__=='__main__':
    run()
