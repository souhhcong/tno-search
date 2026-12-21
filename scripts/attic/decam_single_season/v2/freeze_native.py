"""Lock independent DES X1 native-CCD and kernel tests before acquiring images."""
import json
import shutil
from pathlib import Path
import native_test
from paired import digest,save,now

ROOT=Path('data/decam_single_season/v2/x1')
SRC=Path('scripts/decam_single_season/v2')

def freeze():
    ROOT.mkdir()
    native_test.ROOT=ROOT
    for v in ('baseline','trial'):
        code=native_test.build(v)
        p=code/'fields.py'
        s=p.read_text().replace('Path("data/decam_single_season/v2/native_s1")','Path("data/decam_single_season/v2/x1")')
        s=s.replace('"x2": (35.6645, -6.4121, 57680., 57724., "data/decam_single_season/v2/x2/raw")',
                    '"x1": (34.4757, -4.9295, 57680., 57724., "data/decam_single_season/v2/x1/raw")')
        assert '"x1":' in s
        p.write_text(s)
        p=code/'s2_process.py'
        s=p.read_text().replace('sky = catalogue(fakes,plan,grid,NX,NY,PIX,REF,offsets)','sky = catalogue(fakes,plan,grid,NX,NY,PIX,REF,offsets) if fakes else {}')
        s=s.replace('        inject(data,w_in,sky[key],fakes,h.get("FWHM") or fwhm/.263)','        if fakes:\n            inject(data,w_in,sky[key],fakes,h.get("FWHM") or fwhm/.263)')
        p.write_text(s)
    (ROOT/'kernel').mkdir()
    for name in ['fast_stack.py','stack_kernel.c']:
        shutil.copyfile(SRC/'kernel'/name,ROOT/'kernel'/name)
    shutil.copyfile(SRC/'kernel_validation.py',ROOT/'kernel_validation.py')
    shutil.copyfile(SRC/'compare.py',ROOT/'compare.py')
    s=(SRC/'paired.py').read_text()
    s=s[:s.index('def freeze():')]+s[s.index('def verify(files):'):]
    s=s.replace("x2","x1").replace('20261214,20261215','20261217,20261218').replace("{'freeze':freeze,'run':run}","{'run':run}")
    (ROOT/'paired.py').write_text(s)
    files=[p for p in ROOT.rglob('*') if p.is_file()]+[Path('scripts')/n for n in ['common/validation_data.py','decam_single_season/validation_download.py','common/known_query.py']]
    settings=json.loads(Path('data/decam_single_season/v2/x2/freeze.json').read_text())
    settings.update(frozen=now(),field='DES X1 34.4757,-4.9295',seeds=[0,20261217,20261218],
        model='S1 wide distribution, calibrated native pixels before reprojection, per-chip FWHM and Moffat beta 3.5, 2x2 quadrature',
        decision='Independent corroboration of X2. Require same gain criteria as X2 for native validation. Do not promote the projector if either field fails.',
        kernel='Separate equivalence and timing on clean baseline map, eight threads ABBAAB, compiled once, median speed ratio >1.05 and zero differing signed scores and indices over full maps. Independent decision.',
        hashes={str(p):digest(p) for p in files})
    save(ROOT/'freeze.json',settings)
    (ROOT/'freeze.sha256').write_text(digest(ROOT/'freeze.json')+'  '+str(ROOT/'freeze.json')+'\n')
    for p in ROOT.rglob('*'):
        if p.is_file():
            p.chmod(0o444)
    print(digest(ROOT/'freeze.json'))

if __name__=='__main__':
    freeze()
