"""Start a frozen comparison once the last requested CCD pair lands atomically."""
from pathlib import Path
import subprocess
import sys
import time
import json
import shutil

root=Path('data/decam_single_season/v2/x2')
raw=root/'raw'
plan=json.loads((raw/'plan.json').read_text())
files=[raw/f'{key}_{ext}_{k}.fits' for key,_,_,want in plan for i,ext in want for k in ['img','dqm']]
assert len(set(files))==len(files)==132
last=None
for _ in range(360):
    count=sum(p.is_file() and p.stat().st_size>=2880 for p in files)
    if count!=last:
        print(count,'/',len(files),flush=True)
        last=count
    if count==len(files):
        break
    time.sleep(10)
else:
    raise TimeoutError('missing inputs')
if shutil.disk_usage('.').free < 25_000_000_000:
    raise RuntimeError('disk reserve')
for name in ('freeze','launcher'):
    subprocess.run(['shasum','-a','256','-c',str(root/(name+'.sha256'))],check=True)
for command in [['scripts/decam_single_season/v2/paired.py','run'],['scripts/decam_single_season/v2/compare.py']]:
    subprocess.run([sys.executable,'-B',*command],check=True)
