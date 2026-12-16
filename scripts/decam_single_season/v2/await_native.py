"""Queue X1 behind X2 so paired CPU timing never overlaps across fields."""
import os
from pathlib import Path
import json
import shutil
import subprocess
import sys
import time

root=Path('data/decam_single_season/v2/x1')
raw=root/'raw'
plan=raw/'plan.json'
last=None
for _ in range(720):
    if plan.is_file():
        rows=json.loads(plan.read_text())
        files=[raw/f'{key}_{ext}_{k}.fits' for key,_,_,want in rows for i,ext in want for k in ['img','dqm']]
        assert files and len(files)==len(set(files))
        count=sum(p.is_file() and p.stat().st_size>=2880 for p in files)
        if count!=last:
            print(count,'/',len(files),flush=True)
            last=count
        if count==len(files) and Path('data/decam_single_season/v2/x2/sealed.json').exists():
            break
    time.sleep(10)
else:
    raise TimeoutError("pending X1 inputs or X2 comparison")
if shutil.disk_usage('.').free < 25_000_000_000:
    raise RuntimeError("disk reserve")
subprocess.run(['shasum','-a','256','-c',str(root/'freeze.sha256')],check=True)
env=dict(os.environ,TNO_FIELD='x1',TNO_VERSION='baseline',TMPDIR=str(Path('data/decam_single_season/v2/tmp').resolve()))
for command in [[str(root/'paired.py'),'run'],[str(root/'compare.py')],[str(root/'kernel_validation.py')]]:
    subprocess.run([sys.executable,'-B',*command],env=env,check=True)
