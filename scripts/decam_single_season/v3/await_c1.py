"""Launch only after all scheduled C1 data files are in place."""
import json
from pathlib import Path
import sys,subprocess,time,shutil
root=Path('data/decam_single_season/v3/c1')
raw=root/'raw'
last=None
for _ in range(720):
    if (raw/'plan.json').exists():
        rows=json.loads((raw/'plan.json').read_text())
        files=[raw/f'{key}_{ext}_{k}.fits' for key,_,_,want in rows for i,ext in want for k in ['img','dqm']]
        assert files and len(files)==len(set(files))
        count=sum(p.is_file() and p.stat().st_size>=2880 for p in files)
        if count!=last:
            print(count,'/',len(files),flush=True)
            last=count
        if count==len(files):
            break
    time.sleep(10)
else:
    raise TimeoutError("pending inputs")
if shutil.disk_usage('.').free < 25_000_000_000:
    raise RuntimeError("disk reserve")
for f in ['freeze.sha256','acquire.sha256']:
    subprocess.run(['shasum','-a','256','-c',str(root/f)],check=True)
subprocess.run([sys.executable,'-B','scripts/decam_single_season/v3/holdout.py','run'],check=True)
