"""Wait for E1 files. Avoid competing for CPU during C2 timed reductions."""
import json,sys,time,shutil,subprocess
from pathlib import Path
root=Path('data/decam_single_season/v5/e1')
raw=root/'raw'
c2=Path('data/decam_single_season/v4/c2')
def counts(folder):
    plan=folder/'plan.json'
    if not plan.exists():
        return 0,0
    try:
        rows=json.loads(plan.read_text())
    except json.JSONDecodeError:
        return 0,0
    files=[folder/f'{key}_{ext}_{k}.fits' for key,_,_,want in rows for _,ext in want for k in ['img','dqm']]
    assert files and len(files)==len(set(files))
    return sum(p.is_file() and p.stat().st_size>=2880 for p in files),len(files)
last=None
for _ in range(1080):
    n,total=counts(raw)
    if n!=last:
        print(n,'/',total,flush=True)
        last=n
    if n==total and n:
        done,needed=counts(c2/'long/raw')
        if (c2/'comparison.json').exists() or needed-done>150:
            break
    time.sleep(10)
else:
    raise TimeoutError('pending E1 inputs or C2 timing')
if shutil.disk_usage('.').free<26_000_000_000:
    raise RuntimeError('disk reserve')
subprocess.run([sys.executable,'-B','scripts/decam_single_season/v5/holdout.py','run'],check=True)
