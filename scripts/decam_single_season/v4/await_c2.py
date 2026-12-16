"""Wait for complete archived short and long data, and start serial timed reductions."""
import json,sys,time,shutil,subprocess
from pathlib import Path
root=Path('data/decam_single_season/v4/c2')
last={}
for _ in range(1080):
    ready=[]
    for version in ['short','long']:
        raw=root/version/'raw'
        plan=raw/'plan.json'
        if not plan.exists():
            continue
        try:
            rows=json.loads(plan.read_text())
        except json.JSONDecodeError:
            continue
        files=[raw/f'{key}_{ext}_{k}.fits' for key,_,_,want in rows for i,ext in want for k in ['img','dqm']]
        assert files and len(files)==len(set(files))
        count=sum(p.is_file() and p.stat().st_size>=2880 for p in files)
        if count!=last.get(version):
            print(version,count,'/',len(files),flush=True)
            last[version]=count
        if count==len(files):
            ready.append(version)
    if len(ready)==2 and Path('data/decam_single_season/v4/long_x1/result.json').exists():
        break
    time.sleep(10)
else:
    raise TimeoutError("pending C2 inputs or X1 processing")
if shutil.disk_usage('.').free<29_000_000_000:
    raise RuntimeError('disk reserve')
subprocess.run([sys.executable,'-B','scripts/decam_single_season/v4/long_pair.py','run'],check=True)
