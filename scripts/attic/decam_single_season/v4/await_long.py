"""Wait for the C1 timing seal and new X1 inputs before starting expanded reductions."""
from pathlib import Path
import sys,subprocess,time,json
root=Path('data/decam_single_season/v4/long_x1')
raw=root/'raw'
last=None
for _ in range(720):
    if (raw/'plan.json').is_file():
        rows=json.loads((raw/'plan.json').read_text())
        files=[raw/f'{key}_{ext}_{k}.fits' for key,_,_,want in rows for _,ext in want for k in ['img','dqm']]
        assert len(files)==len(set(files))>0
        count=sum(p.is_file() and p.stat().st_size>=2880 for p in files)
        if count!=last:
            print(count,'/',len(files),flush=True)
            last=count
        if count==len(files) and Path('data/decam_single_season/v3/c1/comparison.json').exists():
            break
    time.sleep(10)
else:
    raise TimeoutError('pending C1 timings or additional X1 inputs')
subprocess.run([sys.executable,'-B','scripts/decam_single_season/v4/long_search.py'],check=True)
