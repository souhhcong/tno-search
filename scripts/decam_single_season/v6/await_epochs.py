"""Start only after the offline outer-night selection is written."""
from pathlib import Path
import sys,time,json,subprocess
root=Path('data/decam_single_season/v6/e1_epochs')
for _ in range(720):
    try:
        plan=json.loads((root/'raw/plan.json').read_text())
    except (FileNotFoundError,json.JSONDecodeError):
        time.sleep(10)
        continue
    nights={}
    for key,im,mask,want in plan:
        nights.setdefault(im['ifilter'][0],set()).add(int(im['mjd_obs']-.625))
    if not any(len(days)>=4 for days in nights.values()):
        raise RuntimeError('no band with four retained nights')
    print({b:len(n) for b,n in nights.items()},flush=True)
    subprocess.run([sys.executable,'-B','scripts/decam_single_season/v6/epochs.py','process'],check=True)
    break
else:
    raise TimeoutError('incomplete outer epoch plan')
