"""Motion errors of simulated objects recovered in the 2016 images of the checked tiles."""
import sys; sys.path.insert(0,"scripts/decam_single_season/overnight"); codepaths.add()
from pathlib import Path
sys.path.insert(0, str(next(p for p in Path(__file__).resolve().parents if p.name == "scripts")))
import codepaths  # noqa: E402
import subprocess
from motion_orbits import *
from v9_motion import start, refine_candidates
for f,name in CASES:
    t,i=name.rsplit('_',1); point,ref,td,ts=case(f,name); md=Projection(td,ref,point); E=[]
    for seed in (7101,7102,7103,7104):
        tag=f"{f}_{t}".replace('+','p'); p=Path(f"data/decam_single_season/prediction_check/inj/{tag}_{seed}/seed_{seed}")
        if not (p/"nightly_fakes120.npz").exists():
            import shutil; shutil.rmtree(p.parent,ignore_errors=True)
            subprocess.run([sys.executable,"-B","scripts/decam_single_season/overnight/motion_inject.py",f,t,str(seed)],check=True,stdout=subprocess.DEVNULL,stderr=subprocess.DEVNULL)
        with np.load(p/"nightly_fakes120.npz") as z: z=dict(z)
        d=json.load(open(p/"candidates_wide_nightly_fakes120.json"))["candidates"]; xyc=np.array(md.w.world_to_pixel_values([c['ra'] for c in d],[c['dec'] for c in d])).T
        for k in json.load(open(p/"fakes.json")):
            qt=np.r_[np.array(md.w.world_to_pixel_values(k['ra'],k['dec'])),k['ve'],k['vn'],k['inv_d']]
            c=[c for c,x in zip(d,xyc) if np.hypot(*(x-qt[:2]))<2 and c['score']>c['threshold']]
            if c:
                c=max(c,key=lambda c:c['score']); E.append(dict(score=c['score'],q=start(next(refine_candidates(z,point,[c])),md.w).tolist(),qt=qt.tolist(),seed=seed))
        (p/"nightly_fakes120.npz").unlink()
    Path(f"data/decam_single_season/prediction_check/errors_{f}_{name}.json").write_text(json.dumps(E)); print(f,name,len(E),"faint",sum(e['score']<8.5 for e in E),flush=True)
