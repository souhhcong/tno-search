"""Source tables (SRC) of the CCDs that hold the chosen known objects: data/planet_x2/hsc/ssp/known/fetch_list.csv -> known/visits/."""
import sys, time
from pathlib import Path
import pandas as pd
sys.path.insert(0, str(next(p for p in Path(__file__).resolve().parents if p.name == "scripts")))
import codepaths  # noqa: E402
codepaths.add()
import ssp_bright as B

HOME = Path(__file__).resolve().parents[2] / "data/planet_x2/hsc/ssp/known"
out = HOME / "visits"; out.mkdir(exist_ok=True)
want = pd.read_csv(HOME / "fetch_list.csv")[["visit", "ccd"]].drop_duplicates()
inv = B.inventory().merge(want, on=["visit", "ccd"])
arch = B.Archive(); t0 = time.time()
for v, g in inv.groupby("visit"):
    if (out / f"{v}.npz").exists():
        continue
    o = B.fetch_visit(arch, g)
    if o is None:
        print(f"visit {v}: no catalogues", flush=True); continue
    B.save_visit(out, v, g, o)
    print(f"visit {v}: {len(o['feet_ccd'])} CCDs, {(time.time() - t0) / 60:.1f} min", flush=True)
print("KNOWN_FETCH_DONE", flush=True)
