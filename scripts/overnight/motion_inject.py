"""Simulated objects in the real 2016 images of the five checked tiles. Keeps the maps so the final motion fit can be run."""
import sys, json, shutil
from pathlib import Path
sys.path.insert(0, "scripts")
import v9_search as v9
f, t, seed = sys.argv[1], sys.argv[2], int(sys.argv[3])
src = Path(f"data/overnight/{f}/field/tiles/{t}"); tag = f"{f}_{t}".replace("+", "p")
out = Path("data/prediction_check/inj"); out.mkdir(parents=True, exist_ok=True)
ns = {}; exec((src/"code/fields.py").read_text(), ns)
v9.ROOT = out; name = f"{tag}_{seed}"
v9.FIELDS[name] = (ns["RA"], ns["DEC"], ns["LO"], ns["HI"], str(src/"raw"))
v9.run(name, name, seed, model=Path("scripts/v9/model.json"), process_driver=Path("scripts/v10_process.py").resolve(), stack_driver=Path("scripts/v10_stack.py").resolve())
