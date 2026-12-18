"""Exact parity of the general field scan with the saved E1 full-tile scans.

    .venv/bin/python -B scripts/x2_shortstack/field_parity.py data/x2_shortstack/full_r5w2aa3u \
        data/x2_shortstack/cpu_eq80uqul --device metal

Scans the saved clean and planted E1 maps with field_scan and requires identical
score and winner arrays to a saved benchmark run. On 15 exposures in five nights
of three, seven valid samples always span three nights, so the added night rule
must change nothing.
"""
import argparse
import json
from pathlib import Path
import tempfile

import numpy as np

from benchmark import inputs
from e1_trial import geometry, PIX, SEEDS
from field_scan import scanner
from full_tile import SIZE
from search import OUT


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("fixture", type=Path)
    ap.add_argument("reference", type=Path)
    ap.add_argument("--device", choices=["cpu", "metal"], required=True)
    a = ap.parse_args()
    meta = json.loads((a.fixture/"fixture.json").read_text())
    shifts = np.array([g[2]/PIX for g in geometry(meta["rows"])[-1]])
    run = Path(tempfile.mkdtemp(dir=OUT, prefix=f"fieldparity_{a.device}_"))
    scan = scanner(a.device, run, SIZE)
    nights = np.arange(15)//3
    for seed in [0, *SEEDS]:
        best, ids = scan(*inputs(a.fixture, seed), nights, shifts)
        for name, arr in (("best", best), ("ids", ids)):
            ref = np.load(a.reference/f"{seed}_{name}.npy")
            if not np.array_equal(arr, ref):
                raise SystemExit(f"seed {seed} {name}: differs from {a.reference.name}")
        print(seed, "identical", flush=True)
    (run/"parity.json").write_text(json.dumps(dict(fixture=a.fixture.name, reference=a.reference.name,
                                                   device=a.device, seeds=[0, *SEEDS], identical=True)))
    print("All score and winner arrays identical.", run)


if __name__ == "__main__":
    main()
