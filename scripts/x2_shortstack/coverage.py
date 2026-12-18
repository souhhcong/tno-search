"""Post-run diagnostic only. Count usable bilinear samples on exact injected tracks."""
import json
from pathlib import Path
import sys

import numpy as np
from scipy.ndimage import map_coordinates

from full_tile import X, Y, PIX
from search import OUT


def coverage(run):
    report = json.loads((run/"comparison.json").read_text())
    folder = OUT/report["inputs"]
    meta = json.loads((folder/"fixture.json").read_text())
    totals = np.zeros((3,4),int)
    for row in report["objects"][1:]:
        seed = str(row["seed"])
        objects = meta["truth"][seed]
        f = np.load(folder/f"{seed}_f.npy",mmap_mode="r")
        xy = np.array([o["track"] for o in objects])/PIX+[X,Y]
        count = np.sum([np.isfinite(map_coordinates(frame,xy[:,i,::-1].T,order=1,
                                                    cval=np.nan)) for i,frame in enumerate(f)],axis=0)
        for j,o in enumerate(objects):
            totals[int(o["mag"])-23] += [1,count[j]<7,j not in row["found"] and count[j]<7,
                                            j not in row["found"] and count[j]>=7]
    print("r bins 23-24, 24-25, 25-26: total, below seven, missed below seven, missed with seven or more")
    print(totals)
    print("total",totals.sum(0))


if __name__=="__main__":
    coverage(Path(sys.argv[1]))
