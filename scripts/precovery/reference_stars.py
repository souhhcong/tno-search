"""Save DES DR2 stars, the position and brightness reference for the maps. Run alone, it does the IRAS-AKARI track (about 100 kB)."""

from pathlib import Path

import numpy as np
import requests

VIZIER = "https://vizier.cfa.harvard.edu/viz-bin/asu-tsv"
COLUMNS = ["RA_ICRS", "DE_ICRS", *(f"{b}magPSF" for b in "grizY")]


def save(path, ra, dec, wide, high, faintest):
    """Stars in a box of wide x high arcmin."""
    r = requests.get(VIZIER, timeout=300, params={
        "-source": "II/371/des_dr2", "-c": f"{ra:.4f}{dec:+.4f}", "-c.bm": f"{wide}x{high}", "-out": ",".join(COLUMNS),
        "ClCoad": "0..1", "rmagPSF": f"15..{faintest}", "-out.max": "60000"})
    r.raise_for_status()
    rows = [line.split("\t") for line in r.text.splitlines() if line.count("\t") == len(COLUMNS) - 1]
    stars = [[float(v) if v.strip() else np.nan for v in row] for row in rows if row[0].strip()[:2].isdigit()]
    np.savetxt(path, stars, delimiter=",", header="ra,dec,g,r,i,z,Y", comments="", fmt="%.6f")
    print(len(stars), "stars,", len(r.content) // 1000, "kB")


if __name__ == "__main__":
    save(Path("data/precovery/iras_akari/reference_stars.csv"), 35.225, -49.50, 26, 18, faintest=22)
