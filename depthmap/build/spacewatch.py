"""Reduce the VizieR J/AJ/133/1247 TSV to effective paired-night rectangles."""
import csv
import math
from pathlib import Path
import sys


def angle(text):
    a, b, c = map(float, text.split())
    return math.copysign(abs(a) + b/60 + c/3600, a)


def overlap(row):
    a, b = angle(row["RAJ2000"]) * 15, angle(row["RA2"]) * 15
    d, e = angle(row["DEJ2000"]), angle(row["DE2"])
    delta = (b - a + 180) % 360 - 180
    ra, dec = (a + delta/2) % 360, (d + e)/2
    # Use the displacement to estimate aspect ratio, then enforce the reported common area.
    width = 1.71 - abs(delta) * math.cos(math.radians(dec))
    height = 1.71 - abs(e - d)
    scale = math.sqrt(float(row["Cover"]) / (width * height))
    return ra, dec, width * scale, height * scale


def main(path):
    with open(path) as stream:
        lines = (s for s in stream if not s.startswith("#") and s.strip())
        table = csv.DictReader(lines, delimiter="\t")
        next(table)  # units
        next(table)  # separator
        pairs = [overlap(r) for r in table if float(r["Cover"]) > 0]
    assert len(pairs) == 3923
    assert abs(sum(w*h for _, _, w, h in pairs) - 7790.6491) < .001
    with Path(__file__).with_suffix(".csv").open("w") as out:
        out.write("ra,dec,width,height\n")
        for values in pairs:
            out.write(",".join(f"{x:.6f}" for x in values) + "\n")


if __name__ == "__main__":
    main(sys.argv[1])
