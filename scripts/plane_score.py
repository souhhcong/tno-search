"""Compare frozen links with the JPL position of the target and trace where it is lost if unmatched."""

import json
import os
from pathlib import Path

import numpy as np
from known_query import ccd_wcs

ROOT = Path(os.environ.get("PLANE_ROOT", "data/plane_test"))
OUT = ROOT / os.environ.get("PLANE_RUN", "run")


def off(ra, dec, t):
    return np.hypot((np.asarray(ra) - t["ra"]) * np.cos(np.radians(t["dec"])), np.asarray(dec) - t["dec"]) * 3600


truth = json.loads((ROOT / "truth.json").read_text())
trans = json.loads((OUT / "transients.json").read_text())
links = json.loads((OUT / "links.json").read_text())
plan = {r[0]: r for r in json.loads((ROOT / "plan.json").read_text())}


def at(mjd):
    k = min(truth, key=lambda t: abs(t["mjd"] - mjd))
    return k


print("per image: detector, distance of nearest catalogued source (arcsec), signal to noise")
for t in truth:
    heads = json.loads((ROOT / f"raw/{t['key']}_hdr.json").read_text())
    for i, e in plan[t["key"]][3]:
        w, nx, ny = ccd_wcs(heads[i])
        x, y = w.all_world2pix(t["ra"], t["dec"], 0, quiet=True)
        if 0 <= x < nx and 0 <= y < ny:
            c = np.load(OUT / f"cat/{t['key']}_{e}.npy")
            d = off(c[:, 0], c[:, 1], t)
            j = d.argmin()
            print(" ", t["key"], t["band"], e, "x %.0f y %.0f" % (x, y), "%.2f" % d[j], "%.0f" % c[j, 4])
print("per night: nearest transient")
for n, rows in trans.items():
    if rows:
        d = [off(r["ra"], r["dec"], at(r["mjd"])) for r in rows]
        j = int(np.argmin(d))
        print(" ", n, len(rows), "transients, nearest %.2f arcsec" % d[j], rows[j]["mags"])
best = []
for r in links["links"]:
    d = [off(trans[n][k]["ra"], trans[n][k]["dec"], at(trans[n][k]["mjd"])) for n, k in r["hit"].items()]
    best.append((sum(x < 2 for x in d), r["accepted"], r["nights"], round(r["rms"], 2), round(r["distance"], 1), [round(float(x), 2) for x in d]))
best.sort(reverse=True, key=lambda b: (b[0], b[1]))
print("links matching the target (nights within 2 arcsec, accepted, nights, rms, AU, offsets)")
print(*best[:5], sep="\n")
print("RECOVERED" if any(b[0] >= 4 and b[1] for b in best) else "NOT RECOVERED")
print("accepted links", sum(r["accepted"] for r in links["links"]), "other than the target", sum(b[1] and b[0] < 4 for b in best), "| control mean", np.mean([len(c) for c in links["control"]]))
