"""Plan the remaining-quadrant sweep of ZTF fields 562 (2024-01-10) and 563 (2024-01-08).
Lists every quadrant with good frames that night, marks those already swept, and drops 562 quadrants whose
centre lies inside a 563 quadrant footprint (that sky is covered by the 563 sweep). Writes
data/ztf_inventory/remaining_562_563.csv."""
import io, requests, pandas as pd, numpy as np
from astropy.coordinates import SkyCoord, GeocentricTrueEcliptic
import astropy.units as u

S = requests.Session()
BASE = "https://irsa.ipac.caltech.edu/ibe/search/ztf/products/sci"
NIGHTS = {562: (2460319.5, 2460320.2), 563: (2460317.5, 2460318.2)}
SWEPT = {
    563: "11:1 11:2 12:1 12:3 12:4 13:2 14:1 14:3 14:4 15:1 15:3 15:4 16:1 16:2 16:3 16:4".split(),
    562: "9:3 10:1 10:4 11:1 13:2 13:3 14:1 14:2 14:3 14:4 15:1 15:2 15:3 15:4 16:1 16:2 16:3 16:4".split(),
}
cols = "field,ccdid,qid,ra,dec,ra1,dec1,ra2,dec2,ra3,dec3,ra4,dec4,obsjd,maglimit,infobits"
tabs = []
for f, (j0, j1) in NIGHTS.items():
    q = f"{BASE}?WHERE=field={f}+AND+obsjd>{j0}+AND+obsjd<{j1}+AND+filtercode=%27zr%27&COLUMNS={cols}&ct=csv"
    df = pd.read_csv(io.StringIO(S.get(q, timeout=300).text))
    df = df[df.infobits == 0]
    g = df.groupby(["field", "ccdid", "qid"]).agg(n=("obsjd", "size"), lim=("maglimit", "median"),
        **{c: (c, "median") for c in ["ra", "dec", "ra1", "dec1", "ra2", "dec2", "ra3", "dec3", "ra4", "dec4"]}).reset_index()
    tabs.append(g)
g = pd.concat(tabs, ignore_index=True)
c = SkyCoord(g.ra.values * u.deg, g.dec.values * u.deg)
g["b"] = c.galactic.b.deg
g["beta"] = c.transform_to(GeocentricTrueEcliptic()).lat.deg
g["quad"] = g.ccdid.astype(str) + ":" + g.qid.astype(str)
g["swept"] = [q in SWEPT[f] for f, q in zip(g.field, g.quad)]

def inside(px, py, poly):
    x, y = poly[:, 0], poly[:, 1]; ins = False
    for i in range(4):
        j = (i + 1) % 4
        if ((y[i] > py) != (y[j] > py)) and (px < (x[j] - x[i]) * (py - y[i]) / (y[j] - y[i]) + x[i]):
            ins = not ins
    return ins

polys563 = [np.array([[r[f"ra{k}"], r[f"dec{k}"]] for k in range(1, 5)]) for _, r in g[g.field == 563].iterrows()]
g["dup_of_563"] = [f == 562 and any(inside(ra, de, p) for p in polys563) for f, ra, de in zip(g.field, g.ra, g.dec)]
g["todo"] = ~g.swept & ~g.dup_of_563
g["score"] = 0.5 * g.b.abs() + g.beta.abs()
out = g.sort_values(["todo", "score"], ascending=[False, True])
out[["field", "quad", "n", "lim", "ra", "dec", "b", "beta", "score", "swept", "dup_of_563", "todo"]].to_csv(
    "data/ztf_inventory/remaining_562_563.csv", index=False)
for f in (562, 563):
    s = g[g.field == f]
    print(f"field {f}: {len(s)} quadrants with data, swept {s.swept.sum()}, dup of 563 {s.dup_of_563.sum()}, to do {s.todo.sum()}; "
          f"todo |beta| {s[s.todo].beta.abs().min():.1f}-{s[s.todo].beta.abs().max():.1f}, |b| {s[s.todo].b.abs().min():.1f}-{s[s.todo].b.abs().max():.1f}, "
          f"frames min {s[s.todo].n.min()}")
print("dup 562 quads:", " ".join(g[g.dup_of_563].quad))
