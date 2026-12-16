"""Known slow-moving objects as Planet X2 stand-ins: are they in the catalogues, do they survive the filters, form
tracklets, and does the linker join them with the right distance once the 180 AU floor is lowered?

python -B scripts/planet_x2/known_test.py   (after known_eph.py and known_fetch.py)
Diagnostic only: D_MIN is lowered to 30 AU here; the frozen search keeps 180 AU.
"""
import glob, json, sys
from pathlib import Path
import numpy as np
import pandas as pd
sys.path.insert(0, str(next(p for p in Path(__file__).resolve().parents if p.name == "scripts")))
import codepaths  # noqa: E402
codepaths.add()
import ssp_bright as B

HOME = Path(__file__).resolve().parents[2] / "data/planet_x2/hsc/ssp/known"
MATCH = 1.0        # arcsec
H = {}
for l in open(HOME / "Distant.txt", encoding="latin-1"):
    if len(l) > 190:
        try:
            H[l[166:194].strip()] = float(l[8:13])
        except ValueError:
            pass


def load(visits, basis):
    rows, feet = [], []
    for v in visits:
        p = HOME / "visits" / f"{v}.npz"
        if not p.exists():
            continue
        z = np.load(p)
        zp = dict(zip(z["feet_ccd"].tolist(), z["zeropt"].tolist()))
        xy = B.to_xy(z["ra"], z["dec"], basis)
        for j, cc in enumerate(z["feet_ccd"].tolist()):
            feet.append(dict(visit=v, ccd=cc, xy=B.to_xy(z["feet"][j][:, 0], z["feet"][j][:, 1], basis), sky=z["feet"][j],
                             depth=float(z["depth"][j]), zp=zp[cc], mjd=float(z["mjd"]), band=str(z["band"]), seeing=float(z["seeing"])))
        n = len(z["ra"])
        rows.append(dict(visit=np.full(n, v), mjd=np.full(n, float(z["mjd"])), x=xy[:, 0], y=xy[:, 1], ra=z["ra"], dec=z["dec"],
                         flux=z["flux"].astype(float), err=z["err"].astype(float), bad=z["bad"], parent=z["parent"],
                         fake=np.full(n, -1), seeing=np.full(n, float(z["seeing"])),
                         zp=np.array([zp.get(int(c), np.nan) for c in z["ccd"]], float)))
    if not rows:
        return None, feet
    det = {k: np.concatenate([r[k] for r in rows]) for k in rows[0]}
    return det, feet


def one(f):
    e = pd.read_csv(f).drop_duplicates("visit")
    name = e.name.iloc[0]
    basis = B.tangent_basis(float(e.ra.mean()), float(e.dec.mean()))
    det, feet = load(sorted(e.visit.unique()), basis)
    if det is None:
        return dict(name=name, frames_on_chip=0), pd.DataFrame()
    rows = []
    for r in e.itertuples():
        on = [ft for ft in feet if ft["visit"] == r.visit and B.inside(ft["sky"], np.array([[r.ra, r.dec]]))[0]]
        if not on:
            continue
        ft = on[0]
        m5 = ft["zp"] - 2.5 * np.log10(5 * ft["depth"])
        Vexp = H.get(name, np.nan) + 5 * np.log10(r.delta * (r.delta + 1))
        k = np.flatnonzero(det["visit"] == r.visit)
        sep = np.hypot((det["ra"][k] - r.ra) * np.cos(np.radians(r.dec)), det["dec"][k] - r.dec) * 3600
        j = k[np.argmin(sep)] if len(k) else None
        hit = j is not None and sep.min() < MATCH
        if hit:
            det["fake"][j] = 0
        rows.append(dict(visit=r.visit, mjd=r.mjd, band=ft["band"], m5=round(m5, 2), Vexp=round(Vexp, 1), hit=bool(hit),
                         sep=round(float(sep.min()), 2) if len(k) else None, sn=round(float(det["flux"][j] / det["err"][j]), 1) if hit else None,
                         rate=round(float(np.hypot(r.dra, r.ddec)), 2), delta=r.delta))
    fr = pd.DataFrame(rows)
    if fr.empty:
        return dict(name=name, frames_on_chip=0), fr
    # static veto only: the depth rule needs other epochs' CCDs over the same sky spots, which were not downloaded
    # (only the CCDs on the object's own track were); in the cell search, findable bodies have that coverage by definition
    keep, night = B.candidates_static(det, None)
    obj = np.flatnonzero(det["fake"] == 0)
    trk = B.tracklets(det, keep, night)
    obj_trk = [g for g in trk if (det["fake"][g] == 0).all()]
    obj_nights = sorted({int(B.night_of(det["mjd"][g].mean())) for g in obj_trk})
    out = dict(name=name, delta_au=round(float(e.delta.median()), 1), rate_med=round(float(np.hypot(e.dra, e.ddec).median()), 2),
               frames_on_chip=len(fr), detected=int(fr.hit.sum()), sn_med=float(fr.sn.median()) if fr.hit.any() else None,
               usable=int(keep[obj].sum()), tracklets=len(obj_trk), tracklet_nights=obj_nights,
               tracklet_epochs=B.n_epochs(obj_nights) if obj_nights else 0)
    # linker, frozen floor and lowered floor
    for dmin in (180.0, 30.0):
        B.D_MIN = dmin
        links = B.link(det, trk, basis)
        mine = [l for l in links if l["fakes"] == [0]]
        pure = [l for l in mine if all(det["fake"][i] == 0 for i in l["det"])]
        best = max(pure, key=lambda l: (B.passes(l), l["n_det"]), default=None)
        out[f"link_{int(dmin)}"] = None if best is None else dict(passes=B.passes(best), dist=best["dist_au"], chi2=best["chi2_dof"],
                                                                 n_det=best["n_det"], n_epochs=best["n_epochs"], rms=best["rms"])
        out[f"other_passing_{int(dmin)}"] = sum(B.passes(l) and not l["fakes"] for l in links)
    B.D_MIN = 180.0
    return out, fr


def main():
    res = []
    for f in sorted(glob.glob(str(HOME / "eph" / "*.csv"))):
        o, fr = one(f)
        fr.to_csv(HOME / f"frames_{Path(f).stem}.csv", index=False)
        print(json.dumps(o, default=str), flush=True)
        res.append(o)
    json.dump(res, open(HOME / "known_test.json", "w"), indent=1, default=str)


if __name__ == "__main__":
    main()
