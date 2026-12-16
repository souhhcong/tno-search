"""Vet slow-mover candidates from search.py.

For a distant body, the apparent motion over one night is dominated by Earth's
reflex: w = -v_perp / d, where v_perp is Earth's barycentric velocity projected
on the sky at the target position. We fit d from the observed proper motion and
require the observed direction to agree with the reflex direction.
"""
import numpy as np
from astropy.coordinates import get_body_barycentric_posvel
from astropy.table import Table
from astropy.time import Time

MAS_PER_YR_PER_ARCSEC_PER_HR = 8.766e6
RAD2MAS = 206264806.2

t = Table.read("data/slow_movers_raw.ecsv")
print(len(t), "raw rows")

pmra = np.asarray(t["pmra"], float)    # mas/yr, already *cos(dec)
pmdec = np.asarray(t["pmdec"], float)
pm = np.hypot(pmra, pmdec)
pme = np.hypot(np.asarray(t["pmraerr"], float), np.asarray(t["pmdecerr"], float))
t["rate_arcsec_hr"] = pm / MAS_PER_YR_PER_ARCSEC_PER_HR
t["pm_sig"] = pm / pme

# Earth barycentric velocity (AU/day) at each object's mean epoch.
_, vel = get_body_barycentric_posvel("earth", Time(np.asarray(t["mjd"], float), format="mjd"))
v = vel.xyz.to_value("AU/day").T  # (N, 3)
a = np.radians(np.asarray(t["ra"], float))
dd = np.radians(np.asarray(t["dec"], float))
east = np.stack([-np.sin(a), np.cos(a), np.zeros_like(a)], 1)
north = np.stack([-np.sin(dd) * np.cos(a), -np.sin(dd) * np.sin(a), np.cos(dd)], 1)
# Reflex angular velocity per unit 1/d, in rad/day (times AU) -> convert to mas/yr
ref_e = -(v * east).sum(1) * RAD2MAS * 365.25
ref_n = -(v * north).sum(1) * RAD2MAS * 365.25
k = (pmra * ref_e + pmdec * ref_n) / (ref_e**2 + ref_n**2)  # = 1/d (AU^-1)
t["dist_au"] = np.where(k > 0, 1 / np.where(k > 0, k, 1), np.nan)
cosang = (pmra * ref_e + pmdec * ref_n) / (pm * np.hypot(ref_e, ref_n))
t["angle_resid_deg"] = np.degrees(np.arccos(np.clip(cosang, -1, 1)))
t["reflex_rate_at_100au"] = np.hypot(ref_e, ref_n) / 100 / MAS_PER_YR_PER_ARCSEC_PER_HR

sig_ok = t["pm_sig"] > 5
dir_ok = t["angle_resid_deg"] < 20
print("pm_sig>5:", sig_ok.sum(), " +direction<20deg:", (sig_ok & dir_ok).sum())

movers = t[sig_ok & dir_ok]
movers.sort("dist_au")
movers.write("data/reflex_movers.ecsv", overwrite=True)

bins = [0, 30, 60, 150, 300, 1000, 1e9]
labels = ["<30 AU", "30-60 AU (Kuiper belt)", "60-150 AU", "150-300 AU", "300-1000 AU (P9 range)", ">1000 AU"]
h, _ = np.histogram(movers["dist_au"], bins)
for lab, n in zip(labels, h):
    print(f"  {lab:28s} {n}")

# Null test: how many noise objects point the "wrong" way with sig>5?
anti = sig_ok & (t["angle_resid_deg"] > 160)
print("null test (sig>5, pointing opposite to reflex, i.e. unphysical):", anti.sum())

for r in movers:
    print(f"id={r['id']}  {r['ra']:.5f} {r['dec']:+.5f}  mjd={r['mjd']:.3f}  "
          f"rate={r['rate_arcsec_hr']:.3f}\"/h  sig={r['pm_sig']:.1f}  d~{r['dist_au']:.0f} AU  "
          f"ang={r['angle_resid_deg']:.0f}  ndet={r['ndet']}  dt={r['deltamjd'] * 24:.2f}h  "
          f"r={r['rmag']:.2f} i={r['imag']:.2f}")
