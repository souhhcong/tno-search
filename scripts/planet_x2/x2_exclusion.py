# Share of Planet X2 possibilities excluded by the ZTF and Pan-STARRS1 Planet Nine searches (docs/hsc-deep-plan.md).
import sys, numpy as np
from pathlib import Path
sys.path.insert(0, str(next(p for p in Path(__file__).resolve().parents if p.name == "scripts")))
import codepaths  # noqa: E402
codepaths.add(); import band_map as B
from astropy.coordinates import SkyCoord; import astropy.units as u
edges, per = B.density(); ra, dec, cell = B.grid(); lon, lat = B.to_ecl(ra, dec)
m = np.abs(lat) < B.BAND; ra, dec, lon, lat = ra[m], dec[m], lon[m], lat[m]
w = B.per_deg2(lat, edges, per) * cell / 100; w = w / w.sum()
b = SkyCoord(ra=ra*u.deg, dec=dec*u.deg).galactic.b.deg
beta9 = np.degrees(np.arcsin(np.sin(np.radians(16)) * np.sin(np.radians(lon - 97))))
south_gp = (np.abs(b) < 15) & (dec < 0)
# Planet X2 orbit samples: distance r and V
rng = np.random.default_rng(1); n = 400_000
a = rng.uniform(350, 500, n); e = 1 - 200 / a; M = rng.uniform(0, 2*np.pi, n); E = M.copy()
for _ in range(40): E = E - (E - e*np.sin(E) - M) / (1 - e*np.cos(E))
r = a * (1 - e*np.cos(E)); D = 2*6371*rng.uniform(1.2, 1.8, n); pv = rng.uniform(0.1, 0.5, n)
V = 5*np.log10(1329/(np.sqrt(pv)*D)) + 5*np.log10(r*(r-1))
P = lambda cond: float(np.mean(cond))
for half in (12, 15):
    sw = np.abs(lat - beta9) < half
    ztf = sw & (dec > -25) & ~south_gp; ps1 = sw & (dec > -30) & ~south_gp
    pz, pp = w[ztf].sum(), w[ps1].sum()
    excl = w[ztf].sum()*P(V < 20.6) + (w[ps1 & ~ztf].sum())*P(V < 21.0) + 0  # ps1 deeper covers ztf area too
    excl = w[ps1].sum()*P(V < 21.0) + w[ztf & ~ps1].sum()*P(V < 20.6)
    print(f"swath ±{half}°: sky chance in ZTF swath {pz:.3f}, in PS1 swath {pp:.3f}; optical exclusion {excl:.3f}")
    # with ephemeris limit r<375 anywhere in band (unverified)
    eph = r < 375
    tot = w[ps1].sum()*P((V < 21.0) | eph) + (1 - w[ps1].sum())*P(eph)
    print(f"   plus ephemeris r<375 everywhere: {tot:.3f}")
print("P(V<20.6)", P(V<20.6), "P(V<21.0)", P(V<21.0), "P(r<296)", P(r<296), "P(r<375)", P(r<375))
print("all-north, no swath (old upper bound):", w[(dec>-30)].sum()*P(V<21.5))
