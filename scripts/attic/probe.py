import pyvo, time, sys
s = pyvo.dal.TAPService("https://datalab.noirlab.edu/tap")
ra, dec, rad = float(sys.argv[1]), float(sys.argv[2]), float(sys.argv[3])
q = f"""
SELECT id, ra, dec, elat, pmra, pmdec, pmraerr, pmdecerr, mjd, deltamjd, ndet, gmag, rmag, imag, zmag, class_star, fwhm
FROM nsc_dr2.object
WHERE 't' = q3c_radial_query(ra, dec, {ra}, {dec}, {rad})
  AND ndet >= 3 AND deltamjd < 1 AND deltamjd > 0.003
  AND (pmra*pmra + pmdec*pmdec) > 1.6e11
"""
t=time.time(); r = s.run_sync(q, maxrec=100000).to_table(); print(len(r), 'rows', round(time.time()-t,1),'s')
import numpy as np
pm = np.hypot(r['pmra'], r['pmdec']); pme = np.hypot(r['pmraerr'], r['pmdecerr'])
rate = pm/8.766e6  # arcsec/hr
sig = pm/pme
print('rate quantiles', np.percentile(rate,[5,50,95]) if len(r) else None)
for row, rt, sg in sorted(zip(r, rate, sig), key=lambda x:-x[2])[:15]:
    print(f"{row['ra']:.5f} {row['dec']:+.5f} rate={rt:.3f}\"/h sig={sg:.1f} ndet={row['ndet']} dmjd={row['deltamjd']*24:.2f}h mjd={row['mjd']:.3f} r={row['rmag']:.2f}")
r.write(f"data/probe_{ra}_{dec}.ecsv", overwrite=True)
