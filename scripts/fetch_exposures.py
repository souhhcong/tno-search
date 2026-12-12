"""Fetch NSC DR2 exposures covering the predicted Planet Nine region."""
import pyvo

svc = pyvo.dal.TAPService("https://datalab.noirlab.edu/tap")
t = svc.run_sync("""SELECT instrument, exposure, ra, dec, mjd, filter, exptime, depth95, fwhm, elat, glat
FROM nsc_dr2.exposure WHERE ra BETWEEN 40 AND 100 AND dec BETWEEN -15 AND 35""", maxrec=500000).to_table()
t.write("data/exposures_p9region.ecsv", overwrite=True)
print(len(t), "exposures")
