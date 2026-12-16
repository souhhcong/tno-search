"""Deep checks on reflex-consistent movers.

For each candidate:
  1. pull its individual detections and refit linear motion (rms residual);
  2. look for a persistent (multi-night) NSC source at the same spot - if one
     exists the "motion" is probably a blend/mislink, not a real mover;
  3. ask IMCCE SkyBoT which known solar-system bodies were there at that epoch.
Usage: deep.py [min_dist_au] [comma-separated ids]
"""
import sys
import warnings

import numpy as np
import pyvo
from astropy import units as u
from astropy.coordinates import SkyCoord
from astropy.table import Table
from astropy.time import Time

warnings.filterwarnings("ignore")
svc = pyvo.dal.TAPService("https://datalab.noirlab.edu/tap")
min_d = float(sys.argv[1]) if len(sys.argv) > 1 else 0
mv = Table.read("data/reflex_movers.ecsv")
mv = mv[mv["dist_au"] >= min_d]
if len(sys.argv) > 2:
    keep = set(sys.argv[2].split(","))
    mv = mv[[i in keep for i in mv["id"]]]
print(len(mv), "candidates with d >=", min_d, "AU")


def skybot(ra, dec, mjd):
    try:
        from astroquery.imcce import Skybot
        res = Skybot.cone_search(SkyCoord(ra * u.deg, dec * u.deg), 30 * u.arcsec,
                                 Time(mjd, format="mjd"), location="807")
        best = min(res, key=lambda r: r["centerdist"].to_value(u.arcsec))
        return f"{best['Name']} ({best['Type']}, {best['centerdist'].to_value(u.arcsec):.1f}\", V={best['V']})"
    except Exception as e:
        return "none" if "No solar system object" in str(e) else f"error: {str(e)[:60]}"


rows = []
for r in mv:
    m = svc.run_sync(f"SELECT mjd, ra, dec, raerr, decerr, filter, mag_auto, exposure "
                     f"FROM nsc_dr2.meas WHERE objectid = '{r['id']}' ORDER BY mjd").to_table()
    th = (np.asarray(m["mjd"]) - m["mjd"][0]) * 24
    x = (np.asarray(m["ra"]) - r["ra"]) * np.cos(np.radians(r["dec"])) * 3600
    y = (np.asarray(m["dec"]) - r["dec"]) * 3600
    if len(m) >= 3 and np.ptp(th) > 0:
        px, py = np.polyfit(th, x, 1), np.polyfit(th, y, 1)
        resid = np.hypot(x - np.polyval(px, th), y - np.polyval(py, th))
        rms = float(np.sqrt(np.mean(resid**2)))
        rate = float(np.hypot(px[0], py[0]))
        total_disp = rate * np.ptp(th)
    else:
        rms = rate = total_disp = np.nan
    nexp = len(set(m["exposure"]))
    # persistent source within 1" spanning more than one night?
    st = svc.run_sync(f"""SELECT id, deltamjd, ndet, rmag FROM nsc_dr2.object
        WHERE 't' = q3c_radial_query(ra, dec, {r['ra']}, {r['dec']}, {1.0 / 3600})
        AND id <> '{r['id']}' AND deltamjd > 1""").to_table()
    static = len(st) > 0
    sb = skybot(r["ra"], r["dec"], r["mjd"])
    rows.append((r["id"], r["ra"], r["dec"], r["mjd"], r["dist_au"], r["rate_arcsec_hr"], r["pm_sig"],
                 len(m), nexp, rms, total_disp, static, sb))
    print(f"{r['id']}  d~{r['dist_au']:.0f}AU  rate={rate:.3f}\"/h  disp={total_disp:.2f}\"  "
          f"rms={rms:.3f}\"  ndet={len(m)}/{nexp}exp  static_src={static}  skybot={sb}", flush=True)

out = Table(rows=rows, names=["id", "ra", "dec", "mjd", "dist_au", "rate", "pm_sig", "ndet", "nexp",
                              "fit_rms_arcsec", "total_disp_arcsec", "static_source", "skybot"])
out.write(f"data/deep_checks_min{int(min_d)}.ecsv", overwrite=True)
