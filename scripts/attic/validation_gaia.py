"""Get stars for a separate, catalogued control population in S1."""
import requests
from astropy.table import Table
from pathlib import Path

path = Path("data/validation_s1/gaia.ecsv")
if not path.exists():
    sql = """SELECT source_id,ra,dec,phot_g_mean_mag,pmra,pmdec FROM gaiadr3.gaia_source
    WHERE 1=CONTAINS(POINT('ICRS',ra,dec),CIRCLE('ICRS',42.82,0,1.25))
    AND phot_g_mean_mag BETWEEN 10 AND 19 AND parallax_over_error>5"""
    resp = requests.get("https://gea.esac.esa.int/tap-server/tap/sync",
                        params=dict(REQUEST="doQuery", LANG="ADQL", FORMAT="csv", QUERY=sql), timeout=90)
    resp.raise_for_status()
    tab = Table.read(resp.text, format="ascii.csv")
    assert len(tab)>0 and "ra" in tab.colnames, resp.text[:200]
    tab.write(path)
print(len(Table.read(path)), "parallax-selected stars")
