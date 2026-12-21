"""DES Y6 published forced photometry. See https://github.com/bernardinelli/des_tno_catalog."""
from concurrent.futures import ThreadPoolExecutor
import hashlib
import json
from pathlib import Path
import re
import time

import requests

ROOT = Path("data/decam_single_season/validation_s1")
DEST = ROOT/"des_y6"


def download():
    DEST.mkdir(exist_ok=True, parents=True)
    orbit = ROOT/"des_orbits.fits"
    if not orbit.exists():
        r = requests.get("https://raw.githubusercontent.com/bernardinelli/des_tno_catalog/main/y6_des_tnos_color.fits",
                         timeout=60)
        r.raise_for_status()
        orbit.write_bytes(r.content)
    if hashlib.sha256(orbit.read_bytes()).hexdigest() != "4f2153f8726485bb661cbf9027a840c69e11c6d87c925d386055b3fdff4ea6e8":
        raise ValueError("DES orbit release changed. Check classifications before comparing results.")
    index = ROOT/"des_fluxes.json"
    if not index.exists():
        resp = requests.get("https://api.github.com/repos/bernardinelli/des_tno_catalog/contents/fluxes", timeout=40)
        resp.raise_for_status()
        index.write_text(resp.text)
    files = json.loads(index.read_text())

    def get(item):
        name = item["name"]
        if not re.fullmatch(r"[A-Za-z0-9_-]+\.hdf5", name):
            raise ValueError(name)
        path = DEST/name
        for i in range(4):
            try:
                if path.exists():
                    data = path.read_bytes()
                else:
                    resp = requests.get("https://raw.githubusercontent.com/bernardinelli/des_tno_catalog/main/fluxes/"+name, timeout=80)
                    resp.raise_for_status()
                    data = resp.content
                if hashlib.sha1(f"blob {len(data)}\0".encode()+data).hexdigest() != item["sha"]:
                    raise ValueError(f"wrong checksum: {name}")
                if not path.exists():
                    path.write_bytes(data)
                return
            except requests.RequestException:
                if i == 3:
                    raise
                time.sleep(5*(i+1))

    with ThreadPoolExecutor(5) as pool:
        for i, _ in enumerate(pool.map(get, files), 1):
            if i % 100 == 0 or i == len(files):
                print(i, "verified", flush=True)


if __name__ == "__main__":
    download()
