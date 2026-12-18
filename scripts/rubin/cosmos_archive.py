"""Bounded NOIRLab retrieval for four retired Rubin leads. Only public DECam fields, never target coordinates."""
from pathlib import Path
import concurrent.futures as cf
import json
import shutil
import threading
import time
import sys
import fcntl
import requests

ROOT = Path(__file__).resolve().parents[2] / "data/rubin"
OUT = ROOT / "cosmos_decam"
API = "https://astroarchive.noirlab.edu/api"
LIMIT = 2_000_000_000
LOCK = threading.Lock()


def read(p):
    return json.loads(p.read_text())


def charge(n, note):
    with LOCK:
        log = OUT / "bytes.jsonl"
        total = sum(json.loads(l)[0] for l in log.read_text().splitlines()) if log.exists() else 0
        if n > 0 and (total+n > LIMIT or shutil.disk_usage(OUT).free < 24e9 + n):
            raise RuntimeError("transfer or storage budget")
        with log.open("a") as f:
            print(json.dumps([n, note]), file=f)
        return total+n


def get(path, endpoint, payload=None, ceiling=3000000):
    if path.exists():
        return path
    path.parent.mkdir(parents=True, exist_ok=True)
    temp = path.with_suffix(".part")
    for attempt in range(2):
        charge(ceiling, path.name)
        size = 0
        try:
            with requests.request("GET" if payload is None else "POST", API+endpoint, json=payload,
                                  headers={"Accept-Encoding":"identity"}, timeout=(12,70),
                                  allow_redirects=False, stream=True) as r:
                with temp.open("wb") as f:
                    while size < ceiling:
                        b = r.raw.read(min(65536, ceiling-size))
                        if not b:
                            break
                        size += len(b)
                        f.write(b)
                if size == ceiling or r.status_code != 200:
                    raise ValueError(f"HTTP {r.status_code}, {size} bytes, {r.headers.get('Location','')[:72]}")
                if path.suffix == ".json":
                    read(temp)
                elif size < 5760 or size % 2880 or temp.open('rb').read(6) != b'SIMPLE':
                    raise ValueError("truncated FITS")
                temp.rename(path)
                return path
        except (requests.RequestException, OSError, ValueError) as e:
            print(path.name, e, flush=True)
            if attempt:
                raise
            time.sleep(2)
        finally:
            charge(size-ceiling, path.name)


def metadata(prod):
    return get(OUT / f"{prod}.json", "/adv_search/find/?limit=5000",
               dict(outfields=["md5sum","archive_filename","dateobs_center"],
                    search=[["instrument","decam"],["proc_type","instcal"],["prod_type",prod],
                            ["proposal","2024A-755342"],["caldat","2025-01-01","2025-04-30"],
                            ["ra_center",149.8,151.0],["dec_center",1.5,3.4]]))


def header(row):
    return get(OUT/'headers'/(row['key']+'.json'), '/header/'+row['md5sum']+'/?format=json', ceiling=5000000)


def main():
    action = sys.argv[1]
    with cf.ThreadPoolExecutor(5) as pool:
        if action == "meta":
            jobs = [pool.submit(metadata,k) for k in ("dqmask","wtmap")]
            if (OUT/'315.json').exists():
                jobs.append(pool.submit(header,read(OUT/'315.json')[0]))
            for j in jobs:
                print(j.result(),flush=True)
        elif action == "headers":
            rows = {r["key"]:r for l in sys.argv[2:] for r in read(OUT/f"{l}.json")}
            for p in pool.map(header,rows.values()):
                print(p.name,flush=True)
    print("total bytes", charge(0, action))


if __name__ == "__main__":
    OUT.mkdir(parents=True, exist_ok=True)
    with (OUT/'.lock').open('a') as f:
        fcntl.flock(f,fcntl.LOCK_EX | fcntl.LOCK_NB)
        main()
