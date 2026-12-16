"""Run one SQL query on the HSC-SSP (or HSC Legacy Archive) database and save the result as CSV.

    python3 -I scripts/planet_x2/ssp_query.py QUERY.sql OUT.csv [--release pdr3] [--site ssp|la]

The account and password come from the macOS Keychain item named "hsc-ssp" (or "hsc-la" for --site la).
Store them once with (it prompts for the password, so it stays out of shell history):

    security add-generic-password -s hsc-ssp -a ACCOUNT_NAME -w

Without a Keychain item the script asks in the terminal. The password is sent only to the archive's own
API over HTTPS and is never written anywhere. Standard library only.
"""
import argparse
import getpass
import json
import re
import subprocess
import sys
import time
import urllib.error
import urllib.request

SITES = {"ssp": "https://hsc-release.mtk.nao.ac.jp/datasearch/api/catalog_jobs/",
         "la": "https://hscla.mtk.nao.ac.jp/datasearch/api/catalog_jobs/"}


CLIENT_VERSION = 20190514.1  # what the archive's own hscReleaseQuery.py (pdr3) sends; older or missing values are refused


def call(api, what, body, stream=False):
    body = dict(body, clientVersion=CLIENT_VERSION)
    req = urllib.request.Request(api + what, data=json.dumps(body).encode(), headers={"Content-Type": "application/json"})
    try:
        r = urllib.request.urlopen(req, timeout=300)
    except urllib.error.HTTPError as e:
        raise SystemExit(f"{what}: HTTP {e.code}: {e.read()[:300].decode(errors='replace')}")
    return r if stream else json.loads(r.read() or b"null")


def credential(service):
    """Account and password from the Keychain item `service`, else typed in the terminal."""
    try:
        attrs = subprocess.run(["security", "find-generic-password", "-s", service],
                               capture_output=True, text=True, check=True).stdout
        account = re.search(r'"acct"<blob>="(.*)"', attrs).group(1)
        password = subprocess.run(["security", "find-generic-password", "-s", service, "-a", account, "-w"],
                                  capture_output=True, text=True, check=True).stdout.rstrip("\n")
        print(f"using Keychain item {service!r} for {account}", flush=True)
        return {"account_name": account, "password": password}
    except (FileNotFoundError, subprocess.CalledProcessError, AttributeError):
        return {"account_name": input("HSC account name: ").strip(), "password": getpass.getpass("HSC password: ")}


def main():
    p = argparse.ArgumentParser()
    p.add_argument("sql")
    p.add_argument("out")
    p.add_argument("--release", default="pdr3")
    p.add_argument("--site", choices=SITES, default="ssp")
    a = p.parse_args()
    api = SITES[a.site]
    cred = credential("hsc-" + a.site)
    job = call(api, "submit", {"credential": cred, "nomail": True, "skip_syntax_check": False, "catalog_job": {
        "sql": open(a.sql).read(), "release_version": a.release, "out_format": "csv",
        "include_metainfo_to_body": False}})
    jid = job["id"]
    print(f"job {jid} submitted", flush=True)
    try:
        while True:
            s = call(api, "status", {"credential": cred, "id": jid})
            if s["status"] == "error":
                raise SystemExit(f"query failed: {s.get('error')}")
            if s["status"] == "done":
                break
            print(f"  {s['status']} ...", flush=True)
            time.sleep(10)
        r = call(api, "download", {"credential": cred, "id": jid}, stream=True)
        n = 0
        with open(a.out, "wb") as f:
            while chunk := r.read(1 << 20):
                f.write(chunk)
                n += len(chunk)
        print(f"saved {a.out} ({n / 1e6:.1f} MB)")
    finally:
        try:
            call(api, "delete", {"credential": cred, "id": jid})
        except SystemExit:
            pass


if __name__ == "__main__":
    sys.exit(main())
