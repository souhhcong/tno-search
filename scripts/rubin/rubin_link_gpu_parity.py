"""Does rubin_link_gpu give the same links as rubin_link? Development sky and synthetic patches only.

    .venv/bin/python -B -m scripts.rubin.rubin_link_gpu_parity

For each case, every window of fink_fields.windows is linked by both, and the yielded (seed ids, refit ids, refit
state, chi) are compared as sets. Writes data/rubin/survey_link/gpu_parity.json.

rubin_link's own links are saved in data/rubin/survey_link/gpu_parity_cpu.json with a fingerprint of rubin_link.py
and of the input detections (the synthetic case has a fixed seed), so the slow CPU side runs again only when one of
them changes. Delete that file to force a fresh CPU run.
"""
from __future__ import annotations

import hashlib
import json
import time
from pathlib import Path

import numpy as np

from scripts.rubin import survey_link as S


def links(nights, device: str, min_nights: int, near: bool):
    from scripts.rubin.fink_fields import windows

    if device == "metal":
        from scripts.rubin.rubin_link_gpu import link
    else:
        from scripts.rubin.rubin_link import link
    out = []
    start = time.time()
    for early, late in windows(nights):
        if len(early) < min_nights:
            continue
        try:
            for seed, best in link(early, late or [], device=device, min_nights=min_nights, near=near):
                out.append((tuple(seed.ids), tuple(best.ids), tuple(np.round(best.state, 12)), round(best.chi, 9)))
        except ValueError:
            continue
    return out, time.time() - start


def fingerprint(nights) -> str:
    """SHA-256 of rubin_link.py and of every detection given to the linker. A saved CPU result is reused only
    while both are unchanged."""
    h = hashlib.sha256((Path(__file__).parent / "rubin_link.py").read_bytes())
    for n in nights:
        for a in (n.xy, n.t, n.earth, n.ids):
            h.update(np.ascontiguousarray(a).tobytes())
    return h.hexdigest()


def patch_nights(col, p):
    idx = S.patch_rows(col, p["ra"], p["dec"])
    c = {k: v[idx] for k, v in col.items()}
    return S.build_nights(c["ra"], c["dec"], c["midpointMjdTai"], c["day"], c["diaSourceId"], p["ra"], p["dec"])[0]


def make_cases() -> list:
    """(name, nights, near) for every parity case."""
    from scripts.rubin import survey_bench as B

    plist = {p["index"]: p for p in json.loads((S.OUT / "patches_development.json").read_text())}
    fakes = json.loads((S.OUT / "development" / "fakes600.json").read_text())["rows"]
    known = json.loads((S.OUT / "development" / "known.json").read_text())["rows"]
    cases = []
    col = S.candidates(0, negative=False, fakes=fakes)
    for i in (1098, 1003, 1100, 1202, 1306, 1410, 1514, 1622):
        cases.append((f"dev {i} + injections", patch_nights(col, plist[i]), False))
    colk = S.candidates(0, negative=False, fakes=known)
    for i in (1102, 1308, 1410, 1514):
        cases.append((f"dev {i} + known TNOs", patch_nights(colk, plist[i]), True))
    r0, d0, mjd, day = B.cadence(1768)
    rng = np.random.default_rng(np.random.SeedSequence([S.SEED, 1768, 7]))
    ra, dec, m, d, ids = B.synthetic(r0, d0, mjd, day, 0.05, rng)
    syn = S.build_nights(ra, dec, m, d, ids, r0, d0)[0]
    cases += [("synthetic 1768 at 5%", syn, False), ("synthetic 1768 at 5%", syn, True)]
    return cases


def main() -> None:
    cases = make_cases()
    rows = []
    cache_path = S.OUT / "gpu_parity_cpu.json"  # rubin_link's own links; it does not change, so they are kept
    cache = json.loads(cache_path.read_text()) if cache_path.exists() else {}
    for name, nights, near in cases:
        for mn in (3, 4):
            key = f"{name} | near={near} | min{mn}"
            stamp = fingerprint(nights)
            if cache.get(key, {}).get("inputs") != stamp:
                got, took = links(nights, "cpu", mn, near)
                cache[key] = dict(links=got, seconds=took, inputs=stamp)
                cache_path.write_text(json.dumps(cache))
            a = sorted(tuple(tuple(x) if isinstance(x, list) else x for x in l) for l in cache[key]["links"])
            ta = cache[key]["seconds"]
            b, tb = links(nights, "metal", mn, near)
            same = a == sorted(b)
            rows.append(dict(case=name, band="25-180 AU" if near else "180-2000 AU", min_nights=mn, links=len(a),
                             gpu_links=len(b), identical=same, cpu_s=round(ta, 2), gpu_s=round(tb, 2)))
            print(rows[-1], flush=True)
    (S.OUT / "gpu_parity.json").write_text(json.dumps(rows, indent=1))
    bad = [r for r in rows if not r["identical"]]
    print("ALL IDENTICAL" if not bad else f"{len(bad)} cases differ")


if __name__ == "__main__":
    main()
