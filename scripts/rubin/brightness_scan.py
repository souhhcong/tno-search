"""Score brightness rules with different colour allowances (brightness.TAUS) on development sky (exploratory).

    .venv/bin/python -B -m scripts.rubin.brightness_scan [--variant merge_win_audit_dev]

For each tau: shuffle links per run and negatives kept (chance links), real links kept, and counts of clean
injected and known links kept, for TNO colours and each planet colour set. Needs the pos step rerun with link ids
in the controls (survey_merge run --step pos --force). Writes <variant>/brightness_scan.json.
"""
from __future__ import annotations

import argparse
import json
import math

from scripts.rubin import survey_link as S
from scripts.rubin import survey_merge as M
from scripts.rubin.brightness import TAUS, colour_p


def photometry(variant, tag):
    col, patches = M.step_input(tag)
    expected = {f"patch{p['index']:05d}_{tag}.json" for p in patches}
    actual = {f.name for f in (S.OUT / variant).glob(f"patch*_{tag}.json")}
    if actual != expected:
        raise ValueError(f"{tag}: patch set differs by {len(actual ^ expected)} files")
    pos = {int(i): k for k, i in enumerate(col["diaSourceId"])}

    def p(ids, tau):
        k = [pos[int(i)] for i in ids]
        return colour_p(col["psfFlux"][k], col["psfFluxErr"][k], col["band"][k], tau)
    return p


def clean_sample(variant, tag):
    """Use the same best link per eligible object as score and score_hard."""
    if tag == "known":
        name = "known"
    elif tag == "inj600":
        name = "fakes600"
    else:
        name = tag.replace("inj600h", "fakes600_hard")
    truth = json.loads((M.OUTDIR / f"{name}.json").read_text())["truth"]
    eligible = {o["obj"] for o in truth if o["best_window"] >= 4}
    best = {}
    for x in S.merged(variant, tag, 4):
        if len(x["fakes"]) == 1 and x["fakes"][0] in eligible:
            best.setdefault(x["fakes"][0], x["ids"])
    return list(best.values())


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--variant", default="merge_win_audit_dev", choices=tuple(M.VARIANTS))
    v = ap.parse_args().variant
    rep = dict(variant=v, p_min=S.P_MIN, taus=[str(t) for t in TAUS], rows={})
    pp = photometry(v, "pos")
    for m in (3, 4):
        runs, links = 0, []
        for f in sorted((S.OUT / v).glob("patch*_pos.json")):
            patch = json.loads(f.read_text())
            if patch["detections"] < 10:
                continue
            c = patch[f"min{m}"]["controls"]
            if len(c) != M.STEPS["pos"]["shuffles"] or any("ids" not in run for run in c):
                raise SystemExit(f"{f} has no control ids: rerun the pos step with --force")
            runs = max(runs, len(c))
            links += [ids for run in c for ids in run["ids"]]
        rep["rows"][f"shuffle links per run, {m}+ nights"] = {str(t): round(sum(pp(i, t) >= S.P_MIN for i in links) / runs, 2)
                                                              for t in TAUS}
        real = [x["ids"] for x in S.merged(v, "pos", m)]
        rep["rows"][f"real links, {m}+ nights"] = {str(t): sum(pp(i, t) >= S.P_MIN for i in real) for t in TAUS}
    del pp
    pn = photometry(v, "neg")
    for m in (3, 4):
        sel = [x["ids"] for x in S.merged(v, "neg", m)]
        rep["rows"][f"negatives, {m}+ nights"] = {str(t): sum(pn(i, t) >= S.P_MIN for i in sel) for t in TAUS}
    del pn
    for tag in ("known", "inj600", *M.EXTRA):
        if tag in M.EXTRA and not any((S.OUT / v).glob(f"patch*_{tag}.json")):
            continue
        good = clean_sample(v, tag)
        if not good:
            raise ValueError(f"{tag}: no eligible clean four-night links")
        pi = photometry(v, tag)
        rep["rows"][f"{tag} objects kept (of {len(good)})"] = {
            str(t): sum(int(pi(i, t) >= S.P_MIN) for i in good) for t in TAUS}
        del pi
    (S.OUT / v / "brightness_scan.json").write_text(json.dumps(rep, indent=1))
    w = max(len(k) for k in rep["rows"])
    print(f"{'tau (mag)':<{w}} " + " ".join(f"{('inf' if math.isinf(t) else t):>7}" for t in TAUS))
    for k, row in rep["rows"].items():
        print(f"{k:<{w}} " + " ".join(f"{row[str(t)]:>7}" for t in TAUS))


if __name__ == "__main__":
    main()
