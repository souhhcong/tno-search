"""Retrospective paired injection check with one track per source."""

import numpy as np
from v9_accuracy import OUT, load
from v9_link import link
from v9_motion import Projection, refine_candidates
from v9_rank import save
from v9_search import ROOT, read


def benchmark(work):
    rows = [r for r in load(work) if not r["control"] and r["detected"]]
    cfg = read(work / "input.json")
    tag = cfg["tag"]
    point = cfg["config"][:2]
    c = read(work / f"candidates_wide_{tag}.json")["candidates"]
    with np.load(work / (tag + ".npz")) as z:
        for r, q in zip(
            rows,
            refine_candidates(z, point, [c[r["index"]] for r in rows]),
            strict=True,
        ):
            r["motion"] = q
    output = link(work, rows)
    clean = ROOT / ("pair_" + cfg["field"] + "_0") / "seed_0"
    clean_cfg = read(clean / "input.json")
    assert clean_cfg["config"] == cfg["config"] and not read(clean / "fakes.json")
    with (
        np.load(clean / "season/nightly.npz") as clear,
        np.load(work / "season" / (tag + ".npz")) as simulated,
    ):
        np.testing.assert_array_equal(clear["mjd"], simulated["mjd"])
    blank = link(clean, rows)
    save(OUT / (cfg["field"] + "_blank.json"), blank)
    for sign in ["positive", "negative"]:
        b = [r[sign] for r in blank if r[sign]]
        print(
            work.name, "blank", sign, len(b), sum(r["accepted"] for r in b), flush=True
        )
    truth = read(work / "fakes.json")
    with np.load(work / "season" / (tag + ".npz")) as z:
        m = Projection(z["mjd"], float(z["ref"]), point)
    for row, item in zip(rows, output, strict=True):
        f = truth[row["truth"]]
        target = m.track(np.array([f[k] for k in ("e0", "n0", "ve", "vn", "inv_d")]))
        for sign in ["positive", "negative"]:
            a = item[sign]
            if a:
                a["rms"] = float(
                    np.sqrt(
                        np.mean(
                            np.sum((m.track(np.array(a["q"])) - target) ** 2, axis=1)
                        )
                    )
                )
    save(OUT / (cfg["field"] + "_links.json"), output)
    for sign in ["positive", "negative"]:
        v = [r[sign] for r in output if r[sign]]
        good = [a for a in v if a["accepted"]]
        print(
            work.name,
            sign,
            len(v),
            len(good),
            sum(a["rms"] < 2 for a in good),
            max(a["score"] for a in v),
            flush=True,
        )


if __name__ == "__main__":
    OUT.mkdir(exist_ok=True)
    for w in sorted(ROOT.glob("pair_*/seed_20*")):
        benchmark(w)
