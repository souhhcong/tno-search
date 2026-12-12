"""Summarize the strict V9 experiment without disclosing positions."""

from pathlib import Path

import numpy as np
from astropy.coordinates import SkyCoord
from v5.measure import frame
from v9_rank import morphology, paths, rank, sample, save
from v9_search import ROOT, read, suite


def outer_check(tile, arm, selected, candidates):
    """Use the five other 2016 nights only after ranking. Never optimize here."""
    keep = [r for r in selected if not r["extended"]]
    if not keep:
        return []
    root = (
        Path("data/v6/e1_epochs")
        if tile == "t+00+00"
        else Path("data/e1_followup") / tile
    )
    point = read(arm / "input.json")["config"][:2]
    w = frame(point)
    q = []
    for r in keep:
        c = candidates[r["index"]]
        e, n = w.world_to_pixel_values(c["ra"], c["dec"])
        q.append([float(e), float(n), c["v_e"], c["v_n"], 1 / c["dist_au"]])
    with np.load(root / "seed_0/nightly.npz") as z:
        assert (
            np.all((z["mjd"] < 57680) | (z["mjd"] > 57724))
            and float(z["ref"]) == 57702.0
        )
        tr = paths(np.array(q), z["mjd"], float(z["ref"]), point)
        stamps = sample(z, tr, np.ones(len(q)), True)
    rows = []
    for r, s in zip(keep, stamps):
        sn = s[np.isfinite(s[:, 0]), 0]
        rows.append(
            {
                "tile": tile,
                "index": r["index"],
                "rank": r["rank"],
                "priority": r["priority"],
                "score": r["score"],
                "nights": len(sn),
                "outer_extended": morphology(s)[1],
                "outer_snr": [float(v) if np.isfinite(v) else None for v in s[:, 0]],
                "outer_capped": float(np.clip(sn, -4, 4).sum() / np.sqrt(len(sn)))
                if len(sn) >= 3
                else None,
            }
        )
    return rows


def summarize():
    summary = {}
    for arm in ("old", "new", "strict"):
        files = (
            list(ROOT.glob("e1_*/seed_*/evaluation*.json"))
            if arm == "strict"
            else list(Path("data/v9/speed").glob(f"t*/{arm}/seed_*/evaluation*.json"))
        )
        data = [read(f) for f in files]
        recovered = [r for d in data for r in d["recovery"]]
        assert len(recovered) == 600
        summary[arm] = {
            "injected": len(recovered),
            "recovered": sum(r["recovered"] for r in recovered),
            "tracks": sum(r["track_recovered"] for r in recovered),
            "other": sum(len(d["candidates"]) for d in data),
        }
    observed = []
    for name, field, seed, _ in suite():
        if not field.startswith("t"):
            arm = ROOT / name / f"seed_{seed}"
            ev = read(next(arm.glob("evaluation*.json")))
            observed.append(
                {
                    "field": field,
                    "seed": seed,
                    "injected": len(ev["recovery"]),
                    "tracks": sum(r["track_recovered"] for r in ev["recovery"]),
                    "recovered": sum(r["recovered"] for r in ev["recovery"]),
                    "other": len(ev["candidates"]),
                }
            )
    summary["fresh"] = observed
    replay = []
    review = []
    for tile in read(Path("data/field_runs/e1/summary.json"))["boxes_with_peaks"]:
        original = Path("data/field_runs/e1/tiles") / tile / "seed_0"
        arm = ROOT / ("replay_" + tile) / "seed_0"
        old = read(original / "evaluation_wide_nightly.json")["candidates"]
        new = read(arm / "candidates_wide_nightly.json")["candidates"]
        selected = rank(arm, ROOT / "model.json")
        review.extend(outer_check(tile, arm, selected, new))
        matches = 0
        for point in old:
            if selected:
                targets = [new[r["index"]] for r in selected]
                c = SkyCoord(point["ra"], point["dec"], unit="deg")
                coords = SkyCoord(
                    [t["ra"] for t in targets], [t["dec"] for t in targets], unit="deg"
                )
                matches += int(np.min(coords.separation(c).arcsec) < 2)
        replay.append(
            {
                "tile": tile,
                "previous": len(old),
                "above": len(selected),
                "same_reference": matches,
                "extended": sum(r["extended"] for r in selected),
                "priority": sum(r["priority"] for r in selected),
            }
        )
    summary["tiles"] = replay
    summary["replay"] = {
        k: sum(r[k] for r in replay)
        for k in ("previous", "above", "same_reference", "extended", "priority")
    }
    save(ROOT / "summary.json", summary)
    save(ROOT / "review.json", sorted(review, key=lambda r: -r["rank"]))
    print(summary["replay"])


if __name__ == "__main__":
    summarize()
