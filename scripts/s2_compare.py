"""Summarise paired injection runs on the same nightly maps."""
import argparse
import json
from pathlib import Path
from statistics import median


def compare(maps, modes=("refined", "wide")):
    def load(mode):
        return json.loads(maps.with_name(f"evaluation_{mode}_{maps.stem}.json").read_text())

    first, second = map(load, modes)
    paired = list(zip(first["recovery"], second["recovery"], strict=True))
    if any((a["mag"], a["dist_au"]) != (b["mag"], b["dist_au"]) for a, b in paired):
        raise ValueError("Mismatched injection lists")
    common = [(a, b) for a, b in paired if a["recovered"] and b["recovered"]]
    report = dict(maps=str(maps), injections=len(paired), common=len(common))
    for i, (mode, result) in enumerate(zip(modes, (first, second))):
        errors = [pair[i]["best_track_rms_arcsec"] for pair in common]
        fitted = [pair[i].get("fitted_rms_arcsec") for pair in common]
        report[mode] = dict(
            common_fitted_median_rms_arcsec=median(fitted) if fitted and None not in fitted else None,
            recovered=sum(r["recovered"] for r in result["recovery"]),
            track_recovered=sum(r["track_recovered"] for r in result["recovery"]),
            threshold=result["threshold"],
            unmatched=len(result["candidates"]),
            common_median_rms_arcsec=median(errors) if errors else None,
        )
    return report


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("maps", type=Path, nargs="+")
    parser.add_argument("--dense", action="store_true", help="compare capped and refined modes")
    args = parser.parse_args()
    modes = ("capped", "refined") if args.dense else ("refined", "wide")
    prefix = "comparison" if args.dense else "comparison_wide"
    for path in args.maps:
        report = json.dumps(compare(path, modes), indent=2)
        print(report)
        path.with_name(f"{prefix}_{path.stem}.json").write_text(report+"\n")
