"""Audit v26 and v27 development searches. Median paired wall speed is separate from total speed."""
from __future__ import annotations

import argparse
import json

from v25_report import audit
from v26_bench import ARMS


def evaluate(run, experiment="v26_search", arms=ARMS):
    import v24_dev as dev

    result = audit(run, experiment=experiment, variants=arms)
    root = dev.OUT.parent / experiment / run
    if json.loads((root / "settings.json").read_text()) != arms:
        raise ValueError("different development configuration")
    data = json.loads((root / "report.json").read_text())["variants"]
    for name, values in result["summary"].items():
        if name == "base":
            continue
        pair = data[name]["vs_base"]
        tiles = result["tiles"].values()
        for key in ("lost", "gained"):
            if pair[key] != sum(t[name]["paired"][key] for t in tiles):
                raise ValueError(f"inconsistent {key} counts")
        values.update(paired=pair, total_speedup=data["base"]["seconds"]/values["seconds"],
                      recovery_pass=pair["new"] >= .98*pair["base"] and pair["p_worse"] >= .05,
                      sky_pass=all(t[name]["sky_above"] <= t["base"]["sky_above"]+1 for t in tiles),
                      speed_pass=values["median_speedup"] >= 5.)
    return result


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("run", help="timestamp folder in this experiment")
    parser.add_argument("--experiment", choices=("v26_search", "v27_bands", "v27_near", "v28_radial", "v28_near"), default="v26_search")
    args = parser.parse_args()
    arms = ARMS
    if args.experiment.startswith("v27"):
        from v27_bands import ARMS as arms
    elif args.experiment.startswith("v28"):
        from v28_radial import ARMS as arms
    print(json.dumps(evaluate(args.run, args.experiment, arms), indent=2, allow_nan=False))
