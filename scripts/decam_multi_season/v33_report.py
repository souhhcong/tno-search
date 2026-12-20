"""Audit a finished C2 stream against the map-only run and historical v27 timings."""
import argparse
import json
from pathlib import Path

from astropy.coordinates import SkyCoord
from PIL import Image

from metrics import BOX_AREA_DEG2, far_threshold


def read(path):
    return json.loads(path.read_text())


def require(ok, label):
    if not ok:
        raise ValueError(label)


def audit(run, blocks):
    home = run.parents[2]
    prior = home/"multiseason_v27"
    ref = read(prior/"c2_audit.json")
    previous = read(prior/"c2_report.json")
    tiles = {r["tile"] for r in read(home/"multiseason_v17/tiles.json") if r["field"]=="c2"}
    timing = read(run/"timing.json")
    maps = read(blocks)["layers"]
    require(len(tiles)==118 and tiles==set(timing["tiles"]), "tile registry mismatch")
    require(ref["completed"]==118 and not ref["issues"] and len(previous)==ref["detections"], "invalid baseline")
    strips = timing["strips"]
    require(sorted((s["layer"], s["strip"]) for s in strips)==sorted(
        (name,i) for name,n in (("2016",16),("15_17",20)) for i in range(n)), "strip schedule")
    leads, early, controls, area = [], 0, 0, 0.
    for t, stat in timing["tiles"].items():
        row = read(run/f"{t}.json")
        require((row["tile"],row["field"])==(t,"c2"), t)
        for name, layer in zip(("2016","15_17"),stat["layers"],strict=True):
            other = maps[name]["tiles"][t]
            require(all(layer[k]==other[k] for k in ("covered","nights","origin","strips","empty_rows"))
                    and layer["nights"]==row["nights"][name], f"{t} {name} metadata")
        n = len(row["controls"])
        require(0<n<=31 and n==row["controls_run"]==stat["controls_run"]
                and row["early_stopped"]==stat["early_stopped"]==(n<31), f"{t} controls")
        a = BOX_AREA_DEG2*row["covered"]
        scores = [s for order in row["controls"] for s in order]
        threshold = far_threshold(scores, 31*a, 5.)[0]
        bound, cutoff = row["cutoff_lower_bound"], row["cutoff"]
        if n<31:
            require(cutoff is None and bound>=row["best"] and not row["found"], f"{t} early stop")
        else:
            require(bound is None and cutoff is not None, f"{t} full search")
        # Control logs retain the top 12 per run rounded to 0.001. The required rank is at most five.
        require(abs(threshold-(bound if n<31 else cutoff))<=.000501, f"{t} cutoff")
        for i,c in enumerate(row["found"]):
            require(c["score"]>cutoff, f"{t} score")
            with Image.open(run/"cutouts"/f"c2_{t}_{i}.png") as image:
                image.verify()
            leads.append(dict(c, tile=t, field="c2", cutoff=cutoff))
        controls += n
        early += n<31
        area += a
    def sky(rows):
        return SkyCoord([c["ra"] for c in rows], [c["dec"] for c in rows], unit="deg")
    matched = previous_matched = 0
    if leads and previous:
        distances = sky(leads)[:,None].separation(sky(previous)).arcsec
        matched = int((distances.min(axis=1)<2).sum())
        previous_matched = int((distances.min(axis=0)<2).sum())
    wall = timing["wall_s"]
    stages = dict(setup=timing["setup_s"], strips=sum(s["seconds"] for s in strips))
    for k in ("assemble_s","mask_s","search_s","post_s"):
        stages[k] = sum(s[k] for s in timing["tiles"].values())
    stages["other"] = wall-sum(stages.values())
    summary = dict(tiles=len(tiles), strips=len(strips), peak_strip_GB=timing["peak_strip_bytes"]/1e9,
                   wall_s=wall, stages_s=stages, previous_wall_s=ref["wall_seconds"],
                   historical_speedup=ref["wall_seconds"]/wall, controls=controls,
                   previous_controls=ref["controls"], early=early, area_deg2=area, leads=len(leads),
                   previous_leads=len(previous), within_2arcsec=matched, previous_within_2arcsec=previous_matched)
    for name, data in (("leads",sorted(leads,key=lambda c:-c["score"])), ("summary",summary)):
        (run/f"{name}.json").write_text(json.dumps(data,indent=2,allow_nan=False)+"\n")
    return summary


if __name__=="__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("run", type=Path)
    parser.add_argument("blocks", type=Path)
    args = parser.parse_args()
    print(json.dumps(audit(args.run.resolve(),args.blocks),indent=2))
