"""Audit the local C1 run and combine its measured stage times with the download log."""
import argparse
import json
from pathlib import Path

from PIL import Image

from metrics import BOX_AREA_DEG2, far_threshold


def read(path):
    return json.loads(path.read_text())


def require(ok, label):
    if not ok:
        raise ValueError(label)


def audit(run):
    tiles = {r["tile"] for r in read(run/"tiles.json") if r["field"]=="c1"}
    timing = read(run/"timing.json")
    require(len(tiles)==118 and tiles==set(timing["tiles"]), "tile registry mismatch")
    strips = timing["strips"]
    for name in ("2016","15_17"):
        jobs = [s for s in strips if s["layer"]==name]
        require([s["strip"] for s in jobs]==list(range(len(jobs))) and jobs, name)
        require(all(a["core"][1]==b["core"][0] for a,b in zip(jobs,jobs[1:])),name)
    leads, early, controls, area = [], 0, 0, 0.
    for t, stat in timing["tiles"].items():
        row = read(run/f"{t}.json")
        require((row["tile"],row["field"])==(t,"c1"), t)
        for name, layer in zip(("2016","15_17"),stat["layers"],strict=True):
            require(layer["covered"]>0 and layer["nights"]==row["nights"][name]>0,
                    f"{t} {name} metadata")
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
            with Image.open(run/"cutouts"/f"c1_{t}_{i}.png") as image:
                image.verify()
            leads.append(dict(c, tile=t, field="c1", cutoff=cutoff))
        controls += n
        early += n<31
        area += a
    events = [json.loads(s) for s in (run.parent/"times.jsonl").read_text().splitlines()]
    start,transfer,end = events[-3:]
    require([s["event"] for s in (start,transfer,end)]==["start","transfer","transfer_end"]
            and end["rc"]==0 and end["missing"]==0,"download status")
    download = json.loads((run.parent/"transfer.log").read_text().splitlines()[-1])
    require(download["ok"] and download["arrived"]==112 and not download["failed"]
            and download["archive_bytes"]<=25_000_000_000,"incomplete download")
    wall = timing["wall_s"]
    stages = dict(setup=timing["setup_s"], strips=sum(s["seconds"] for s in strips))
    for k in ("assemble_s","mask_s","search_s","post_s"):
        stages[k] = sum(s[k] for s in timing["tiles"].values())
    stages["other"] = wall-sum(stages.values())
    summary = dict(tiles=len(tiles), strips=len(strips), peak_strip_GB=timing["peak_strip_bytes"]/1e9,
                   wall_s=wall,local_s=timing["local_s"],stages_s=stages,controls=controls,
                   early=early,area_deg2=area,leads=len(leads),nominal_false_alarms=area*5,
                   cache_s=transfer["t"]-start["t"],transfer_s=end["t"]-transfer["t"],
                   archive_GB=download["archive_bytes"]/1e9,active_s=end["t"]-start["t"]+timing["local_s"])
    for name, data in (("leads",sorted(leads,key=lambda c:-c["score"])), ("summary",summary)):
        (run/f"{name}.json").write_text(json.dumps(data,indent=2,allow_nan=False)+"\n")
    return summary


if __name__=="__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("run", type=Path)
    args = parser.parse_args()
    print(json.dumps(audit(args.run.resolve()),indent=2))

