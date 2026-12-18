"""Exploratory Metal search of the historical Rubin cells retired on 18 Dec 2026.

    .venv/bin/python -B -m scripts.rubin.retired_348

Uses the original alert table only. Does not run a plan split or read sealed links.
"""
import json
import time
from pathlib import Path

from scripts.rubin import survey_link as S, survey_merge as M, survey_3 as R

NAME = "retired_348_dev"
HISTORICAL = 2


def save(path: Path, obj):
    with path.open("x") as f:
        json.dump(obj, f, indent=1, allow_nan=False, default=lambda x: x.item())


def follow(col, links):
    from scripts.rubin.rubin_backsearch import Detection, backsearch

    if not links:
        return []
    wanted = {int(s) for link in links for s in link["ids"]}
    rows = {int(s): i for i, s in enumerate(col["diaSourceId"]) if int(s) in wanted}
    reports = []
    for link in links:
        indices = sorted((rows[int(s)] for s in link["ids"]), key=lambda i: col["midpointMjdTai"][i])
        points = [Detection(float(col["midpointMjdTai"][i]), float(col["ra"][i]), float(col["dec"][i]),
                            0.14, str(col["day"][i])) for i in indices]
        reports.append(dict(link=link, decam=backsearch(points, device="cpu")))
    return reports


def main():
    digest = R.verify()
    old = R.read(S.PLANS / "survey_2.json")
    S.verify(old)
    patch_list = R.read(S.OUT / "patches_evaluation.json")
    if len(patch_list) != 114 or S.patches_for(HISTORICAL) != patch_list:
        raise ValueError("unexpected historical coverage")
    folder = S.OUT / NAME
    R.storage_guard(S.OUT)
    folder.mkdir(mode=0o700)
    report = dict(exploratory=True, method=digest, code=S._sha(Path(__file__)),
                  area_deg2=S.searched_area(HISTORICAL), patches=len(patch_list))
    start = time.monotonic()
    with R.isolated(S.OUT, HISTORICAL):
        for tag in ("pos", "neg"):
            col = S.candidates(HISTORICAL, negative=tag == "neg")
            report[tag] = dict(detections=len(col["ra"]))
            for i, p in enumerate(patch_list, 1):
                R.storage_guard(folder)
                row = M.run_patch(col, p, "metal", window="all", shuffles=20 if tag == "pos" else 0)
                if row["detections"] >= 10 and tag == "pos":
                    for key in ("min3", "min4"):
                        if len(row[key]["controls"]) != 20:
                            raise ValueError("incomplete controls")
                save(folder / f"patch{p['index']:05d}_{tag}.json", row)
                if i % 10 == 0 or i == len(patch_list):
                    print(tag, i, "patches in", round(time.monotonic() - start), "s", flush=True)
            for m in (3, 4):
                links = S.merged(NAME, tag, m)
                kept = [x for x in links if x["brightness_p"] >= S.P_MIN]
                result = dict(raw=len(links), kept=len(kept))
                if tag == "pos":
                    counts = [0] * 20
                    for f in folder.glob("patch*_pos.json"):
                        for j, c in enumerate(R.read(f).get(f"min{m}", {}).get("controls", [])):
                            counts[j] += c["kept"]
                    result.update(shuffles=counts, mean=sum(counts)/20)
                    if m == 4:
                        save(folder / "four_nights.json", links)
                        save(folder / "decam_records.json", follow(col, kept))
                report[tag][f"min{m}"] = result
            del col
    if digest != R.verify():
        raise ValueError("method changed")
    report["seconds"] = round(time.monotonic() - start, 1)
    save(folder / "summary.json", report)
    print(json.dumps(report))


if __name__ == "__main__":
    main()
