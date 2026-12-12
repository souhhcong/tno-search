"""Replay all previously flagged E1 tiles from unchanged nightly maps, including masked regions."""

from pathlib import Path

from v9_search import FIELDS, ROOT, read, run

if __name__ == "__main__":
    field = Path("data/field_runs/e1")
    for tile in read(field / "summary.json")["boxes_with_peaks"]:
        src = field / "tiles" / tile
        d = read(src / "done.json")
        FIELDS[tile] = (d["ra"], d["dec"], 57680.0, 57724.0, str(src / "raw"))
        name = "replay_" + tile
        if not (ROOT / name / "seed_0/evaluation_wide_nightly.json").is_file():
            run(name, tile, 0, str(src / "seed_0"))
