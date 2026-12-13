import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import tarfile

import drive_bundles as d


def test_only_public_images_are_bundled(tmp_path):
    names = [
        "data/v2/x1/raw/c4d_160930_014119_S12_img.fits",
        "data/v2/x1/raw/c4d_160930_014119_S12_dqm.fits",
        "data/v2/x1/raw/c4d_160930_014119_N4_img.fits",
        "data/bulge/c4d_190801_230717_img.fits",
        "data/candidate_a/august/c4d_160930_014119_S12_img.fits",
        "data/v2/x1/raw/plan.json",
        "data/v2/x1/cutout.fits",
    ]
    for n in names:
        (tmp_path / n).parent.mkdir(parents=True, exist_ok=True)
        (tmp_path / n).write_bytes(n.encode())
    (tmp_path / "data/link").mkdir()
    (tmp_path / "data/link/c4d_160930_014119_S12_img.fits").symlink_to(tmp_path / names[0])
    found = d.find_bundles(tmp_path)
    assert {k: len(v) for k, v in found.items()} == {
        "v2/x1/raw/S12.tar": 2, "v2/x1/raw/N4.tar": 1, "bulge/all.tar": 1}


def test_bundle_restores_identical_files(tmp_path):
    rel = "data/a/c4d_160930_014119_S12_img.fits"
    (tmp_path / "data/a").mkdir(parents=True)
    (tmp_path / rel).write_bytes(b"pixels" * 1000)
    tar = tmp_path / "out/S12.tar"
    info = d.build(tmp_path, [rel], tar)
    with tarfile.open(tar) as t:
        t.extractall(tmp_path / "back", filter="data")
    assert (tmp_path / "back" / rel).read_bytes() == (tmp_path / rel).read_bytes()
    assert list(info["files"]) == [rel] and info["md5"] == d.digest(tar, "md5")
