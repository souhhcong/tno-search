# Images: this Mac, Google Drive and the archive

## Layout

`data/` is grouped like `scripts/`: `common/` (images in `field_runs` and `s2_raw`, the image cache, Drive manifests, `decam_recent`), `decam_multi_season/` (`bench`, `multiseason*`), `decam_single_season/` (`v2`–`v10_3`, `overnight`, `cross_season`, `s1_blind`, `candidate_a`, ...), `rubin/`, `planet_x2/` (`hsc`, `band_coverage`), `kbmod_compare/`, `outreach/`, `surveys/` (other teams' lists) and `attic/` (ZTF, Milky Way and Planet Nine region work). The folders were regrouped on 16 December 2026; `scripts/common/data_layout.json` maps each old folder to its new place.

## Data on Google Drive

Raw public images go to the user's SOUHHCONG Google Drive, through the rclone remote `tnodrive`, in the folder `tno-search`. Each bundle holds one CCD from one folder: `data/common/field_runs/x3/raw` CCD S12 is `field_runs/x3/raw/S12.tar`.

```sh
.venv/bin/python -B scripts/common/drive_bundles.py plan     # list bundles
.venv/bin/python -B scripts/common/drive_bundles.py upload   # resumable
.venv/bin/python -B scripts/common/drive_bundles.py verify   # compare all bundles with Drive
```

Drive keeps the bundle names from before the regroup. Use `image_cache.py need` to get images back: it puts them in the new folders. By hand, a tar uploaded before 16 December 2026 restores to the old path, so move the files afterwards (`data_layout.json` says where):

```sh
rclone copy tnodrive:tno-search/field_runs/x3/raw/S12.tar data/drive_staging/
tar -xf data/drive_staging/S12.tar
```

- The first upload (765 bundles, 40,607 files, 111.8 GB) finished and every bundle matched Drive on 13 December 2026. Images downloaded later, such as `data/decam_single_season/overnight/seasons/s2/raw`, are not on Drive yet. Run `upload` again once those downloads finish, then `verify`. Do not use `data/drive_staging` while an upload is running.
- `data/common/drive_manifest/` holds the checksums. Keep it.
- **Delete local images only through `scripts/common/image_cache.py`.** The user approved this on 13 December 2026: when the disk is full, images that are already on Drive may go without asking. Any other deletion still needs an explicit yes.
- If rclone says the sign-in has expired, the user must sign in again.

## The disk is a cache

Images are looked up on this Mac, then on Drive, then in the public archive. The cache only reads Drive and the archive.

```sh
.venv/bin/python -B scripts/common/image_cache.py status             # what is here, on Drive and in use
.venv/bin/python -B scripts/common/image_cache.py need PATH          # bring images back from Drive
.venv/bin/python -B scripts/common/image_cache.py need PATH --archive  # also download from the archive
.venv/bin/python -B scripts/common/image_cache.py free 30            # make sure 30 GB are free
.venv/bin/python -B scripts/common/image_cache.py check              # compare all Drive copies with their manifests
```

- **Run `need` before reading images**, or use `with images(PATH):` in a script, which also keeps them here until the block ends. PATH can be a tile's `raw` folder of links. Some older code uses whatever files it finds, so missing images can thin out a map without an error.
- Images are deleted only when less than 24 GB would stay free, oldest use first, and only as many as needed. Each Drive copy and each local file is checked against its manifest first.
- Images that are only on this Mac, `data/decam_single_season/candidate_a`, and images in use are never deleted.
- Nothing is deleted while another Python program runs in this project without saying which images it uses. Declare it with `image_cache.py pin PATH --pid N`, or without a PATH if it uses none.
- Older scripts do not call the cache, so it cannot step in when they fill the disk. Run `free` before starting them.
- `--archive` is needed for every archive download. Still ask the user before a large one.
- New archive images stay on this Mac until `drive_bundles.py upload` copies them, which is a separate step. `upload` skips a CCD that already has a manifest, so new exposures added to an existing folder are not uploaded yet. The cache keeps them.

Tests: `.venv/bin/python -B -m unittest scripts/common/test_image_cache.py`

Research on other archives and surveys moved to [surveys.md](surveys.md); Rubin alert work moved to [rubin.md](rubin.md) (16 December 2026).
