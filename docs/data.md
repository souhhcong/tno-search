# Image preflight and storage

## Before reading DECam images

1. Preview each raw source with `.venv/bin/python -B scripts/common/image_cache.py need PATH --dry-run`. PATH can be a tile’s raw folder of links. Include `--archive` in the preview if public archive files are needed.
2. If files must transfer, follow [the approval rules](../AGENTS.md). Agree on source, scope and maximum bytes including retries. A real `need` can restore Drive files and evict verified copies under disk pressure. Archive downloads also require `--archive`.
3. Run `need PATH` with the approved options before reading, or use `with images(PATH):` to check and pin in one step. Check expected exposures and masks against the plan. A partial folder can silently thin a map. For other surveys verify the corresponding visit manifest and required files.
4. Release pins when finished. Leave verified copies available for reuse. Never clean up an evaluation by deleting raw files manually.

## Space and pins

The project minimum is 20 GB free. The cache targets 24 GB to leave room for processing. It evicts the least recently used eligible copies after checking local and Drive manifests. Local-only images, active inputs and candidate A stay here.

- Inspect with `image_cache.py status`. Preview a larger target with `image_cache.py free 30 --dry-run` before running `free 30`.
- An undeclared project process blocks eviction. Use `image_cache.py pin PATH --pid N` to identify its inputs. Omit PATH only when it uses no images.
- Keep `data/common/drive_manifest/`. Use `image_cache.py check` to compare Drive bundles with their manifests.

## Separate backup work

An approved raw-image backup uses the rclone remote `tnodrive:tno-search` and `scripts/common/drive_bundles.py` actions `plan`, `upload` and `verify`. Avoid `data/drive_staging` during uploads. The first verified upload on 13 December covered 765 bundles, 40,607 files and 111.8 GB. New files in an already manifested CCD folder can remain local because upload skips that bundle.

Drive retains the old bundle names. Restore through the cache, which uses [the path mapping](../scripts/common/data_layout.json). For example, `field_runs/x3/raw/S12.tar` maps to CCD S12 under `data/common/field_runs/x3/raw`.

## Layout

`data/` is grouped like `scripts/`: `common/` (images in `field_runs` and `s2_raw`, the image cache, Drive manifests, `decam_recent`), `decam_multi_season/` (`bench`, `multiseason*`), `decam_single_season/` (`v2`–`v10_3`, `overnight`, `cross_season`, `s1_blind`, `candidate_a`, ...), `rubin/`, `planet_x2/` (`hsc`, `band_coverage`), `kbmod_compare/`, `outreach/`, `surveys/` (other teams' lists) and `attic/` (ZTF, Milky Way and Planet Nine region work). The folders were regrouped on 16 December 2026; `scripts/common/data_layout.json` maps each old folder to its new place.
