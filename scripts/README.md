# Which scripts are live

Paths are relative to `scripts/`. Run everything from the project root with `.venv/bin/python -B`.

## Layout

Code and data are grouped by the work they belong to. `data/` has the same groups.

| Folder | What is in it |
|---|---|
| `common/` | used by several kinds of work: image cache and Drive, downloads, map building (`v10_*`, `v16_*`, `v9/code/`), fakes (`orbits.py`, `psf_stamps.py`), known-object lookups, the refactor tool |
| `decam_multi_season/` | the multi-season DECam detector (`v11`–`v18`), its harness, plans, night searches and follow-ups |
| `decam_single_season/` | the earlier one-season DECam searches (`v2`–`v9`, `overnight/`, cross-season, MPC tracklets) |
| `rubin/` | Rubin alerts: linking, orbits, and checks in DECam ([docs/rubin.md](../docs/rubin.md)) |
| `planet_x2/` | HSC-SSP and survey coverage of Planet X2's band ([docs/hsc-deep-plan.md](../docs/hsc-deep-plan.md)) |
| `kbmod_compare/` | the KBMOD comparison |
| `outreach/` | summaries for other teams (not in git: it holds unpublished candidates) |
| `attic/` | scripts nothing live uses ([attic/README.md](attic/README.md)) |

The top level holds `status.py`, `check.py`, `codepaths.py` and their tests. In `data/`, `data/common/` holds the images (`field_runs`, `s2_raw`), the image cache and the Drive manifests, and `data/surveys/` holds other teams' lists.

**Imports.** A script finds modules in any group through `codepaths.py`. Start a new script with:

```python
import sys
from pathlib import Path
sys.path.insert(0, str(next(p for p in Path(__file__).resolve().parents if p.name == "scripts")))
import codepaths; codepaths.add()  # noqa: E401,E402
```

Module names are unique across the groups, so `import tile5` or `from v17_search import V17Config` works from anywhere. `decam_multi_season` is also a package (`from decam_multi_season import tile5`). Tests sit next to their code and `check.py` finds them in every group.

**Moving or renaming.** Use `common/refactor.py`, not `git mv`. It rewrites imports, paths and `sys.path` lines and then checks that every import still loads the same file. For `data/` folders it also retargets links and the paths stored in data files (see its docstring).

## Routine checks

| Task | Script |
|---|---|
| See what is running, free disk and what passed | `status.py` |
| Run the quick tests (CPU, about 10 s) | `check.py`; `--gpu` and `--all` only when no job runs |
| Restore or free images | `common/image_cache.py`, `common/drive_bundles.py` ([docs/data.md](../docs/data.md)) |

## The detector loop

See the [experiment protocol](../docs/experiments.md) for development tiles, inventory, preflight and read-only rescoring.

| Task | Script |
|---|---|
| Reproduce legacy Sun-only E1 benchmarks | `decam_multi_season/tile5.py --tile e1_kbo`, `decam_multi_season/v17_bench.py` (`PRESETS`) |
| Tune `v18` on E1 with gravity and light time | `decam_multi_season/v18_bench.py` |
| Validate or evaluate a version | `decam_multi_season/harness.py` with a plan from `decam_multi_season/plans/` |
| Search real sky | `decam_multi_season/multiseason_search_v17.py`; `multiseason_search_v18.py` for the five-season tiles |
| Follow up detections on unused images | `decam_multi_season/fresh_images.py`, `unused_images.py`; `fresh_v18.py` for the v18 lead (local images only) |
| Check unused 2016 nights on the tuning tile | `decam_multi_season/more16_fetch.py`, `more16_check.py` |
| Check long paths against real KBOs and full gravity | `decam_multi_season/path_check.py` (orbits), `kbo_images.py` (images), `test_kbo_paths.py` |
| Compare with KBMOD on the tuning tile | `kbmod_compare/kbmod_bench.py` (local), `kbmod_compare/kbmod_modal.py` (Modal GPU) |

## The current detector (v17, and v18 on top of it)

All in `decam_multi_season/` unless a folder is given.

| File | Job |
|---|---|
| `v17_search.py` | the search, its settings (`V17Config`) and the orbit linker |
| `v17_gpu.py`, `v17_metal.*` | the GPU scan |
| `v17_clean.py`, `v17_kernel.c` | masks fixed residuals such as star halos |
| `v17_bench.py` | named settings (`PRESETS`) and the tuning runs |
| `v18_search.py`, `v18_gpu.py`, `v18_link.metal`, `v18_kernel.c` | `v18`: adds motion toward or away from us |
| `v13_multiseason.py`, `v13_gpu.py` | older, but v17 uses `SeasonLayer` and other parts of them |
| `common/v16_process.py`, `common/v10_process.py` | turn raw images into nightly maps |
| `prepare.py`, `common/orbits.py`, `common/psf_stamps.py` | make fakes and put them in the raw images ([docs/fakes.md](../docs/fakes.md)) |
| `controls.py`, `metrics.py` | shuffled controls, cutoffs and depths |

## Planet X2 and other surveys (`planet_x2/`)

| Task | Script |
|---|---|
| HSC-SSP: one SQL query (`--site ssp` or `--site la`, account from the macOS Keychain item `hsc-ssp` / `hsc-la`) | `ssp_query.py` |
| HSC-SSP: download PDR3 CORR files from a frames CSV (keeps the 20 GB reserve) | `ssp_fetch.py` |
| HSC-SSP: frozen test of the four X detections (`plan`, `fetch`, `selftest`, `run`; rule in `data/planet_x2/hsc/ssp/freeze.json`) | `ssp_test.py` |
| HSC-SSP bright-mode search for Planet X2 ([docs/hsc-deep-plan.md](../docs/hsc-deep-plan.md)) | `ssp_bright.py` |
| Known distant objects on HSC-SSP frames, as stand-ins for Planet X2 | `known_slow.py`, `known_eph.py`, `known_fetch.py`, `known_test.py` |
| Survey coverage of Planet X2's band, expected depth, share excluded by other searches | `band_map.py`, `band_coverage.py`, `decam_stack_depth.py`, `x2_exclusion.py` |
| Old MPC tracklets against one-night candidates | `decam_single_season/itf_search.py`, `itf_past.py` |

## Rubin alerts (`rubin/`; a feasibility question, still open)

| Task | Script |
|---|---|
| Rubin alerts and known objects | `rubin_*.py` |
| Confirm a Rubin orbit in DECam (stage 1, tuning tile) | `rubin_decam.py` |
| Where DECam imaged the sky in 2024–2025 (records only) | `common/decam_recent.py` |
| Rubin alerts along the ecliptic, linked, and back-searched in DECam records | `fink_fields.py`, `rubin_backsearch.py` |
| One Rubin link checked in DECam images: region, CCD download, search with fakes, older template, older epochs | `rubin_check.py`, `rubin_epoch.py` (one older night stacked along the predicted motion), `rubin_coverage.py` (does the region hold simulated objects) |
| Whole Fink export linked patch by patch, with injections, shuffles, negatives and known TNOs (frozen plan `rubin/plans/survey_2.json`) | `survey_link.py`, `survey_bench.py` (timing on a synthetic dense patch) |
| The linker on the Metal GPU, same links as `rubin_link.py` | `rubin_link_gpu.py` (+ `rubin_link_metal.metal`, `rubin_link_metal.m`), `rubin_link_gpu_parity.py` |

## Traps

- `refine.py`, `s2_common.py` and `fast_stack.py` exist both in `common/` and in `common/v9/code/`, and the first two differ. v17 uses the `common/v9/code/` copies, because that folder comes first on `sys.path`. `fields.py` also exists in several folders.
- Do not edit `common/v9/code/` or `common/v10_*.py`. Add a new version beside them.
- Map building starts new Python processes during a run, so editing a file it uses changes a search that is already running. Check `status.py` first.
- Freezes record a hash of every code file a run uses, and `status.py` lists the files that changed since. Status resolves unambiguous moves and flags missing or changed files. Preserve the original freeze.
- Google Drive keeps the bundle names from before the regroup (`field_runs/x3/raw/S12.tar`). `common/data_layout.json` maps old `data/` paths to new ones, and `image_cache.py` and `drive_bundles.py` use it.

## History

- **`attic/`**: 58 scripts from earlier searches that nothing live imports or runs (ZTF, Milky Way, Planet Nine region, candidate A, V9 checks). Do not start new work from them.
- `decam_single_season/` holds `v2/`–`v9` and the `validation_*`, `s2_*`, `a_tracks.py` and `v9_*` scripts from earlier searches. Something live still imports or runs some of them, such as `v5/measure.py`, `v4/long_search.py`, `v9_motion.py`, `v9_rank.py` and `v9_search.py`.
- `decam_multi_season/evaluate.py`, `evaluate_v17*.py`, `validate_v17*.py`, `holdout.py` and `runner.py` ran the past tests. Use `harness.py` for new ones. Its scoring gives the same numbers as the old scripts on Evaluation 3 and Validation 4. Its `run` step was first used for Validation 5, after a rehearsal on the tuning tile.
- Notes on the V10 speed-ups (`V10*.md`) are in [docs/archive/v10/](../docs/archive/v10/).
