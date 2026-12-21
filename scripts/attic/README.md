# Attic: scripts from earlier searches

Moved here on 16 December 2026 so that `scripts/` holds mostly live code. Nothing live imports or runs these files; the check covered every Python import, every `name.py` mention in code, the docs and the plans.

Do not start new work from these files. They are kept so that old results can be reproduced and old docs still make sense.

| Prefix | Earlier work |
|---|---|
| `a_*` | candidate A follow-up (`data/decam_single_season/candidate_a`, which stays on this Mac) |
| `plane_*`, `plane_blind.sh` | Milky Way single-image search (stopped) |
| `p9_*`, `fetch_exposures.py`, `vet.py`, `deep.py`, `probe.py` | NSC DR2 search of the Planet Nine region |
| `ztf_*`, `show_motion.py`, `one_night_orbits.py`, `orbit_track_frames.py`, `recovery_plan.py`, `ztf_shift_stack.c` | ZTF pilot and one-night candidates |
| `decam_diff.py`, `decam_search.py`, `decam_inventory.py` | DECam bulge pilot |
| `validation_gaia/horizons/sky/stamps.py`, `known_astrometry/compare/download.py`, `s2_compare.py`, `s1_blind_*.py` | checks from up to 12 December, described in [docs/archive/README_2026-12-12.md](../../docs/archive/README_2026-12-12.md) |
| `v9_accuracy/link_test/replay/seasons/summary.py` | V9 checks, described in [scripts/common/v9/README.md](../common/v9/README.md) |
| `e1_*`, `diagnose_recall.py`, `modal_compare.py`, `modal_patch.py` | one-off E1 and Modal checks |
| `bench_verify.py`, `cascade.py`, `evaluate_v17.py`, `evaluate_v17_v2.py`, `fresh_c1.py`, `holdout.py`, `pooled_controls_test.py`, `real_sky_gpu.py`, `runner.py`, `test_cascade.py`, `test_v17_sparse_trial.py`, `v14_combined_5season.py`, `v15_anchors.py`, `v17_fast_bench.py`, `v17_fast_parity.py`, `v17_single_injection.py`, `v17_sparse_trial.py`, `v17_wide_bench.py`, `v20_parity.py`, `v27_validate.py`, `v28_bench.py`, `v29_near.py`, `v30_near.py`, `v31_validate.py`, `v35_audit.py`, `v35_c1.py`, `v36_c1_grid.py`, `validate_v17_v2.py` | finished multi-season experiments and past test runs from `decam_multi_season/`, moved on 21 December 2026 |
| `make_kbmod_notebook.py` | builder for the KBMOD comparison notebook, from `kbmod_compare/` |

## Single-season searches

Moved here on 21 December 2026, unedited:

- **`decam_single_season/`**: the one-season DECam searches `v2`–`v9`, their validation runs, the cross-season follow-up and the `overnight/` runs.
- **`v10_single_season/`**: the V10 field runner, joint motion scoring and speed checks from `common/`, and the old whole-field search (`field_search.py`).

`overnight/plan.py` and `overnight/run.py` made each DES field's tile folders, and `overnight/season_lists.py` its `chosen.json`. Every DES field has them except E2, which is sealed. The multi-season search starts from those files, so another DES field needs these scripts first. They depend on their old places, so run them from the last commit that has them there:

```sh
git worktree add ../tno-search-old 334d73c
```

## Running one

Paths inside these files still say `scripts/NAME.py`, and many find their imports next to themselves. Move the file back first, run it from the project root, then move it here again:

```sh
git mv scripts/attic/NAME.py scripts/ && .venv/bin/python -B scripts/NAME.py ...
```

Multi-season scripts go back to `scripts/decam_multi_season/` instead of `scripts/`. Commands for them in the docs and in their own docstrings assume that folder.

## Deleted experiments

The v12–v18 tuning, v21–v34 speed and strip trials, the old validation harness (`harness.py`) and the one-off lead checks were deleted on 21 December 2026. The docs still name them where they explain a result. The last commit with all of them, and the live code they need, is `b122ca0`:

```sh
git worktree add ../tno-search-old b122ca0
```

There they are in `scripts/decam_multi_season/`, and their procedures are in `scripts/metal_maps.md`.
